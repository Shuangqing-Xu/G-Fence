import numpy as np
import torch

from .constants import BASE, PRECISION_FRACTIONAL, Q, inverse_for_precision
from .gpu_arithmetic import encode_gpu, sum_mod_Q_gpu, radix_split_mult_gpu, mul_gpu, mul_gpu_int, fast_mul_mod_Q_gpu, b2a_gpu, share_tensor_gpu
from .rss import reconstruct_array, decode

def generate_onehot_shares_shuffle_gpu(n_samples, table_size, q, device):
    base_vectors = torch.zeros((n_samples, table_size), dtype=torch.int64, device=device)
    base_vectors[:, 0] = 1
    first = torch.randint(0, q, (n_samples, table_size), dtype=torch.int64, device=device)
    second = torch.randint(0, q, (n_samples, table_size), dtype=torch.int64, device=device)
    third = (base_vectors + (2 * q) - first - second) % q
    shares = torch.stack([first, second, third], dim=-1)
    for _ in range(3):
        pi = torch.rand((n_samples, table_size), device=device).argsort(dim=1)
        pi_expanded = pi.unsqueeze(-1).expand(-1, -1, 3)
        reshuffled = torch.gather(shares, 1, pi_expanded)
        m0 = torch.randint(0, q, (n_samples, table_size), dtype=torch.int64, device=device)
        m1 = torch.randint(0, q, (n_samples, table_size), dtype=torch.int64, device=device)
        m2 = ((2 * q) - m0 - m1) % q
        shares = (reshuffled + torch.stack([m0, m1, m2], dim=-1)) % q
    return shares

def generate_onehot_shares_shuffle_gpu_inplace(n_samples, table_size, q, device):
    shares = torch.empty((n_samples, table_size, 3), dtype=torch.int64, device=device)
    shares[..., 0].random_(0, q)
    shares[..., 1].random_(0, q)
    shares[..., 2] = 0
    shares[:, 0, 2] = 1
    shares[..., 2] = (shares[..., 2] + (2 * q) - shares[..., 0] - shares[..., 1]) % q
    for _ in range(3):
        pi = torch.rand((n_samples, table_size), device=device).argsort(dim=1)
        pi_expanded = pi.unsqueeze(-1).expand(-1, -1, 3)
        reshuffled = torch.gather(shares, 1, pi_expanded)
        del pi, pi_expanded
        shares[..., 0].random_(0, q)
        shares[..., 1].random_(0, q)
        shares[..., 2] = ((2 * q) - shares[..., 0] - shares[..., 1]) % q
        shares.add_(reshuffled).remainder_(q)
        del reshuffled
    return shares

def generate_onehot_shares_shuffle_gpu_malicious(n_samples, table_size, q, device):
    base = torch.zeros((n_samples, table_size), dtype=torch.int64, device=device)
    base[:, 0] = 1
    first = torch.randint(0, 2, base.shape, dtype=torch.int64, device=device)
    second = torch.randint(0, 2, base.shape, dtype=torch.int64, device=device)
    shares = torch.stack([first, second, base ^ first ^ second], dim=-1)
    for _ in range(3):
        permutation = torch.rand((n_samples, table_size), device=device).argsort(dim=1)
        shuffled = torch.gather(shares, 1, permutation.unsqueeze(-1).expand(-1, -1, 3))
        mask_first = torch.randint(0, 2, base.shape, dtype=torch.int64, device=device)
        mask_second = torch.randint(0, 2, base.shape, dtype=torch.int64, device=device)
        masks = torch.stack([mask_first, mask_second, mask_first ^ mask_second], dim=-1)
        shares = shuffled ^ masks
    return b2a_gpu(shares, q, device)

def verify_onehot_shares_gpu(shares, alpha_public, q, device):
    sums = sum_mod_Q_gpu(shares, dim=1, q=q)
    total = sum_mod_Q_gpu(sums, dim=1, q=q)
    if torch.any(total != 1):
        return False
    first, second, third = shares[..., 0], shares[..., 1], shares[..., 2]
    square_first = fast_mul_mod_Q_gpu(first, (first + 2 * second) % q, q)
    square_second = fast_mul_mod_Q_gpu(second, (second + 2 * third) % q, q)
    square_third = fast_mul_mod_Q_gpu(third, (third + 2 * first) % q, q)
    alpha = alpha_public.unsqueeze(0)
    weighted_first = sum_mod_Q_gpu(fast_mul_mod_Q_gpu((square_first - first + q) % q, alpha, q), dim=1, q=q)
    weighted_second = sum_mod_Q_gpu(fast_mul_mod_Q_gpu((square_second - second + q) % q, alpha, q), dim=1, q=q)
    weighted_third = sum_mod_Q_gpu(fast_mul_mod_Q_gpu((square_third - third + q) % q, alpha, q), dim=1, q=q)
    return not torch.any((weighted_first + weighted_second + weighted_third) % q != 0).item()

def verify_scalar_multiplication_gpu(left, right, product, q, device):
    shape = left.shape[:-1]
    mask = share_tensor_gpu(torch.randint(0, q, shape, dtype=torch.int64, device=device), q, device)
    check_mask = share_tensor_gpu(torch.randint(0, q, shape, dtype=torch.int64, device=device), q, device)
    masked_product = mul_gpu_int(mask, right, q, device)
    challenge = torch.randint(0, q, shape, dtype=torch.int64, device=device).unsqueeze(-1)
    opened = sum_mod_Q_gpu((left + fast_mul_mod_Q_gpu(challenge, mask, q)) % q, dim=-1, q=q)
    discrepancy = ((product + fast_mul_mod_Q_gpu(challenge, masked_product, q)) % q - fast_mul_mod_Q_gpu(opened.unsqueeze(-1), right, q) + q) % q
    checked = mul_gpu_int(check_mask, discrepancy, q, device)
    return not torch.any(sum_mod_Q_gpu(checked, dim=-1, q=q) != 0).item()

def secure_noise_sampling_gpu(tables_np, support_vals_np, n_samples, device, q=Q, precision_fractional=PRECISION_FRACTIONAL, support_is_encoded=False, scale_factor=None, inverse=None, inplace_onehot=False):
    n_layers = tables_np.shape[0]
    table_size = tables_np.shape[1]
    tables = torch.tensor(tables_np, dtype=torch.int64, device=device)
    if support_is_encoded:
        support_vals = torch.tensor(support_vals_np, dtype=torch.int64, device=device)
        encoded_support = support_vals % q
    else:
        support_vals = torch.tensor(support_vals_np, dtype=torch.float64, device=device)
        encoded_support = encode_gpu(support_vals, device, precision_fractional=precision_fractional)
    inverse = inverse if inverse is not None else inverse_for_precision(precision_fractional)
    scale_t = torch.tensor(scale_factor if scale_factor is not None else BASE**precision_fractional, dtype=torch.int64, device=device)
    y_next = torch.zeros((n_samples, 3), dtype=torch.int64, device=device)
    onehot_fn = generate_onehot_shares_shuffle_gpu_inplace if inplace_onehot else generate_onehot_shares_shuffle_gpu
    for i in reversed(range(n_layers)):
        table = tables[i]
        x_i = (table != -1).sum().item()
        onehot_shares = onehot_fn(n_samples, table_size, q, device)
        if x_i < table_size:
            c_p = sum_mod_Q_gpu(onehot_shares[:, x_i:, :], dim=1, q=q)
        else:
            c_p = torch.zeros((n_samples, 3), dtype=torch.int64, device=device)
        c_p_fixed = radix_split_mult_gpu(c_p, scale_t, op="mul", q=q)
        term1 = torch.zeros((n_samples, 3), dtype=torch.int64, device=device)
        if x_i > 0:
            valid_entries = table[:x_i]
            encoded_table_values = encoded_support[valid_entries]
            valid_onehot = onehot_shares[:, :x_i, :]
            for s in range(3):
                term1[:, s] = radix_split_mult_gpu(valid_onehot[:, :, s], encoded_table_values, op="matmul", q=q)
        term2 = mul_gpu(c_p_fixed, y_next, q, device, inverse=inverse)
        y_next = (term1 + term2) % q
        if device != "cpu" and torch.device(device).type == "cuda":
            torch.cuda.empty_cache()
    return y_next.cpu().numpy()

def secure_noise_sampling_gpu_malicious(tables_np, support_vals_np, n_samples, device, q=Q, precision_fractional=15):
    n_layers = tables_np.shape[0]
    table_size = tables_np.shape[1]
    tables = torch.tensor(tables_np, dtype=torch.int64, device=device)
    support_vals = torch.tensor(support_vals_np, dtype=torch.float64, device=device)
    encoded_support = encode_gpu(support_vals, device, precision_fractional=precision_fractional)
    y_next = torch.zeros((n_samples, 3), dtype=torch.int64, device=device)
    alpha_public = torch.randint(1, q, (table_size,), dtype=torch.int64, device=device)
    for i in reversed(range(n_layers)):
        table = tables[i]
        x_i = (table != -1).sum().item()
        onehot_shares = generate_onehot_shares_shuffle_gpu_malicious(n_samples, table_size, q, device)
        if not verify_onehot_shares_gpu(onehot_shares, alpha_public, q, device):
            raise RuntimeError("One-hot verification failed.")
        if x_i < table_size:
            c_p = sum_mod_Q_gpu(onehot_shares[:, x_i:, :], dim=1, q=q)
        else:
            c_p = torch.zeros((n_samples, 3), dtype=torch.int64, device=device)
        term1 = torch.zeros((n_samples, 3), dtype=torch.int64, device=device)
        if x_i > 0:
            valid_entries = table[:x_i]
            encoded_table_values = encoded_support[valid_entries]
            valid_onehot = onehot_shares[:, :x_i, :]
            for s in range(3):
                term1[:, s] = radix_split_mult_gpu(valid_onehot[:, :, s], encoded_table_values, op="matmul", q=q)
        term2 = mul_gpu_int(c_p, y_next, q, device)
        if not verify_scalar_multiplication_gpu(c_p, y_next, term2, q, device):
            raise RuntimeError("Noise chaining verification failed.")
        y_next = (term1 + term2) % q
    return y_next.cpu().numpy()

def get_dp_noise_shares(n_total, tables_np, support_vals_np, q, scale_factor, chunk_size=512):
    num_gpus = torch.cuda.device_count()
    devices = [torch.device(f"cuda:{i}") for i in range(num_gpus)] if num_gpus > 0 else [torch.device("cpu")]
    all_noise = []
    for i, start_idx in enumerate(range(0, n_total, chunk_size)):
        cur_device = devices[i % len(devices)]
        cur_n = min(chunk_size, n_total - start_idx)
        noise_chunk = secure_noise_sampling_gpu(
            tables_np,
            support_vals_np,
            cur_n,
            cur_device,
            q=q,
            support_is_encoded=True,
            scale_factor=scale_factor,
            inplace_onehot=True,
        )
        all_noise.append(noise_chunk)
    return np.concatenate(all_noise, axis=0)

def plaintext_noise_sampling(tables, support_vals, n_samples):
    n_layers = tables.shape[0]
    table_size = tables.shape[1]
    y_next = np.zeros(n_samples)
    for i in reversed(range(n_layers)):
        table = tables[i]
        valid_indices = table[table != -1]
        x_i = len(valid_indices)
        indices = np.random.randint(0, table_size, size=n_samples)
        onehot = np.zeros((n_samples, table_size))
        onehot[np.arange(n_samples), indices] = 1
        c_p = onehot[:, x_i:].sum(axis=1) if x_i < table_size else np.zeros(n_samples)
        if x_i > 0:
            term1 = np.zeros(n_samples)
            table_values = support_vals[valid_indices]
            for k in range(x_i):
                term1 += onehot[:, k] * table_values[k]
        else:
            term1 = np.zeros(n_samples)
        y_next = term1 + c_p * y_next
    return y_next

def reconstruct_noise(noise_shares, precision_fractional=PRECISION_FRACTIONAL):
    noise_rec = reconstruct_array(noise_shares)
    return np.array([decode(x, precision_fractional=precision_fractional) for x in noise_rec])

