import numpy as np
import torch
from torch_geometric.datasets import Planetoid, KarateClub, WebKB, Reddit
from torch_geometric.utils import coalesce, to_undirected

def load_data(dataset_name, root="../data"):
    name = dataset_name.strip().lower()
    if name == "karateclub":
        dataset = KarateClub()
        return dataset, dataset[0]
    if name in {"cora", "citeseer", "pubmed"}:
        canonical = {"cora": "Cora", "citeseer": "Citeseer", "pubmed": "PubMed"}[name]
        dataset = Planetoid(root=root, name=canonical)
        return dataset, dataset[0]
    if name == "reddit":
        dataset = Reddit(root=f"{root}/Reddit")
        return dataset, dataset[0]
    if name in {"ogbn-arxiv", "ogbn_arxiv", "ogbnarxiv", "ogb-arxiv", "arxiv"}:
        from ogb.nodeproppred import PygNodePropPredDataset
        dataset = PygNodePropPredDataset(name="ogbn-arxiv", root=f"{root}/OGB")
        data = dataset[0]
        data.y = data.y.view(-1).long()
        data.edge_index = coalesce(to_undirected(data.edge_index, num_nodes=data.num_nodes), num_nodes=data.num_nodes)
        return dataset, data
    if name in {"texas", "cornell", "wisconsin"}:
        canonical = name.capitalize()
        dataset = WebKB(root=root, name=canonical)
        return dataset, dataset[0]
    raise ValueError(f"Dataset {dataset_name} not supported.")

def row_normalize(x, eps=1e-12):
    norm = torch.norm(x, p=2, dim=1, keepdim=True)
    return x / (norm + eps)

def random_node_split(num_nodes, train_ratio, val_ratio, test_ratio, seed=42):
    torch.manual_seed(seed)
    perm = torch.randperm(num_nodes)
    n_train = int(train_ratio * num_nodes)
    n_val = int(val_ratio * num_nodes)
    train_idx = perm[:n_train]
    val_idx = perm[n_train:n_train + n_val]
    test_idx = perm[n_train + n_val:]
    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)
    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True
    return train_mask, val_mask, test_mask

def partition_data(data, num_clients):
    indices = np.random.permutation(data.num_nodes)
    split_indices = np.array_split(indices, num_clients)
    return [torch.tensor(idx, dtype=torch.long) for idx in split_indices]

