#!/usr/bin/env python3
"""Shared graph utilities and GNN policy for PPO elimination-forest learning."""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

FEATURE_NAMES = ["degree", "normalized_degree", "log_degree"]


def load_pace_graph(path):
    """Load an undirected PACE .gr graph; vertices are zero-based."""
    path = Path(path)
    n = None
    edges = set()
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith(("c", "#", "%")):
                continue
            parts = line.split()
            if parts[0] == "p":
                n = int(parts[-2])
                continue
            if parts[0] in ("e", "a"):
                parts = parts[1:]
            if len(parts) < 2:
                continue
            if n is None:
                raise ValueError(f"Missing PACE header in {path}")
            u, v = int(parts[0]) - 1, int(parts[1]) - 1
            if u == v:
                continue
            if not (0 <= u < n and 0 <= v < n):
                raise ValueError(f"Invalid edge ({u + 1}, {v + 1}) in {path}")
            edges.add((min(u, v), max(u, v)))
    if n is None or n < 1:
        raise ValueError(f"Invalid or missing vertex count in {path}")
    return list(range(n)), sorted(edges)


def load_quality_labels(path, n):
    import csv

    labels = {}
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"Missing CSV header in {path}")
        cols = {name.strip().lower(): name for name in reader.fieldnames}
        if "vertex" not in cols or "quality" not in cols:
            raise ValueError(f"{path} must contain vertex and quality columns")
        for row in reader:
            v = int(row[cols["vertex"]]) - 1
            q = float(row[cols["quality"]])
            if v < 0 or v >= n or not math.isfinite(q):
                raise ValueError(f"Invalid quality row in {path}: {row}")
            labels[v] = q
    if set(labels) != set(range(n)):
        raise ValueError(f"Incomplete vertex labels in {path}: {len(labels)}/{n}")
    return [labels[v] for v in range(n)]


def connected_components(vertices, edges):
    vertices = list(vertices)
    adjacency = {v: [] for v in vertices}
    for u, v in edges:
        adjacency[u].append(v)
        adjacency[v].append(u)
    seen = set()
    components = []
    for start in vertices:
        if start in seen:
            continue
        seen.add(start)
        stack = [start]
        comp = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adjacency[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        components.append(sorted(comp))
    return components


def build_graph_tensors(vertices, edges, device="cpu"):
    local = {v: i for i, v in enumerate(vertices)}
    degree = [0] * len(vertices)
    edge_pairs = []
    for u, v in edges:
        i, j = local[u], local[v]
        degree[i] += 1
        degree[j] += 1
        edge_pairs.extend(((i, j), (j, i)))
    max_degree = max(max(degree, default=0), 1)
    x = torch.tensor(
        [[float(d), float(d) / max_degree, math.log1p(d)] for d in degree],
        dtype=torch.float32,
        device=device,
    )
    if edge_pairs:
        edge_index = torch.tensor(edge_pairs, dtype=torch.long, device=device).t().contiguous()
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
    return x, edge_index


class GraphConvolution(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x, edge_index):
        n = x.size(0)
        loops = torch.arange(n, device=x.device, dtype=torch.long)
        loop_edges = torch.stack((loops, loops), dim=0)
        edge_index = torch.cat((edge_index, loop_edges), dim=1)
        src, dst = edge_index
        degree = torch.bincount(dst, minlength=n).to(dtype=x.dtype)
        inv_sqrt = degree.clamp(min=1).pow(-0.5)
        norm = inv_sqrt[src] * inv_sqrt[dst]
        transformed = self.linear(x)
        out = torch.zeros_like(transformed)
        out.index_add_(0, dst, transformed[src] * norm.unsqueeze(1))
        return out + self.bias


class EliminationActorCritic(nn.Module):
    """Node-wise categorical policy and graph-level state-value estimator."""

    def __init__(self, input_dim=3, hidden_dim=64, dropout=0.2):
        super().__init__()
        self.conv1 = GraphConvolution(input_dim, hidden_dim)
        self.conv2 = GraphConvolution(hidden_dim, hidden_dim)
        self.conv3 = GraphConvolution(hidden_dim, hidden_dim)
        self.dropout = float(dropout)
        self.policy_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.value_head = nn.Sequential(
            nn.Linear(2 * hidden_dim + 1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x, edge_index):
        h = F.relu(self.conv1(x, edge_index))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.relu(self.conv2(h, edge_index))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.relu(self.conv3(h, edge_index))

        # A supervised quality head predicts low values for good roots.
        # Negating it gives policy logits, where high values are preferred.
        logits = -self.policy_head(h).squeeze(-1)

        mean_pool = h.mean(dim=0)
        max_pool = h.max(dim=0).values
        log_size = torch.log1p(torch.tensor(float(h.size(0)), device=h.device, dtype=h.dtype)).view(1)
        graph_embedding = torch.cat((mean_pool, max_pool, log_size), dim=0)
        value = self.value_head(graph_embedding).squeeze(-1)
        return logits, value


def load_supervised_initialization(model, checkpoint_path, device):
    """Transfer the supervised GCN encoder and quality head into the PPO actor."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    source = checkpoint.get("model_state_dict", checkpoint)
    target = model.state_dict()
    transferred = {}
    for key, value in source.items():
        new_key = "policy_head." + key[len("quality_head."):] if key.startswith("quality_head.") else key
        if new_key in target and target[new_key].shape == value.shape:
            transferred[new_key] = value
    missing, unexpected = model.load_state_dict(transferred, strict=False)
    required = ["conv1.linear.weight", "conv2.linear.weight", "conv3.linear.weight", "policy_head.0.weight", "policy_head.2.weight"]
    absent = [key for key in required if key not in transferred]
    if absent:
        raise ValueError(
            "Could not transfer expected supervised parameters: " + ", ".join(absent)
        )
    return sorted(transferred.keys())


def construct_forest(model, vertices, edges, device="cpu", deterministic=True):
    """Autoregressively construct an elimination forest using the policy."""
    from torch.distributions import Categorical

    parent = {}
    depth = {}
    decisions = []
    model.eval()

    def recurse(comp_vertices, comp_edges, parent_vertex):
        if not comp_vertices:
            return
        x, edge_index = build_graph_tensors(comp_vertices, comp_edges, device)
        with torch.no_grad():
            logits, _ = model(x, edge_index)
            if deterministic:
                local_idx = int(torch.argmax(logits).item())
            else:
                local_idx = int(Categorical(logits=logits).sample().item())
        root = comp_vertices[local_idx]
        parent[root] = parent_vertex
        depth[root] = 1 if parent_vertex is None else depth[parent_vertex] + 1
        decisions.append({
            "root": root + 1,
            "parent": None if parent_vertex is None else parent_vertex + 1,
            "depth": depth[root],
            "component_size": len(comp_vertices),
            "policy_logit": float(logits[local_idx].item()),
        })
        remaining_vertices = [v for v in comp_vertices if v != root]
        remaining_edges = [(u, v) for u, v in comp_edges if u != root and v != root]
        components = connected_components(remaining_vertices, remaining_edges)
        for comp in components:
            comp_set = set(comp)
            comp_edges_local = [(u, v) for u, v in remaining_edges if u in comp_set and v in comp_set]
            recurse(comp, comp_edges_local, root)

    for comp in connected_components(vertices, edges):
        comp_set = set(comp)
        comp_edges = [(u, v) for u, v in edges if u in comp_set and v in comp_set]
        recurse(comp, comp_edges, None)

    height = max(depth.values(), default=0)
    return parent, depth, height, decisions


def validate_elimination_forest(vertices, edges, parent):
    if set(parent) != set(vertices):
        raise ValueError("Parent map does not contain every vertex.")
    for v in vertices:
        seen = set()
        cur = v
        while cur is not None:
            if cur in seen:
                raise ValueError(f"Cycle detected at vertex {v + 1}")
            seen.add(cur)
            cur = parent[cur]
    def is_ancestor(a, v):
        cur = parent[v]
        while cur is not None:
            if cur == a:
                return True
            cur = parent[cur]
        return False
    violations = [(u + 1, v + 1) for u, v in edges if not is_ancestor(u, v) and not is_ancestor(v, u)]
    if violations:
        raise ValueError(f"Elimination-forest property violated by edges: {violations[:10]}")
    return True
