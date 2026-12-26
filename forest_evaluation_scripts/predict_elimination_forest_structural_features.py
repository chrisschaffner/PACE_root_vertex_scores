#!/usr/bin/env python3
"""Generate GNN-predicted elimination forests from PACE .gr graphs.

The model is the multi-task GCN trained by train_gcn_forest.py. At each
recursive connected graph state, it predicts per-vertex root qualities and
selects the lowest-scoring vertex. Removing that root splits the graph into
components, which are processed recursively. The resulting parent pointers
are an elimination forest.

This is greedy autoregressive inference (one root choice per state), not
top-k search. It always constructs a structurally valid elimination forest
provided the input graph is parsed correctly; optimal height is not guaranteed.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import networkx as nx


FEATURE_NAMES = [
    "degree",
    "normalized_degree",
    "log_degree",
    "betweenness_centrality",
    "closeness_centrality",
    "normalized_eccentricity",
]


class GraphConvolution(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x, edge_index):
        n = x.size(0)
        loops = torch.arange(n, device=x.device, dtype=torch.long)
        loop_edges = torch.stack([loops, loops], dim=0)
        edge_index = torch.cat([edge_index, loop_edges], dim=1)
        src, dst = edge_index
        degree = torch.bincount(dst, minlength=n).to(dtype=x.dtype)
        inv_sqrt = degree.clamp(min=1).pow(-0.5)
        norm = inv_sqrt[src] * inv_sqrt[dst]
        transformed = self.linear(x)
        out = torch.zeros_like(transformed)
        out.index_add_(0, dst, transformed[src] * norm.unsqueeze(1))
        return out + self.bias


class RootQualityGCN(nn.Module):
    """Architecture compatible with scalar and legacy multitask checkpoints."""

    def __init__(self, input_dim=6, hidden_dim=64, dropout=0.2,
                 has_depth_head=False):
        super().__init__()
        self.conv1 = GraphConvolution(input_dim, hidden_dim)
        self.conv2 = GraphConvolution(hidden_dim, hidden_dim)
        self.conv3 = GraphConvolution(hidden_dim, hidden_dim)
        self.dropout = dropout
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.has_depth_head = has_depth_head
        if self.has_depth_head:
            self.depth_head = nn.Sequential(
                nn.Linear(2 * hidden_dim + 1, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, 1),
            )

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.conv2(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.conv3(x, edge_index))
        quality_pred = self.head(x).squeeze(-1)
        if not self.has_depth_head:
            return quality_pred

        mean_pool = x.mean(dim=0)
        max_pool = x.max(dim=0).values
        graph_size = torch.log1p(
            torch.tensor(float(x.size(0)), dtype=x.dtype, device=x.device)
        ).view(1)
        graph_embedding = torch.cat([mean_pool, max_pool, graph_size])
        depth_pred = self.depth_head(graph_embedding).squeeze(-1)
        return quality_pred, depth_pred


def load_pace_graph(path):
    """Read an undirected PACE graph; return 0-based vertices and edges."""
    path = Path(path)
    n = None
    edges = set()
    with path.open("r") as f:
        for raw in f:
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
            u, v = int(parts[0]) - 1, int(parts[1]) - 1
            if u == v:
                continue
            if n is None:
                raise ValueError(f"Missing PACE header in {path}")
            if not (0 <= u < n and 0 <= v < n):
                raise ValueError(f"Invalid edge ({u + 1}, {v + 1}) in {path}")
            edges.add((min(u, v), max(u, v)))
    if n is None or n < 1:
        raise ValueError(f"Invalid or missing vertex count in {path}")
    return list(range(n)), sorted(edges)


def connected_components(vertices, edges):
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
        component = []
        while stack:
            u = stack.pop()
            component.append(u)
            for v in adjacency[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        components.append(sorted(component))
    return components


def build_features(vertices, edges, device):
    """Build the six node features used by train_gcn_new_node_features.py."""
    graph = nx.Graph()
    graph.add_nodes_from(vertices)
    graph.add_edges_from(edges)

    degree_map = dict(graph.degree())
    max_degree = max(max(degree_map.values(), default=0), 1)

    betweenness = nx.betweenness_centrality(graph, normalized=True)
    closeness = nx.closeness_centrality(graph)

    # Eccentricity is defined within connected components. Normalize each
    # component independently, matching the training feature implementation.
    normalized_eccentricity = {}
    for component in nx.connected_components(graph):
        subgraph = graph.subgraph(component)
        eccentricity = nx.eccentricity(subgraph)
        max_eccentricity = max(max(eccentricity.values(), default=0), 1)
        for vertex, value in eccentricity.items():
            normalized_eccentricity[vertex] = float(value) / max_eccentricity

    feature_rows = []
    for vertex in vertices:
        degree = degree_map[vertex]
        feature_rows.append([
            float(degree),
            float(degree) / max_degree,
            math.log1p(degree),
            float(betweenness[vertex]),
            float(closeness[vertex]),
            float(normalized_eccentricity[vertex]),
        ])

    x = torch.tensor(feature_rows, dtype=torch.float32, device=device)

    local = {v: i for i, v in enumerate(vertices)}
    edge_pairs = []
    for u, v in edges:
        i, j = local[u], local[v]
        edge_pairs.extend([(i, j), (j, i)])
    if edge_pairs:
        edge_index = torch.tensor(
            edge_pairs, dtype=torch.long, device=device
        ).t().contiguous()
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
    return x, edge_index


@torch.no_grad()
def predict_root(model, vertices, edges, device):
    x, edge_index = build_features(vertices, edges, device)
    output = model(x, edge_index)
    quality_pred = output[0] if isinstance(output, tuple) else output
    idx = int(torch.argmin(quality_pred).item())
    return vertices[idx], float(quality_pred[idx].item())


def construct_elimination_forest(model, vertices, edges, device):
    """Return parent/depth/score maps and maximum forest height."""
    parent = {}
    depth = {}
    scores = {}
    decisions = []

    def recurse(component_vertices, component_edges, parent_vertex):
        if not component_vertices:
            return
        root, score = predict_root(model, component_vertices, component_edges, device)
        parent[root] = parent_vertex
        depth[root] = 1 if parent_vertex is None else depth[parent_vertex] + 1
        scores[root] = score
        decisions.append({
            "root": root + 1,
            "parent": None if parent_vertex is None else parent_vertex + 1,
            "component_size": len(component_vertices),
            "predicted_quality": score,
        })
        remaining_vertices = [v for v in component_vertices if v != root]
        remaining_edges = [(u, v) for u, v in component_edges if u != root and v != root]
        for comp in connected_components(remaining_vertices, remaining_edges):
            comp_set = set(comp)
            comp_edges = [(u, v) for u, v in remaining_edges if u in comp_set and v in comp_set]
            recurse(comp, comp_edges, root)

    for comp in connected_components(vertices, edges):
        comp_set = set(comp)
        comp_edges = [(u, v) for u, v in edges if u in comp_set and v in comp_set]
        recurse(comp, comp_edges, None)

    height = max(depth.values(), default=0)
    return parent, depth, scores, height, decisions


def is_ancestor(ancestor, vertex, parent):
    current = parent[vertex]
    while current is not None:
        if current == ancestor:
            return True
        current = parent[current]
    return False


def validate_forest(vertices, edges, parent):
    if set(parent) != set(vertices):
        raise ValueError("Parent map does not contain every graph vertex exactly once.")
    for v, p in parent.items():
        if p is not None and (p not in parent or p == v):
            raise ValueError(f"Invalid parent pointer for vertex {v + 1}: {p}")
        seen = set()
        current = v
        while current is not None:
            if current in seen:
                raise ValueError(f"Cycle detected in parent pointers at vertex {v + 1}.")
            seen.add(current)
            current = parent[current]
    violations = []
    for u, v in edges:
        if not is_ancestor(u, v, parent) and not is_ancestor(v, u, parent):
            violations.append((u + 1, v + 1))
    if violations:
        preview = violations[:10]
        raise ValueError(
            f"Elimination-forest property violated for {len(violations)} edges; "
            f"first violations: {preview}"
        )
    return True


def exact_tree_depth_from_csv(path):
    with Path(path).open("r", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "quality" not in reader.fieldnames:
            raise ValueError(f"{path} must contain a 'quality' column")
        values = [float(row["quality"]) for row in reader]
    if not values:
        raise ValueError(f"No quality values in {path}")
    return min(values)


def save_outputs(out_dir, graph_name, parent, depth, scores, decisions):
    out_dir.mkdir(parents=True, exist_ok=True)
    forest_path = out_dir / f"{graph_name}_forest.csv"
    with forest_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["vertex", "parent", "depth", "predicted_quality"])
        for v in sorted(parent):
            writer.writerow([
                v + 1,
                "" if parent[v] is None else parent[v] + 1,
                depth[v],
                scores[v],
            ])
    decisions_path = out_dir / f"{graph_name}_decisions.json"
    with decisions_path.open("w") as f:
        json.dump(decisions, f, indent=2)
    return forest_path, decisions_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="dataset", help="Dataset root containing one folder per original graph")
    parser.add_argument("--split-file", default="checkpoints_multitask_w1/split.json", help="Group split JSON; only its test groups are evaluated")
    parser.add_argument("--checkpoint", default="checkpoints_forest_set/best_model.pt")
    parser.add_argument("--output-dir", default="forest_predictions")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--all-groups", action="store_true", help="Predict every dataset group instead of only test groups")
    args = parser.parse_args()

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    state_dict = checkpoint["model_state_dict"]
    has_depth_head = any(key.startswith("depth_head.") for key in state_dict)
    model = RootQualityGCN(
        input_dim=checkpoint.get("input_dim", 6),
        hidden_dim=checkpoint.get("hidden_dim", 64),
        dropout=checkpoint.get("dropout", 0.2),
        has_depth_head=has_depth_head,
    ).to(device)
    model.load_state_dict(state_dict, strict=True)

    checkpoint_feature_names = checkpoint.get("feature_names")
    if checkpoint_feature_names is not None and list(checkpoint_feature_names) != FEATURE_NAMES:
        raise ValueError(
            "Checkpoint feature order does not match inference features. "
            f"Checkpoint: {checkpoint_feature_names}; inference: {FEATURE_NAMES}"
        )
    if model.conv1.linear.in_features != len(FEATURE_NAMES):
        raise ValueError(
            f"Checkpoint expects {model.conv1.linear.in_features} input features, "
            f"but inference builds {len(FEATURE_NAMES)}."
        )
    model.eval()

    print(f"Device: {device}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Architecture: {checkpoint.get('architecture', 'scalar quality' if not has_depth_head else 'multitask quality + depth')}")
    print(f"Input features ({len(FEATURE_NAMES)}): {FEATURE_NAMES}")
    print("Inference: greedy autoregressive root selection (no top-k branching)")

    dataset_dir = Path(args.dataset)
    if args.all_groups:
        groups = sorted(p.name for p in dataset_dir.iterdir() if p.is_dir())
    else:
        with Path(args.split_file).open("r") as f:
            groups = json.load(f)["test"]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []

    for i, group in enumerate(groups, start=1):
        graph_dir = dataset_dir / group
        graph_path = graph_dir / "root.gr"
        labels_path = graph_dir / "root.csv"
        if not graph_path.exists():
            print(f"[{i}/{len(groups)}] Skip {group}: missing root.gr")
            continue
        vertices, edges = load_pace_graph(graph_path)
        parent, depth, scores, height, decisions = construct_elimination_forest(
            model, vertices, edges, device
        )
        validate_forest(vertices, edges, parent)
        forest_path, decisions_path = save_outputs(
            output_dir, group, parent, depth, scores, decisions
        )

        exact_td = None
        gap = None
        if labels_path.exists():
            exact_td = exact_tree_depth_from_csv(labels_path)
            gap = height - exact_td

        result = {
            "graph": group,
            "num_vertices": len(vertices),
            "num_edges": len(edges),
            "predicted_forest_height": height,
            "exact_tree_depth": exact_td,
            "height_gap": gap,
            "exact": None if gap is None else int(gap == 0),
            "forest_csv": forest_path.name,
            "decisions_json": decisions_path.name,
        }
        results.append(result)
        gap_text = "n/a" if gap is None else f"{gap:.1f}"
        exact_text = "n/a" if exact_td is None else f"{exact_td:.1f}"
        print(
            f"[{i:3d}/{len(groups)}] {group:20s} "
            f"height={height:4d} exact_td={exact_text:>6s} gap={gap_text:>6s} "
            f"roots={sum(p is None for p in parent.values()):3d}"
        )

    results_path = output_dir / "forest_results.csv"
    if results:
        with results_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)

    comparable = [r for r in results if r["height_gap"] is not None]
    if comparable:
        n = len(comparable)
        exact_rate = sum(r["exact"] for r in comparable) / n
        mean_gap = sum(r["height_gap"] for r in comparable) / n
        mean_height = sum(r["predicted_forest_height"] for r in comparable) / n
        print("\n" + "=" * 68)
        print("AUTOREGRESSIVE ELIMINATION FOREST EVALUATION")
        print("=" * 68)
        print(f"Evaluated graphs:       {n}")
        print(f"Exact forest rate:      {100 * exact_rate:.2f}%")
        print(f"Mean predicted height:  {mean_height:.3f}")
        print(f"Mean height gap:        {mean_gap:.3f}")
        print(f"Maximum height gap:     {max(r['height_gap'] for r in comparable):.3f}")
    print(f"\nParent-pointer forests: {output_dir}")
    print(f"Summary:                {results_path}")


if __name__ == "__main__":
    main()
