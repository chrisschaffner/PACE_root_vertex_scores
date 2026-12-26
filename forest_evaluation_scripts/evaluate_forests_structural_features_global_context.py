#!/usr/bin/env python3
"""
Evaluate GNN-guided top-k search for tree-depth elimination forests.

The GNN proposes candidate roots. For each candidate, the algorithm
recursively searches the resulting connected components and chooses
the root that produces the smallest final forest height.

Supported checkpoints:
- Single-head checkpoints with a `head` vertex-quality head.
- Multi-task checkpoints with a `quality_head`, `root_head`,
  or `vertex_head` vertex-quality head.
- Both local-only GCN checkpoints and global-context GCN checkpoints
  (with optional `node_norm` and `global_proj` layers).

The graph-level tree-depth head, if present, is ignored.

The six node features must match the structural-feature training script.

Example:
    python evaluate_forests.py --k 1
    python evaluate_forests.py --k 3
    python evaluate_forests.py --k 5

A maximum expansion budget can be set with:
    --max-expanded-states 10000

Use --max-expanded-states 0 for no limit.
"""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import networkx as nx


# ============================================================
# GCN architecture
# ============================================================

class GraphConvolution(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()

        self.linear = nn.Linear(
            in_features,
            out_features,
            bias=False
        )
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x, edge_index):
        num_nodes = x.size(0)

        self_loops = torch.arange(
            num_nodes,
            device=x.device,
            dtype=torch.long
        )

        self_loop_edges = torch.stack(
            [self_loops, self_loops],
            dim=0
        )

        edge_index = torch.cat(
            [edge_index, self_loop_edges],
            dim=1
        )

        src = edge_index[0]
        dst = edge_index[1]

        degree = torch.zeros(
            num_nodes,
            device=x.device,
            dtype=x.dtype
        )

        degree.index_add_(
            0,
            dst,
            torch.ones_like(dst, dtype=x.dtype)
        )

        degree_inv_sqrt = degree.clamp(min=1).pow(-0.5)

        # Symmetric GCN normalization: D^(-1/2) A D^(-1/2)
        norm = (
            degree_inv_sqrt[src]
            * degree_inv_sqrt[dst]
        )

        x = self.linear(x)

        out = torch.zeros_like(x)

        out.index_add_(
            0,
            dst,
            x[src] * norm.unsqueeze(-1)
        )

        return out + self.bias


class RootQualityInferenceGCN(nn.Module):
    """
    Inference-only GCN supporting both local-only and global-context
    architectures.

    Auxiliary checkpoint heads are ignored.
    """

    def __init__(
        self,
        input_dim,
        hidden_dim,
        dropout,
        head_prefix,
        head_modules,
        use_global_context=False,
        use_layer_norm=False,
        global_proj_modules=None,
    ):
        super().__init__()

        self.conv1 = GraphConvolution(input_dim, hidden_dim)
        self.conv2 = GraphConvolution(hidden_dim, hidden_dim)
        self.conv3 = GraphConvolution(hidden_dim, hidden_dim)

        self.dropout = dropout
        self.head_prefix = head_prefix
        self.use_global_context = use_global_context
        self.use_layer_norm = use_layer_norm

        if use_layer_norm:
            self.node_norm = nn.LayerNorm(hidden_dim)

        if use_global_context:
            if global_proj_modules is None:
                raise ValueError(
                    "global_proj_modules must be provided when "
                    "use_global_context=True."
                )
            self.global_proj = nn.Sequential(*global_proj_modules)

        # Preserve the original Sequential layer indices so that
        # checkpoint keys such as head.0.weight and head.2.weight
        # load correctly.
        setattr(
            self,
            head_prefix,
            nn.Sequential(*head_modules)
        )

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(
            x,
            p=self.dropout,
            training=self.training
        )

        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = F.dropout(
            x,
            p=self.dropout,
            training=self.training
        )

        node_emb = F.relu(self.conv3(x, edge_index))

        if self.use_layer_norm:
            node_emb = self.node_norm(node_emb)

        if self.use_global_context:
            global_mean = node_emb.mean(dim=0, keepdim=True)
            global_max = node_emb.max(dim=0, keepdim=True).values
            global_raw = torch.cat([global_mean, global_max], dim=-1)

            graph_emb = self.global_proj(global_raw)
            graph_emb_expanded = graph_emb.expand(node_emb.size(0), -1)
            features_for_head = torch.cat(
                [node_emb, graph_emb_expanded],
                dim=-1
            )
        else:
            features_for_head = node_emb

        head = getattr(self, self.head_prefix)
        return head(features_for_head).squeeze(-1)


def _reconstruct_sequential(state, prefix):
    """
    Reconstruct an nn.Sequential block (Linear, LayerNorm, ReLU)
    from saved checkpoint state_dict keys with the given prefix.
    """
    layer_weights = {}
    full_prefix = prefix + "."

    for key, value in state.items():
        if not key.startswith(full_prefix):
            continue

        remainder = key[len(full_prefix):]
        parts = remainder.split(".")

        if len(parts) == 2 and parts[1] == "weight" and parts[0].isdigit():
            layer_weights[int(parts[0])] = value

    if not layer_weights:
        raise ValueError(f"No layer weights found for '{prefix}'.")

    max_index = max(layer_weights)
    modules = []

    for index in range(max_index + 1):
        if index in layer_weights:
            weight = layer_weights[index]
            if weight.ndim == 2:
                out_features, in_features = weight.shape
                modules.append(nn.Linear(int(in_features), int(out_features)))
            elif weight.ndim == 1:
                modules.append(nn.LayerNorm(int(weight.shape[0])))
            else:
                raise ValueError(
                    f"Unsupported parameter shape {tuple(weight.shape)} "
                    f"at {prefix}.{index}"
                )
        else:
            modules.append(nn.ReLU())

    return modules


def load_inference_model(checkpoint_path, device):
    """
    Loads the vertex-quality part of a single-head, multi-task,
    or global-context checkpoint.

    The auxiliary tree-depth head, if present, is ignored.
    """

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    state = checkpoint["model_state_dict"]

    # Find the vertex-quality head.
    possible_prefixes = [
        "quality_head",
        "root_head",
        "vertex_head",
        "head",
    ]

    head_prefix = None

    for prefix in possible_prefixes:
        if any(
            key.startswith(prefix + ".")
            and key.endswith(".weight")
            for key in state
        ):
            head_prefix = prefix
            break

    if head_prefix is None:
        raise ValueError(
            "Could not identify the vertex-quality head in the "
            "checkpoint. Expected one of: "
            + ", ".join(possible_prefixes)
        )

    conv1_weight = state.get("conv1.linear.weight")

    if conv1_weight is None:
        raise ValueError(
            "Checkpoint does not contain conv1.linear.weight. "
            "The graph-convolution architecture may be different."
        )

    input_dim = int(conv1_weight.shape[1])
    hidden_dim = int(conv1_weight.shape[0])

    dropout = float(checkpoint.get("dropout", 0.2))

    # Detect global context and LayerNorm from metadata or state_dict keys.
    has_global_proj_keys = any(
        key.startswith("global_proj.") for key in state
    )
    has_node_norm_keys = any(
        key.startswith("node_norm.") for key in state
    )

    use_global_context = bool(
        checkpoint.get("use_global_context", has_global_proj_keys)
    )
    use_layer_norm = bool(
        checkpoint.get("use_layer_norm", has_node_norm_keys)
    )

    head_modules = _reconstruct_sequential(state, head_prefix)

    global_proj_modules = None
    if use_global_context:
        global_proj_modules = _reconstruct_sequential(state, "global_proj")

    model = RootQualityInferenceGCN(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        dropout=dropout,
        head_prefix=head_prefix,
        head_modules=head_modules,
        use_global_context=use_global_context,
        use_layer_norm=use_layer_norm,
        global_proj_modules=global_proj_modules,
    ).to(device)

    # Load only the graph-convolution layers, optional context/norm layers,
    # and quality head.
    required_prefixes = [
        "conv1.",
        "conv2.",
        "conv3.",
        head_prefix + ".",
    ]
    if use_layer_norm:
        required_prefixes.append("node_norm.")
    if use_global_context:
        required_prefixes.append("global_proj.")

    inference_state = {
        key: value
        for key, value in state.items()
        if key.startswith(tuple(required_prefixes))
    }

    missing, unexpected = model.load_state_dict(
        inference_state,
        strict=False
    )

    if unexpected:
        raise ValueError(
            f"Unexpected checkpoint parameters: {unexpected}"
        )

    if missing:
        raise ValueError(
            "Missing inference-model parameters: "
            + ", ".join(missing)
        )

    model.eval()

    return model, checkpoint


# ============================================================
# PACE graph loading
# ============================================================

def load_pace_graph(path):
    """
    Reads a PACE tree-depth graph (.gr) file.

    Supports:
        p tdp n m
        u v
        ...

    Also supports edge lines prefixed with 'e'.

    Returns zero-based vertex IDs and undirected edges.
    """

    path = Path(path)

    num_vertices = None
    edges = set()

    with path.open("r") as f:
        for line in f:
            line = line.strip()

            if not line or line.startswith(("c", "#", "%")):
                continue

            parts = line.split()

            if parts[0] == "p":
                num_vertices = int(parts[2])
                continue

            if parts[0] == "e":
                parts = parts[1:]

            if len(parts) < 2:
                continue

            if not parts[0].isdigit():
                continue

            u = int(parts[0]) - 1
            v = int(parts[1]) - 1

            if u == v:
                continue

            edges.add((min(u, v), max(u, v)))

    if num_vertices is None:
        raise ValueError(f"No graph header found in {path}")

    if any(
        u < 0 or v < 0
        or u >= num_vertices
        or v >= num_vertices
        for u, v in edges
    ):
        raise ValueError(f"Invalid vertex ID in {path}")

    return list(range(num_vertices)), sorted(edges)


# ============================================================
# Graph utilities
# ============================================================

def connected_components(vertices, edges):
    """Find connected components in an induced graph."""

    adjacency = {v: [] for v in vertices}

    for u, v in edges:
        adjacency[u].append(v)
        adjacency[v].append(u)

    visited = set()
    components = []

    for start in vertices:
        if start in visited:
            continue

        stack = [start]
        visited.add(start)
        component = []

        while stack:
            vertex = stack.pop()
            component.append(vertex)

            for neighbor in adjacency[vertex]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    stack.append(neighbor)

        components.append(sorted(component))

    return components


def induced_edges(vertices, edges):
    vertex_set = set(vertices)

    return [
        (u, v)
        for u, v in edges
        if u in vertex_set and v in vertex_set
    ]


# ============================================================
# GNN features and inference
# ============================================================

def build_features(vertices, edges, device):
    """
    Six structural features, in exactly the order used for training:

    1. degree
    2. normalized_degree
    3. log_degree
    4. betweenness_centrality
    5. closeness_centrality
    6. normalized_eccentricity

    Eccentricity is normalized independently within each connected
    component, matching the training implementation.
    """

    local_index = {
        vertex: index
        for index, vertex in enumerate(vertices)
    }

    graph = nx.Graph()
    graph.add_nodes_from(vertices)
    graph.add_edges_from(edges)

    degrees_by_vertex = dict(graph.degree())
    max_degree = max(max(degrees_by_vertex.values(), default=0), 1)

    betweenness = nx.betweenness_centrality(graph, normalized=True)
    closeness = nx.closeness_centrality(graph)

    normalized_eccentricity = {}
    for component in nx.connected_components(graph):
        component_graph = graph.subgraph(component)
        eccentricities = nx.eccentricity(component_graph)
        max_eccentricity = max(max(eccentricities.values()), 1)
        for vertex, eccentricity in eccentricities.items():
            normalized_eccentricity[vertex] = (
                float(eccentricity) / float(max_eccentricity)
            )

    features = []
    edge_pairs = []

    for vertex in vertices:
        degree = degrees_by_vertex[vertex]
        features.append([
            float(degree),
            float(degree) / float(max_degree),
            math.log1p(degree),
            float(betweenness[vertex]),
            float(closeness[vertex]),
            float(normalized_eccentricity[vertex]),
        ])

    for u, v in edges:
        i = local_index[u]
        j = local_index[v]
        edge_pairs.append((i, j))
        edge_pairs.append((j, i))

    x = torch.tensor(
        features,
        dtype=torch.float32,
        device=device
    )

    if edge_pairs:
        edge_index = torch.tensor(
            edge_pairs,
            dtype=torch.long,
            device=device
        ).t().contiguous()
    else:
        edge_index = torch.empty(
            (2, 0),
            dtype=torch.long,
            device=device
        )

    return x, edge_index


@torch.no_grad()
def predict_vertex_scores(model, vertices, edges, device, stats):
    """
    Returns predicted quality scores for all vertices.

    Lower predicted quality means a better root.
    """

    x, edge_index = build_features(
        vertices,
        edges,
        device
    )

    predictions = model(x, edge_index)

    stats["gnn_evaluations"] += 1

    return {
        vertex: float(predictions[index].item())
        for index, vertex in enumerate(vertices)
    }


# ============================================================
# Recursive top-k search
# ============================================================

class TopKEliminationSearch:
    """
    Recursive top-k elimination search with memoization.

    For each connected state:
    1. Obtain GNN scores for all vertices.
    2. Select the k vertices with lowest predicted quality.
    3. Try each candidate as the elimination root.
    4. Recursively solve all connected components.
    5. Select the candidate with the smallest resulting height.

    The cached solution for a state is independent of its parent.
    Its root therefore has parent=None in the cached representation.
    """

    def __init__(
        self,
        model,
        original_edges,
        device,
        k=1,
        max_expanded_states=10000
    ):
        if k < 1:
            raise ValueError("k must be at least 1.")

        self.model = model
        self.device = device
        self.k = k
        self.max_expanded_states = max_expanded_states

        self.original_edge_set = {
            (min(u, v), max(u, v))
            for u, v in original_edges
        }

        self.cache = {}

        self.stats = {
            "expanded_states": 0,
            "cache_hits": 0,
            "gnn_evaluations": 0,
            "budget_fallbacks": 0,
            "candidate_roots_evaluated": 0,
        }

    def get_edges(self, vertices):
        """
        Every recursive graph is an induced subgraph of the original
        graph. Its vertex tuple uniquely identifies its edge set.
        """

        vertex_set = set(vertices)

        return [
            (u, v)
            for u, v in self.original_edge_set
            if u in vertex_set and v in vertex_set
        ]

    def solve(self, vertices):
        """
        Returns:
            height
            parent map
            selected-root score map

        Parent map uses None for the root of this connected state.
        """

        vertices = tuple(sorted(vertices))

        if not vertices:
            return 0, {}, {}

        # Memoization: residual states are identified by their
        # original vertex IDs. Edges are induced from the same
        # original graph and are therefore uniquely determined.
        if vertices in self.cache:
            self.stats["cache_hits"] += 1

            height, parent, scores = self.cache[vertices]

            return (
                height,
                dict(parent),
                dict(scores)
            )

        edges = self.get_edges(vertices)

        # A connected state should be passed to solve().
        # This check also protects against accidental misuse.
        components = connected_components(vertices, edges)

        if len(components) != 1:
            raise ValueError(
                "TopKEliminationSearch.solve() received a "
                "disconnected graph state."
            )

        scores = predict_vertex_scores(
            self.model,
            vertices,
            edges,
            self.device,
            self.stats
        )

        # Lower predicted quality is better.
        ranked_vertices = sorted(
            vertices,
            key=lambda vertex: (scores[vertex], vertex)
        )

        # Apply the global expansion budget.
        budget_reached = (
            self.max_expanded_states > 0
            and self.stats["expanded_states"]
                >= self.max_expanded_states
        )

        if budget_reached:
            # Continue with greedy inference rather than aborting.
            # This keeps the resulting forest complete.
            candidates = ranked_vertices[:1]
            self.stats["budget_fallbacks"] += 1
        else:
            candidates = ranked_vertices[:min(self.k, len(vertices))]
            self.stats["expanded_states"] += 1

        best_height = float("inf")
        best_parent = None
        best_scores = None

        for root in candidates:
            self.stats["candidate_roots_evaluated"] += 1

            remaining_vertices = [
                vertex
                for vertex in vertices
                if vertex != root
            ]

            remaining_edges = [
                (u, v)
                for u, v in edges
                if u != root and v != root
            ]

            components = connected_components(
                remaining_vertices,
                remaining_edges
            )

            # The selected root is the root of this local tree.
            parent = {root: None}
            selected_scores = {root: scores[root]}

            maximum_child_height = 0

            for component in components:
                child_height, child_parent, child_scores = (
                    self.solve(component)
                )

                maximum_child_height = max(
                    maximum_child_height,
                    child_height
                )

                # Attach the root of this component below the
                # current elimination root.
                for vertex, parent_vertex in child_parent.items():
                    if parent_vertex is None:
                        parent[vertex] = root
                    else:
                        parent[vertex] = parent_vertex

                selected_scores.update(child_scores)

            candidate_height = 1 + maximum_child_height

            # Candidates are processed in GNN rank order.
            # Keeping the first candidate on ties makes the
            # search deterministic and GNN-preference preserving.
            if candidate_height < best_height:
                best_height = candidate_height
                best_parent = parent
                best_scores = selected_scores

        result = (
            int(best_height),
            dict(best_parent),
            dict(best_scores)
        )

        self.cache[vertices] = result

        return (
            result[0],
            dict(result[1]),
            dict(result[2])
        )


# ============================================================
# Forest utilities
# ============================================================

def parent_map_to_depth(parent):
    """Convert a parent map into root-to-vertex depths."""

    depth = {}

    def get_depth(vertex):
        if vertex in depth:
            return depth[vertex]

        parent_vertex = parent[vertex]

        if parent_vertex is None:
            depth[vertex] = 1
        else:
            depth[vertex] = get_depth(parent_vertex) + 1

        return depth[vertex]

    for vertex in parent:
        get_depth(vertex)

    return depth


def validate_elimination_forest(vertices, edges, parent):
    """
    Verify the elimination-forest property:
    every original edge must connect an ancestor and descendant.
    """

    if set(parent) != set(vertices):
        raise ValueError(
            "Forest does not contain exactly the original vertices."
        )

    for u, v in edges:
        current = u
        is_ancestor = False

        while current is not None:
            if current == v:
                is_ancestor = True
                break
            current = parent[current]

        if is_ancestor:
            continue

        current = v
        is_ancestor = False

        while current is not None:
            if current == u:
                is_ancestor = True
                break
            current = parent[current]

        if not is_ancestor:
            raise ValueError(
                f"Invalid elimination forest: edge ({u}, {v}) "
                "connects vertices that are not ancestor/descendant."
            )


def save_forest_csv(
    output_path,
    parent,
    depth,
    predicted_scores
):
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)

        writer.writerow([
            "vertex",
            "parent",
            "depth",
            "predicted_quality"
        ])

        for vertex in sorted(parent):
            writer.writerow([
                vertex + 1,
                (
                    ""
                    if parent[vertex] is None
                    else parent[vertex] + 1
                ),
                depth[vertex],
                predicted_scores[vertex],
            ])


# ============================================================
# Exact tree-depth from root.csv
# ============================================================

def load_exact_tree_depth(csv_path):
    """
    For a connected original graph:

        td(G) = min_v q(G, v)

    root.csv contains exact per-vertex root qualities.
    """

    qualities = []

    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)

        if not reader.fieldnames or "quality" not in reader.fieldnames:
            raise ValueError(
                f"CSV {csv_path} has no 'quality' column."
            )

        for row in reader:
            qualities.append(float(row["quality"]))

    if not qualities:
        raise ValueError(
            f"No quality labels in {csv_path}."
        )

    return min(qualities)


# ============================================================
# Device selection
# ============================================================

def get_device(device_argument):
    if device_argument == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")

        if torch.backends.mps.is_available():
            return torch.device("mps")

        return torch.device("cpu")

    device = torch.device(device_argument)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable.")

    return device


# ============================================================
# Main evaluation
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate GNN-guided recursive top-k elimination search."
        )
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default="dataset"
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints_global_context/best_model.pt"
    )

    parser.add_argument(
        "--split-file",
        type=str,
        default="checkpoints_global_context/split.json"
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="forest_search_k3"
    )

    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"]
    )

    parser.add_argument(
        "--k",
        type=int,
        default=3,
        help="Number of candidate roots considered at each state."
    )

    parser.add_argument(
        "--max-expanded-states",
        type=int,
        default=10000,
        help=(
            "Maximum number of states expanded with full top-k "
            "branching per graph. Use 0 for unlimited search."
        )
    )

    args = parser.parse_args()

    if args.k < 1:
        parser.error("--k must be at least 1.")

    if args.max_expanded_states < 0:
        parser.error("--max-expanded-states cannot be negative.")

    dataset_dir = Path(args.dataset)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = get_device(args.device)

    print(f"Using device: {device}")
    print(f"Top-k: {args.k}")
    print(
        "Maximum expanded states: "
        + (
            "unlimited"
            if args.max_expanded_states == 0
            else str(args.max_expanded_states)
        )
    )

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    model, checkpoint = load_inference_model(
        args.checkpoint,
        device
    )

    expected_input_dim = model.conv1.linear.in_features
    if expected_input_dim != 6:
        raise ValueError(
            f"This evaluator builds six node features, but the checkpoint "
            f"expects {expected_input_dim}. Use the matching six-feature checkpoint."
        )

    checkpoint_feature_names = checkpoint.get("feature_names")
    expected_feature_names = [
        "degree",
        "normalized_degree",
        "log_degree",
        "betweenness_centrality",
        "closeness_centrality",
        "normalized_eccentricity",
    ]
    if checkpoint_feature_names is not None and list(checkpoint_feature_names) != expected_feature_names:
        raise ValueError(
            "Checkpoint feature order does not match this evaluator: "
            f"{checkpoint_feature_names}"
        )

    print(f"Loaded checkpoint: {args.checkpoint}")
    print(
        "Best training epoch: "
        f"{checkpoint.get('best_epoch', 'unknown')}"
    )
    print(
        f"Global context enabled: {model.use_global_context} | "
        f"LayerNorm enabled: {model.use_layer_norm}"
    )

    # --------------------------------------------------------
    # Load fixed test split
    # --------------------------------------------------------

    with open(args.split_file, "r") as f:
        split = json.load(f)

    test_groups = split["test"]

    print(f"\nTest graphs: {len(test_groups)}")

    # --------------------------------------------------------
    # Evaluate each original graph
    # --------------------------------------------------------

    results = []

    for index, group in enumerate(test_groups, start=1):
        graph_dir = dataset_dir / group

        graph_path = graph_dir / "root.gr"
        labels_path = graph_dir / "root.csv"

        if not graph_path.exists():
            print(f"Skipping {group}: root.gr not found")
            continue

        if not labels_path.exists():
            print(f"Skipping {group}: root.csv not found")
            continue

        vertices, edges = load_pace_graph(graph_path)

        components = connected_components(vertices, edges)

        if len(components) != 1:
            raise ValueError(
                f"{group} is disconnected. "
                "The current exact-depth calculation assumes "
                "a connected original graph."
            )

        exact_td = load_exact_tree_depth(labels_path)

        search = TopKEliminationSearch(
            model=model,
            original_edges=edges,
            device=device,
            k=args.k,
            max_expanded_states=args.max_expanded_states
        )

        start_time = time.perf_counter()

        predicted_height, parent, scores = search.solve(vertices)

        elapsed = time.perf_counter() - start_time

        depth = parent_map_to_depth(parent)

        # The returned parent map must describe a valid elimination
        # forest, regardless of the search budget.
        validate_elimination_forest(
            vertices,
            edges,
            parent
        )

        measured_height = max(depth.values()) if depth else 0

        if measured_height != predicted_height:
            raise RuntimeError(
                f"Height mismatch for {group}: "
                f"search={predicted_height}, "
                f"parent map={measured_height}"
            )

        height_gap = predicted_height - exact_td

        result = {
            "graph": group,
            "num_vertices": len(vertices),
            "num_edges": len(edges),
            "k": args.k,
            "exact_tree_depth": exact_td,
            "predicted_forest_height": predicted_height,
            "height_gap": height_gap,
            "exact": int(height_gap == 0),
            "runtime_seconds": elapsed,
            "expanded_states": search.stats["expanded_states"],
            "cache_hits": search.stats["cache_hits"],
            "gnn_evaluations": search.stats["gnn_evaluations"],
            "candidate_roots_evaluated": (
                search.stats["candidate_roots_evaluated"]
            ),
            "budget_fallbacks": search.stats["budget_fallbacks"],
        }

        results.append(result)

        save_forest_csv(
            output_dir / f"{group}_forest.csv",
            parent,
            depth,
            scores
        )

        print(
            f"[{index:4d}/{len(test_groups)}] "
            f"{group:20s} "
            f"exact={exact_td:6.1f} "
            f"predicted={predicted_height:6d} "
            f"gap={height_gap:6.1f} "
            f"time={elapsed:8.2f}s "
            f"states={search.stats['expanded_states']:6d} "
            f"cache={search.stats['cache_hits']:6d} "
            f"fallbacks={search.stats['budget_fallbacks']:4d}"
        )

    # --------------------------------------------------------
    # Save per-graph results
    # --------------------------------------------------------

    results_path = output_dir / "forest_results.csv"

    if results:
        with open(results_path, "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=list(results[0].keys())
            )

            writer.writeheader()
            writer.writerows(results)

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    if not results:
        print("No graphs were evaluated.")
        return

    num_graphs = len(results)

    exact_rate = sum(
        result["exact"] for result in results
    ) / num_graphs

    mean_gap = sum(
        result["height_gap"] for result in results
    ) / num_graphs

    max_gap = max(
        result["height_gap"] for result in results
    )

    mean_exact_td = sum(
        result["exact_tree_depth"] for result in results
    ) / num_graphs

    mean_predicted_height = sum(
        result["predicted_forest_height"] for result in results
    ) / num_graphs

    mean_runtime = sum(
        result["runtime_seconds"] for result in results
    ) / num_graphs

    mean_expanded_states = sum(
        result["expanded_states"] for result in results
    ) / num_graphs

    total_cache_hits = sum(
        result["cache_hits"] for result in results
    )

    total_gnn_evaluations = sum(
        result["gnn_evaluations"] for result in results
    )

    total_fallbacks = sum(
        result["budget_fallbacks"] for result in results
    )

    print("\n" + "=" * 72)
    print("GNN-GUIDED TOP-K ELIMINATION FOREST EVALUATION")
    print("=" * 72)

    print(f"Top-k:                       {args.k}")
    print(f"Evaluated graphs:            {num_graphs}")
    print(f"Exact forest rate:           {100 * exact_rate:.2f}%")
    print(f"Mean exact tree-depth:       {mean_exact_td:.3f}")
    print(f"Mean predicted forest height:{mean_predicted_height:8.3f}")
    print(f"Mean height gap:             {mean_gap:.3f}")
    print(f"Maximum height gap:          {max_gap:.3f}")
    print(f"Mean runtime per graph:      {mean_runtime:.3f}s")
    print(f"Mean expanded states:        {mean_expanded_states:.1f}")
    print(f"Total cache hits:            {total_cache_hits}")
    print(f"Total GNN evaluations:       {total_gnn_evaluations}")
    print(f"Total budget fallbacks:      {total_fallbacks}")

    print(f"\nResults saved to: {results_path}")
    print(f"Individual forests saved in: {output_dir}")


if __name__ == "__main__":
    main()