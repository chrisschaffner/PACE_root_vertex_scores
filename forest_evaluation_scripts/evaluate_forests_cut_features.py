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
- Both 6-feature structural checkpoints and 10-feature structural +
  cut-sensitivity (articulation-point / biconnected-component) checkpoints.

The graph-level tree-depth head, if present, is ignored.
If `root.csv` is missing for a graph (e.g., PACE2020 heuristic track),
the script runs in inference-only mode and still saves the forest CSV.

Example:
    python evaluate_forests_cut_features.py --k 1
    python evaluate_forests_cut_features.py --k 4 --max-expanded-states 10000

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
# Feature definitions
# ============================================================

SIX_FEATURE_NAMES = [
    "degree",
    "normalized_degree",
    "log_degree",
    "betweenness_centrality",
    "closeness_centrality",
    "normalized_eccentricity",
]

TEN_FEATURE_NAMES = [
    "degree",
    "normalized_degree",
    "log_degree",
    "betweenness_centrality",
    "closeness_centrality",
    "normalized_eccentricity",
    "is_articulation_point",
    "normalized_components_after_removal",
    "largest_remaining_component_ratio",
    "normalized_biconnected_components",
]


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
    Inference-only GCN.

    The model contains the three graph-convolution layers and the
    vertex-quality head. Auxiliary checkpoint heads are not needed.
    """

    def __init__(
        self,
        input_dim,
        hidden_dim,
        dropout,
        head_prefix,
        head_modules
    ):
        super().__init__()

        self.conv1 = GraphConvolution(input_dim, hidden_dim)
        self.conv2 = GraphConvolution(hidden_dim, hidden_dim)
        self.conv3 = GraphConvolution(hidden_dim, hidden_dim)

        self.dropout = dropout
        self.head_prefix = head_prefix

        # Preserve the original Sequential layer indices so that
        # checkpoint keys such as quality_head.0.weight and
        # quality_head.2.weight load correctly.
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

        x = self.conv3(x, edge_index)
        x = F.relu(x)

        head = getattr(self, self.head_prefix)
        return head(x).squeeze(-1)


def load_inference_model(checkpoint_path, device):
    """
    Loads the vertex-quality part of either a single-head or
    multi-task checkpoint.

    The auxiliary tree-depth head is deliberately ignored.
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

    # Reconstruct the Sequential quality head from its saved
    # Linear-layer weights.
    head_weights = {}

    for key, value in state.items():
        prefix = head_prefix + "."

        if not key.startswith(prefix):
            continue

        remainder = key[len(prefix):]
        parts = remainder.split(".")

        if len(parts) == 2 and parts[1] == "weight":
            if parts[0].isdigit():
                head_weights[int(parts[0])] = value

    if not head_weights:
        raise ValueError(
            f"No Linear-layer weights found for {head_prefix}."
        )

    max_index = max(head_weights)
    head_modules = []

    for index in range(max_index + 1):
        if index in head_weights:
            weight = head_weights[index]

            out_features = int(weight.shape[0])
            in_features = int(weight.shape[1])

            head_modules.append(
                nn.Linear(in_features, out_features)
            )
        else:
            # The original quality head uses ReLU between
            # consecutive Linear layers.
            head_modules.append(nn.ReLU())

    model = RootQualityInferenceGCN(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        dropout=dropout,
        head_prefix=head_prefix,
        head_modules=head_modules
    ).to(device)

    # Load only the graph-convolution layers and quality head.
    required_prefixes = (
        "conv1.",
        "conv2.",
        "conv3.",
        head_prefix + ".",
    )

    inference_state = {
        key: value
        for key, value in state.items()
        if key.startswith(required_prefixes)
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

def _compute_cut_features(graph, vertices):
    """
    Compute exact cut-sensitivity and biconnected-component features
    in O(V + E) time using Tarjan's DFS algorithm:

    - is_articulation_point: 1.0 if removing v disconnects its component, else 0.0
    - normalized_components_after_removal: (# resulting components in v's component) / |C|
    - largest_remaining_component_ratio: (max component size after removing v) / |C|
    - normalized_biconnected_components: (# biconnected blocks containing v) / max_blocks
    """

    is_articulation = {v: 0.0 for v in vertices}
    norm_components_after = {v: 0.0 for v in vertices}
    largest_rem_ratio = {v: 0.0 for v in vertices}
    bicomp_count = {v: 0 for v in vertices}

    for component_nodes in nx.connected_components(graph):
        comp_size = len(component_nodes)

        if comp_size == 1:
            v = next(iter(component_nodes))
            is_articulation[v] = 0.0
            norm_components_after[v] = 0.0
            largest_rem_ratio[v] = 0.0
            bicomp_count[v] = 0
            continue

        disc = {}
        low = {}
        timer = 0
        edge_stack = []

        child_comp_sizes = {u: [] for u in component_nodes}

        start_node = next(iter(component_nodes))
        disc[start_node] = low[start_node] = timer
        timer += 1

        stack = [(start_node, None, iter(graph.neighbors(start_node)))]
        root_children = 0

        while stack:
            u, parent, neighbors = stack[-1]

            try:
                v = next(neighbors)
                if v == parent:
                    continue

                if v in disc:
                    if disc[v] < disc[u]:
                        low[u] = min(low[u], disc[v])
                        edge_stack.append((u, v))
                else:
                    disc[v] = low[v] = timer
                    timer += 1
                    edge_stack.append((u, v))
                    if parent is None:
                        root_children += 1
                    stack.append((v, u, iter(graph.neighbors(v))))

            except StopIteration:
                stack.pop()
                if parent is not None:
                    low[parent] = min(low[parent], low[u])

                    if low[u] >= disc[parent]:
                        block_vertices = set()
                        while edge_stack:
                            eu, ev = edge_stack.pop()
                            block_vertices.add(eu)
                            block_vertices.add(ev)
                            if (eu == parent and ev == u) or (eu == u and ev == parent):
                                break

                        for bv in block_vertices:
                            bicomp_count[bv] += 1

                        separated_size = len(block_vertices) - 1
                        if parent != start_node or root_children > 1:
                            is_articulation[parent] = 1.0
                        child_comp_sizes[parent].append(separated_size)

        for u in component_nodes:
            separated = child_comp_sizes[u]
            total_separated = sum(separated)
            remainder = (comp_size - 1) - total_separated

            rem_sizes = [s for s in separated if s > 0]
            if remainder > 0:
                rem_sizes.append(remainder)

            num_after = len(rem_sizes)
            max_rem = max(rem_sizes, default=0)

            norm_components_after[u] = num_after / float(comp_size)
            largest_rem_ratio[u] = max_rem / float(comp_size)

    max_bicomp = max(bicomp_count.values(), default=0)
    bicomp_denom = max(max_bicomp, 1)
    norm_bicomp = {v: bicomp_count[v] / float(bicomp_denom) for v in vertices}

    return (
        is_articulation,
        norm_components_after,
        largest_rem_ratio,
        norm_bicomp,
    )


def build_features(vertices, edges, device, use_cut_features=True):
    """
    Build structural (6) or structural + cut-sensitivity (10) node features
    in the exact order used for training:

    1. degree
    2. normalized_degree
    3. log_degree
    4. betweenness_centrality
    5. closeness_centrality
    6. normalized_eccentricity
    [7. is_articulation_point]
    [8. normalized_components_after_removal]
    [9. largest_remaining_component_ratio]
    [10. normalized_biconnected_components]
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

    if use_cut_features:
        (
            is_articulation,
            norm_components_after,
            largest_rem_ratio,
            norm_bicomp,
        ) = _compute_cut_features(graph, vertices)

    features = []
    edge_pairs = []

    for vertex in vertices:
        degree = degrees_by_vertex[vertex]
        row = [
            float(degree),
            float(degree) / float(max_degree),
            math.log1p(degree),
            float(betweenness[vertex]),
            float(closeness[vertex]),
            float(normalized_eccentricity[vertex]),
        ]
        if use_cut_features:
            row.extend([
                float(is_articulation[vertex]),
                float(norm_components_after[vertex]),
                float(largest_rem_ratio[vertex]),
                float(norm_bicomp[vertex]),
            ])
        features.append(row)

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
def predict_vertex_scores(
    model,
    vertices,
    edges,
    device,
    stats,
    use_cut_features=True
):
    """
    Returns predicted quality scores for all vertices.

    Lower predicted quality means a better root.
    """

    x, edge_index = build_features(
        vertices,
        edges,
        device,
        use_cut_features=use_cut_features,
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
        max_expanded_states=10000,
        use_cut_features=True,
    ):
        if k < 1:
            raise ValueError("k must be at least 1.")

        self.model = model
        self.device = device
        self.k = k
        self.max_expanded_states = max_expanded_states
        self.use_cut_features = use_cut_features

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
            self.stats,
            use_cut_features=self.use_cut_features,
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
        default="checkpoints_cut_features/best_model.pt"
    )

    parser.add_argument(
        "--split-file",
        type=str,
        default="checkpoints_cut_features/split.json"
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="forest_search_cut_features_k4"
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
    if expected_input_dim == 10:
        use_cut_features = True
        expected_feature_names = TEN_FEATURE_NAMES
    elif expected_input_dim == 6:
        use_cut_features = False
        expected_feature_names = SIX_FEATURE_NAMES
    else:
        raise ValueError(
            f"This evaluator supports 6 or 10 node features, but the checkpoint "
            f"expects {expected_input_dim}."
        )

    checkpoint_feature_names = checkpoint.get("feature_names")
    if (
        checkpoint_feature_names is not None
        and list(checkpoint_feature_names) != expected_feature_names
    ):
        raise ValueError(
            "Checkpoint feature order does not match this evaluator: "
            f"{checkpoint_feature_names}"
        )

    print(f"Loaded checkpoint: {args.checkpoint}")
    print(f"Input feature count: {expected_input_dim}")
    print(
        "Best training epoch: "
        f"{checkpoint.get('best_epoch', 'unknown')}"
    )
    print(
        "Checkpoint architecture: "
        f"{checkpoint.get('architecture', 'not specified')}"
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

        vertices, edges = load_pace_graph(graph_path)

        components = connected_components(vertices, edges)

        if len(components) != 1:
            print(
                f"Warning: {group} has {len(components)} connected components; "
                "solving each component independently."
            )

        exact_td = (
            load_exact_tree_depth(labels_path)
            if labels_path.exists()
            else None
        )

        search = TopKEliminationSearch(
            model=model,
            original_edges=edges,
            device=device,
            k=args.k,
            max_expanded_states=args.max_expanded_states,
            use_cut_features=use_cut_features,
        )

        start_time = time.perf_counter()

        parent = {}
        scores = {}
        predicted_height = 0
        for comp in components:
            comp_height, comp_parent, comp_scores = search.solve(comp)
            predicted_height = max(predicted_height, comp_height)
            parent.update(comp_parent)
            scores.update(comp_scores)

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

        height_gap = (
            predicted_height - exact_td
            if exact_td is not None
            else None
        )

        result = {
            "graph": group,
            "num_vertices": len(vertices),
            "num_edges": len(edges),
            "k": args.k,
            "exact_tree_depth": "" if exact_td is None else exact_td,
            "predicted_forest_height": predicted_height,
            "height_gap": "" if height_gap is None else height_gap,
            "exact": "" if height_gap is None else int(height_gap == 0),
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

        if exact_td is not None:
            exact_str = f"exact={exact_td:6.1f} "
            gap_str = f"gap={height_gap:6.1f} "
        else:
            exact_str = "exact=   N/A "
            gap_str = "gap=   N/A "

        print(
            f"[{index:4d}/{len(test_groups)}] "
            f"{group:20s} "
            f"{exact_str}"
            f"predicted={predicted_height:6d} "
            f"{gap_str}"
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
    labeled = [r for r in results if r["exact_tree_depth"] != ""]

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

    if labeled:
        num_labeled = len(labeled)
        exact_rate = sum(r["exact"] for r in labeled) / num_labeled
        mean_gap = sum(r["height_gap"] for r in labeled) / num_labeled
        max_gap = max(r["height_gap"] for r in labeled)
        mean_exact_td = sum(r["exact_tree_depth"] for r in labeled) / num_labeled
        print(f"Labeled graphs:              {num_labeled}")
        print(f"Exact forest rate:           {100 * exact_rate:.2f}%")
        print(f"Mean exact tree-depth:       {mean_exact_td:.3f}")
        print(f"Mean height gap:             {mean_gap:.3f}")
        print(f"Maximum height gap:          {max_gap:.3f}")
    else:
        print("Ground truth (root.csv):     none (inference-only mode)")

    print(f"Mean predicted forest height:{mean_predicted_height:8.3f}")
    print(f"Mean runtime per graph:      {mean_runtime:.3f}s")
    print(f"Mean expanded states:        {mean_expanded_states:.1f}")
    print(f"Total cache hits:            {total_cache_hits}")
    print(f"Total GNN evaluations:       {total_gnn_evaluations}")
    print(f"Total budget fallbacks:      {total_fallbacks}")

    print(f"\nResults saved to: {results_path}")
    print(f"Individual forests saved in: {output_dir}")


if __name__ == "__main__":
    main()