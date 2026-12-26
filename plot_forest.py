#!/usr/bin/env python3
"""
Plot a PACE graph (.gr) alongside its GNN-predicted elimination forest CSV
(and optionally compare against exact ground-truth root qualities from root.csv).

Example:
    python plot_forest.py \
        --graph synthetic_dataset/synthetic008/root.gr \
        --forest forest_search_synthetic_10_features_k4_10k/synthetic008_forest.csv \
        --ground-truth synthetic_dataset/synthetic008/root.csv \
        --output synthetic008_comparison.png
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import networkx as nx


def load_pace_graph(path):
    """Load an undirected PACE .gr graph with 1-based vertex IDs."""
    graph = nx.Graph()
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith(("c", "#", "%")):
                continue
            parts = line.split()
            if parts[0] == "p":
                num_vertices = int(parts[-2])
                graph.add_nodes_from(range(1, num_vertices + 1))
                continue
            if parts[0] in ("e", "a"):
                parts = parts[1:]
            if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                u, v = int(parts[0]), int(parts[1])
                if u != v:
                    graph.add_edge(u, v)
    return graph


def load_predicted_forest(path):
    """Load `<group>_forest.csv` produced by evaluate_forests_cut_features.py."""
    tree = nx.DiGraph()
    depths = {}
    predicted_scores = {}
    roots = []

    with Path(path).open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            v = int(row["vertex"])
            d = int(row["depth"])
            depths[v] = d
            if "predicted_quality" in row and row["predicted_quality"] != "":
                predicted_scores[v] = float(row["predicted_quality"])
            tree.add_node(v, depth=d)

            parent_str = row["parent"].strip()
            if parent_str == "":
                roots.append(v)
            else:
                tree.add_edge(int(parent_str), v)

    return tree, roots, depths, predicted_scores


def load_ground_truth(path):
    """Load exact per-vertex qualities from `root.csv`."""
    qualities = {}
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            v = int(row["vertex"])
            qualities[v] = int(float(row["quality"]))

    exact_td = min(qualities.values())
    optimal_roots = {v for v, q in qualities.items() if q == exact_td}
    return exact_td, qualities, optimal_roots


def hierarchy_pos(tree, roots, width=28.0, vert_gap=1.0, vert_loc=0.0):
    """Compute top-down tree layout positions supporting single trees or multi-component forests."""
    def _leaf_count(u):
        children = list(tree.successors(u))
        if not children:
            return 1
        return sum(_leaf_count(c) for c in children)

    pos = {}

    def _assign(u, left, right, y):
        pos[u] = ((left + right) / 2.0, y)
        children = sorted(tree.successors(u), key=lambda c: (-_leaf_count(c), c))
        if not children:
            return
        total_leaves = sum(_leaf_count(c) for c in children)
        cur = left
        for c in children:
            frac = _leaf_count(c) / total_leaves
            span = (right - left) * frac
            _assign(c, cur, cur + span, y - vert_gap)
            cur += span

    sorted_roots = sorted(roots, key=lambda r: (-_leaf_count(r), r))
    total = sum(_leaf_count(r) for r in sorted_roots)
    cur = -width / 2.0
    for r in sorted_roots:
        span = width * (_leaf_count(r) / total)
        _assign(r, cur, cur + span, vert_loc)
        cur += span

    return pos


def draw_contrast_labels(graph, pos, depths, ax, font_size, threshold):
    """Draw black labels on light nodes and white labels on dark nodes."""
    light_labels = {v: str(v) for v in graph.nodes() if depths[v] < threshold}
    dark_labels = {v: str(v) for v in graph.nodes() if depths[v] >= threshold}

    nx.draw_networkx_labels(
        graph, pos, labels=light_labels, ax=ax,
        font_size=font_size, font_color="black", font_weight="bold"
    )
    nx.draw_networkx_labels(
        graph, pos, labels=dark_labels, ax=ax,
        font_size=font_size, font_color="white", font_weight="bold"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Plot a PACE .gr graph alongside its GNN-predicted elimination forest."
    )
    parser.add_argument(
        "--graph",
        type=Path,
        required=True,
        help="Path to the input PACE .gr file (e.g., synthetic_dataset/synthetic008/root.gr).",
    )
    parser.add_argument(
        "--forest",
        type=Path,
        required=True,
        help="Path to the model output forest CSV (e.g., synthetic008_forest.csv).",
    )
    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=None,
        help="Optional path to root.csv for exact treedepth and optimal-root comparison.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("graph_and_forest.png"),
        help="Output PNG image path.",
    )
    args = parser.parse_args()

    G = load_pace_graph(args.graph)
    T, roots, depths, predicted_scores = load_predicted_forest(args.forest)

    if set(G.nodes()) != set(T.nodes()):
        raise ValueError(
            f"Vertex mismatch between graph ({len(G.nodes())}) and forest ({len(T.nodes())})."
        )

    exact_td = None
    optimal_roots = set()
    if args.ground_truth is not None:
        exact_td, _, optimal_roots = load_ground_truth(args.ground_truth)

    max_depth = max(depths.values())
    label_threshold = max(2, int(round(0.65 * max_depth)))

    # Identify all nodes/edges on paths reaching max_depth
    critical_nodes = {v for v, d in depths.items() if d == max_depth}
    critical_edges = set()
    for v in list(critical_nodes):
        cur = v
        while True:
            preds = list(T.predecessors(cur))
            if not preds:
                break
            p = preds[0]
            critical_nodes.add(p)
            critical_edges.add((p, cur))
            cur = p

    cmap = cm.viridis_r
    norm = mcolors.Normalize(vmin=1, vmax=max_depth)

    n = G.number_of_nodes()
    node_size_g = max(140, min(340, int(28000 / max(n, 1))))
    node_size_t = max(120, min(280, int(23000 / max(n, 1))))
    font_size = 8.0 if n <= 45 else 6.5

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(22, 10), gridspec_kw={"width_ratios": [1.0, 1.35]}
    )

    # ---------------------------------------------------------
    # Left Panel: Input Graph Colored by Elimination Depth
    # ---------------------------------------------------------
    pos_g = nx.kamada_kawai_layout(G)
    g_nodes = list(G.nodes())
    g_colors = [cmap(norm(depths[v])) for v in g_nodes]

    # Highlight chosen root(s) in crimson and ground-truth optimal roots in limegreen
    g_edgecolors = []
    g_linewidths = []
    for v in g_nodes:
        if v in roots:
            g_edgecolors.append("crimson")
            g_linewidths.append(2.6)
        elif v in optimal_roots:
            g_edgecolors.append("#16a34a")
            g_linewidths.append(2.4)
        else:
            g_edgecolors.append("#222222")
            g_linewidths.append(0.8)

    nx.draw_networkx_edges(G, pos_g, ax=ax1, edge_color="#cccccc", width=1.1, alpha=0.85)
    nx.draw_networkx_nodes(
        G,
        pos_g,
        nodelist=g_nodes,
        ax=ax1,
        node_color=g_colors,
        node_size=node_size_g,
        edgecolors=g_edgecolors,
        linewidths=g_linewidths,
    )
    draw_contrast_labels(G, pos_g, depths, ax1, font_size=font_size, threshold=label_threshold)

    subtitle_left = f"Chosen root(s): {roots} (red border)"
    if optimal_roots:
        subtitle_left += f" | Optimal root(s): {sorted(optimal_roots)} (green border)"

    ax1.set_title(
        f"{args.graph.parent.name} — Input Graph (n={n}, m={G.number_of_edges()})\n"
        f"{subtitle_left}",
        fontsize=11.5,
        fontweight="bold",
    )
    ax1.axis("off")

    # ---------------------------------------------------------
    # Right Panel: GNN Elimination Forest
    # ---------------------------------------------------------
    width = 28.0
    pos_t = hierarchy_pos(T, roots, width=width, vert_gap=1.0)
    non_crit_edges = [e for e in T.edges() if e not in critical_edges]
    crit_edges_list = [e for e in T.edges() if e in critical_edges]

    nx.draw_networkx_edges(
        T, pos_t, edgelist=non_crit_edges, ax=ax2, edge_color="#bbbbbb", arrows=False, width=0.9
    )
    nx.draw_networkx_edges(
        T, pos_t, edgelist=crit_edges_list, ax=ax2, edge_color="crimson", arrows=False, width=1.8
    )

    t_nodes = list(T.nodes())
    t_colors = [cmap(norm(depths[v])) for v in t_nodes]
    t_edgecolors = []
    t_linewidths = []
    for v in t_nodes:
        if v in optimal_roots:
            t_edgecolors.append("#16a34a")
            t_linewidths.append(2.2)
        elif v in critical_nodes:
            t_edgecolors.append("crimson")
            t_linewidths.append(1.6)
        else:
            t_edgecolors.append("#333333")
            t_linewidths.append(0.7)

    nx.draw_networkx_nodes(
        T,
        pos_t,
        nodelist=t_nodes,
        ax=ax2,
        node_color=t_colors,
        node_size=node_size_t,
        edgecolors=t_edgecolors,
        linewidths=t_linewidths,
    )
    draw_contrast_labels(T, pos_t, depths, ax2, font_size=font_size - 0.5, threshold=label_threshold)

    for d in range(1, max_depth + 1):
        ax2.text(-(width / 2.0 + 0.6), -(d - 1), f"d={d}", fontsize=8, color="#444444", va="center", ha="right")

    ax2.set_xlim(-(width / 2.0 + 1.5), (width / 2.0 + 0.5))

    if exact_td is not None:
        gap = max_depth - exact_td
        header_right = f"Elimination Forest (Height = {max_depth}, Exact = {exact_td}, Gap = {gap})"
    else:
        header_right = f"Elimination Forest (Height = {max_depth})"

    ax2.set_title(
        f"{header_right}\n"
        f"Red Paths = Depth-{max_depth} Bottlenecks | Green Border = Ground-Truth Optimal Roots",
        fontsize=11.5,
        fontweight="bold",
    )
    ax2.axis("off")

    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=[ax1, ax2], orientation="horizontal", fraction=0.035, pad=0.04)
    cbar.set_label(f"Elimination Depth (1 = Root, {max_depth} = Deepest Leaf)", fontsize=10)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.output, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()