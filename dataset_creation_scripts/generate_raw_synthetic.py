#!/usr/bin/env python3
"""
Generate 10 diverse connected benchmark graphs in PACE .gr format
named synthetic001.gr .. synthetic010.gr inside raw_synthetic/.
"""

import random
from pathlib import Path
import networkx as nx


def connected_random_graph(n, target_edges, seed):
    """Build a guaranteed-connected graph in O(m) with zero retry loops."""
    rng = random.Random(seed)
    g = nx.random_labeled_tree(n, seed=seed)
    nodes = list(g.nodes())
    while g.number_of_edges() < target_edges:
        u, v = rng.sample(nodes, 2)
        if not g.has_edge(u, v):
            g.add_edge(u, v)
    return g


def build_benchmark_graphs():
    graphs = []

    # synthetic001: Random tree (n=22)
    graphs.append(("synthetic001", nx.random_labeled_tree(22, seed=101)))

    # synthetic002: 4x5 Grid (n=20)
    g2 = nx.grid_2d_graph(4, 5)
    graphs.append(("synthetic002", nx.convert_node_labels_to_integers(g2)))

    # synthetic003: Sparse random graph (n=20, m=28)
    graphs.append(("synthetic003", connected_random_graph(20, 28, seed=103)))

    # synthetic004: Medium-density random graph (n=18, m=34)
    graphs.append(("synthetic004", connected_random_graph(18, 34, seed=104)))

    # synthetic005: Barabasi-Albert scale-free (n=24, m=2)
    graphs.append(("synthetic005", nx.barabasi_albert_graph(24, 2, seed=105)))

    # synthetic006: Watts-Strogatz small-world (n=22, k=4, p=0.15)
    graphs.append(("synthetic006", nx.watts_strogatz_graph(22, 4, 0.15, seed=106)))

    # synthetic007: 1-vertex cut block graph (4 blocks of 6 joined at single articulation points, n=24)
    g7 = nx.Graph()
    for b in range(4):
        offset = b * 6
        sub = connected_random_graph(6, 10, seed=200 + b)
        for u, v in sub.edges():
            g7.add_edge(offset + u, offset + v)
        if b > 0:
            g7.add_edge(offset - 1, offset)
    graphs.append(("synthetic007", nx.convert_node_labels_to_integers(g7)))

    # synthetic008: 2-vertex cut block chain (4 blocks of 6 joined by 2 parallel edges, n=24)
    g8 = nx.Graph()
    for b in range(4):
        offset = b * 6
        sub = connected_random_graph(6, 10, seed=300 + b)
        for u, v in sub.edges():
            g8.add_edge(offset + u, offset + v)
        if b > 0:
            g8.add_edge(offset - 2, offset)
            g8.add_edge(offset - 1, offset + 1)
    graphs.append(("synthetic008", nx.convert_node_labels_to_integers(g8)))

    # synthetic009: Connected random bipartite graph (9 + 9, n=18, m=28)
    rng = random.Random(109)
    g9 = nx.Graph()
    left = list(range(0, 9))
    right = list(range(9, 18))
    g9.add_nodes_from(left + right)
    # Spanning tree across partitions so connectivity is guaranteed immediately
    for i in range(9):
        g9.add_edge(left[i], right[i])
        if i + 1 < 9:
            g9.add_edge(right[i], left[i + 1])
    while g9.number_of_edges() < 28:
        u = rng.choice(left)
        v = rng.choice(right)
        g9.add_edge(u, v)
    graphs.append(("synthetic009", g9))

    # synthetic010: Outerplanar triangulated ring (n=26)
    g10 = nx.cycle_graph(26)
    for i in range(0, 24, 2):
        g10.add_edge(i, (i + 2) % 26)
    graphs.append(("synthetic010", g10))

    return graphs


def main():
    raw_dir = Path("raw_synthetic")
    raw_dir.mkdir(parents=True, exist_ok=True)

    for name, g in build_benchmark_graphs():
        g = nx.convert_node_labels_to_integers(g, first_label=1)
        g.remove_edges_from(nx.selfloop_edges(g))
        assert nx.is_connected(g), f"{name} is not connected"

        edges = sorted((min(u, v), max(u, v)) for u, v in g.edges())
        out_path = raw_dir / f"{name}.gr"
        with out_path.open("w", encoding="utf-8") as f:
            f.write(f"p tdp {g.number_of_nodes()} {len(edges)}\n")
            for u, v in edges:
                f.write(f"{u} {v}\n")

        print(f"Wrote {out_path} (n={g.number_of_nodes()}, m={len(edges)})")


if __name__ == "__main__":
    main()