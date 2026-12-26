#!/usr/bin/env python3
"""
Train a stabilized GCN with global graph context to predict tree-depth root quality scores.

Expected dataset structure:

dataset/
    exact_001/
        root.gr
        root.csv
        root-1.gr
        root-1.csv
        root-1-1.gr
        root-1-1.csv
    exact_002/
        ...

Graph format:
    p tdp <num_vertices> <num_edges>
    <vertex_1> <vertex_2>
    ...

Label format:
    vertex,quality
    1,4
    2,3
    ...

All graph states belonging to the same original graph folder
are assigned to the same train/validation/test split.

Training objectives:
    regression:
        Smooth L1 regression on normalized vertex qualities.

    ranking:
        Pairwise ranking loss. Optimal roots should receive lower
        predicted qualities than suboptimal roots.

    set:
        Set-valued classification objective. Probability mass is
        assigned to the complete set of optimal roots.

Checkpoint selection:
1. Lowest validation mean root regret.
2. Highest validation optimal-root rate as tie-breaker.
"""

import argparse
import csv
import json
import math
import random
from collections import Counter
from pathlib import Path

import networkx as nx
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

FEATURE_NAMES = [
    "degree",
    "normalized_degree",
    "log_degree",
    "betweenness_centrality",
    "closeness_centrality",
    "normalized_eccentricity",
]

DEFAULT_SEED = 42


# ---------------------------------------------------------
# Training objectives
# ---------------------------------------------------------

def compute_training_loss(
    pred_norm,
    target_norm,
    loss_type="regression",
    ranking_margin=1.0,
    temperature=1.0,
    max_pairs=4096,
):
    """
    Calculate the selected training objective.

    pred_norm:
        Predicted qualities normalized by number of vertices.

    target_norm:
        Ground-truth qualities normalized by number of vertices.

    Lower quality means a better root.
    """

    pred_norm = pred_norm.reshape(-1)
    target_norm = target_norm.reshape(-1)

    n = target_norm.numel()

    if n == 0:
        raise ValueError("Cannot train on an empty graph.")

    # Original regression baseline.
    if loss_type == "regression":
        return F.smooth_l1_loss(pred_norm, target_norm)

    # Convert to original quality scale.
    pred = pred_norm * n
    target = target_norm * n

    # All vertices with minimum quality are optimal.
    optimal_mask = target == target.min()

    optimal_indices = torch.where(optimal_mask)[0]
    suboptimal_indices = torch.where(~optimal_mask)[0]

    # -----------------------------------------------------
    # Pairwise ranking loss
    # -----------------------------------------------------

    if loss_type == "ranking":

        # All vertices are optimal.
        if len(suboptimal_indices) == 0:
            return pred.sum() * 0.0

        num_pairs = min(
            max_pairs,
            len(optimal_indices) * len(suboptimal_indices),
        )

        # Sample optimal vertices.
        opt_idx = optimal_indices[
            torch.randint(
                len(optimal_indices),
                (num_pairs,),
                device=pred.device,
            )
        ]

        # Sample suboptimal vertices.
        sub_idx = suboptimal_indices[
            torch.randint(
                len(suboptimal_indices),
                (num_pairs,),
                device=pred.device,
            )
        ]

        # Optimal roots should have lower predicted quality.
        ranking_loss = F.relu(
            ranking_margin
            + pred[opt_idx]
            - pred[sub_idx]
        )

        return ranking_loss.mean()

    # -----------------------------------------------------
    # Set-valued optimal-root loss
    # -----------------------------------------------------

    if loss_type == "set":

        if temperature <= 0:
            raise ValueError("Temperature must be positive.")

        # Negative predicted quality acts as a logit.
        logits = -pred / temperature

        # Maximize probability assigned to all optimal roots.
        log_probability_optimal = (
            torch.logsumexp(logits[optimal_mask], dim=0)
            - torch.logsumexp(logits, dim=0)
        )

        return -log_probability_optimal

    raise ValueError(f"Unknown loss type: {loss_type}")


# ---------------------------------------------------------
# Graph and label loading
# ---------------------------------------------------------

def load_graph(path):
    """Load an undirected PACE .gr graph."""

    num_vertices = None
    edges = set()

    with open(path, "r") as f:

        for line in f:

            line = line.strip()

            if not line or line.startswith(("c", "#", "%")):
                continue

            parts = line.split()

            if parts[0] == "p":

                # Example: p tdp 10 15
                num_vertices = int(parts[-2])
                continue

            if parts[0] in ("e", "a"):
                parts = parts[1:]

            if len(parts) < 2:
                continue

            u, v = int(parts[0]), int(parts[1])

            if u == v:
                continue

            # Convert to zero-based indexing.
            u -= 1
            v -= 1

            if num_vertices is None:
                raise ValueError("Graph header missing.")

            if not (
                0 <= u < num_vertices
                and 0 <= v < num_vertices
            ):
                raise ValueError(
                    f"Invalid edge ({u + 1}, {v + 1})"
                )

            edges.add((min(u, v), max(u, v)))

    if num_vertices is None:
        raise ValueError("Could not determine vertex count.")

    if num_vertices < 1:
        raise ValueError("Empty graphs have no root-selection examples.")

    return num_vertices, sorted(edges)


def load_labels(path, num_vertices):
    """Load and validate vertex-quality CSV."""

    labels = {}

    with open(path, "r", newline="") as f:

        reader = csv.DictReader(f)

        if reader.fieldnames is None:
            raise ValueError("CSV has no header.")

        columns = {
            name.strip().lower(): name
            for name in reader.fieldnames
        }

        if "vertex" not in columns or "quality" not in columns:
            raise ValueError(
                "CSV must contain vertex and quality columns."
            )

        for row in reader:

            vertex = int(row[columns["vertex"]])
            quality = float(row[columns["quality"]])

            if vertex in labels:
                raise ValueError(
                    f"Duplicate vertex ID: {vertex}"
                )

            if not math.isfinite(quality) or quality <= 0:
                raise ValueError(
                    f"Invalid quality score for vertex {vertex}"
                )

            if not (1 <= vertex <= num_vertices):
                raise ValueError(
                    f"Vertex ID {vertex} outside graph range."
                )

            labels[vertex] = quality

    expected = set(range(1, num_vertices + 1))
    actual = set(labels.keys())

    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)

    if missing or unexpected:
        raise ValueError(
            f"Incomplete labels: {len(labels)}/{num_vertices}. "
            f"Missing vertices: {missing}"
        )

    return [
        labels[v]
        for v in range(1, num_vertices + 1)
    ]


# ---------------------------------------------------------
# Node features
# ---------------------------------------------------------

def create_features(num_vertices, edges):
    """Create six structural node features for an undirected graph.

    Centrality is represented by closeness centrality. Eccentricity is
    computed within each connected component (it is undefined across
    disconnected components) and normalized by that component's maximum.
    Betweenness and closeness use NetworkX's standard normalized measures.
    """

    graph = nx.Graph()
    graph.add_nodes_from(range(num_vertices))
    graph.add_edges_from(edges)

    degrees = [degree for _, degree in graph.degree()]
    max_degree = max(degrees, default=0)
    degree_denominator = max(max_degree, 1)

    # Centrality measures are calculated on the current graph state.
    betweenness = nx.betweenness_centrality(graph, normalized=True)
    closeness = nx.closeness_centrality(graph)

    # Eccentricity is only defined within a connected graph. Calculate it
    # independently for each component and scale to [0, 1].
    eccentricity = [0.0] * num_vertices
    for component_nodes in nx.connected_components(graph):
        component = graph.subgraph(component_nodes)
        component_eccentricity = nx.eccentricity(component)
        component_max = max(component_eccentricity.values(), default=0)
        denominator = max(component_max, 1)
        for vertex, value in component_eccentricity.items():
            eccentricity[vertex] = value / denominator

    features = []
    for vertex, degree in enumerate(degrees):
        features.append([
            float(degree),
            degree / degree_denominator,
            math.log1p(degree),
            float(betweenness[vertex]),
            float(closeness[vertex]),
            float(eccentricity[vertex]),
        ])

    return torch.tensor(features, dtype=torch.float32)


# ---------------------------------------------------------
# Dataset discovery and validation
# ---------------------------------------------------------

def discover_dataset(dataset_dir):
    """
    Each .gr file is a separate graph state.

    Its corresponding .csv must have the same filename stem.
    """

    dataset_dir = Path(dataset_dir)

    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"Dataset directory does not exist: {dataset_dir}"
        )

    samples = []
    report = []

    folders = sorted(
        p for p in dataset_dir.iterdir()
        if p.is_dir()
    )

    for folder in folders:

        graph_files = sorted(folder.glob("*.gr"))

        if not graph_files:

            report.append({
                "original_graph": folder.name,
                "sample": "",
                "status": "NO_GRAPH_FILES",
                "details": "",
            })

            continue

        for graph_path in graph_files:

            label_path = graph_path.with_suffix(".csv")
            sample_name = graph_path.stem

            try:

                if not label_path.exists():
                    raise ValueError("Missing CSV file.")

                n, edges = load_graph(graph_path)

                qualities = load_labels(
                    label_path,
                    n,
                )

                features = create_features(
                    n,
                    edges,
                )

                # Bidirectional edge representation.
                edge_index = []

                for u, v in edges:
                    edge_index.append((u, v))
                    edge_index.append((v, u))

                if edge_index:

                    edge_index = torch.tensor(
                        edge_index,
                        dtype=torch.long,
                    ).t().contiguous()

                else:

                    edge_index = torch.empty(
                        (2, 0),
                        dtype=torch.long,
                    )

                quality = torch.tensor(
                    qualities,
                    dtype=torch.float32,
                )

                samples.append({
                    "original_graph": folder.name,
                    "sample_name": sample_name,
                    "graph_path": str(graph_path),
                    "num_vertices": n,
                    "features": features,
                    "edge_index": edge_index,
                    "quality": quality,
                })

                report.append({
                    "original_graph": folder.name,
                    "sample": sample_name,
                    "status": "COMPLETE",
                    "details": f"{n}/{n} labels",
                })

            except Exception as exc:

                report.append({
                    "original_graph": folder.name,
                    "sample": sample_name,
                    "status": "EXCLUDED",
                    "details": str(exc),
                })

    return samples, report


def save_dataset_report(report, output_dir):

    path = Path(output_dir) / "dataset_report.csv"

    with open(path, "w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "original_graph",
                "sample",
                "status",
                "details",
            ],
        )

        writer.writeheader()
        writer.writerows(report)

    return path


# ---------------------------------------------------------
# Group-aware train / validation / test split
# ---------------------------------------------------------

def split_by_original_graph(samples, seed=DEFAULT_SEED):

    groups = sorted({
        sample["original_graph"]
        for sample in samples
    })

    if len(groups) < 3:
        raise ValueError(
            "At least 3 original graph folders with valid "
            "samples are required."
        )

    rng = random.Random(seed)
    rng.shuffle(groups)

    n = len(groups)

    n_test = max(1, round(0.15 * n))
    n_val = max(1, round(0.15 * n))
    n_train = n - n_test - n_val

    if n_train < 1:
        raise ValueError("Not enough groups for splitting.")

    train_groups = set(groups[:n_train])

    val_groups = set(
        groups[n_train:n_train + n_val]
    )

    test_groups = set(
        groups[n_train + n_val:]
    )

    train = [
        s for s in samples
        if s["original_graph"] in train_groups
    ]

    val = [
        s for s in samples
        if s["original_graph"] in val_groups
    ]

    test = [
        s for s in samples
        if s["original_graph"] in test_groups
    ]

    return train, val, test, {
        "train": sorted(train_groups),
        "validation": sorted(val_groups),
        "test": sorted(test_groups),
    }


# ---------------------------------------------------------
# GCN implementation with Stabilized Global Graph Context
# ---------------------------------------------------------

class GraphConvolution(nn.Module):

    def __init__(self, in_features, out_features):

        super().__init__()

        self.linear = nn.Linear(
            in_features,
            out_features,
            bias=False,
        )

        self.bias = nn.Parameter(
            torch.zeros(out_features)
        )

    def forward(self, x, edge_index):

        n = x.size(0)

        # Add self-loops.
        loops = torch.arange(
            n,
            device=x.device,
        )

        loop_edges = torch.stack([
            loops,
            loops,
        ])

        edge_index = torch.cat(
            [edge_index, loop_edges],
            dim=1,
        )

        src, dst = edge_index

        # Degree of each vertex.
        degree = torch.bincount(
            dst,
            minlength=n,
        ).float()

        inv_sqrt_degree = (
            degree.clamp(min=1).pow(-0.5)
        )

        # Symmetric GCN normalization: D^(-1/2) A D^(-1/2)
        norm = (
            inv_sqrt_degree[src]
            * inv_sqrt_degree[dst]
        )

        x = self.linear(x)

        out = torch.zeros_like(x)

        out.index_add_(
            0,
            dst,
            x[src] * norm.unsqueeze(1),
        )

        return out + self.bias


class RootQualityGCN(nn.Module):

    def __init__(
        self,
        input_dim=6,
        hidden_dim=64,
        dropout=0.2,
    ):

        super().__init__()

        self.conv1 = GraphConvolution(
            input_dim,
            hidden_dim,
        )

        self.conv2 = GraphConvolution(
            hidden_dim,
            hidden_dim,
        )

        self.conv3 = GraphConvolution(
            hidden_dim,
            hidden_dim,
        )

        self.dropout = dropout

        # Normalize local node embeddings to prevent scale drift.
        self.node_norm = nn.LayerNorm(hidden_dim)

        # Project concatenated [mean_pool, max_pool] into a normalized graph-level embedding.
        self.global_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        # Prediction head receives [local_node_embedding || global_graph_embedding].
        self.head = nn.Sequential(
            nn.Linear(
                hidden_dim * 2,
                hidden_dim // 2,
            ),
            nn.ReLU(),
            nn.Linear(
                hidden_dim // 2,
                1,
            ),
        )

    def forward(self, x, edge_index):

        x = F.relu(
            self.conv1(x, edge_index)
        )

        x = F.dropout(
            x,
            p=self.dropout,
            training=self.training,
        )

        x = F.relu(
            self.conv2(x, edge_index)
        )

        x = F.dropout(
            x,
            p=self.dropout,
            training=self.training,
        )

        # Normalized local node embeddings: (num_vertices, hidden_dim)
        node_emb = self.node_norm(
            F.relu(self.conv3(x, edge_index))
        )

        # Global graph readout via mean and max pooling across all vertices.
        global_mean = node_emb.mean(dim=0, keepdim=True)
        global_max = node_emb.max(dim=0, keepdim=True).values
        global_raw = torch.cat([global_mean, global_max], dim=-1)

        # Graph-level context vector: (1, hidden_dim)
        graph_emb = self.global_proj(global_raw)

        # Broadcast graph context to every node and fuse with local embeddings.
        graph_emb_expanded = graph_emb.expand(node_emb.size(0), -1)
        combined_emb = torch.cat([node_emb, graph_emb_expanded], dim=-1)

        # One predicted quality score per vertex.
        return self.head(combined_emb).squeeze(-1)


# ---------------------------------------------------------
# Evaluation
# ---------------------------------------------------------

@torch.no_grad()
def evaluate(model, samples, device):

    model.eval()

    absolute_errors = []
    squared_errors = []
    regrets = []

    for sample in samples:

        x = sample["features"].to(device)
        edge_index = sample["edge_index"].to(device)
        y = sample["quality"].to(device)

        n = len(y)

        # Predictions in original quality scale.
        pred = model(x, edge_index) * n

        errors = pred - y

        absolute_errors.extend(
            errors.abs().cpu().tolist()
        )

        squared_errors.extend(
            errors.pow(2).cpu().tolist()
        )

        # Select the vertex with the lowest predicted quality.
        predicted_root = int(
            torch.argmin(pred).item()
        )

        # Evaluate selected vertex using exact quality.
        optimal_quality = y.min()
        selected_quality = y[predicted_root]

        regret = float(
            (selected_quality - optimal_quality).item()
        )

        regrets.append(regret)

    if not absolute_errors:
        return {}

    mae = (
        sum(absolute_errors)
        / len(absolute_errors)
    )

    rmse = math.sqrt(
        sum(squared_errors)
        / len(squared_errors)
    )

    optimal_selections = sum(
        regret == 0.0
        for regret in regrets
    )

    suboptimal_regrets = [
        regret
        for regret in regrets
        if regret > 0.0
    ]

    mean_regret = (
        sum(regrets)
        / len(regrets)
    )

    mean_suboptimal_regret = (
        sum(suboptimal_regrets)
        / len(suboptimal_regrets)
        if suboptimal_regrets
        else 0.0
    )

    regret_distribution = dict(
        sorted(
            Counter(
                f"{regret:g}"
                for regret in regrets
            ).items(),
            key=lambda item: float(item[0]),
        )
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "mean_root_regret": mean_regret,
        "optimal_root_rate": (
            optimal_selections / len(regrets)
        ),
        "mean_regret_when_suboptimal": (
            mean_suboptimal_regret
        ),
        "regret_distribution": regret_distribution,
        "num_graph_states": len(samples),
        "num_vertices": len(absolute_errors),
    }


# ---------------------------------------------------------
# Training
# ---------------------------------------------------------

def train(args):

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"\nDevice: {device}")

    print(f"Training objective: {args.loss}")

    # Dataset validation.
    print("\nDiscovering and validating dataset...")

    samples, report = discover_dataset(
        args.dataset
    )

    report_path = save_dataset_report(
        report,
        output_dir,
    )

    complete = sum(
        r["status"] == "COMPLETE"
        for r in report
    )

    excluded = sum(
        r["status"] == "EXCLUDED"
        for r in report
    )

    print(f"Complete graph states: {complete}")
    print(f"Excluded graph states: {excluded}")
    print(f"Dataset report: {report_path}")

    if not samples:
        raise RuntimeError(
            "No complete graph samples found."
        )

    # Split by original graph, not individual subgraph.
    train_data, val_data, test_data, splits = (
        split_by_original_graph(
            samples,
            args.seed,
        )
    )

    print("\nDATA SPLIT")

    print(f"Training states:   {len(train_data)}")
    print(f"Validation states: {len(val_data)}")
    print(f"Test states:       {len(test_data)}")

    with open(
        output_dir / "split.json",
        "w",
    ) as f:

        json.dump(
            splits,
            f,
            indent=2,
        )

    model = RootQualityGCN(
        input_dim=len(FEATURE_NAMES),
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    best_val_regret = float("inf")
    best_val_optimal_rate = -float("inf")

    best_epoch = 0
    patience_counter = 0

    history_path = (
        output_dir / "training_history.csv"
    )

    with open(
        history_path,
        "w",
        newline="",
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "epoch",
            "train_loss",
            "val_mae",
            "val_rmse",
            "val_regret",
            "val_optimal_root_rate",
            "val_mean_suboptimal_regret",
        ])

    # -----------------------------------------------------
    # Epoch loop
    # -----------------------------------------------------

    for epoch in range(1, args.epochs + 1):

        model.train()

        random.shuffle(train_data)

        epoch_losses = []

        for sample in train_data:

            x = sample["features"].to(device)
            edge_index = sample["edge_index"].to(device)
            y = sample["quality"].to(device)

            # Normalize target to make different graph sizes
            # more comparable.
            target = y / len(y)

            optimizer.zero_grad()

            pred = model(
                x,
                edge_index,
            )

            loss = compute_training_loss(
                pred_norm=pred,
                target_norm=target,
                loss_type=args.loss,
                ranking_margin=args.ranking_margin,
                temperature=args.temperature,
                max_pairs=args.max_pairs,
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()

            epoch_losses.append(
                float(loss.item())
            )

        train_loss = (
            sum(epoch_losses)
            / len(epoch_losses)
        )

        # Validation.
        val_metrics = evaluate(
            model,
            val_data,
            device,
        )

        val_mae = val_metrics["MAE"]
        val_regret = val_metrics["mean_root_regret"]
        val_optimal_rate = val_metrics["optimal_root_rate"]

        # Save history.
        with open(
            history_path,
            "a",
            newline="",
        ) as f:

            writer = csv.writer(f)

            writer.writerow([
                epoch,
                train_loss,
                val_mae,
                val_metrics["RMSE"],
                val_regret,
                val_optimal_rate,
                val_metrics["mean_regret_when_suboptimal"],
            ])

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"Train loss: {train_loss:.5f} | "
            f"Val MAE: {val_mae:.4f} | "
            f"Val regret: {val_regret:.4f} | "
            f"Optimal root rate: {val_optimal_rate:.3f}"
        )

        # -------------------------------------------------
        # Checkpoint selection
        # -------------------------------------------------

        # Primary criterion: lowest mean root regret.
        # Tie-breaker: highest optimal-root rate.
        is_better = (
            val_regret < best_val_regret - 1e-8
            or (
                abs(val_regret - best_val_regret) <= 1e-8
                and val_optimal_rate > best_val_optimal_rate
            )
        )

        if is_better:

            best_val_regret = val_regret
            best_val_optimal_rate = val_optimal_rate

            best_epoch = epoch
            patience_counter = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "input_dim": len(FEATURE_NAMES),
                    "hidden_dim": args.hidden_dim,
                    "dropout": args.dropout,
                    "use_global_context": True,
                    "use_layer_norm": True,
                    "feature_names": FEATURE_NAMES,
                    "best_epoch": best_epoch,
                    "best_val_regret": best_val_regret,
                    "best_val_optimal_rate": best_val_optimal_rate,
                    "loss_type": args.loss,
                    "ranking_margin": args.ranking_margin,
                    "temperature": args.temperature,
                    "max_pairs": args.max_pairs,
                    "seed": args.seed,
                },
                output_dir / "best_model.pt",
            )

        else:

            patience_counter += 1

        # Early stopping.
        if patience_counter >= args.patience:

            print("\nEarly stopping.")
            break

    # -----------------------------------------------------
    # Final evaluation using the best checkpoint
    # -----------------------------------------------------

    checkpoint = torch.load(
        output_dir / "best_model.pt",
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    test_metrics = evaluate(
        model,
        test_data,
        device,
    )

    print("\nBEST MODEL")

    print(f"Best epoch: {best_epoch}")

    print(
        f"Best validation regret: "
        f"{best_val_regret:.4f}"
    )

    print(
        f"Best validation optimal-root rate: "
        f"{best_val_optimal_rate:.4f}"
    )

    print("\nTEST RESULTS")

    for key, value in test_metrics.items():

        print(f"{key}: {value}")

    with open(
        output_dir / "test_metrics.json",
        "w",
    ) as f:

        json.dump(
            test_metrics,
            f,
            indent=2,
        )

    print(
        f"\nModel saved to: "
        f"{output_dir / 'best_model.pt'}"
    )


# ---------------------------------------------------------
# Command line interface
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Train a stabilized GCN with global graph context for tree-depth root quality "
            "using six structural node features."
        )
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default="dataset",
        help="Dataset root directory.",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="checkpoints",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=200,
    )

    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--dropout",
        type=float,
        default=0.2,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.001,
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=25,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
    )

    # Training objective.
    parser.add_argument(
        "--loss",
        type=str,
        choices=[
            "regression",
            "ranking",
            "set",
        ],
        default="regression",
        help="Training objective.",
    )

    parser.add_argument(
        "--ranking-margin",
        type=float,
        default=1.0,
        help="Required separation between optimal and suboptimal roots.",
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Temperature for set-valued optimal-root loss.",
    )

    parser.add_argument(
        "--max-pairs",
        type=int,
        default=4096,
        help="Maximum sampled ranking pairs per graph.",
    )

    args = parser.parse_args()

    if args.hidden_dim < 2:
        parser.error("--hidden-dim must be at least 2.")

    if args.max_pairs < 1:
        parser.error("--max-pairs must be positive.")

    if args.ranking_margin <= 0:
        parser.error("--ranking-margin must be positive.")

    if args.temperature <= 0:
        parser.error("--temperature must be positive.")

    train(args)


if __name__ == "__main__":
    main()