
#!/usr/bin/env python3
"""
Multi-task GCN for tree-depth elimination.

Predicts:
    1. Vertex quality q(G, v), for every vertex.
    2. Graph tree-depth td(G), for the entire graph.

The exact tree-depth is derived from min_v q(G, v), provided
the graph state is connected.

All states belonging to the same original graph remain in
the same train/validation/test split.
"""

import argparse
import csv
import json
import math
import random
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


FEATURE_NAMES = [
    "degree",
    "normalized_degree",
    "log_degree",
]

DEFAULT_SEED = 42


# ============================================================
# Graph loading
# ============================================================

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
                num_vertices = int(parts[-2])
                continue

            if parts[0] in ("e", "a"):
                parts = parts[1:]

            if len(parts) < 2:
                continue

            u, v = int(parts[0]), int(parts[1])

            if u == v:
                continue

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
        raise ValueError("Empty graphs are not supported.")

    return num_vertices, sorted(edges)


def is_connected_graph(num_vertices, edges):
    """Check whether a nonempty graph is connected."""

    if num_vertices <= 0:
        return False

    adjacency = [[] for _ in range(num_vertices)]

    for u, v in edges:
        adjacency[u].append(v)
        adjacency[v].append(u)

    visited = {0}
    stack = [0]

    while stack:
        vertex = stack.pop()

        for neighbor in adjacency[vertex]:
            if neighbor not in visited:
                visited.add(neighbor)
                stack.append(neighbor)

    return len(visited) == num_vertices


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
    actual = set(labels)

    missing = sorted(expected - actual)

    if missing:
        raise ValueError(
            f"Incomplete labels: {len(labels)}/{num_vertices}. "
            f"Missing vertices: {missing}"
        )

    return [
        labels[v]
        for v in range(1, num_vertices + 1)
    ]


# ============================================================
# Features
# ============================================================

def create_features(num_vertices, edges):

    degrees = [0] * num_vertices

    for u, v in edges:
        degrees[u] += 1
        degrees[v] += 1

    max_degree = max(max(degrees), 1)

    features = []

    for degree in degrees:
        features.append([
            float(degree),
            float(degree) / max_degree,
            math.log1p(degree),
        ])

    return torch.tensor(
        features,
        dtype=torch.float32,
    )


def create_edge_index(edges):

    edge_pairs = []

    for u, v in edges:
        edge_pairs.append((u, v))
        edge_pairs.append((v, u))

    if not edge_pairs:
        return torch.empty((2, 0), dtype=torch.long)

    return torch.tensor(
        edge_pairs,
        dtype=torch.long,
    ).t().contiguous()


# ============================================================
# Dataset discovery
# ============================================================

def discover_dataset(dataset_dir):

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

                # The identity td(G) = min_v q(G,v) is valid
                # for connected graph states.
                if not is_connected_graph(n, edges):
                    raise ValueError(
                        "Graph state is disconnected; "
                        "min(quality) is not its tree-depth."
                    )

                qualities = load_labels(label_path, n)

                tree_depth = min(qualities)

                features = create_features(n, edges)
                edge_index = create_edge_index(edges)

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
                    "tree_depth": float(tree_depth),
                })

                report.append({
                    "original_graph": folder.name,
                    "sample": sample_name,
                    "status": "COMPLETE",
                    "details": f"{n}/{n} labels; td={tree_depth:g}",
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


# ============================================================
# Train / validation / test split
# ============================================================

def split_by_original_graph(samples, seed=DEFAULT_SEED):

    groups = sorted({
        sample["original_graph"]
        for sample in samples
    })

    if len(groups) < 3:
        raise ValueError(
            "At least 3 original graph folders are required."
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


def split_from_file(samples, split_path):

    with open(split_path, "r") as f:
        splits = json.load(f)

    required = {"train", "validation", "test"}

    if not required.issubset(splits):
        raise ValueError(
            "Split file must contain train, validation and test."
        )

    train_groups = set(splits["train"])
    val_groups = set(splits["validation"])
    test_groups = set(splits["test"])

    if train_groups & val_groups:
        raise ValueError("Train/validation groups overlap.")

    if train_groups & test_groups:
        raise ValueError("Train/test groups overlap.")

    if val_groups & test_groups:
        raise ValueError("Validation/test groups overlap.")

    dataset_groups = {
        sample["original_graph"]
        for sample in samples
    }

    split_groups = train_groups | val_groups | test_groups

    missing = dataset_groups - split_groups
    unexpected = split_groups - dataset_groups

    if missing or unexpected:
        raise ValueError(
            "Split does not match discovered dataset groups.\n"
            f"Unassigned groups: {sorted(missing)}\n"
            f"Groups without valid samples: {sorted(unexpected)}"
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

    return train, val, test, splits


# ============================================================
# Training objectives
# ============================================================

def compute_training_loss(
    pred_norm,
    target_norm,
    loss_type="regression",
    ranking_margin=1.0,
    temperature=1.0,
    max_pairs=4096,
):

    pred_norm = pred_norm.reshape(-1)
    target_norm = target_norm.reshape(-1)

    n = target_norm.numel()

    if n == 0:
        raise ValueError("Cannot train on an empty graph.")

    if loss_type == "regression":
        return F.smooth_l1_loss(
            pred_norm,
            target_norm,
        )

    pred = pred_norm * n
    target = target_norm * n

    optimal_mask = target == target.min()

    optimal_indices = torch.where(optimal_mask)[0]
    suboptimal_indices = torch.where(~optimal_mask)[0]

    if loss_type == "ranking":

        if len(suboptimal_indices) == 0:
            return pred.sum() * 0.0

        num_pairs = min(
            max_pairs,
            len(optimal_indices) * len(suboptimal_indices),
        )

        opt_idx = optimal_indices[
            torch.randint(
                len(optimal_indices),
                (num_pairs,),
                device=pred.device,
            )
        ]

        sub_idx = suboptimal_indices[
            torch.randint(
                len(suboptimal_indices),
                (num_pairs,),
                device=pred.device,
            )
        ]

        return F.relu(
            ranking_margin
            + pred[opt_idx]
            - pred[sub_idx]
        ).mean()

    if loss_type == "set":

        if temperature <= 0:
            raise ValueError("Temperature must be positive.")

        logits = -pred / temperature

        log_probability_optimal = (
            torch.logsumexp(logits[optimal_mask], dim=0)
            - torch.logsumexp(logits, dim=0)
        )

        return -log_probability_optimal

    raise ValueError(f"Unknown loss type: {loss_type}")


# ============================================================
# GCN architecture
# ============================================================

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

        loops = torch.arange(
            n,
            device=x.device,
            dtype=torch.long,
        )

        loop_edges = torch.stack([loops, loops])

        edge_index = torch.cat(
            [edge_index, loop_edges],
            dim=1,
        )

        src, dst = edge_index

        degree = torch.bincount(
            dst,
            minlength=n,
        ).to(dtype=x.dtype)

        inv_sqrt_degree = degree.clamp(min=1).pow(-0.5)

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
    """
    Multi-task model.

    Output:
        quality_pred: [num_vertices]
        depth_pred: scalar
    """

    def __init__(
        self,
        input_dim=3,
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

        self.quality_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        self.depth_head = nn.Sequential(
            nn.Linear(2 * hidden_dim + 1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x, edge_index):

        x = F.relu(self.conv1(x, edge_index))

        x = F.dropout(
            x,
            p=self.dropout,
            training=self.training,
        )

        x = F.relu(self.conv2(x, edge_index))

        x = F.dropout(
            x,
            p=self.dropout,
            training=self.training,
        )

        x = F.relu(self.conv3(x, edge_index))

        # Vertex-quality predictions.
        quality_pred = self.quality_head(x).squeeze(-1)

        # Graph-level representation.
        mean_pool = x.mean(dim=0)
        max_pool = x.max(dim=0).values

        graph_size = torch.log1p(
            torch.tensor(
                float(x.size(0)),
                dtype=x.dtype,
                device=x.device,
            )
        ).view(1)

        graph_embedding = torch.cat([
            mean_pool,
            max_pool,
            graph_size,
        ])

        depth_pred = self.depth_head(
            graph_embedding
        ).squeeze(-1)

        return quality_pred, depth_pred


# ============================================================
# Evaluation
# ============================================================

@torch.no_grad()
def evaluate(model, samples, device):

    model.eval()

    absolute_errors = []
    squared_errors = []
    regrets = []

    depth_absolute_errors = []
    depth_squared_errors = []

    for sample in samples:

        x = sample["features"].to(device)
        edge_index = sample["edge_index"].to(device)
        y = sample["quality"].to(device)

        n = len(y)

        quality_pred_norm, depth_pred_norm = model(
            x,
            edge_index,
        )

        quality_pred = quality_pred_norm * n

        errors = quality_pred - y

        absolute_errors.extend(
            errors.abs().cpu().tolist()
        )

        squared_errors.extend(
            errors.pow(2).cpu().tolist()
        )

        predicted_root = int(
            torch.argmin(quality_pred).item()
        )

        regret = float(
            (y[predicted_root] - y.min()).item()
        )

        regrets.append(regret)

        predicted_depth = float(
            (depth_pred_norm * n).item()
        )

        depth_error = (
            predicted_depth - sample["tree_depth"]
        )

        depth_absolute_errors.append(abs(depth_error))
        depth_squared_errors.append(depth_error ** 2)

    if not absolute_errors:
        return {}

    mae = sum(absolute_errors) / len(absolute_errors)

    rmse = math.sqrt(
        sum(squared_errors) / len(squared_errors)
    )

    optimal_selections = sum(
        regret == 0.0 for regret in regrets
    )

    suboptimal_regrets = [
        regret for regret in regrets
        if regret > 0.0
    ]

    mean_regret = sum(regrets) / len(regrets)

    mean_suboptimal_regret = (
        sum(suboptimal_regrets) / len(suboptimal_regrets)
        if suboptimal_regrets else 0.0
    )

    regret_distribution = dict(
        sorted(
            Counter(
                f"{regret:g}" for regret in regrets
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
        "mean_regret_when_suboptimal": mean_suboptimal_regret,
        "regret_distribution": regret_distribution,
        "tree_depth_MAE": (
            sum(depth_absolute_errors)
            / len(depth_absolute_errors)
        ),
        "tree_depth_RMSE": math.sqrt(
            sum(depth_squared_errors)
            / len(depth_squared_errors)
        ),
        "num_graph_states": len(samples),
        "num_vertices": len(absolute_errors),
    }


# ============================================================
# Training
# ============================================================

def train(args):

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"\nDevice: {device}")
    print(f"Root-selection objective: {args.loss}")
    print(f"Tree-depth loss weight: {args.depth_loss_weight}")

    print("\nDiscovering and validating dataset...")

    samples, report = discover_dataset(args.dataset)

    report_path = save_dataset_report(report, output_dir)

    complete = sum(
        r["status"] == "COMPLETE" for r in report
    )

    excluded = sum(
        r["status"] == "EXCLUDED" for r in report
    )

    print(f"Complete graph states: {complete}")
    print(f"Excluded graph states: {excluded}")
    print(f"Dataset report: {report_path}")

    if not samples:
        raise RuntimeError("No complete graph samples found.")

    # Use the supplied fixed split when available.
    if args.split_file:

        print(f"\nUsing fixed split: {args.split_file}")

        train_data, val_data, test_data, splits = (
            split_from_file(samples, args.split_file)
        )

    else:

        print("\nNo split file supplied; generating a new split.")

        train_data, val_data, test_data, splits = (
            split_by_original_graph(samples, args.seed)
        )

    print("\nDATA SPLIT")
    print(f"Training states:   {len(train_data)}")
    print(f"Validation states: {len(val_data)}")
    print(f"Test states:       {len(test_data)}")

    with open(output_dir / "split.json", "w") as f:
        json.dump(splits, f, indent=2)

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

    history_path = output_dir / "training_history.csv"

    with open(history_path, "w", newline="") as f:
        writer = csv.writer(f)

        writer.writerow([
            "epoch",
            "train_loss",
            "train_quality_loss",
            "train_depth_loss",
            "val_mae",
            "val_rmse",
            "val_regret",
            "val_optimal_root_rate",
            "val_tree_depth_mae",
            "val_tree_depth_rmse",
        ])

    # --------------------------------------------------------
    # Epoch loop
    # --------------------------------------------------------

    for epoch in range(1, args.epochs + 1):

        model.train()
        random.shuffle(train_data)

        epoch_losses = []
        epoch_quality_losses = []
        epoch_depth_losses = []

        for sample in train_data:

            x = sample["features"].to(device)
            edge_index = sample["edge_index"].to(device)
            y = sample["quality"].to(device)

            n = len(y)

            quality_target = y / n
            depth_target = sample["tree_depth"] / n

            optimizer.zero_grad()

            quality_pred, depth_pred = model(
                x,
                edge_index,
            )

            quality_loss = compute_training_loss(
                pred_norm=quality_pred,
                target_norm=quality_target,
                loss_type=args.loss,
                ranking_margin=args.ranking_margin,
                temperature=args.temperature,
                max_pairs=args.max_pairs,
            )

            depth_target_tensor = torch.tensor(
                depth_target,
                dtype=torch.float32,
                device=device,
            )

            depth_loss = F.smooth_l1_loss(
                depth_pred.reshape(()),
                depth_target_tensor,
            )

            loss = (
                quality_loss
                + args.depth_loss_weight * depth_loss
            )

            loss.backward()
            optimizer.step()

            epoch_losses.append(float(loss.item()))
            epoch_quality_losses.append(float(quality_loss.item()))
            epoch_depth_losses.append(float(depth_loss.item()))

        train_loss = sum(epoch_losses) / len(epoch_losses)
        train_quality_loss = (
            sum(epoch_quality_losses) / len(epoch_quality_losses)
        )
        train_depth_loss = (
            sum(epoch_depth_losses) / len(epoch_depth_losses)
        )

        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

        val_metrics = evaluate(
            model,
            val_data,
            device,
        )

        val_regret = val_metrics["mean_root_regret"]
        val_optimal_rate = val_metrics["optimal_root_rate"]

        with open(history_path, "a", newline="") as f:
            writer = csv.writer(f)

            writer.writerow([
                epoch,
                train_loss,
                train_quality_loss,
                train_depth_loss,
                val_metrics["MAE"],
                val_metrics["RMSE"],
                val_regret,
                val_optimal_rate,
                val_metrics["tree_depth_MAE"],
                val_metrics["tree_depth_RMSE"],
            ])

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"Loss: {train_loss:.5f} | "
            f"Quality: {train_quality_loss:.5f} | "
            f"Depth: {train_depth_loss:.5f} | "
            f"Val regret: {val_regret:.4f} | "
            f"Optimal roots: {val_optimal_rate:.3f} | "
            f"Depth MAE: {val_metrics['tree_depth_MAE']:.3f}"
        )

        # ----------------------------------------------------
        # Checkpoint selection
        # ----------------------------------------------------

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
                    "architecture": "multitask_tree_depth_v1",
                    "root_selection_objective": (
                        "optimal_root_set" if args.loss == "set" else args.loss
                    ),
                    "model_state_dict": model.state_dict(),
                    "input_dim": len(FEATURE_NAMES),
                    "hidden_dim": args.hidden_dim,
                    "dropout": args.dropout,
                    "feature_names": FEATURE_NAMES,
                    "best_epoch": best_epoch,
                    "best_val_regret": best_val_regret,
                    "best_val_optimal_rate": best_val_optimal_rate,
                    "loss_type": args.loss,
                    "ranking_margin": args.ranking_margin,
                    "temperature": args.temperature,
                    "max_pairs": args.max_pairs,
                    "depth_loss_weight": args.depth_loss_weight,
                    "seed": args.seed,
                },
                output_dir / "best_model.pt",
            )

        else:
            patience_counter += 1

        if patience_counter >= args.patience:
            print("\nEarly stopping.")
            break

    # --------------------------------------------------------
    # Final test evaluation
    # --------------------------------------------------------

    checkpoint = torch.load(
        output_dir / "best_model.pt",
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    test_metrics = evaluate(
        model,
        test_data,
        device,
    )

    print("\nBEST MODEL")
    print(f"Best epoch: {checkpoint['best_epoch']}")
    print(f"Best validation regret: {checkpoint['best_val_regret']:.4f}")
    print(
        "Best validation optimal-root rate: "
        f"{checkpoint['best_val_optimal_rate']:.4f}"
    )

    print("\nTEST RESULTS")

    for key, value in test_metrics.items():
        print(f"{key}: {value}")

    with open(output_dir / "test_metrics.json", "w") as f:
        json.dump(test_metrics, f, indent=2)

    print(
        f"\nModel saved to: {output_dir / 'best_model.pt'}"
    )


# ============================================================
# CLI
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Train a GCN root-selection policy for recursive "
            "tree-depth elimination-forest construction."
        )
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default="dataset",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="checkpoints_multitask",
    )

    parser.add_argument(
        "--split-file",
        type=str,
        default=None,
        help="Existing group split JSON. Recommended for comparisons.",
    )

    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)

    parser.add_argument(
        "--loss",
        type=str,
        choices=["regression", "ranking", "set"],
        default="set",
        help=(
            "Root-selection objective. 'set' maximizes probability "
            "mass over all optimal roots and is recommended for "
            "recursive elimination-forest prediction."
        ),
    )

    parser.add_argument(
        "--ranking-margin",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--max-pairs",
        type=int,
        default=4096,
    )

    parser.add_argument(
        "--depth-loss-weight",
        type=float,
        default=1.0,
        help="Weight of the graph-level tree-depth loss.",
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

    if args.depth_loss_weight < 0:
        parser.error("--depth-loss-weight cannot be negative.")

    if args.epochs < 1 or args.patience < 1:
        parser.error("--epochs and --patience must be positive.")

    train(args)


if __name__ == "__main__":
    main()
