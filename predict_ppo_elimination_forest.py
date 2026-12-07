#!/usr/bin/env python3
"""Generate and evaluate elimination forests using a trained PPO GNN policy."""

import argparse
import csv
import json
from pathlib import Path

import torch

from elimination_rl import (
    EliminationActorCritic,
    construct_forest,
    load_pace_graph,
    load_quality_labels,
    validate_elimination_forest,
)


def choose_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_forest(out_dir, graph_name, parent, depth, decisions):
    out_dir.mkdir(parents=True, exist_ok=True)
    forest_path = out_dir / f"{graph_name}_forest.csv"
    with forest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["vertex", "parent", "depth"])
        for v in sorted(parent):
            writer.writerow([v + 1, "" if parent[v] is None else parent[v] + 1, depth[v]])
    decisions_path = out_dir / f"{graph_name}_decisions.json"
    with decisions_path.open("w", encoding="utf-8") as f:
        json.dump(decisions, f, indent=2)
    return forest_path, decisions_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="dataset")
    parser.add_argument("--checkpoint", default="checkpoints_ppo/best_model.pt")
    parser.add_argument("--split-file", default="checkpoints_ranking/split.json")
    parser.add_argument("--output-dir", default="forest_predictions_ppo")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--all-groups", action="store_true")
    parser.add_argument("--stochastic", action="store_true",
                        help="Sample actions instead of using the highest-probability root")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model = EliminationActorCritic(
        input_dim=checkpoint.get("input_dim", 3),
        hidden_dim=checkpoint.get("hidden_dim", 64),
        dropout=checkpoint.get("dropout", 0.2),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    dataset_dir = Path(args.dataset)
    if args.all_groups:
        groups = sorted(p.name for p in dataset_dir.iterdir() if p.is_dir())
    else:
        with Path(args.split_file).open("r", encoding="utf-8") as f:
            groups = json.load(f)["test"]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    print(f"Device: {device}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Policy: {'stochastic sampling' if args.stochastic else 'greedy argmax'}")

    for i, group in enumerate(groups, 1):
        graph_path = dataset_dir / group / "root.gr"
        label_path = dataset_dir / group / "root.csv"
        if not graph_path.exists():
            print(f"[{i}/{len(groups)}] Skip {group}: missing root.gr")
            continue
        vertices, edges = load_pace_graph(graph_path)
        parent, depth, height, decisions = construct_forest(
            model, vertices, edges, device, deterministic=not args.stochastic
        )
        validate_elimination_forest(vertices, edges, parent)
        forest_path, decisions_path = save_forest(out_dir, group, parent, depth, decisions)

        exact_td, gap = None, None
        if label_path.exists():
            quality = load_quality_labels(label_path, len(vertices))
            exact_td = min(quality)
            gap = float(height - exact_td)
        result = {
            "graph": group,
            "num_vertices": len(vertices),
            "num_edges": len(edges),
            "predicted_forest_height": height,
            "exact_tree_depth": exact_td,
            "height_gap": gap,
            "exact": None if gap is None else int(abs(gap) < 1e-9),
            "forest_csv": forest_path.name,
            "decisions_json": decisions_path.name,
        }
        results.append(result)
        print(
            f"[{i:2d}/{len(groups)}] {group:20s} height={height:3d} "
            f"exact_td={exact_td if exact_td is not None else 'n/a':>5} "
            f"gap={gap if gap is not None else 'n/a':>5}"
        )

    summary = out_dir / "forest_results.csv"
    if results:
        with summary.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)
    comparable = [r for r in results if r["height_gap"] is not None]
    if comparable:
        print("\n" + "=" * 66)
        print("PPO ELIMINATION FOREST EVALUATION")
        print("=" * 66)
        print(f"Evaluated graphs:       {len(comparable)}")
        print(f"Exact forest rate:      {100 * sum(r['exact'] for r in comparable) / len(comparable):.2f}%")
        print(f"Mean predicted height:  {sum(r['predicted_forest_height'] for r in comparable) / len(comparable):.3f}")
        print(f"Mean height gap:        {sum(r['height_gap'] for r in comparable) / len(comparable):.3f}")
        print(f"Maximum height gap:     {max(r['height_gap'] for r in comparable):.3f}")
    print(f"\nParent-pointer forests: {out_dir}")
    print(f"Summary:                {summary}")


if __name__ == "__main__":
    main()
