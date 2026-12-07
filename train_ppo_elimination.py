#!/usr/bin/env python3
"""Train a GNN elimination-root policy with Proximal Policy Optimization.

Each episode starts from one connected graph state. The policy repeatedly
chooses a root, removes it, and recursively processes the resulting connected
components. The terminal reward is the negative height of the complete
elimination forest. No exact root-quality labels are used by the PPO loss.

The existing group split is reused to prevent original-graph leakage. An
optional supervised checkpoint can initialize the GNN encoder and actor.
"""

import argparse
import csv
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from elimination_rl import (
    EliminationActorCritic,
    FEATURE_NAMES,
    build_graph_tensors,
    construct_forest,
    connected_components,
    load_pace_graph,
    load_quality_labels,
    load_supervised_initialization,
    validate_elimination_forest,
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def discover_samples(dataset_dir):
    samples, report = [], []
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")
    for folder in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
        for graph_path in sorted(folder.glob("*.gr")):
            label_path = graph_path.with_suffix(".csv")
            try:
                vertices, edges = load_pace_graph(graph_path)
                if not label_path.exists():
                    raise ValueError("Missing matching CSV labels")
                if len(connected_components(vertices, edges)) != 1:
                    raise ValueError("Disconnected graph state; root.csv min quality is not its tree-depth")
                quality = load_quality_labels(label_path, len(vertices))
                samples.append({
                    "group": folder.name,
                    "name": graph_path.stem,
                    "path": str(graph_path),
                    "vertices": vertices,
                    "edges": edges,
                    "quality": quality,
                    "tree_depth": min(quality),
                })
                report.append((folder.name, graph_path.stem, "COMPLETE", len(vertices)))
            except Exception as exc:
                report.append((folder.name, graph_path.stem, f"EXCLUDED: {exc}", ""))
    return samples, report


def apply_split(samples, split_file):
    with Path(split_file).open("r", encoding="utf-8") as f:
        split = json.load(f)
    required = {"train", "validation", "test"}
    if not required.issubset(split):
        raise ValueError("Split file must contain train, validation, and test")
    groups = {s["group"] for s in samples}
    train_groups, val_groups, test_groups = map(set, (split["train"], split["validation"], split["test"]))
    if train_groups & val_groups or train_groups & test_groups or val_groups & test_groups:
        raise ValueError("The supplied split contains overlapping groups")
    missing, extra = groups - (train_groups | val_groups | test_groups), (train_groups | val_groups | test_groups) - groups
    if missing or extra:
        raise ValueError(f"Split mismatch. Unassigned={sorted(missing)}, missing dataset groups={sorted(extra)}")
    return (
        [s for s in samples if s["group"] in train_groups],
        [s for s in samples if s["group"] in val_groups],
        [s for s in samples if s["group"] in test_groups],
    )


def rollout_episode(model, sample, device, stochastic=True):
    """Collect one full episode; all decisions receive terminal return -height."""
    tasks = []
    vertices, edges = sample["vertices"], sample["edges"]
    # Stack entries: (component vertices, component edges, parent vertex, depth).
    from elimination_rl import connected_components
    for comp in reversed(connected_components(vertices, edges)):
        comp_set = set(comp)
        comp_edges = [(u, v) for u, v in edges if u in comp_set and v in comp_set]
        tasks.append((comp, comp_edges, None, 1))

    trajectory = []
    parent, depth = {}, {}
    model.eval()
    while tasks:
        comp_vertices, comp_edges, parent_vertex, current_depth = tasks.pop()
        x, edge_index = build_graph_tensors(comp_vertices, comp_edges, device)
        with torch.no_grad():
            logits, value = model(x, edge_index)
            dist = Categorical(logits=logits)
            action = dist.sample() if stochastic else torch.argmax(logits)
            log_prob = dist.log_prob(action)
        action_idx = int(action.item())
        root = comp_vertices[action_idx]
        parent[root] = parent_vertex
        depth[root] = current_depth
        trajectory.append({
            "x": x.detach().cpu(),
            "edge_index": edge_index.detach().cpu(),
            "action": action_idx,
            "root": root,
            "old_log_prob": float(log_prob.item()),
            "old_value": float(value.item()),
        })
        remaining_vertices = [v for v in comp_vertices if v != root]
        remaining_edges = [(u, v) for u, v in comp_edges if u != root and v != root]
        child_components = connected_components(remaining_vertices, remaining_edges)
        for child in reversed(child_components):
            child_set = set(child)
            child_edges = [(u, v) for u, v in remaining_edges if u in child_set and v in child_set]
            tasks.append((child, child_edges, root, current_depth + 1))

    height = max(depth.values(), default=0)
    validate_elimination_forest(vertices, edges, parent)
    # Hierarchical terminal returns: each decision is credited with the final
    # height of the elimination subtree rooted at the vertex it selected.
    # This makes the critic target depend primarily on the current component,
    # rather than on unrelated sibling components processed elsewhere.
    subtree_max_depth = {v: depth[v] for v in vertices}
    for v in sorted(vertices, key=lambda node: depth[node], reverse=True):
        p = parent[v]
        if p is not None:
            subtree_max_depth[p] = max(subtree_max_depth[p], subtree_max_depth[v])
    for item in trajectory:
        root = item["root"]
        subtree_height = subtree_max_depth[root] - depth[root] + 1
        item["return"] = -float(subtree_height)
    return trajectory, height


def evaluate_policy(model, samples, device, limit=None):
    if limit is not None and len(samples) > limit:
        samples = samples[:limit]
    gaps, heights, exact = [], [], 0
    model.eval()
    for sample in samples:
        parent, depth, height, _ = construct_forest(
            model, sample["vertices"], sample["edges"], device, deterministic=True
        )
        validate_elimination_forest(sample["vertices"], sample["edges"], parent)
        gap = float(height - sample["tree_depth"])
        gaps.append(gap)
        heights.append(height)
        exact += int(gap == 0)
    if not gaps:
        return {"mean_gap": float("inf"), "exact_rate": 0.0, "mean_height": float("inf"), "episodes": 0}
    return {
        "mean_gap": float(np.mean(gaps)),
        "exact_rate": exact / len(gaps),
        "mean_height": float(np.mean(heights)),
        "episodes": len(gaps),
    }


def ppo_update(model, optimizer, experiences, device, epochs, minibatch_size,
               clip_epsilon, value_coef, entropy_coef, max_grad_norm):
    if not experiences:
        return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

    returns = torch.tensor([e["return"] for e in experiences], dtype=torch.float32, device=device)
    old_values = torch.tensor([e["old_value"] for e in experiences], dtype=torch.float32, device=device)
    advantages = returns - old_values
    if advantages.numel() > 1:
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

    indices = np.arange(len(experiences))
    losses_policy, losses_value, entropies = [], [], []
    model.train()
    for _ in range(epochs):
        np.random.shuffle(indices)
        for start in range(0, len(indices), minibatch_size):
            batch_ids = indices[start:start + minibatch_size]
            new_log_probs, new_values, entropy_values = [], [], []
            for idx in batch_ids:
                exp = experiences[int(idx)]
                x = exp["x"].to(device)
                edge_index = exp["edge_index"].to(device)
                logits, value = model(x, edge_index)
                dist = Categorical(logits=logits)
                action = torch.tensor(exp["action"], dtype=torch.long, device=device)
                new_log_probs.append(dist.log_prob(action))
                new_values.append(value)
                entropy_values.append(dist.entropy())

            new_log_probs = torch.stack(new_log_probs)
            new_values = torch.stack(new_values)
            entropy = torch.stack(entropy_values).mean()
            batch_idx_tensor = torch.as_tensor(batch_ids, dtype=torch.long, device=device)
            old_log_probs = torch.tensor(
                [experiences[int(i)]["old_log_prob"] for i in batch_ids],
                dtype=torch.float32, device=device,
            )
            batch_advantages = advantages[batch_idx_tensor]
            batch_returns = returns[batch_idx_tensor]

            ratio = torch.exp(new_log_probs - old_log_probs)
            unclipped = ratio * batch_advantages
            clipped = torch.clamp(ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon) * batch_advantages
            policy_loss = -torch.minimum(unclipped, clipped).mean()
            value_loss = F.smooth_l1_loss(new_values, batch_returns)
            loss = policy_loss + value_coef * value_loss - entropy_coef * entropy

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

            losses_policy.append(float(policy_loss.detach().item()))
            losses_value.append(float(value_loss.detach().item()))
            entropies.append(float(entropy.detach().item()))

    return {
        "policy_loss": float(np.mean(losses_policy)),
        "value_loss": float(np.mean(losses_value)),
        "entropy": float(np.mean(entropies)),
    }


def choose_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="dataset")
    parser.add_argument("--split-file", default="checkpoints_ranking/split.json")
    parser.add_argument("--output-dir", default="checkpoints_ppo")
    parser.add_argument("--init-supervised-checkpoint", default=None,
                        help="Optional supervised GCN checkpoint for warm-starting the encoder and actor")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--updates", type=int, default=500)
    parser.add_argument("--episodes-per-update", type=int, default=32)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--clip-epsilon", type=float, default=0.2)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--val-episodes", type=int, default=128)
    parser.add_argument("--patience", type=int, default=20,
                        help="Early-stopping evaluations without improvement")
    parser.add_argument("--max-train-episodes", type=int, default=0,
                        help="Optional cap on training states; 0 uses all available states")
    args = parser.parse_args()

    set_seed(args.seed)
    device = choose_device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device}")
    print("Discovering graph states...")
    samples, report = discover_samples(args.dataset)
    train_samples, val_samples, test_samples = apply_split(samples, args.split_file)
    with (out_dir / "dataset_report.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "sample", "status", "num_vertices"])
        writer.writerows(report)

    if args.max_train_episodes > 0:
        train_samples = train_samples[:args.max_train_episodes]
    if not train_samples or not val_samples:
        raise RuntimeError("Training and validation splits must both be nonempty")
    # Fix the validation subset once; do not use a sorted prefix of one graph group.
    val_rng = random.Random(args.seed + 1)
    val_eval_samples = val_rng.sample(val_samples, min(args.val_episodes, len(val_samples)))

    print("\nDATA SPLIT")
    print(f"Training states:   {len(train_samples)}")
    print(f"Validation states: {len(val_samples)}")
    print(f"Test states:       {len(test_samples)}")

    model = EliminationActorCritic(hidden_dim=args.hidden_dim, dropout=args.dropout).to(device)
    transferred = []
    if args.init_supervised_checkpoint:
        transferred = load_supervised_initialization(model, args.init_supervised_checkpoint, device)
        print(f"Warm-started {len(transferred)} tensors from {args.init_supervised_checkpoint}")
    else:
        print("Training from random initialization (no supervised warm start)")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    best_gap = float("inf")
    best_exact = -1.0
    evaluations_without_improvement = 0
    metrics_path = out_dir / "training_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["update", "mean_episode_height", "policy_loss", "value_loss", "entropy",
                         "val_mean_gap", "val_exact_rate", "val_mean_height"])

        for update in range(1, args.updates + 1):
            experiences = []
            episode_heights = []
            model.eval()
            for _ in range(args.episodes_per_update):
                sample = random.choice(train_samples)
                trajectory, height = rollout_episode(model, sample, device, stochastic=True)
                experiences.extend(trajectory)
                episode_heights.append(height)

            losses = ppo_update(
                model, optimizer, experiences, device,
                args.ppo_epochs, args.minibatch_size,
                args.clip_epsilon, args.value_coef, args.entropy_coef,
                args.max_grad_norm,
            )

            if update % args.eval_every == 0 or update == 1:
                val = evaluate_policy(model, val_eval_samples, device, None)
                improved = (val["mean_gap"] < best_gap - 1e-9 or
                            (abs(val["mean_gap"] - best_gap) <= 1e-9 and val["exact_rate"] > best_exact))
                if improved:
                    best_gap, best_exact = val["mean_gap"], val["exact_rate"]
                    evaluations_without_improvement = 0
                    torch.save({
                        "architecture": "elimination_actor_critic_ppo_v1",
                        "model_state_dict": model.state_dict(),
                        "input_dim": 3,
                        "hidden_dim": args.hidden_dim,
                        "dropout": args.dropout,
                        "feature_names": FEATURE_NAMES,
                        "best_update": update,
                        "best_val_mean_gap": best_gap,
                        "best_val_exact_rate": best_exact,
                        "ppo_args": vars(args),
                        "transferred_parameters": transferred,
                    }, out_dir / "best_model.pt")
                else:
                    evaluations_without_improvement += 1

                writer.writerow([
                    update, float(np.mean(episode_heights)), losses["policy_loss"],
                    losses["value_loss"], losses["entropy"], val["mean_gap"],
                    val["exact_rate"], val["mean_height"],
                ])
                f.flush()
                print(
                    f"Update {update:04d}/{args.updates} | "
                    f"Train height: {np.mean(episode_heights):.3f} | "
                    f"Policy: {losses['policy_loss']:.4f} | Value: {losses['value_loss']:.4f} | "
                    f"Entropy: {losses['entropy']:.4f} | "
                    f"Val gap: {val['mean_gap']:.3f} | Val exact: {val['exact_rate']:.3f}"
                )
                if evaluations_without_improvement >= args.patience:
                    print("Early stopping.")
                    break

            torch.save({
                "architecture": "elimination_actor_critic_ppo_v1",
                "model_state_dict": model.state_dict(),
                "input_dim": 3,
                "hidden_dim": args.hidden_dim,
                "dropout": args.dropout,
                "feature_names": FEATURE_NAMES,
                "last_update": update,
                "ppo_args": vars(args),
            }, out_dir / "last_model.pt")

    print("\nTRAINING COMPLETE")
    print(f"Best validation mean height gap: {best_gap:.4f}")
    print(f"Best validation exact rate:      {best_exact:.4f}")
    print(f"Best checkpoint:                 {out_dir / 'best_model.pt'}")
    print("The test split was not used for checkpoint selection.")


if __name__ == "__main__":
    main()
