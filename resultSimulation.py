"""
resultSimulation.py
-------------------
Batch-run trained-policy rollouts and write a CSV of per-episode metrics.

By default, 25% of episodes are shape-pair scenarios (built via
makeShapeEnv, drawing from SHAPE_PAIRS in nodeObject.py); the remaining
75% are random-placement GridEnv episodes (matching test.py / train.py).
Each scenario is replayed by two policies — the transformer-based default
(best.pt) and the vanilla MLP (best_mlp_last.pt) — by snapshotting numpy's
RNG state around the two rollouts so both see the identical scenario.

Sparseness is reported as the mean Euclidean distance from each point to its
nearest neighbour (cells).

Usage:
    python resultSimulation.py
    python resultSimulation.py --out results.csv --episodes 100 --shape-frac 0.25
"""

import argparse
import csv
import os
import time
import numpy as np
import torch

from nodeObject import GridEnv, makeShapeEnv, STATE_DIM, NUM_ACTIONS
from ppo import PPOAgent
from optimal import cbs
from test import rollout_with_trace

GRID_SIZE   = 1000
MIN_AGENTS  = 3
MAX_AGENTS  = 100
MAX_AGENTS_SHAPE = 75


def mean_nn_distance(points):
    """Mean Euclidean distance from each point to its nearest other point (cells)."""
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n < 2:
        return float("nan")
    diff = pts[:, None, :] - pts[None, :, :]
    d2 = (diff ** 2).sum(axis=2)
    np.fill_diagonal(d2, np.inf)
    nn = np.sqrt(d2.min(axis=1))
    return float(nn.mean())


def load_agent(checkpoint, device, policy_type):
    agent = PPOAgent(state_dim=STATE_DIM, action_dim=NUM_ACTIONS,
                     device=device, policy_type=policy_type)
    agent.load(checkpoint)
    agent.policy.eval()
    return agent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/best_encoder_last_3.pt",
                        help="Transformer policy checkpoint.")
    parser.add_argument("--mlp-checkpoint", default="checkpoints/best_mlp_last.pt",
                        help="Vanilla MLP policy checkpoint.")
    parser.add_argument("--episodes", type=int, default=100,
                        help="Total number of episodes to simulate.")
    parser.add_argument("--shape-frac", type=float, default=0.25,
                        help="Fraction of episodes that use shape-pair scenarios.")
    parser.add_argument("--out", default="results.csv",
                        help="Output CSV path.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--opt-time-limit", type=float, default=20.0,
                        help="CBS wall-clock seconds per scenario.")
    parser.add_argument("--opt-max-nodes", type=int, default=50000,
                        help="CBS CT node budget per scenario.")
    args = parser.parse_args()

    rng = np.random.RandomState(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(
            f"Checkpoint not found: {args.checkpoint}. Train first with `python train.py`."
        )
    if not os.path.exists(args.mlp_checkpoint):
        raise FileNotFoundError(f"MLP checkpoint not found: {args.mlp_checkpoint}.")

    ppo     = load_agent(args.checkpoint,     device, policy_type="transformer")
    ppo_mlp = load_agent(args.mlp_checkpoint, device, policy_type="mlp")
    print(f"Loaded transformer policy: {args.checkpoint}")
    print(f"Loaded MLP policy:         {args.mlp_checkpoint}")

    # Pre-decide which episodes are shape pairs so the exact count is fixed.
    n_shape = int(round(args.shape_frac * args.episodes))
    is_shape_flags = np.array([True] * n_shape + [False] * (args.episodes - n_shape))
    rng.shuffle(is_shape_flags)

    fieldnames = [
        "episode", "is_shape", "start_shape", "goal_shape", "n_agents",
        "sparseness_start", "sparseness_goal",
        "success_rate", "length", "collisions", "sim_wall_time_s",
        "optimal_length", "cbs_status", "optimal_wall_time_s",
        "mlp_length", "mlp_collisions",
    ]

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for ep in range(1, args.episodes + 1):
            is_shape = bool(is_shape_flags[ep - 1])
            # n_agents = int(rng.randint(MIN_AGENTS, MAX_AGENTS + 1))

            if is_shape:
                n_agents = int(rng.randint(MIN_AGENTS, MAX_AGENTS_SHAPE + 1))
                env = makeShapeEnv(GRID_SIZE, n_agents, rng=rng)
                start_name = env.start_shape
                goal_name = env.goal_shape
            else:
                n_agents = int(rng.randint(MIN_AGENTS, MAX_AGENTS + 1))
                env = GridEnv(grid_size=GRID_SIZE, num_agents=n_agents)
                start_name = ""
                goal_name = ""

            # Snapshot numpy state so both policies see the same env.reset()
            # (matters for GridEnv random placement; ShapeGridEnv reset is
            # deterministic, so the snapshot is a no-op there).
            np_state = np.random.get_state()

            t0 = time.perf_counter()
            rollout = rollout_with_trace(env, ppo)
            sim_time = time.perf_counter() - t0

            np.random.set_state(np_state)
            mlp_rollout = rollout_with_trace(env, ppo_mlp)

            sp_start = mean_nn_distance(rollout["starts"])
            sp_goal  = mean_nn_distance(rollout["goals"])

            cbs_starts = [(int(s[0]), int(s[1])) for s in rollout["starts"]]
            cbs_goals  = [(int(g[0]), int(g[1])) for g in rollout["goals"]]
            cbs_result = cbs(cbs_starts, cbs_goals, GRID_SIZE, env.max_steps,
                             args.opt_time_limit, args.opt_max_nodes)
            opt_len = cbs_result["makespan"] if cbs_result["status"] == "OPTIMAL" else ""
            opt_time = cbs_result["elapsed"]

            writer.writerow({
                "episode": ep,
                "is_shape": is_shape,
                "start_shape": start_name,
                "goal_shape": goal_name,
                "n_agents": rollout["n"],
                "sparseness_start": f"{sp_start:.4f}",
                "sparseness_goal":  f"{sp_goal:.4f}",
                "success_rate":     f"{rollout['successes'] / rollout['n']:.4f}",
                "length":           rollout["length"],
                "collisions":       rollout["collisions"],
                "sim_wall_time_s":  f"{sim_time:.4f}",
                "optimal_length":   opt_len,
                "cbs_status":       cbs_result["status"],
                "optimal_wall_time_s": f"{opt_time:.4f}",
                "mlp_length":       mlp_rollout["length"],
                "mlp_collisions":   mlp_rollout["collisions"],
            })
            f.flush()

            print(
                f"[{ep:3d}/{args.episodes}] "
                f"{'SHAPE' if is_shape else 'RAND '} "
                f"n={rollout['n']:3d} "
                f"start={start_name or '-':<16} goal={goal_name or '-':<16} "
                f"succ={rollout['successes']}/{rollout['n']} "
                f"len={rollout['length']} col={rollout['collisions']} "
                f"opt={opt_len if opt_len != '' else cbs_result['status']} "
                f"mlp_len={mlp_rollout['length']} mlp_col={mlp_rollout['collisions']} "
                f"sim={sim_time:.1f}s optT={opt_time:.1f}s"
            )

    print(f"\nWrote {args.episodes} rows to {args.out}")


if __name__ == "__main__":
    main()
