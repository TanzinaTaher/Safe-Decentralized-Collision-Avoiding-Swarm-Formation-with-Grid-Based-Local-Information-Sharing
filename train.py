

import os
import time
from collections import deque

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")  # save plots without needing a display
import matplotlib.pyplot as plt

from nodeObject import GridEnv, makeShapeEnv, STATE_DIM, NUM_ACTIONS
from ppo import PPOAgent

GRID_SIZE       = 1000
MIN_AGENTS      = 3
MAX_AGENTS      = 100

TOTAL_UPDATES   = 2000
EPISODES_PER_UPDATE = 4    # rollout this many episodes before each PPO update
SHAPE_EPISODES_PER_UPDATE = 1   # of EPISODES_PER_UPDATE, run >= this many on shape pairs

VAL_EVERY       = 25       # validate every N updates
VAL_EPISODES    = 100      # episodes per validation pass
VAL_SHAPE_FRACTION = 0.25  # fraction of validation episodes drawn from SHAPE_PAIRS
VAL_BASE_SEED   = 1000     # starting RNG seed for validation scenarios

SEED            = 42
CHECKPOINT_DIR  = "checkpoints"
PLOTS_DIR       = "plots"
LOG_EVERY       = 5

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def run_episode(env, ppo_agent, deterministic=False, store=True, rng=None):

    states = env.reset(rng=rng)
    n = len(env.agents)

    traj_s  = [[] for _ in range(n)]
    traj_a  = [[] for _ in range(n)]
    traj_lp = [[] for _ in range(n)]
    traj_v  = [[] for _ in range(n)]
    traj_r  = [[] for _ in range(n)]
    traj_d  = [[] for _ in range(n)]

    total_reward = 0.0
    total_collisions = 0
    length = 0

    while True:
        active_idx = [i for i, a in enumerate(env.agents) if not a.done]
        if not active_idx:
            break

        active_states = np.stack([states[i] for i in active_idx], axis=0)
        actions, log_probs, values = ppo_agent.select_action_batch(
            active_states, deterministic=deterministic
        )

        full_actions = np.zeros(n, dtype=np.int64)
        for k, idx in enumerate(active_idx):
            full_actions[idx] = actions[k]

        next_states, rewards, dones, info = env.step(full_actions)

        if store:
            for k, idx in enumerate(active_idx):
                traj_s[idx].append(active_states[k])
                traj_a[idx].append(int(actions[k]))
                traj_lp[idx].append(float(log_probs[k]))
                traj_v[idx].append(float(values[k]))
                traj_r[idx].append(float(rewards[idx]))
                traj_d[idx].append(float(dones[idx]))

        total_reward += float(rewards.sum())
        total_collisions += info["collisions_this_step"]
        states = next_states
        length += 1

        if env.all_done() or length >= env.max_steps:
            break

    if store:
        for i in range(n):
            ppo_agent.buffer.add_trajectory(
                traj_s[i], traj_a[i], traj_lp[i], traj_v[i], traj_r[i], traj_d[i]
            )

    successes = sum(1 for a in env.agents if a.at_goal())
    return {
        "reward": total_reward,
        "reward_per_agent": total_reward / n,
        "successes": successes,
        "success_rate": successes / n,
        "num_agents": n,
        "length": length,
        "collisions": total_collisions,
    }


def _smooth(xs, w=20):
    """Simple moving-average smoothing for noisy training curves."""
    xs = np.asarray(xs, dtype=np.float32)
    if xs.size < w:
        return xs
    return np.convolve(xs, np.ones(w, dtype=np.float32) / w, mode="valid")


def save_training_plots(metrics, save_path):
    """Render a 3x3 grid of training/validation diagnostics and save to disk."""
    fig, axes = plt.subplots(3, 3, figsize=(16, 12))
    upd = metrics["update_idx"]
    val_upd = metrics["val_idx"]

    def with_val(ax, title, train_key, val_key, ylabel):
        train_vals = metrics[train_key]
        if train_vals:
            ax.plot(upd, train_vals, color="C0", alpha=0.25, label="train (raw)")
            sm = _smooth(train_vals)
            if len(sm) > 0:
                ax.plot(upd[-len(sm):], sm, color="C0", linewidth=2, label="train (smoothed)")
        if metrics[val_key]:
            ax.plot(val_upd, metrics[val_key], "o-", color="C3",
                    markersize=5, linewidth=1.5, label="val")
        ax.set_title(title)
        ax.set_xlabel("update")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)

    def simple(ax, title, key, ylabel, color="C2"):
        vals = metrics[key]
        if vals:
            ax.plot(upd, vals, color=color, alpha=0.4)
            sm = _smooth(vals)
            if len(sm) > 0:
                ax.plot(upd[-len(sm):], sm, color=color, linewidth=2)
        ax.set_title(title)
        ax.set_xlabel("update")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)

    with_val(axes[0, 0], "Reward / agent",   "train_reward",     "val_reward",     "reward")
    with_val(axes[0, 1], "Success rate",     "train_success",    "val_success",    "rate")
    with_val(axes[0, 2], "Episode length",   "train_length",     "val_length",     "steps")
    with_val(axes[1, 0], "Collisions",       "train_collisions", "val_collisions", "count")
    simple(axes[1, 1], "Policy loss",                "policy_loss", "loss",    "C2")
    simple(axes[1, 2], "Value loss",                 "value_loss",  "loss",    "C2")
    simple(axes[2, 0], "Entropy",                    "entropy",     "H",       "C4")
    simple(axes[2, 1], "Approx KL (old||new)",       "approx_kl",   "KL",      "C5")
    simple(axes[2, 2], "Mean advantage (pre-norm)",  "mean_adv",    "adv",     "C6")

    fig.tight_layout()
    fig.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def main():
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    print(f"Device: {DEVICE}")
    print(f"State dim: {STATE_DIM}, Action dim: {NUM_ACTIONS}")
    print(f"Grid: {GRID_SIZE}x{GRID_SIZE}, agents: {MIN_AGENTS}-{MAX_AGENTS}")
    n_shape_val = max(1, int(round(VAL_EPISODES * VAL_SHAPE_FRACTION)))
    print(f"Validation: {VAL_EPISODES} episodes every {VAL_EVERY} updates "
          f"({n_shape_val} shape-pair, {VAL_EPISODES - n_shape_val} random; "
          f"initial val_seed={VAL_BASE_SEED}, +1 on each save)")

    ppo = PPOAgent(state_dim=STATE_DIM, action_dim=NUM_ACTIONS, device=DEVICE)

    best_val_reward = -float("inf")
    val_seed = VAL_BASE_SEED
    train_returns = deque(maxlen=100)

    metrics = {
        "update_idx":       [],
        "train_reward":     [],
        "train_success":    [],
        "train_length":     [],
        "train_collisions": [],
        "policy_loss":      [],
        "value_loss":       [],
        "entropy":          [],
        "approx_kl":        [],
        "mean_adv":         [],
        "val_idx":          [],
        "val_reward":       [],
        "val_success":      [],
        "val_length":       [],
        "val_collisions":   [],
    }

    t0 = time.time()
    plot_path = os.path.join(PLOTS_DIR, "training_metrics.png")

    for update in range(1, TOTAL_UPDATES + 1):
        # ----- collect rollout ----- #
        ep_returns, ep_success, ep_lengths, ep_collisions = [], [], [], []
        for ep in range(EPISODES_PER_UPDATE):
            n_agents = int(np.random.randint(MIN_AGENTS, MAX_AGENTS + 1))
            if ep < SHAPE_EPISODES_PER_UPDATE:
                env = makeShapeEnv(GRID_SIZE, n_agents)
            else:
                env = GridEnv(grid_size=GRID_SIZE, num_agents=n_agents)
            stats = run_episode(env, ppo, deterministic=False, store=True)
            ep_returns.append(stats["reward_per_agent"])
            ep_success.append(stats["success_rate"])
            ep_lengths.append(stats["length"])
            ep_collisions.append(stats["collisions"])
            train_returns.append(stats["reward_per_agent"])

        info = ppo.update()

        metrics["update_idx"].append(update)
        metrics["train_reward"].append(float(np.mean(ep_returns)))
        metrics["train_success"].append(float(np.mean(ep_success)))
        metrics["train_length"].append(float(np.mean(ep_lengths)))
        metrics["train_collisions"].append(float(np.mean(ep_collisions)))
        metrics["policy_loss"].append(float(info.get("policy_loss", 0.0)))
        metrics["value_loss"].append(float(info.get("value_loss", 0.0)))
        metrics["entropy"].append(float(info.get("entropy", 0.0)))
        metrics["approx_kl"].append(float(info.get("approx_kl", 0.0)))
        metrics["mean_adv"].append(float(info.get("mean_adv", 0.0)))

        if update % LOG_EVERY == 0:
            elapsed = time.time() - t0
            print(
                f"[upd {update:5d}] "
                f"R/agent={np.mean(ep_returns):8.4f}  "
                f"succ={np.mean(ep_success):.2f}  "
                f"len={np.mean(ep_lengths):6.0f}  "
                f"coll={np.mean(ep_collisions):5.1f}  "
                f"pi_loss={info.get('policy_loss', 0):+.4f}  "
                f"v_loss={info.get('value_loss', 0):.3f}  "
                f"H={info.get('entropy', 0):.3f}  "
                f"KL={info.get('approx_kl', 0):.4f}  "
                f"clip={info.get('clip_frac', 0):.2f}  "
                f"trans={info.get('transitions', 0):d}  "
                f"t={elapsed:.0f}s"
            )

        if update % VAL_EVERY == 0:
            save_training_plots(metrics, plot_path)

            val_rng = np.random.RandomState(val_seed)
            val_returns, val_success, val_lengths, val_collisions = [], [], [], []
            n_shape_val = max(1, int(round(VAL_EPISODES * VAL_SHAPE_FRACTION)))
            for ep in range(VAL_EPISODES):
                n_agents = int(val_rng.randint(MIN_AGENTS, MAX_AGENTS + 1))
                if ep < n_shape_val:
                    env = makeShapeEnv(GRID_SIZE, n_agents, rng=val_rng)
                else:
                    env = GridEnv(grid_size=GRID_SIZE, num_agents=n_agents)
                vstats = run_episode(env, ppo, deterministic=True, store=False, rng=val_rng)
                val_returns.append(vstats["reward_per_agent"])
                val_success.append(vstats["success_rate"])
                val_lengths.append(vstats["length"])
                val_collisions.append(vstats["collisions"])

            mean_val = float(np.mean(val_returns))
            mean_succ = float(np.mean(val_success))
            mean_len = float(np.mean(val_lengths))
            mean_coll = float(np.mean(val_collisions))

            metrics["val_idx"].append(update)
            metrics["val_reward"].append(mean_val)
            metrics["val_success"].append(mean_succ)
            metrics["val_length"].append(mean_len)
            metrics["val_collisions"].append(mean_coll)

            print(
                f"  --> [VAL upd {update}] val_seed={val_seed}  "
                f"mean R/agent={mean_val:.4f}  "
                f"succ={mean_succ:.2f}  "
                f"len={mean_len:.0f}  "
                f"coll={mean_coll:.1f}"
            )

            ppo.save(os.path.join(CHECKPOINT_DIR, "latest.pt"))
            if mean_val > best_val_reward:
                best_val_reward = mean_val
                ppo.save(os.path.join(CHECKPOINT_DIR, "best.pt"))
                print(f"  --> [SAVED best.pt] new best mean reward = {best_val_reward:.4f}  "
                      f"(val_seed advances {val_seed} -> {val_seed + 1})")

                val_seed += 1

    save_training_plots(metrics, plot_path)
    print(f"\nDone. Best validation mean reward: {best_val_reward:.4f}")
    print(f"Plots saved to: {plot_path}")


if __name__ == "__main__":
    main()
