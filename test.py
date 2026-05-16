"""
test.py
-------
Load a trained checkpoint and watch the policy run.

Runs N test episodes with random scenarios on the same 1000x1000 grid and
animates each one with matplotlib. Squares = starts, stars = goals, circles =
current positions, faded lines = trails.

Usage:
    python test.py
    python test.py --checkpoint checkpoints/best.pt --episodes 3 --save out.mp4
"""

import argparse
import os
import numpy as np
import torch

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, writers as _anim_writers

from nodeObject import GridEnv, STATE_DIM, NUM_ACTIONS
from ppo import PPOAgent
from optimal import cbs

GRID_SIZE   = 1000
MIN_AGENTS  = 3
MAX_AGENTS  = 100


def rollout_with_trace(env, ppo_agent):
    """Run one deterministic episode, recording every agent's position each step."""
    states = env.reset()
    n = len(env.agents)

    # trajectories[i] is a list of (x, y) positions for agent i, including t=0
    trajectories = [[env.agents[i].position.copy()] for i in range(n)]
    goals  = [env.agents[i].goal.copy() for i in range(n)]
    starts = [env.agents[i].position.copy() for i in range(n)]

    # Per-step collision events: list of (frame_idx, x, y), one entry per
    # colliding pair, placed at the actual overlap cell reported by the env.
    # Frame indexing matches `trajectories` (t=0 is the initial frame; first
    # step lands at t=1). Count of marks equals total_collisions exactly.
    collision_marks = []
    total_collisions = 0

    length = 0
    while length < env.max_steps and not env.all_done():
        active_idx = [i for i, a in enumerate(env.agents) if not a.done]
        if not active_idx:
            break
        active_states = np.stack([states[i] for i in active_idx], axis=0)
        actions, _, _ = ppo_agent.select_action_batch(active_states, deterministic=True)
        full_actions = np.zeros(n, dtype=np.int64)
        for k, idx in enumerate(active_idx):
            full_actions[idx] = actions[k]
        next_states, _, _, info = env.step(full_actions)
        states = next_states
        length += 1
        total_collisions += info["collisions_this_step"]
        for i in range(n):
            trajectories[i].append(env.agents[i].position.copy())
        for cx, cy in info["collision_cells"]:
            collision_marks.append((length, int(cx), int(cy)))

    successes = sum(1 for a in env.agents if a.at_goal())
    return {
        "trajectories": trajectories,
        "starts": starts,
        "goals": goals,
        "n": n,
        "length": length,
        "successes": successes,
        "collisions": total_collisions,
        "collision_marks": collision_marks,
    }


def animate_rollout(rollout, grid_size, episode_idx=1, save_path=None,
                    interval_ms=50, stride=1, save_fps=20):
    """Animate one rollout with matplotlib."""
    n = rollout["n"]
    trajectories = rollout["trajectories"]
    goals = rollout["goals"]
    starts = rollout["starts"]
    collision_marks = rollout.get("collision_marks", [])
    total_collisions = rollout.get("collisions", 0)

    # Subsample frames for very long episodes so the animation is watchable
    max_len = max(len(t) for t in trajectories)
    if stride < 1:
        stride = max(1, max_len // 600)
    frame_idx = list(range(0, max_len, stride))
    if frame_idx[-1] != max_len - 1:
        frame_idx.append(max_len - 1)

    fig, ax = plt.subplots(figsize=(9, 9))
    ax.set_xlim(-5, grid_size + 5)
    ax.set_ylim(-5, grid_size + 5)
    ax.set_aspect("equal")
    ax.set_xlabel("x (cells)")
    ax.set_ylabel("y (cells)")
    ax.set_title(
        f"Episode {episode_idx} — {n} agents — "
        f"{rollout['successes']}/{n} reached goal — "
        f"len {rollout['length']} — collisions {total_collisions}"
    )
    ax.grid(True, alpha=0.2)

    cmap = plt.get_cmap("tab10" if n <= 10 else "tab20")
    colors = [cmap(i % cmap.N) for i in range(n)]

    # Static markers: starts (squares) and goals (stars)
    for i in range(n):
        ax.plot(starts[i][0], starts[i][1], marker="s", markersize=8,
                color=colors[i], markeredgecolor="black", linestyle="None")
        ax.plot(goals[i][0], goals[i][1], marker="*", markersize=16,
                color=colors[i], markeredgecolor="black", linestyle="None")

    # Dynamic artists: trail line + current position dot per agent
    lines, points = [], []
    for i in range(n):
        ln, = ax.plot([], [], color=colors[i], alpha=0.5, linewidth=1.2)
        pt, = ax.plot([], [], marker="o", markersize=10, color=colors[i],
                      markeredgecolor="black", linestyle="None")
        lines.append(ln)
        points.append(pt)

    # Collision X markers: persistent, accumulate as the episode plays
    collision_artist, = ax.plot([], [], marker="x", markersize=9, color="red",
                                markeredgewidth=2, alpha=0.7, linestyle="None")

    info_text = ax.text(0.02, 0.98, "", transform=ax.transAxes,
                        verticalalignment="top",
                        bbox=dict(boxstyle="round", facecolor="white", alpha=0.7))

    def init():
        for ln in lines:
            ln.set_data([], [])
        for pt in points:
            pt.set_data([], [])
        collision_artist.set_data([], [])
        info_text.set_text("")
        return lines + points + [collision_artist, info_text]

    def animate(idx):
        t = frame_idx[idx]
        for i in range(n):
            traj = trajectories[i][:t + 1]
            xs = [p[0] for p in traj]
            ys = [p[1] for p in traj]
            lines[i].set_data(xs, ys)
            points[i].set_data([xs[-1]], [ys[-1]])
        # Show every collision that has occurred up to and including frame t
        cx = [m[1] for m in collision_marks if m[0] <= t]
        cy = [m[2] for m in collision_marks if m[0] <= t]
        collision_artist.set_data(cx, cy)
        info_text.set_text(f"step {t}/{max_len - 1}   collisions {len(cx)}")
        return lines + points + [collision_artist, info_text]

    anim = FuncAnimation(
        fig, animate, init_func=init,
        frames=len(frame_idx), interval=interval_ms, blit=True, repeat=False,
    )

    if save_path:
        ext = os.path.splitext(save_path)[1].lower()
        # Fall back to .gif if the user asked for mp4/mov but ffmpeg isn't installed
        if ext in (".mp4", ".mov") and not _anim_writers.is_available("ffmpeg"):
            print("ffmpeg not found — falling back to .gif "
                  "(install ffmpeg with `brew install ffmpeg` for mp4)")
            save_path = os.path.splitext(save_path)[0] + "_new.gif"
            ext = ".gif"
        save_dir = os.path.dirname(save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        try:
            if ext in (".mp4", ".mov"):
                anim.save(save_path, writer="ffmpeg", fps=save_fps)
            elif ext == ".gif":
                anim.save(save_path, writer="pillow", fps=save_fps)
            else:
                anim.save(save_path, fps=save_fps)
            print(f"Saved animation -> {save_path} ({save_fps} fps)")
        except Exception as e:
            print(f"Could not save animation ({e}). Showing live instead.")

    plt.show()
    return anim


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/best_encoder_last_3.pt",
                        help="Path to trained policy checkpoint")
    parser.add_argument("--episodes", type=int, default=3,
                        help="Number of test episodes to run")
    parser.add_argument("--save-dir", default="animations",
                        help="Directory to save per-episode animations (.mp4). "
                             "Set to empty string to disable saving.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stride", type=int, default=0,
                        help="Frame stride for animation (0 = auto)")
    parser.add_argument("--skip-optimal", action="store_true",
                        help="Skip CBS optimal-len computation per scenario")
    parser.add_argument("--opt-time-limit", type=float, default=60.0,
                        help="CBS wall-clock seconds per scenario")
    parser.add_argument("--opt-max-nodes", type=int, default=50000,
                        help="CBS CT node budget per scenario")
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ppo = PPOAgent(state_dim=STATE_DIM, action_dim=NUM_ACTIONS, device=device)

    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(
            f"Checkpoint not found: {args.checkpoint}. Train first with `python train.py`."
        )
    ppo.load(args.checkpoint)
    ppo.policy.eval()
    print(f"Loaded {args.checkpoint}")

    for ep in range(1, args.episodes + 1):
        n_agents = int(np.random.randint(MIN_AGENTS, MAX_AGENTS + 1))
        env = GridEnv(grid_size=GRID_SIZE, num_agents=n_agents)
        rollout = rollout_with_trace(env, ppo)

        if args.skip_optimal:
            optimal_str = "skipped"
        else:
            starts = [(int(s[0]), int(s[1])) for s in rollout["starts"]]
            goals  = [(int(g[0]), int(g[1])) for g in rollout["goals"]]
            cbs_result = cbs(starts, goals, GRID_SIZE, env.max_steps,
                             args.opt_time_limit, args.opt_max_nodes)
            if cbs_result["status"] == "OPTIMAL":
                optimal_str = (
                    f"{cbs_result['makespan']} "
                    f"(CBS nodes={cbs_result['nodes']}, "
                    f"time={cbs_result['elapsed']:.2f}s)"
                )
            else:
                optimal_str = (
                    f"N/A ({cbs_result['status']}, "
                    f"nodes={cbs_result['nodes']}, "
                    f"time={cbs_result['elapsed']:.2f}s)"
                )

        print(
            f"Episode {ep}: {rollout['n']} agents, "
            f"len {rollout['length']}, "
            f"optimal len {optimal_str}, "
            f"{rollout['successes']}/{rollout['n']} reached goal, "
            f"collisions {rollout['collisions']}"
        )
        save = (os.path.join(args.save_dir, f"test_episode_{ep:02d}.mp4")
                if args.save_dir else None)
        animate_rollout(rollout, GRID_SIZE, episode_idx=ep,
                        save_path=save, stride=args.stride)


if __name__ == "__main__":
    main()
