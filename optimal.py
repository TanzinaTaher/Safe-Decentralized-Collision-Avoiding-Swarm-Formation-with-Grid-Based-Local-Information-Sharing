"""
optimal.py
----------
Centralized MAPF baseline. Computes the makespan-optimal episode length
(equivalent to test.py's `len`) for the same scenarios test.py generates,
giving the PPO policy a lower bound to compare against.

Algorithm:
  - High level: Conflict-Based Search (CBS), best-first by makespan.
  - Low level: per-agent A* over (x, y, t).

Conflict semantics mirror GridEnv exactly:
  - Swept-volume vertex conflict. Each agent's swept set at step t includes
    its start cell plus the v sub-step destinations (matches GridEnv.step).
    Two non-done agents conflict iff their swept sets share any cell.
  - Done agents disappear: agent i can no longer conflict with anyone after
    it reaches its goal at time arrival_i.
  - 40 actions per step (8 directions x 5 velocities), no waiting.
  - Bounded grid: out-of-bounds successors are not generated.

Makespan optimality: the CT priority is makespan; replanning under tighter
constraints can only hold or increase an agent's arrival time, so the heap
is monotone non-decreasing in makespan. The first popped node with no
conflicts gives the optimal makespan.

Usage:
    python optimal.py --episodes 3 --seed 0
    python optimal.py --episodes 5 --time-limit 120 --max-nodes 100000
"""

import argparse
import heapq
import itertools
import os
import time

import numpy as np

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from nodeObject import GridEnv, DIRECTIONS, NUM_DIRECTIONS, MAX_VELOCITY

GRID_SIZE  = 1000
MIN_AGENTS = 3
MAX_AGENTS = 100


# --------------------------------------------------------------------------- #
#  Geometry / heuristic
# --------------------------------------------------------------------------- #
def chebyshev(p, q):
    return max(abs(int(p[0]) - int(q[0])), abs(int(p[1]) - int(q[1])))


def heuristic(pos, goal):
    """Admissible: ceil(chebyshev / max_velocity). The agent covers at most
    max_velocity Chebyshev cells per timestep, so timesteps to goal >= this."""
    return (chebyshev(pos, goal) + MAX_VELOCITY - 1) // MAX_VELOCITY


def reconstruct_swept(prev, cur):
    """Cells the agent traversed during the transition prev -> cur. Includes
    the start cell, the v sub-step destinations, and the endpoint -- the
    same cells GridEnv.step records for collision detection."""
    px, py = prev
    cx, cy = cur
    if px == cx and py == cy:
        return {(px, py)}
    sx = (cx > px) - (cx < px)   # sign in {-1, 0, +1}
    sy = (cy > py) - (cy < py)
    v = max(abs(cx - px), abs(cy - py))
    cells = {(px, py)}
    for k in range(1, v + 1):
        cells.add((px + sx * k, py + sy * k))
    return cells


# --------------------------------------------------------------------------- #
#  Low-level: A* in (x, y, t) for one agent
# --------------------------------------------------------------------------- #
def low_level_astar(start, goal, constraints, grid_size, max_time):
    """Find the minimum-arrival path for one agent under constraints.

    constraints: dict t -> set of forbidden cells. The transition arriving
    at time t must produce a swept set disjoint from constraints[t].
    Returns: list of (x, y) for t=0..arrival, or None if no plan exists
    within max_time timesteps.
    """
    sx, sy = int(start[0]), int(start[1])
    gx, gy = int(goal[0]), int(goal[1])

    if (sx, sy) == (gx, gy):
        return [(sx, sy)]

    counter = itertools.count()
    start_state = (sx, sy, 0)
    open_heap = [(heuristic((sx, sy), (gx, gy)), next(counter), 0, sx, sy, 0)]
    closed = {start_state: 0}
    parents = {start_state: None}

    while open_heap:
        _, _, g, x, y, t = heapq.heappop(open_heap)

        if (x, y) == (gx, gy):
            path = []
            cur = (x, y, t)
            while cur is not None:
                path.append((cur[0], cur[1]))
                cur = parents[cur]
            return list(reversed(path))

        if g > closed[(x, y, t)]:
            continue   # stale heap entry

        if t >= max_time:
            continue

        nt = t + 1
        forbidden = constraints.get(nt)

        # Every action's swept set includes the current cell. If it's
        # forbidden at time nt, no expansion from this state succeeds.
        if forbidden and (x, y) in forbidden:
            continue

        for d_idx in range(NUM_DIRECTIONS):
            dx = int(DIRECTIONS[d_idx][0])
            dy = int(DIRECTIONS[d_idx][1])
            for v in range(1, MAX_VELOCITY + 1):
                nx = x + dx * v
                ny = y + dy * v
                if nx < 0 or nx >= grid_size or ny < 0 or ny >= grid_size:
                    continue
                if forbidden:
                    violated = False
                    for k in range(1, v + 1):
                        cx = x + dx * k
                        cy = y + dy * k
                        if (cx, cy) in forbidden:
                            violated = True
                            break
                    if violated:
                        continue

                ng = g + 1
                ns = (nx, ny, nt)
                if ns in closed and closed[ns] <= ng:
                    continue
                closed[ns] = ng
                parents[ns] = (x, y, t)
                heapq.heappush(
                    open_heap,
                    (ng + heuristic((nx, ny), (gx, gy)), next(counter), ng, nx, ny, nt),
                )

    return None


# --------------------------------------------------------------------------- #
#  Conflict detection across all agents' paths
# --------------------------------------------------------------------------- #
def find_first_conflict(paths):
    """Return (i, j, cell, t) for the earliest swept-volume conflict, or None.
    Only considers timesteps where both agents are still active (t <= arrival)."""
    n = len(paths)
    if n == 0:
        return None
    max_t = max(len(p) - 1 for p in paths)
    for t in range(1, max_t + 1):
        active = []
        swept = []
        for i in range(n):
            if t > len(paths[i]) - 1:
                continue       # agent i has reached goal; no longer in play
            active.append(i)
            swept.append(reconstruct_swept(paths[i][t - 1], paths[i][t]))
        # Quick scan: for each cell, record first agent that covers it; on a
        # second hit we have a conflict and can compute the full overlap.
        cell_to_idx = {}
        for ai_idx, s in enumerate(swept):
            for c in s:
                if c in cell_to_idx:
                    aj_idx = cell_to_idx[c]
                    overlap = s & swept[aj_idx]
                    i = active[ai_idx]
                    j = active[aj_idx]
                    return (min(i, j), max(i, j), min(overlap), t)
                cell_to_idx[c] = ai_idx
    return None


# --------------------------------------------------------------------------- #
#  CBS high level
# --------------------------------------------------------------------------- #
def cbs(starts, goals, grid_size, max_time, time_limit, max_nodes):
    """Makespan-optimal CBS. Returns a result dict with status and stats."""
    n = len(starts)

    initial_constraints = [{} for _ in range(n)]
    initial_paths = []
    for i in range(n):
        path = low_level_astar(starts[i], goals[i], initial_constraints[i],
                               grid_size, max_time)
        if path is None:
            return {"status": "INFEASIBLE", "elapsed": 0.0, "nodes": 0,
                    "agent_no_path": i}
        initial_paths.append(path)

    initial_makespan = max(len(p) - 1 for p in initial_paths)
    counter = itertools.count()
    open_heap = [(initial_makespan, next(counter), initial_paths, initial_constraints)]

    nodes = 0
    t0 = time.time()

    if n > 50:
        return {"status": "TIMEOUT", "elapsed": 0, "nodes": 0}

    while open_heap:
        elapsed = time.time() - t0
        if elapsed > time_limit:
            return {"status": "TIMEOUT", "elapsed": elapsed, "nodes": nodes}
        if nodes >= max_nodes:
            return {"status": "NODE_LIMIT", "elapsed": elapsed, "nodes": nodes}

        makespan, _, paths, constraints = heapq.heappop(open_heap)
        nodes += 1

        conflict = find_first_conflict(paths)
        if conflict is None:
            return {"status": "OPTIMAL", "makespan": makespan, "paths": paths,
                    "elapsed": elapsed, "nodes": nodes}

        i, j, cell, t = conflict
        for who in (i, j):
            new_who_c = {tk: vk.copy() for tk, vk in constraints[who].items()}
            new_who_c.setdefault(t, set()).add(cell)

            new_path = low_level_astar(starts[who], goals[who], new_who_c,
                                       grid_size, max_time)
            if new_path is None:
                continue   # this branch infeasible

            new_constraints = list(constraints)
            new_constraints[who] = new_who_c
            new_paths = list(paths)
            new_paths[who] = new_path
            new_makespan = max(len(p) - 1 for p in new_paths)

            heapq.heappush(open_heap,
                           (new_makespan, next(counter), new_paths, new_constraints))

    return {"status": "EXHAUSTED", "elapsed": time.time() - t0, "nodes": nodes}


# --------------------------------------------------------------------------- #
#  Visualization
# --------------------------------------------------------------------------- #
def animate_optimal(paths, starts, goals, grid_size, makespan,
                    episode_idx=1, save_path=None, interval_ms=30):
    """Animate a CBS solution. paths[i] is agent i's positions for t=0..arrival;
    after arrival the agent is shown parked at its goal cell. No collision
    markers -- a CBS solution is conflict-free by construction."""
    n = len(paths)

    # Pad each path to length makespan+1 by holding at the goal post-arrival
    full_traj = []
    for i in range(n):
        path = list(paths[i])
        last = path[-1]
        while len(path) < makespan + 1:
            path.append(last)
        full_traj.append(path)

    max_len = makespan + 1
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
    ax.set_title(f"Episode {episode_idx} (CBS optimal) — {n} agents — makespan {makespan}")
    ax.grid(True, alpha=0.2)

    cmap = plt.get_cmap("tab10" if n <= 10 else "tab20")
    colors = [cmap(i % cmap.N) for i in range(n)]

    for i in range(n):
        ax.plot(starts[i][0], starts[i][1], marker="s", markersize=8,
                color=colors[i], markeredgecolor="black", linestyle="None")
        ax.plot(goals[i][0], goals[i][1], marker="*", markersize=16,
                color=colors[i], markeredgecolor="black", linestyle="None")

    lines, points = [], []
    for i in range(n):
        ln, = ax.plot([], [], color=colors[i], alpha=0.5, linewidth=1.2)
        pt, = ax.plot([], [], marker="o", markersize=10, color=colors[i],
                      markeredgecolor="black", linestyle="None")
        lines.append(ln)
        points.append(pt)

    info_text = ax.text(0.02, 0.98, "", transform=ax.transAxes,
                        verticalalignment="top",
                        bbox=dict(boxstyle="round", facecolor="white", alpha=0.7))

    def init():
        for ln in lines:
            ln.set_data([], [])
        for pt in points:
            pt.set_data([], [])
        info_text.set_text("")
        return lines + points + [info_text]

    def animate(idx):
        t = frame_idx[idx]
        for i in range(n):
            traj = full_traj[i][:t + 1]
            xs = [p[0] for p in traj]
            ys = [p[1] for p in traj]
            lines[i].set_data(xs, ys)
            points[i].set_data([xs[-1]], [ys[-1]])
        info_text.set_text(f"step {t}/{max_len - 1}")
        return lines + points + [info_text]

    anim = FuncAnimation(fig, animate, init_func=init,
                         frames=len(frame_idx), interval=interval_ms,
                         blit=True, repeat=False)

    if save_path:
        ext = os.path.splitext(save_path)[1].lower()
        try:
            if ext in (".mp4", ".mov"):
                anim.save(save_path, writer="ffmpeg", fps=int(1000 / interval_ms))
            elif ext == ".gif":
                anim.save(save_path, writer="pillow", fps=int(1000 / interval_ms))
            else:
                anim.save(save_path, fps=int(1000 / interval_ms))
            print(f"Saved animation -> {save_path}")
        except Exception as e:
            print(f"Could not save animation ({e}). Showing live instead.")

    plt.show()
    return anim


# --------------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--time-limit", type=float, default=60.0,
                        help="Wall-clock seconds per scenario")
    parser.add_argument("--max-nodes", type=int, default=50000,
                        help="Maximum CT nodes expanded per scenario")
    parser.add_argument("--no-viz", action="store_true",
                        help="Skip the matplotlib animation")
    parser.add_argument("--save", default=None,
                        help="Save the first solved episode's animation here (.mp4 or .gif)")
    args = parser.parse_args()

    np.random.seed(args.seed)

    print(f"Grid: {GRID_SIZE}x{GRID_SIZE}, agents: {MIN_AGENTS}-{MAX_AGENTS}")
    print(f"Per scenario: time_limit={args.time_limit}s, max_nodes={args.max_nodes}")
    print()

    optimal_lens = []
    incomplete = 0
    saved = False
    for ep in range(1, args.episodes + 1):
        n_agents = int(np.random.randint(MIN_AGENTS, MAX_AGENTS + 1))
        env = GridEnv(grid_size=GRID_SIZE, num_agents=n_agents)
        env.reset()
        starts = [(int(a.position[0]), int(a.position[1])) for a in env.agents]
        goals  = [(int(a.goal[0]),     int(a.goal[1]))     for a in env.agents]
        max_time = env.max_steps

        result = cbs(starts, goals, GRID_SIZE, max_time,
                     args.time_limit, args.max_nodes)
        status  = result["status"]
        nodes   = result["nodes"]
        elapsed = result["elapsed"]

        if status == "OPTIMAL":
            ms = result["makespan"]
            print(f"Episode {ep}: {n_agents} agents, optimal len = {ms}, "
                  f"CT nodes = {nodes}, time = {elapsed:.2f}s")
            optimal_lens.append(ms)
            if not args.no_viz:
                save_path = args.save if (args.save and not saved) else None
                animate_optimal(result["paths"], starts, goals, GRID_SIZE,
                                ms, episode_idx=ep, save_path=save_path)
                if save_path:
                    saved = True
        else:
            print(f"Episode {ep}: {n_agents} agents, INCOMPLETE ({status}), "
                  f"CT nodes = {nodes}, time = {elapsed:.2f}s")
            incomplete += 1

    print()
    print(f"Solved {len(optimal_lens)}/{args.episodes} scenarios")
    if optimal_lens:
        print(f"Mean optimal len: {np.mean(optimal_lens):.1f}")
    if incomplete:
        print(f"Incomplete: {incomplete} (try a larger --time-limit / --max-nodes)")


if __name__ == "__main__":
    main()
