"""
shapeSimulation.py
------------------
Run the trained policy on shape-based scenarios. Agent starts and goals are
drawn from named shapes defined in shapes.py instead of being placed at random.

Default scenario: 50 agents starting on `innerCircle`, with goals on
`outerCircle`. Inner-circle coordinates are randomly assigned to agents'
starting positions and outer-circle coordinates are independently randomly
assigned to their goals.

Usage:
    python shapeSimulation.py
    python shapeSimulation.py --start-shape innerCircle --goal-shape outerCircle --n 50
    python shapeSimulation.py --save shape_run.mp4
"""

import argparse
import os
import numpy as np
import torch

from nodeObject import ShapeGridEnv, STATE_DIM, NUM_ACTIONS
from ppo import PPOAgent
from test import rollout_with_trace, animate_rollout
import shapes

GRID_SIZE = 1000


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/best_encoder_last_3.pt",
                        help="Path to trained policy checkpoint.")
    parser.add_argument("--n", type=int, default=50,
                        help="Number of agents and points to sample on each shape.")
    parser.add_argument("--start-shape", default="outerCircle",
                        help="Function name in shapes.py for starting positions.")
    parser.add_argument("--goal-shape", default="innerCircle",
                        help="Function name in shapes.py for goal positions.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save", default=None,
                        help="Path to save the animation (.mp4 or .gif). "
                             "Defaults to animations/shape_<start>_to_<goal>.mp4.")
    parser.add_argument("--stride", type=int, default=0,
                        help="Frame stride for animation (0 = auto).")
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    start_fn = getattr(shapes, args.start_shape)
    goal_fn = getattr(shapes, args.goal_shape)
    starts = start_fn(args.n).copy()
    goals = goal_fn(args.n).copy()
    np.random.shuffle(starts)
    np.random.shuffle(goals)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ppo = PPOAgent(state_dim=STATE_DIM, action_dim=NUM_ACTIONS, device=device)
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(
            f"Checkpoint not found: {args.checkpoint}. Train first with `python train.py`."
        )
    ppo.load(args.checkpoint)
    ppo.policy.eval()
    print(f"Loaded {args.checkpoint}")

    env = ShapeGridEnv(grid_size=GRID_SIZE, starts=starts, goals=goals)
    rollout = rollout_with_trace(env, ppo)
    print(
        f"Shape sim: {args.start_shape} -> {args.goal_shape}, "
        f"{rollout['n']} agents, len {rollout['length']}, "
        f"{rollout['successes']}/{rollout['n']} reached goal, "
        f"collisions {rollout['collisions']}"
    )

    save_path = args.save or os.path.join(
        "animations", f"shape_{args.start_shape}_to_{args.goal_shape}.mp4"
    )
    animate_rollout(rollout, GRID_SIZE, episode_idx=1,
                    save_path=save_path, stride=args.stride)


if __name__ == "__main__":
    main()
