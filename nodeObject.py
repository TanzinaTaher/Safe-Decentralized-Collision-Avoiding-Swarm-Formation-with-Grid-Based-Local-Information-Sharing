import numpy as np

H = 1                  # agent footprint h x h (slides: 1)
R_C = 5                # communication coverage radius -> COVERAGE_SIDE = 11
NUM_DIRECTIONS = 8     # 8 movement directions: N, NE, E, SE, S, SW, W, NW
MAX_VELOCITY = 5       # max steps per time unit (v in {1, ..., MAX_VELOCITY})
NUM_VELOCITIES = MAX_VELOCITY                          # 5
NUM_ACTIONS = NUM_DIRECTIONS * NUM_VELOCITIES          # 40 = 8 dirs × 5 speeds

DIRECTIONS = np.array([
    [ 0,  1],   # 0 N
    [ 1,  1],   # 1 NE
    [ 1,  0],   # 2 E
    [ 1, -1],   # 3 SE
    [ 0, -1],   # 4 S
    [-1, -1],   # 5 SW
    [-1,  0],   # 6 W
    [-1,  1],   # 7 NW
], dtype=np.int32)


def decode_action(action):
    a = int(action)
    direction = a // NUM_VELOCITIES
    velocity = (a % NUM_VELOCITIES) + 1
    return direction, velocity


COVERAGE_SIDE = H + 2 * R_C                    # 11 with H=1, R_C=5
NUM_COVERAGE_CELLS = COVERAGE_SIDE ** 2        # 121, no footprint masking
OBS_DIM = NUM_COVERAGE_CELLS * NUM_DIRECTIONS  # 968 with defaults

GOAL_FEATURES = 3
STATE_DIM = OBS_DIM + GOAL_FEATURES

DIST_TANH_SCALE = 100.0

R_GOAL = 20.0           
R_COLLISION = -100.0    
R_PROGRESS = 0.5        
R_TIME = -1.0           

class Agent:
    __slots__ = ("id", "position", "goal", "last_direction", "last_velocity",
                 "done", "collided")

    def __init__(self, agent_id, start, goal):
        self.id = int(agent_id)
        self.position = np.array(start, dtype=np.int32)
        self.goal = np.array(goal, dtype=np.int32)
        self.last_direction = None   # int in [0, 7] or None on step 0
        self.last_velocity = 0       # int in [0, MAX_VELOCITY]; 0 means unmoved
        self.done = False            # has reached its goal
        self.collided = False        # collided this step (debug/metrics only)

    def euclidean_to_goal(self):
        diff = self.position.astype(np.float32) - self.goal.astype(np.float32)
        return float(np.sqrt(diff[0] * diff[0] + diff[1] * diff[1]))

    def at_goal(self):
        return bool(np.array_equal(self.position, self.goal))


def build_state(agent, all_agents, grid_size):
    side = COVERAGE_SIDE
    half = side // 2  # 5 for side=11; agent occupies obs[5, 5]
    obs = np.zeros((side, side, NUM_DIRECTIONS), dtype=np.float32)

    ax, ay = int(agent.position[0]), int(agent.position[1])
    for other in all_agents:
        if other.id == agent.id:
            continue
        dx = int(other.position[0]) - ax  # x-offset
        dy = int(other.position[1]) - ay  # y-offset
        row = dy + half
        col = dx + half
        if row < 0 or row >= side or col < 0 or col >= side:
            continue
        if other.last_direction is None or other.last_velocity == 0:
            continue  # stationary / unmoved -> zeros (per proposal encoding)
        obs[row, col, other.last_direction] = float(other.last_velocity)

    obs_flat = obs.reshape(side * side * NUM_DIRECTIONS)

    goal_dx = float(agent.goal[0] - agent.position[0])
    goal_dy = float(agent.goal[1] - agent.position[1])
    goal_dist = float(np.sqrt(goal_dx * goal_dx + goal_dy * goal_dy))
    inv = 1.0 / (goal_dist + 1e-8)  # guards the agent-on-goal case
    goal_ux = goal_dx * inv
    goal_uy = goal_dy * inv
    goal_dist_feat = float(np.tanh(goal_dist / DIST_TANH_SCALE))

    state = np.empty(STATE_DIM, dtype=np.float32)
    state[:OBS_DIM] = obs_flat
    state[OBS_DIM]     = goal_ux
    state[OBS_DIM + 1] = goal_uy
    state[OBS_DIM + 2] = goal_dist_feat
    return state


class GridEnv:
    def __init__(self, grid_size, num_agents, max_steps_factor=4, min_max_steps=200):
        self.grid_size = int(grid_size)
        self.num_agents = int(num_agents)
        self.max_steps_factor = int(max_steps_factor)
        self.min_max_steps = int(min_max_steps)
        self.agents = []
        self.steps = 0
        self.max_steps = 0

    def reset(self, rng=None):
        if rng is None:
            rng = np.random
        self.agents = []
        used_starts = set()
        used_goals = set()
        attempts = 0
        max_attempts = 1000
        while len(self.agents) < self.num_agents and attempts < max_attempts:
            attempts += 1
            sx = int(rng.randint(0, self.grid_size))
            sy = int(rng.randint(0, self.grid_size))
            gx = int(rng.randint(0, self.grid_size))
            gy = int(rng.randint(0, self.grid_size))
            if (sx, sy) == (gx, gy):
                continue
            if (sx, sy) in used_starts or (gx, gy) in used_goals:
                continue
            used_starts.add((sx, sy))
            used_goals.add((gx, gy))
            self.agents.append(Agent(len(self.agents), (sx, sy), (gx, gy)))
        if len(self.agents) < self.num_agents:
            raise RuntimeError("Could not place all agents — grid too small or too crowded.")

        max_dist = max(a.euclidean_to_goal() for a in self.agents)
        self.max_steps = max(self.min_max_steps,
                             int(self.max_steps_factor * max_dist))
        self.steps = 0
        return [build_state(a, self.agents, self.grid_size) for a in self.agents]

    def step(self, actions):
        prev_dist = [a.euclidean_to_goal() for a in self.agents]

        swept = [None] * len(self.agents)
        for i, a in enumerate(self.agents):
            if a.done:
                continue
            direction, velocity = decode_action(actions[i])
            dvec = DIRECTIONS[direction]
            cells = {(int(a.position[0]), int(a.position[1]))}
            nx, ny = int(a.position[0]), int(a.position[1])
            for k in range(1, velocity + 1):
                nx = int(np.clip(a.position[0] + dvec[0] * k, 0, self.grid_size - 1))
                ny = int(np.clip(a.position[1] + dvec[1] * k, 0, self.grid_size - 1))
                cells.add((nx, ny))
            swept[i] = cells
            a.position = np.array([nx, ny], dtype=np.int32)
            a.last_direction = direction
            a.last_velocity = velocity
            a.collided = False

        rewards = np.zeros(len(self.agents), dtype=np.float32)
        dones = np.zeros(len(self.agents), dtype=bool)

        n = len(self.agents)
        collided_pairs = 0
        collision_cells = []

        per_pair_collision = R_COLLISION / float(n)
        for i in range(n):
            if self.agents[i].done:
                dones[i] = True
                continue
            for j in range(i + 1, n):
                if self.agents[j].done:
                    continue
                overlap = swept[i] & swept[j]
                if overlap:
                    collision_cells.append(min(overlap))
                    rewards[i] += per_pair_collision
                    rewards[j] += per_pair_collision
                    self.agents[i].collided = True
                    self.agents[j].collided = True
                    collided_pairs += 1

        for i, a in enumerate(self.agents):
            if a.done:
                continue
            if a.at_goal():
                rewards[i] += R_GOAL
                a.done = True
                dones[i] = True
            else:
                new_dist = a.euclidean_to_goal()
                rewards[i] += R_PROGRESS * (prev_dist[i] - new_dist)
                rewards[i] += R_TIME

        self.steps += 1

        timeout = self.steps >= self.max_steps
        all_at_goal = self.all_done()
        if timeout or all_at_goal:
            for i in range(n):
                dones[i] = True

        next_states = [build_state(a, self.agents, self.grid_size) for a in self.agents]
        info = {
            "collisions_this_step": collided_pairs,
            "collision_cells": collision_cells,
            "timeout": timeout,
            "all_at_goal": all_at_goal,
        }
        return next_states, rewards, dones, info

    def all_done(self):
        return all(a.done for a in self.agents)


SHAPE_PAIRS = [
    ("innerCircle",     "outerCircle"),
    ("outerCircle",     "innerCircle"),
    ("square",          "outerCircle"),
    ("triangle",        "outerCircle"),
    ("cross",           "outerCircle"),
    ("star5",           "outerCircle"),
    ("star6",           "innerCircle"),
    ("gaussianBlob",    "outerCircle"),
    ("randomBox",       "innerCircle"),
    ("grid",            "outerCircle"),
    ("spiral",          "outerCircle"),
    ("concentricRings", "outerCircle"),
    ("arc",             "innerCircle"),
]

_RNG_AWARE_SHAPES = {"gaussianBlob", "randomBox"}


class ShapeGridEnv(GridEnv):
    def __init__(self, grid_size, starts, goals,
                 start_shape="", goal_shape="", **kwargs):
        super().__init__(grid_size=grid_size, num_agents=len(starts), **kwargs)
        self._starts = np.asarray(starts, dtype=np.int32)
        self._goals  = np.asarray(goals,  dtype=np.int32)
        self.start_shape = start_shape
        self.goal_shape = goal_shape

    def reset(self, rng=None):
        n = len(self._starts)
        self.agents = [
            Agent(i,
                  (int(self._starts[i, 0]), int(self._starts[i, 1])),
                  (int(self._goals[i, 0]),  int(self._goals[i, 1])))
            for i in range(n)
        ]
        max_dist = max(a.euclidean_to_goal() for a in self.agents)
        self.max_steps = max(self.min_max_steps,
                             int(self.max_steps_factor * max_dist))
        self.steps = 0
        return [build_state(a, self.agents, self.grid_size) for a in self.agents]


def makeShapeEnv(grid_size, n_agents, rng=None):

    import shapes as _shapes

    rng_obj = rng if rng is not None else np.random
    start_name, goal_name = SHAPE_PAIRS[rng_obj.randint(len(SHAPE_PAIRS))]

    def _call(name, n):
        fn = getattr(_shapes, name)
        return fn(n, rng=rng_obj) if name in _RNG_AWARE_SHAPES else fn(n)

    starts = _call(start_name, n_agents).copy()
    goals  = _call(goal_name, n_agents).copy()
    rng_obj.shuffle(starts)
    rng_obj.shuffle(goals)
    return ShapeGridEnv(grid_size=grid_size, starts=starts, goals=goals,
                        start_shape=start_name, goal_shape=goal_name)
