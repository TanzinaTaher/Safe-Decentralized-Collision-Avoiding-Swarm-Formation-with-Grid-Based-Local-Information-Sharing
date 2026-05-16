import math
import torch
import torch.nn as nn


COVERAGE_SIDE = 11
NUM_DIRECTIONS = 8
NUM_VELOCITIES = 5
NUM_ACTIONS = NUM_DIRECTIONS * NUM_VELOCITIES   # 40
GOAL_FEATURES = 3
OBS_DIM = COVERAGE_SIDE * COVERAGE_SIDE * NUM_DIRECTIONS   # 968
EXPECTED_STATE_DIM = OBS_DIM + GOAL_FEATURES               # 971

_ORIGIN = (COVERAGE_SIDE / 2.0, COVERAGE_SIDE / 2.0)  # (5.5, 5.5)
_AGENT_CELL_1IDX = (COVERAGE_SIDE // 2 + 1, COVERAGE_SIDE // 2 + 1)  # (6, 6)
_HALF_WEDGE_DEG = 22.5
_DIRECTION_AXES_DEG = [90.0, 45.0, 0.0, -45.0, -90.0, -135.0, 180.0, 135.0]


def _build_partition():
    ox, oy = _ORIGIN
    agent_i, agent_j = _AGENT_CELL_1IDX
    cell_indices = []
    positions = []

    def angle_in_wedge(theta, axis):
        diff = ((theta - axis + 180.0) % 360.0) - 180.0
        return abs(diff) <= _HALF_WEDGE_DEG + 1e-9

    for axis_deg in _DIRECTION_AXES_DEG:
        ux = math.cos(math.radians(axis_deg))
        uy = math.sin(math.radians(axis_deg))
        px, py = -uy, ux

        idxs, pos = [], []
        for j in range(1, COVERAGE_SIDE + 1):
            for i in range(1, COVERAGE_SIDE + 1):
                if (i, j) == (agent_i, agent_j):
                    continue
                in_wedge = False
                for cx, cy in [(i - 1, j - 1), (i, j - 1),
                               (i - 1, j),     (i, j)]:
                    dx, dy = cx - ox, cy - oy
                    if dx == 0.0 and dy == 0.0:
                        continue
                    theta = math.degrees(math.atan2(dy, dx))
                    if angle_in_wedge(theta, axis_deg):
                        in_wedge = True
                        break
                if not in_wedge:
                    continue
                cdx = (i - 0.5) - ox
                cdy = (j - 0.5) - oy
                along = cdx * ux + cdy * uy
                perp = cdx * px + cdy * py
                flat_idx = (j - 1) * COVERAGE_SIDE + (i - 1)
                idxs.append(flat_idx)
                pos.append((along, perp))
        cell_indices.append(torch.tensor(idxs, dtype=torch.long))
        positions.append(torch.tensor(pos, dtype=torch.float32))
    return cell_indices, positions


_CELL_INDICES, _POSITIONS = _build_partition()


class DirectionEncoder(nn.Module):

    def __init__(self, d_model=64, hidden=32):
        super().__init__()
        self.d_model = d_model

        self.cell_mlp = nn.Sequential(
            nn.Linear(NUM_DIRECTIONS + 2, hidden),
            nn.Tanh(),
            nn.Linear(hidden, d_model),
            nn.Tanh(),
        )
        self.pool_proj = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.Tanh(),
        )
        self.dir_pos_embed = nn.Parameter(torch.zeros(NUM_DIRECTIONS, d_model))
        nn.init.normal_(self.dir_pos_embed, std=0.02)

        for d in range(NUM_DIRECTIONS):
            self.register_buffer(f"cell_idx_{d}", _CELL_INDICES[d], persistent=False)
            self.register_buffer(f"cell_pos_{d}", _POSITIONS[d], persistent=False)

    def forward(self, obs_flat):
        B = obs_flat.shape[0]
        obs = obs_flat.view(B, COVERAGE_SIDE * COVERAGE_SIDE, NUM_DIRECTIONS)

        tokens = []
        for d in range(NUM_DIRECTIONS):
            idx = getattr(self, f"cell_idx_{d}")
            pos = getattr(self, f"cell_pos_{d}")

            cells = obs.index_select(1, idx)                  # (B, n_d, 8)
            pos_b = pos.unsqueeze(0).expand(B, -1, -1)        # (B, n_d, 2)
            cell_in = torch.cat([cells, pos_b], dim=-1)       # (B, n_d, 10)

            cell_emb = self.cell_mlp(cell_in)                 # (B, n_d, d_model)
            mean_pool = cell_emb.mean(dim=1)
            max_pool = cell_emb.max(dim=1).values
            pooled = self.pool_proj(torch.cat([mean_pool, max_pool], dim=-1))

            tokens.append(pooled + self.dir_pos_embed[d])
        return torch.stack(tokens, dim=1)                     # (B, 8, d_model)


class ActorCritic(nn.Module):

    def __init__(self, state_dim=EXPECTED_STATE_DIM, action_dim=NUM_ACTIONS,
                 d_model=64, num_heads=4, num_layers=1, ff_mult=2, hidden=128):
        super().__init__()
        assert state_dim == EXPECTED_STATE_DIM, (
            f"state_dim mismatch: directionEncoderNetwork expects "
            f"{EXPECTED_STATE_DIM} (got {state_dim}). Update nodeObject.STATE_DIM "
            f"so build_state emits a flat (11, 11, 8) image + 5 goal features."
        )
        assert action_dim == NUM_ACTIONS, (
            f"action_dim mismatch: expected {NUM_ACTIONS}, got {action_dim}"
        )
        assert d_model % num_heads == 0, (
            f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
        )

        self.obs_dim = OBS_DIM
        self.dir_encoder = DirectionEncoder(d_model=d_model)

        # encoder_layer = nn.TransformerEncoderLayer(
        #     d_model=d_model,
        #     nhead=num_heads,
        #     dim_feedforward=d_model * ff_mult,
        #     activation="gelu",
        #     batch_first=True,
        #     norm_first=True,
        # )
        # self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        spatial_dim = NUM_DIRECTIONS * d_model
        self.backbone = nn.Sequential(
            nn.Linear(spatial_dim + GOAL_FEATURES, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.actor_head = nn.Linear(hidden, action_dim)
        self.critic_head = nn.Linear(hidden, 1)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor_head.weight, gain=0.01)
        nn.init.orthogonal_(self.critic_head.weight, gain=1.0)

    def forward(self, x):
        obs_flat = x[:, :self.obs_dim]
        goal = x[:, self.obs_dim:]

        dir_tokens = self.dir_encoder(obs_flat)              # (B, 8, d_model)
        # dir_tokens = self.transformer(dir_tokens)            # (B, 8, d_model)
        spatial = dir_tokens.flatten(start_dim=1)            # (B, 8 * d_model)

        h = self.backbone(torch.cat([spatial, goal], dim=-1))
        logits = self.actor_head(h)                          # (B, 40)
        value = self.critic_head(h).squeeze(-1)              # (B,)
        return logits, value
