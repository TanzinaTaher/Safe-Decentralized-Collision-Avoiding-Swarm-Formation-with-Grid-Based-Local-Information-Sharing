import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from rlNetwork import ActorCritic as ActorCriticMLP
from directionEncoderNetwork import ActorCritic as ActorCriticTransformer


class RolloutBuffer:
    def __init__(self):
        self.trajectories = []   # list of dicts of np.ndarrays

    def add_trajectory(self, states, actions, log_probs, values, rewards, dones):
        if len(states) == 0:
            return
        self.trajectories.append({
            "states":    np.asarray(states,    dtype=np.float32),
            "actions":   np.asarray(actions,   dtype=np.int64),
            "log_probs": np.asarray(log_probs, dtype=np.float32),
            "values":    np.asarray(values,    dtype=np.float32),
            "rewards":   np.asarray(rewards,   dtype=np.float32),
            "dones":     np.asarray(dones,     dtype=np.float32),
        })

    def clear(self):
        self.trajectories = []

    def total_size(self):
        return sum(len(t["rewards"]) for t in self.trajectories)

    def compute_gae(self, gamma, lam):
        all_adv, all_ret = [], []
        for t in self.trajectories:
            T = len(t["rewards"])
            adv = np.zeros(T, dtype=np.float32)
            gae = 0.0
            for k in reversed(range(T)):
                next_value = 0.0 if k == T - 1 else t["values"][k + 1]
                non_terminal = 1.0 - t["dones"][k]
                delta = t["rewards"][k] + gamma * next_value * non_terminal - t["values"][k]
                gae = delta + gamma * lam * non_terminal * gae
                adv[k] = gae
            ret = adv + t["values"]
            all_adv.append(adv)
            all_ret.append(ret)
        return np.concatenate(all_adv), np.concatenate(all_ret)

    def flatten(self):
        return {
            "states":    np.concatenate([t["states"]    for t in self.trajectories]),
            "actions":   np.concatenate([t["actions"]   for t in self.trajectories]),
            "log_probs": np.concatenate([t["log_probs"] for t in self.trajectories]),
        }


class PPOAgent:
    def __init__(
        self,
        state_dim,
        action_dim,
        lr=3e-4,
        gamma=0.99,
        lam=0.95,
        clip_eps=0.2,
        entropy_coef=0.05,
        value_coef=0.5,
        epochs=4,
        batch_size=512,
        max_grad_norm=0.5,
        device="cpu",
        policy_type="transformer",
    ):
        if policy_type == "transformer":
            self.policy = ActorCriticTransformer(state_dim, action_dim).to(device)
        elif policy_type == "mlp":
            self.policy = ActorCriticMLP(state_dim, action_dim).to(device)
        else:
            raise ValueError(f"Unknown policy_type: {policy_type!r} (use 'transformer' or 'mlp')")
        self.policy_type = policy_type
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.gamma = gamma
        self.lam = lam
        self.clip_eps = clip_eps
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.epochs = epochs
        self.batch_size = batch_size
        self.max_grad_norm = max_grad_norm
        self.device = device
        self.buffer = RolloutBuffer()

    @torch.no_grad()
    def select_action_batch(self, states, deterministic=False):
        """states: ndarray (B, state_dim). Returns numpy arrays of length B."""
        s = torch.as_tensor(np.asarray(states), dtype=torch.float32, device=self.device)
        logits, values = self.policy(s)
        dist = torch.distributions.Categorical(logits=logits)
        if deterministic:
            actions = torch.argmax(logits, dim=-1)
        else:
            actions = dist.sample()
        log_probs = dist.log_prob(actions)
        return (
            actions.cpu().numpy().astype(np.int64),
            log_probs.cpu().numpy().astype(np.float32),
            values.cpu().numpy().astype(np.float32),
        )

    def update(self):
        if self.buffer.total_size() == 0:
            return {}

        advantages, returns = self.buffer.compute_gae(self.gamma, self.lam)
        flat = self.buffer.flatten()

        states_t   = torch.as_tensor(flat["states"],    dtype=torch.float32, device=self.device)
        actions_t  = torch.as_tensor(flat["actions"],   dtype=torch.long,    device=self.device)
        oldlogp_t  = torch.as_tensor(flat["log_probs"], dtype=torch.float32, device=self.device)
        adv_t      = torch.as_tensor(advantages,         dtype=torch.float32, device=self.device)
        ret_t      = torch.as_tensor(returns,            dtype=torch.float32, device=self.device)

        mean_adv_raw = float(adv_t.mean().item())
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        n = states_t.shape[0]
        idxs = np.arange(n)

        sum_pl = sum_vl = sum_ent = sum_kl = sum_clip = 0.0
        n_updates = 0

        for _ in range(self.epochs):
            np.random.shuffle(idxs)
            for start in range(0, n, self.batch_size):
                end = start + self.batch_size
                bi = idxs[start:end]
                b_states  = states_t[bi]
                b_actions = actions_t[bi]
                b_oldlogp = oldlogp_t[bi]
                b_adv     = adv_t[bi]
                b_ret     = ret_t[bi]

                logits, values = self.policy(b_states)
                dist = torch.distributions.Categorical(logits=logits)
                new_logp = dist.log_prob(b_actions)
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_logp - b_oldlogp)
                surr1 = ratio * b_adv
                surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * b_adv
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = ((values - b_ret) ** 2).mean()
                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

                with torch.no_grad():
                    approx_kl = (b_oldlogp - new_logp).mean().item()
                    clip_frac = ((ratio - 1.0).abs() > self.clip_eps).float().mean().item()

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()

                sum_pl += policy_loss.item()
                sum_vl += value_loss.item()
                sum_ent += entropy.item()
                sum_kl += approx_kl
                sum_clip += clip_frac
                n_updates += 1

        self.buffer.clear()
        return {
            "policy_loss": sum_pl / max(n_updates, 1),
            "value_loss":  sum_vl / max(n_updates, 1),
            "entropy":     sum_ent / max(n_updates, 1),
            "approx_kl":   sum_kl / max(n_updates, 1),
            "clip_frac":   sum_clip / max(n_updates, 1),
            "mean_adv":    mean_adv_raw,
            "transitions": n,
        }

    def save(self, path):
        torch.save({
            "policy_state_dict": self.policy.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }, path)

    def load(self, path, load_optimizer=False):
        ckpt = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(ckpt["policy_state_dict"])
        if load_optimizer and "optimizer_state_dict" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
