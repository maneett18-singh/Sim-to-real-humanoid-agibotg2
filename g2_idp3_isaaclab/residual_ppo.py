"""On-policy PPO with a separate successful-episode imitation loss."""
from collections import deque
from pathlib import Path

import torch
from torch import nn
from torch.distributions import Normal


class ResidualPPO(nn.Module):
    def __init__(self, actor_size, critic_size, config, device):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(actor_size, 128), nn.Tanh(), nn.Linear(128, 128),
                                   nn.Tanh(), nn.Linear(128, 14))
        self.critic = nn.Sequential(nn.Linear(critic_size, 128), nn.Tanh(),
                                    nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 1))
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)
        self.log_std = nn.Parameter(torch.full((14,), -1.6))
        self.to(device)
        self.cfg = config["training"]
        self.imitation = config["imitation"]
        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.cfg["learning_rate"])
        self.replay = deque(maxlen=self.imitation["capacity_transitions"])
        self.updates = 0

    def distribution(self, observation):
        return Normal(self.actor(observation), self.log_std.clamp(-4., .3).exp())

    @torch.no_grad()
    def action(self, observation, critic_observation, deterministic=False):
        distribution = self.distribution(observation)
        latent = distribution.mean if deterministic else distribution.sample()
        return latent, distribution.log_prob(latent).sum(-1), self.critic(critic_observation).squeeze(-1)

    def update(self, rollout, final_observation, imitate):
        obs, privileged, actions, old_logps, values, rewards, done, active = map(torch.stack, zip(*rollout))
        with torch.no_grad():
            finish = self.critic(final_observation).squeeze(-1)
            advantages = torch.zeros_like(rewards)
            carry = torch.zeros_like(finish)
            for t in range(len(rewards)-1, -1, -1):
                next_value = finish if t == len(rewards)-1 else values[t+1]
                discount = self.cfg["gamma"] * (~done[t])
                delta = rewards[t] + discount * next_value - values[t]
                carry = (delta + discount * self.cfg["gae_lambda"] * carry) * active[t]
                advantages[t] = carry
            returns = (advantages + values)[active]
            advantages = advantages[active]
            if not len(advantages):
                raise RuntimeError("PPO rollout has no active transitions")
            advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-6)
        obs, privileged, actions, old_logps = (v[active] for v in (obs, privileged, actions, old_logps))
        imitation_samples = None
        if imitate and self.updates >= self.imitation["warmup_updates"] and self.replay:
            replay_indices = torch.randint(len(self.replay), (min(len(self.replay), 1024),))
            imitation_samples = tuple(torch.stack(items).to(obs.device) for items in zip(
                *(self.replay[int(i)] for i in replay_indices)))
        losses = []
        for _ in range(self.cfg["epochs"]):
            for index in torch.randperm(len(obs), device=obs.device).split(self.cfg["minibatch"]):
                distribution = self.distribution(obs[index])
                # Latent Gaussian ratios are exact because tanh is a fixed bijection.
                new_logp = distribution.log_prob(actions[index]).sum(-1)
                ratio = (new_logp - old_logps[index]).exp()
                clipped = ratio.clamp(1-self.cfg["clip_ratio"], 1+self.cfg["clip_ratio"])
                policy = -torch.minimum(ratio * advantages[index], clipped * advantages[index]).mean()
                value = (self.critic(privileged[index]).squeeze(-1) - returns[index]).square().mean()
                entropy = distribution.entropy().sum(-1).mean()
                sil = policy.new_zeros(())
                if imitation_samples is not None:
                    replay_obs, replay_actions = imitation_samples
                    batch = torch.randint(len(replay_obs), (len(index),), device=obs.device)
                    sil = (self.actor(replay_obs[batch]).tanh() - replay_actions[batch].tanh()).square().mean()
                loss = policy + .5 * value - self.cfg["entropy_weight"] * entropy + self.imitation["weight"] * sil
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite PPO loss")
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), .5, error_if_nonfinite=True)
                self.optimizer.step()
                losses.append(torch.stack([policy.detach(), value.detach(), entropy.detach(),
                                           sil.detach(), (old_logps[index] - new_logp).mean().detach()]))
        self.updates += 1
        summary = torch.stack(losses).mean(0).tolist()
        return dict(zip(("policy", "value", "entropy", "imitation", "approx_kl"), summary))

    def save(self, path, metadata):
        temporary = Path(path).with_suffix(".tmp")
        torch.save({"model": self.state_dict(), "optimizer": self.optimizer.state_dict(),
                    "updates": self.updates, "replay": list(self.replay), "metadata": metadata,
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state() if next(self.parameters()).is_cuda else None}, temporary)
        temporary.replace(path)

    def load(self, path, metadata, *, resume):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        for key in ("base_checkpoint", "residual_rad", "actor_size", "critic_size"):
            if checkpoint["metadata"][key] != metadata[key]:
                raise ValueError(f"Residual checkpoint disagrees with current {key}")
        self.load_state_dict(checkpoint["model"])
        if resume:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            self.updates = checkpoint["updates"]
            self.replay.extend(checkpoint["replay"])
            torch.set_rng_state(checkpoint["torch_rng"])
            if checkpoint.get("cuda_rng") is not None and next(self.parameters()).is_cuda:
                torch.cuda.set_rng_state(checkpoint["cuda_rng"])
