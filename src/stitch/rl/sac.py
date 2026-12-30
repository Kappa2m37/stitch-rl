"""Soft actor-critic for a discrete choice between skills."""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def network(inputs, outputs, config, layer_norm):
    activation = {"leaky_relu": nn.LeakyReLU, "relu": nn.ReLU}[config.activation]
    layers, size = [], inputs
    for _ in range(config.layers):
        layers.append(nn.Linear(size, config.hidden))
        if layer_norm:
            layers.append(nn.LayerNorm(config.hidden))
        layers.append(activation())
        size = config.hidden
    return nn.Sequential(*layers, nn.Linear(size, outputs))


class DiscreteSAC:
    """Actor, two critics with target copies and an entropy temperature that is tuned automatically.

    The discount of every transition is stored in the replay buffer, so skills of different lengths
    can be discounted differently.
    """

    def __init__(self, observation_size, skills, config):
        self.config = config
        self.device = torch.device(config.device)
        self.actor = network(observation_size, skills, config, False).to(self.device)
        self.critics, self.targets = (
            nn.ModuleList(network(observation_size, skills, config, True) for _ in range(2))
            .to(self.device) for _ in range(2))
        self.targets.load_state_dict(self.critics.state_dict())
        self.log_alpha = torch.full((1,), float(np.log(config.alpha_init)), device=self.device,
                                    requires_grad=True)
        self.alpha_range = {
            "min": float(np.log(config.alpha_min)),
            "max": None if config.alpha_max is None else float(np.log(config.alpha_max)),
        }
        self.target_entropy = config.target_entropy * np.log(skills)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), config.learning_rate)
        self.critic_optimizer = torch.optim.Adam(self.critics.parameters(), config.learning_rate)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], config.learning_rate)

    @torch.no_grad()
    def act(self, observation, greedy=False):
        observation = torch.as_tensor(observation, dtype=torch.float32, device=self.device)
        logits = self.actor(observation[None])
        if greedy:
            return int(logits.argmax(-1))
        return int(torch.distributions.Categorical(logits=logits).sample())

    def update(self, batch):
        """One gradient step on critics, actor and temperature; returns statistics for the log."""
        observation, skill, reward, next_observation, discount = batch
        c, alpha = self.config, self.log_alpha.exp().detach()

        with torch.no_grad():
            log_policy = F.log_softmax(self.actor(next_observation), -1)
            value = torch.min(*(target(next_observation) for target in self.targets))
            value = (log_policy.exp() * (value - alpha * log_policy)).sum(-1)
            goal = reward + discount * value
            if c.target_clip is not None:
                goal = goal.clamp(-c.target_clip, c.target_clip)
        estimates = [critic(observation).gather(1, skill[:, None]).squeeze(1)
                     for critic in self.critics]
        critic_loss = F.mse_loss(estimates[0], goal) + F.mse_loss(estimates[1], goal)
        self._step(self.critic_optimizer, critic_loss, self.critics.parameters())

        log_policy = F.log_softmax(self.actor(observation), -1)
        policy = log_policy.exp()
        with torch.no_grad():
            value = torch.min(*(critic(observation) for critic in self.critics))
        actor_loss = (policy * (alpha * log_policy - value)).sum(-1).mean()
        self._step(self.actor_optimizer, actor_loss, self.actor.parameters())

        entropy = -(policy * log_policy).sum(-1).detach()
        self._step(self.alpha_optimizer, (self.log_alpha * (entropy - self.target_entropy)).mean())
        with torch.no_grad():
            self.log_alpha.clamp_(**self.alpha_range)
            for source, target in zip(self.critics.parameters(), self.targets.parameters()):
                target.mul_(1 - c.target_rate).add_(c.target_rate * source)
        return {"critic_loss": float(critic_loss), "td_error": float((estimates[0] - goal).abs().mean()),
                "value": float(estimates[0].mean()), "entropy": float(entropy.mean()),
                "alpha": float(alpha)}

    def _step(self, optimizer, loss, clipped=()):
        optimizer.zero_grad()
        loss.backward()
        clipped = list(clipped)
        if clipped:
            nn.utils.clip_grad_norm_(clipped, self.config.grad_clip)
        optimizer.step()

    def state(self):
        """What is needed to run the policy again or to look at its value estimates."""
        return {"actor": self.actor.state_dict(), "critics": self.critics.state_dict(),
                "log_alpha": float(self.log_alpha)}

    def load(self, state):
        self.actor.load_state_dict(state["actor"])
        self.critics.load_state_dict(state["critics"])
        self.targets.load_state_dict(state["critics"])
        with torch.no_grad():
            self.log_alpha.fill_(state["log_alpha"])
