"""Clipped PPO for STARCOIL. Device-agnostic and free of any Modal dependency."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rl.env import (
    GRID_SHAPE,
    GRID_SIZE,
    SCALAR_COUNT,
    StarcoilEnv,
    VecStarcoilEnv,
)
from rl.model import StarcoilNet, build_manifest, checkpoint_bytes, load_checkpoint_bytes

# After this many steps without scoring, the greedy policy samples its own
# probabilities until it scores again, which breaks loops. The browser's Watch AI
# mode applies the same rule (STALL_TICKS in src/ai/watch.ts), so the averages in
# the manifest describe what spectators actually see.
STALL_TICKS = 120


@dataclass
class PPOConfig:
    total_steps: int = 10_000_000
    num_envs: int = 64
    rollout_steps: int = 128
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ppo_epochs: int = 4
    minibatch_size: int = 512
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    lr_start: float = 3e-4
    lr_end: float = 5e-5
    entropy_start: float = 0.02
    entropy_end: float = 0.005
    early_steps: int = 300_000
    learning_steps: int = 2_500_000
    eval_every: int = 500_000
    eval_games: int = 32
    eval_max_ticks: int = 5_000
    # Stop collecting after this long, leaving time for the final evaluation.
    max_seconds: float = 1_380.0
    seed: int = 7


@dataclass
class Rollout:
    grids: torch.Tensor
    scalars: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    values: torch.Tensor
    rewards: torch.Tensor
    dones: torch.Tensor

    @classmethod
    def allocate(cls, steps: int, envs: int, device: torch.device) -> "Rollout":
        def zeros(*shape: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
            return torch.zeros((steps, envs, *shape), dtype=dtype, device=device)

        return cls(
            grids=zeros(*GRID_SHAPE),
            scalars=zeros(SCALAR_COUNT),
            actions=zeros(dtype=torch.int64),
            log_probs=zeros(),
            values=zeros(),
            rewards=zeros(),
            dones=zeros(),
        )


def _observation_tensors(
    observation: dict[str, np.ndarray], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.from_numpy(observation["grid"]).to(device),
        torch.from_numpy(observation["scalars"]).to(device),
    )


@torch.no_grad()
def collect_rollout(
    model: StarcoilNet, envs: VecStarcoilEnv, rollout: Rollout, gamma: float
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    """Fill ``rollout`` and return the bootstrap values plus finished-run infos."""
    device = rollout.grids.device
    steps = rollout.grids.shape[0]
    finished: list[dict[str, Any]] = []
    observation = {"grid": envs.grid, "scalars": envs.scalars}

    for t in range(steps):
        # Copied into the buffer before stepping, because the env reuses its arrays.
        rollout.grids[t].copy_(torch.from_numpy(observation["grid"]))
        rollout.scalars[t].copy_(torch.from_numpy(observation["scalars"]))
        logits, values = model(rollout.grids[t], rollout.scalars[t])
        log_probs = F.log_softmax(logits, dim=-1)
        actions = torch.multinomial(log_probs.exp(), 1).squeeze(-1)

        observation, rewards, terminated, truncated, infos = envs.step(actions.cpu().numpy())
        finished.extend(infos)

        # A truncated run did not really end, so add the value it was cut off from.
        cut = [info for info in infos if info["truncated"]]
        if cut:
            finals = {
                key: np.stack([info["final_observation"][key] for info in cut])
                for key in ("grid", "scalars")
            }
            _, final_values = model(*_observation_tensors(finals, device))
            indices = [info["index"] for info in cut]
            rewards[indices] += gamma * final_values.cpu().numpy()

        rollout.actions[t] = actions
        rollout.log_probs[t] = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
        rollout.values[t] = values
        rollout.rewards[t].copy_(torch.from_numpy(rewards))
        rollout.dones[t].copy_(torch.from_numpy(terminated | truncated))

    _, next_values = model(*_observation_tensors(observation, device))
    return next_values, finished


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    next_values: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(advantages, returns)`` for ``[T, N]`` rollouts."""
    advantages = torch.zeros_like(rewards)
    running = torch.zeros_like(next_values)
    following = next_values
    for t in range(rewards.shape[0] - 1, -1, -1):
        alive = 1.0 - dones[t]
        delta = rewards[t] + gamma * following * alive - values[t]
        running = delta + gamma * gae_lambda * alive * running
        advantages[t] = running
        following = values[t]
    return advantages, advantages + values


def ppo_update(
    model: StarcoilNet,
    optimizer: torch.optim.Optimizer,
    rollout: Rollout,
    next_values: torch.Tensor,
    config: PPOConfig,
    entropy_coef: float,
) -> dict[str, float]:
    advantages, returns = compute_gae(
        rollout.rewards,
        rollout.values,
        rollout.dones,
        next_values,
        config.gamma,
        config.gae_lambda,
    )
    grids = rollout.grids.flatten(0, 1)
    scalars = rollout.scalars.flatten(0, 1)
    actions = rollout.actions.flatten()
    old_log_probs = rollout.log_probs.flatten()
    advantages = advantages.flatten()
    returns = returns.flatten()

    totals: Optional[torch.Tensor] = None
    batches = 0
    for _ in range(config.ppo_epochs):
        order = torch.randperm(actions.shape[0], device=actions.device)
        for batch in order.split(config.minibatch_size):
            logits, values = model(grids[batch], scalars[batch])
            log_probs = F.log_softmax(logits, dim=-1)
            entropy = -(log_probs.exp() * log_probs).sum(-1).mean()
            log_ratio = (
                log_probs.gather(1, actions[batch].unsqueeze(1)).squeeze(1) - old_log_probs[batch]
            )
            ratio = log_ratio.exp()

            advantage = advantages[batch]
            advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8)
            clipped = ratio.clamp(1.0 - config.clip_eps, 1.0 + config.clip_eps)
            policy_loss = -torch.min(ratio * advantage, clipped * advantage).mean()
            value_loss = F.mse_loss(values, returns[batch])
            loss = policy_loss + config.vf_coef * value_loss - entropy_coef * entropy

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                approx_kl = ((ratio - 1.0) - log_ratio).mean()
                stats = torch.stack([policy_loss, value_loss, entropy, approx_kl]).detach()
            totals = stats if totals is None else totals + stats
            batches += 1

    assert totals is not None
    policy_loss, value_loss, entropy, approx_kl = (totals / batches).tolist()
    return {
        "policy_loss": policy_loss,
        "value_loss": value_loss,
        "entropy": entropy,
        "approx_kl": approx_kl,
    }


@torch.no_grad()
def evaluate(
    model: StarcoilNet, device: torch.device, games: int, seed: int, max_ticks: int
) -> dict[str, float]:
    """Play whole games greedily (with the stall rule) and average the results."""
    envs = [StarcoilEnv(seed + i) for i in range(games)]
    rng = np.random.default_rng(seed)
    active = list(envs)
    grid = np.zeros((games, *GRID_SHAPE), dtype=np.float32)
    flat = grid.reshape(games, GRID_SIZE)
    scalars = np.zeros((games, SCALAR_COUNT), dtype=np.float32)

    while active:
        count = len(active)
        for i, env in enumerate(active):
            env.game.write_observation(flat[i], scalars[i])
        logits, _ = model(
            torch.from_numpy(grid[:count]).to(device), torch.from_numpy(scalars[:count]).to(device)
        )
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        actions = probs.argmax(axis=1)
        still_active = []
        for i, env in enumerate(active):
            action = int(actions[i])
            if env.steps_without_score >= STALL_TICKS:
                cumulative = np.cumsum(probs[i])
                action = min(3, int(np.searchsorted(cumulative, rng.random(), side="right")))
            _, terminated, truncated = env.advance(action)
            if not terminated and not truncated and env.steps < max_ticks:
                still_active.append(env)
        active = still_active

    results = [env.info() for env in envs]
    return {
        "avgScore": round(float(np.mean([r["score"] for r in results])), 1),
        "maxScore": int(max(r["score"] for r in results)),
        "avgStars": round(float(np.mean([r["stars"] for r in results])), 2),
        # One-based, to match the numerals shown in the game.
        "avgStage": round(float(np.mean([r["stage"] + 1 for r in results])), 2),
    }


@dataclass
class Snapshot:
    steps: int
    weights: bytes


@dataclass
class TrainingResult:
    # File name to checkpoint bytes, in generation order.
    checkpoints: dict[str, bytes]
    manifest: dict[str, Any]
    master: StarcoilNet
    history: list[dict[str, float]] = field(default_factory=list)


GENERATIONS = (
    ("gen0", "Gen 0", "Untrained", "gen0-untrained.bin"),
    ("gen1", "Gen 1", "Early", "gen1-early.bin"),
    ("gen2", "Gen 2", "Learning", "gen2-learning.bin"),
    ("gen3", "Gen 3", "Master", "gen3-master.bin"),
)


def train(
    config: PPOConfig,
    device: torch.device,
    on_snapshot: Optional[Callable[[str, bytes], None]] = None,
) -> TrainingResult:
    """Train from scratch and return the four generations.

    ``on_snapshot(file_name, weights)`` is called whenever a generation is captured,
    so a long run can persist its progress.
    """
    torch.manual_seed(config.seed)
    model = StarcoilNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr_start, eps=1e-5)
    envs = VecStarcoilEnv(config.num_envs, config.seed)
    rollout = Rollout.allocate(config.rollout_steps, config.num_envs, device)
    batch_steps = config.num_envs * config.rollout_steps
    # Selection games, kept apart from training seeds and from the final evaluation.
    selection_seed = 1_000_003 + config.seed

    snapshots: dict[str, Snapshot] = {}

    def capture(generation: str, steps: int) -> None:
        file_name = next(entry[3] for entry in GENERATIONS if entry[0] == generation)
        snapshots[generation] = Snapshot(steps, checkpoint_bytes(model))
        if on_snapshot:
            on_snapshot(file_name, snapshots[generation].weights)

    capture("gen0", 0)
    best_score = -math.inf
    steps = 0
    next_eval = config.eval_every
    history: list[dict[str, float]] = []
    recent: list[int] = []
    started = time.monotonic()
    updates = 0

    while steps < config.total_steps:
        elapsed = time.monotonic() - started
        if elapsed >= config.max_seconds:
            print(f"Time budget reached at {steps:,} steps.", flush=True)
            break
        # Whichever limit is closer drives the schedules, so they always finish.
        progress = min(1.0, max(steps / config.total_steps, elapsed / config.max_seconds))
        lr = config.lr_end + 0.5 * (config.lr_start - config.lr_end) * (
            1.0 + math.cos(math.pi * progress)
        )
        entropy_coef = config.entropy_start + progress * (
            config.entropy_end - config.entropy_start
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        next_values, finished = collect_rollout(model, envs, rollout, config.gamma)
        stats = ppo_update(model, optimizer, rollout, next_values, config, entropy_coef)
        steps += batch_steps
        updates += 1
        recent = (recent + [info["score"] for info in finished])[-200:]

        if "gen1" not in snapshots and steps >= config.early_steps:
            capture("gen1", steps)
        if "gen2" not in snapshots and steps >= config.learning_steps:
            capture("gen2", steps)

        if updates % 20 == 0:
            rate = steps / max(1e-9, time.monotonic() - started)
            mean = float(np.mean(recent)) if recent else 0.0
            print(
                f"{steps:>11,} steps | {rate:7,.0f}/s | train score {mean:8.1f} | "
                f"entropy {stats['entropy']:.3f} | value loss {stats['value_loss']:.4f} | "
                f"kl {stats['approx_kl']:.4f} | lr {lr:.2e}",
                flush=True,
            )

        if steps >= next_eval or steps >= config.total_steps:
            while next_eval <= steps:
                next_eval += config.eval_every
            score = evaluate(
                model, device, config.eval_games, selection_seed, config.eval_max_ticks
            )
            history.append({"steps": steps, **score})
            print(f"{steps:>11,} steps | EVAL {score}", flush=True)
            if score["avgScore"] > best_score:
                best_score = score["avgScore"]
                capture("gen3", steps)

    # A run cut short still ships real weights, labelled with their true step count.
    for generation in ("gen1", "gen2", "gen3"):
        if generation not in snapshots:
            print(f"Warning: {generation} captured early, at {steps:,} steps.", flush=True)
            capture(generation, steps)

    # Fresh seeds: the best checkpoint was picked on the selection games, so its
    # average there is flattering.
    final_seed = 2_000_003 + config.seed
    generations = []
    checkpoints = {}
    shipped = StarcoilNet().to(device)
    for generation, label, subtitle, file_name in GENERATIONS:
        snapshot = snapshots[generation]
        load_checkpoint_bytes(shipped, snapshot.weights)
        score = evaluate(shipped, device, config.eval_games, final_seed, config.eval_max_ticks)
        print(f"{label} · {subtitle}: {snapshot.steps:,} steps, {score}", flush=True)
        checkpoints[file_name] = snapshot.weights
        generations.append(
            {
                "id": generation,
                "label": label,
                "subtitle": subtitle,
                "file": file_name,
                "steps": snapshot.steps,
                **score,
            }
        )

    # The loop ends on gen3, so ``shipped`` now holds the master weights.
    return TrainingResult(checkpoints, build_manifest(shipped, generations), shipped, history)
