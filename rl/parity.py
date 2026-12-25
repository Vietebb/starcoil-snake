"""Recorded runs that check the Python port against the TypeScript engine.

``tests/ai.test.ts`` replays each trace through the real engine and compares the
score, head, length and random state after every step, plus sampled observations.

The scripted driver below only has to stay alive long enough to meet power-ups and
hazards. Training never imports it, and the agent never sees it.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from rl.env import (
    ACTIONS,
    COLS,
    GRID_SIZE,
    NEIGHBOUR,
    SCALAR_COUNT,
    WRAPPED,
    StarcoilGame,
)

OBSERVATION_EVERY = 20


def _distance(a: int, b: int) -> int:
    return abs(a % COLS - b % COLS) + abs(a // COLS - b // COLS)


def _free_neighbours(cell: int, blocked: set[int]) -> int:
    return sum(table[cell] >= 0 and table[cell] not in blocked for table in NEIGHBOUR)


def _choose_action(game: StarcoilGame) -> int:
    """Head for the nearest item, avoiding cells that kill now or trap next step."""
    head = game.snake[0]
    blocked: set[int] = set()
    if not game.is_ghost():
        blocked.update(game.snake[:-1])
        blocked.update(rock.cell for rock in game.asteroids)
        blocked.update(mark.cell for mark in game.telegraphs)
    goals = [item.cell for item in (*game.orbs, *game.foods)]
    goal = min(goals, key=lambda cell: _distance(cell, head), default=head)
    moves = WRAPPED if "wormhole" in game.powers else NEIGHBOUR

    best, best_cost = game.direction, float("inf")
    for action in range(len(ACTIONS)):
        target = moves[action][head]
        if action == (game.direction + 2) % 4 or target < 0 or target in blocked:
            continue
        cost = _distance(target, goal)
        if target != goal and _free_neighbours(target, blocked) == 0:
            cost += 1000
        if cost < best_cost:
            best, best_cost = action, cost
    return best


def _sample_observation(game: StarcoilGame, tick: int) -> dict[str, Any]:
    grid = np.zeros(GRID_SIZE, dtype=np.float32)
    scalars = np.zeros(SCALAR_COUNT, dtype=np.float32)
    game.write_observation(grid, scalars)
    cells = np.flatnonzero(grid)
    return {
        "tick": tick,
        "indices": cells.tolist(),
        "values": [round(float(value), 7) for value in grid[cells]],
        "scalars": [round(float(value), 7) for value in scalars],
    }


def record_trace(seed: int, max_ticks: int) -> dict[str, Any]:
    game = StarcoilGame(seed)
    actions: list[int] = []
    states: list[list[int]] = []
    observations = [_sample_observation(game, 0)]
    while len(actions) < max_ticks and not game.dead:
        action = _choose_action(game)
        game.advance(action)
        actions.append(action)
        states.append([game.score, game.snake[0], len(game.snake), game.rng_seed])
        if len(actions) % OBSERVATION_EVERY == 0 and not game.dead:
            observations.append(_sample_observation(game, len(actions)))
    return {
        "seed": seed,
        "actions": "".join(str(action) for action in actions),
        "states": states,
        "observations": observations,
        "dead": game.dead,
    }


def record_traces(
    seeds: Sequence[int] = (3, 11, 29, 101), max_ticks: int = 600
) -> list[dict[str, Any]]:
    return [record_trace(seed, max_ticks) for seed in seeds]
