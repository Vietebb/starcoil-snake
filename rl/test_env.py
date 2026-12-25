"""Run from the repository root with ``python -m pytest rl``."""

from __future__ import annotations

import base64

import numpy as np
import pytest

from rl.env import (
    CELLS,
    CH_ASTEROID,
    CH_BODY,
    CH_CRYSTAL,
    CH_GOLDEN,
    CH_HEAD,
    CH_POWER,
    CH_STAR,
    CH_TELEGRAPH,
    COLS,
    DOWN,
    GRID_SHAPE,
    LEFT,
    POWER_UP_ORDER,
    RIGHT,
    ROWS,
    SCALAR_COUNT,
    SHIELD_GRACE_MS,
    STARVATION_PENALTY,
    TARGET_BONUS,
    TARGET_SCORE,
    TELEGRAPH_MS,
    TIME_PENALTY,
    UP,
    Asteroid,
    StarcoilEnv,
    Telegraph,
    VecStarcoilEnv,
    cell_at,
)

# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def clear_board(env: StarcoilEnv) -> None:
    game = env.game
    game.foods, game.orbs, game.asteroids, game.telegraphs = [], [], [], []


def lay_right(env: StarcoilEnv, x: int, y: int, length: int = 5) -> None:
    """A straight serpent heading right with its head at (x, y)."""
    env.game.snake = [cell_at(x - i, y) for i in range(length)]
    env.game.direction = RIGHT
    env.game.pending_growth = 0


def open_env(seed: int = 7) -> StarcoilEnv:
    """A run whose only item is a star far from the action."""
    env = StarcoilEnv(seed)
    env.reset()
    clear_board(env)
    lay_right(env, 9, 10)
    env.game.place_food("star", cell_at(27, 0))
    return env


def distance(a: int, b: int) -> int:
    return abs(a % COLS - b % COLS) + abs(a // COLS - b // COLS)


# --------------------------------------------------------------------------
# Interface
# --------------------------------------------------------------------------


def test_reset_shapes_and_dtypes() -> None:
    observation = StarcoilEnv(3).reset()
    assert observation["grid"].shape == GRID_SHAPE == (16, ROWS, COLS)
    assert observation["grid"].dtype == np.float32
    assert observation["scalars"].shape == (SCALAR_COUNT,) == (14,)
    assert observation["scalars"].dtype == np.float32
    assert observation["grid"][CH_HEAD].sum() == 1
    assert observation["grid"][CH_STAR].sum() == 1


def test_step_moves_the_serpent() -> None:
    env = open_env()
    observation, reward, terminated, truncated, info = env.step(DOWN)
    assert env.game.snake[0] == cell_at(9, 11)
    assert observation["grid"][CH_HEAD, 11, 9] == 1
    assert reward == pytest.approx(-TIME_PENALTY)
    assert terminated is False
    assert truncated is False
    assert info["length"] == 5


def test_same_seed_and_actions_replay_identically() -> None:
    actions = np.random.default_rng(0).integers(0, 4, size=400)
    first, second = VecStarcoilEnv(3, seed=5), VecStarcoilEnv(3, seed=5)
    for action in actions:
        batch = np.full(3, action)
        a, b = first.step(batch), second.step(batch)
        np.testing.assert_array_equal(a[0]["grid"], b[0]["grid"])
        np.testing.assert_array_equal(a[1], b[1])


def test_vector_env_restarts_finished_runs() -> None:
    envs = VecStarcoilEnv(4, seed=2)
    observation = envs.reset()
    assert observation["grid"].shape == (4, *GRID_SHAPE)
    assert observation["scalars"].shape == (4, SCALAR_COUNT)
    finished = 0
    for _ in range(60):
        observation, rewards, terminated, truncated, infos = envs.step(np.full(4, UP))
        assert rewards.dtype == np.float32
        assert len(infos) == int((terminated | truncated).sum())
        finished += len(infos)
        assert (observation["grid"][:, CH_HEAD].sum(axis=(1, 2)) == 1).all()
    assert finished > 0


def test_starves_after_too_long_without_scoring() -> None:
    env = StarcoilEnv(4, max_steps_without_score=6)
    env.reset()
    clear_board(env)
    lay_right(env, 9, 10)
    env.game.place_food("star", cell_at(27, 0))
    results = [env.step(action) for action in (UP, LEFT, LEFT, LEFT, LEFT, LEFT)]
    assert [result[2:4] for result in results[:-1]] == [(False, False)] * 5
    _, reward, terminated, truncated, info = results[-1]
    assert terminated is True
    assert truncated is False
    assert info["cause"] == "starve"
    assert reward == pytest.approx(-TIME_PENALTY - STARVATION_PENALTY)


def test_starved_runs_terminate_without_a_final_observation() -> None:
    envs = VecStarcoilEnv(1, seed=4, max_steps_without_score=1)
    clear_board(envs.envs[0])
    envs.envs[0].game.place_food("star", cell_at(27, 0))
    _, _, terminated, truncated, infos = envs.step(np.array([UP]))
    assert terminated[0] and not truncated[0]
    assert infos[0]["cause"] == "starve"
    assert infos[0]["truncated"] is False


# --------------------------------------------------------------------------
# Reward
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "points"), [("star", 10), ("golden", 50), ("bonus", 10), ("crystal", 5)]
)
def test_reward_is_the_score_change_over_100(kind: str, points: int) -> None:
    env = open_env()
    env.game.place_food(kind, cell_at(10, 10))
    before = env.game.score
    _, reward, _, _, _ = env.step(RIGHT)
    assert env.game.score - before == points
    assert reward == pytest.approx(points / 100.0 - TIME_PENALTY)


def test_target_score_bonus_and_stops_time_penalty() -> None:
    env = open_env()
    env.game.score = TARGET_SCORE - 10
    env.game.place_food("star", cell_at(10, 10))
    reward = env.step(RIGHT)[1]
    assert env.game.score == TARGET_SCORE
    assert reward == pytest.approx(10 / 100.0 - TIME_PENALTY + TARGET_BONUS)

    # At the target: no time penalty, and the bonus is not paid twice.
    env.game.score = TARGET_SCORE
    assert env.step(RIGHT)[1] == 0.0

    env.game.score = TARGET_SCORE
    env.game._lose_combo()
    env.game.place_food("star", cell_at(12, 10))
    assert env.step(RIGHT)[1] == pytest.approx(0.1)


@pytest.mark.parametrize("cause", ["wall", "asteroid", "self"])
def test_death_costs_one(cause: str) -> None:
    env = open_env()
    if cause == "wall":
        lay_right(env, COLS - 1, 10)
    elif cause == "asteroid":
        env.game.asteroids.append(Asteroid(cell_at(10, 10)))
    else:
        # The head turns up into its own fourth segment.
        env.game.snake = [
            cell_at(*xy) for xy in ((10, 10), (9, 10), (9, 9), (10, 9), (11, 9), (12, 9))
        ]
    _, reward, terminated, truncated, info = env.step(UP if cause == "self" else RIGHT)
    assert terminated and not truncated
    assert reward == pytest.approx(-1.0 - TIME_PENALTY)
    assert info["cause"] == cause
    with pytest.raises(RuntimeError):
        env.step(UP)


def test_reversal_is_ignored() -> None:
    env = open_env()
    env.step(LEFT)
    assert env.game.direction == RIGHT
    assert env.game.snake[0] == cell_at(10, 10)


# --------------------------------------------------------------------------
# Rules
# --------------------------------------------------------------------------


def eat_stars(env: StarcoilEnv, count: int) -> None:
    for _ in range(count):
        clear_board(env)
        lay_right(env, 9, 10)
        env.game.place_food("star", cell_at(10, 10))
        env.step(RIGHT)


def test_combo_golden_star_and_power_meter() -> None:
    env = open_env()
    multipliers = []
    for count in range(1, 10):
        eat_stars(env, 1)
        multipliers.append(env.game.combo_multiplier)
        if count == 5:
            assert any(food.kind == "golden" for food in env.game.foods)
            assert len(env.game.orbs) == 1
            assert env.game.power_meter == 0
    assert multipliers == [1, 2, 2, 3, 3, 4, 4, 5, 5]


def test_stage_advances_every_ten_stars_and_wraps_in_the_observation() -> None:
    env = open_env()
    eat_stars(env, 10)
    assert env.game.stage == 1
    assert len(env.game.telegraphs) == 2
    assert env.observe()["scalars"][12] == pytest.approx(1 / 8)
    env.game.stage = 8
    assert env.observe()["scalars"][12] == 0


def test_hazards_respect_the_safe_zone() -> None:
    for seed in range(60):
        env = StarcoilEnv(seed)
        env.reset()
        game = env.game
        clear_board(env)
        for _ in range(12):
            game.telegraph_hazard("meteor")
        assert game.telegraphs
        ahead = game.forward_cells()
        assert len(ahead) == 4
        for mark in game.telegraphs:
            assert distance(mark.cell, game.snake[0]) > 4
            assert mark.cell not in ahead
            assert mark.cell not in game.snake


def test_hazard_does_not_land_within_four_cells_of_the_head() -> None:
    for gap, lands in ((4, False), (5, True)):
        env = open_env()
        mark = Telegraph(cell_at(9, 10 - gap), "meteor")
        mark.remaining = 1.0
        env.game.telegraphs.append(mark)
        env.game.update_timers(2.0)
        assert bool(env.game.asteroids) is lands
        assert not env.game.telegraphs


def test_waves_alternate_starting_with_starfall() -> None:
    env = open_env()
    game = env.game
    kinds = []
    previous = None
    for _ in range(3000):
        game.update_timers(132.0)
        if game.wave_kind and game.wave_kind != previous:
            kinds.append(game.wave_kind)
        previous = game.wave_kind
    assert kinds[:3] == ["starfall", "meteor", "starfall"]


# --------------------------------------------------------------------------
# Power-ups
# --------------------------------------------------------------------------


@pytest.mark.parametrize("kind", POWER_UP_ORDER)
def test_orb_is_observed_and_collected(kind: str) -> None:
    env = open_env()
    env.game.spawn_orb(kind, cell_at(10, 10))
    channel = CH_POWER + POWER_UP_ORDER.index(kind)
    assert env.observe()["grid"][channel, 10, 10] == 1
    env.step(RIGHT)
    assert not env.game.orbs
    assert (kind in env.game.powers) == (kind not in ("trim", "nova"))


def test_gravity_pulls_food() -> None:
    env = open_env()
    env.game.activate_power("gravity")
    food = env.game.place_food("crystal", cell_at(10, 6))
    env.step(RIGHT)
    assert food.cell == cell_at(10, 7)


def test_phase_passes_through_rocks() -> None:
    env = open_env()
    env.game.activate_power("phase")
    env.game.asteroids.append(Asteroid(cell_at(10, 10)))
    _, _, terminated, _, _ = env.step(RIGHT)
    assert not terminated
    assert len(env.game.asteroids) == 1


def test_slow_stretches_the_step() -> None:
    env = open_env()
    base = env.game.tick_ms()
    env.game.activate_power("slow")
    assert env.game.tick_ms() == pytest.approx(base / 0.6)


def test_gemini_doubles_points() -> None:
    env = open_env()
    env.game.activate_power("gemini")
    env.game.place_food("star", cell_at(10, 10))
    assert env.step(RIGHT)[1] == pytest.approx(0.2 - TIME_PENALTY)


def test_shield_survives_one_crash() -> None:
    env = open_env()
    env.game.activate_power("shield")
    assert env.observe()["scalars"][8] == 1
    lay_right(env, COLS - 1, 10)
    _, reward, terminated, _, _ = env.step(RIGHT)
    assert not terminated
    assert reward == pytest.approx(-TIME_PENALTY)
    assert "shield" not in env.game.powers
    assert env.game.grace_ms == SHIELD_GRACE_MS
    assert env.game.direction in (UP, DOWN)


def test_trim_cuts_the_tail_into_crystals() -> None:
    env = open_env()
    lay_right(env, 14, 10, length=10)
    env.game.activate_power("trim")
    assert len(env.game.snake) == 6
    assert sum(food.kind == "crystal" for food in env.game.foods) == 4


def test_nova_turns_nearby_rocks_into_crystals() -> None:
    env = open_env()
    env.game.asteroids = [Asteroid(cell_at(9, 3)), Asteroid(cell_at(9, 2))]
    env.game.activate_power("nova")
    assert [rock.cell for rock in env.game.asteroids] == [cell_at(9, 2)]
    assert any(f.kind == "crystal" and f.cell == cell_at(9, 3) for f in env.game.foods)


def test_starfall_rains_bonus_stars() -> None:
    env = open_env()
    env.game.activate_power("starfall")
    env.step(RIGHT)
    assert any(food.kind == "bonus" for food in env.game.foods)


def test_wormhole_wraps_the_edges() -> None:
    env = open_env()
    env.game.activate_power("wormhole")
    lay_right(env, COLS - 1, 10)
    _, _, terminated, _, _ = env.step(RIGHT)
    assert not terminated
    assert env.game.snake[0] == cell_at(0, 10)


# --------------------------------------------------------------------------
# Observation
# --------------------------------------------------------------------------


def test_observation_channels() -> None:
    env = open_env()
    game = env.game
    clear_board(env)
    game.place_food("star", cell_at(1, 2))
    game.place_food("bonus", cell_at(2, 2))
    game.place_food("golden", cell_at(3, 2))
    game.place_food("crystal", cell_at(4, 2))
    game.asteroids.append(Asteroid(cell_at(5, 2)))
    mark = Telegraph(cell_at(6, 2), "asteroid")
    mark.remaining = TELEGRAPH_MS / 4
    game.telegraphs.append(mark)
    game.activate_power("gravity")
    game.powers["gravity"] = 2500.0
    game.combo_count, game.combo_remaining = 3, 2600.0

    observation = env.observe()
    grid, scalars = observation["grid"], observation["scalars"]
    assert grid[CH_HEAD, 10, 9] == 1
    np.testing.assert_allclose(
        grid[CH_BODY, 10, 5:9], [0.15, 0.15 + 0.85 / 3, 0.15 + 1.7 / 3, 1.0], atol=1e-6
    )
    assert grid[CH_BODY, 10, 9] == 0
    assert grid[CH_STAR, 2, 1] == grid[CH_STAR, 2, 2] == 1
    assert grid[CH_GOLDEN, 2, 3] == grid[CH_CRYSTAL, 2, 4] == grid[CH_ASTEROID, 2, 5] == 1
    assert grid[CH_TELEGRAPH, 2, 6] == pytest.approx(0.75)
    np.testing.assert_allclose(
        scalars, [0, 1, 0, 0, 0.25, 0, 0, 0, 0, 0, 0, 0.5, 0, 5 / 60], atol=1e-6
    )


# --------------------------------------------------------------------------
# Model, export and PPO
# --------------------------------------------------------------------------


def test_checkpoint_round_trip_and_fixture() -> None:
    torch = pytest.importorskip("torch")
    from rl.model import (
        StarcoilNet,
        build_manifest,
        build_parity_fixture,
        checkpoint_bytes,
        load_checkpoint_bytes,
        parameter_count,
    )

    torch.manual_seed(0)
    model = StarcoilNet()
    assert parameter_count(model) == 147_093
    blob = checkpoint_bytes(model)
    assert len(blob) == 147_093 * 2
    assert build_manifest(model, [])["architecture"]["byteLength"] == len(blob)

    copy = load_checkpoint_bytes(StarcoilNet(), blob)
    assert checkpoint_bytes(copy) == blob

    fixture = build_parity_fixture(model)
    assert base64.b64decode(fixture["weightsBase64"]) == blob
    assert len(fixture["grid"]) == 16 * CELLS
    logits, value = copy(
        torch.tensor(fixture["grid"]).reshape(1, *GRID_SHAPE),
        torch.tensor(fixture["scalars"]).unsqueeze(0),
    )
    np.testing.assert_allclose(logits[0].detach().numpy(), fixture["logits"], atol=1e-5)
    assert value.item() == pytest.approx(fixture["value"], abs=1e-5)

    # The traces are only worth replaying if they get somewhere.
    traces = fixture["traces"]
    assert sum(len(trace["actions"]) for trace in traces) > 200
    assert max(trace["states"][-1][0] for trace in traces) > 100


def test_gae_matches_a_hand_worked_case() -> None:
    torch = pytest.importorskip("torch")
    from rl.ppo import compute_gae

    advantages, returns = compute_gae(
        rewards=torch.tensor([[1.0], [2.0]]),
        values=torch.tensor([[0.5], [1.0]]),
        dones=torch.tensor([[0.0], [1.0]]),
        next_values=torch.tensor([9.0]),
        gamma=0.5,
        gae_lambda=0.5,
    )
    # t=1 ends the run: 2 - 1 = 1. t=0: (1 + 0.5 * 1 - 0.5) + 0.25 * 1 = 1.25.
    np.testing.assert_allclose(advantages.numpy(), [[1.25], [1.0]])
    np.testing.assert_allclose(returns.numpy(), [[1.75], [2.0]])


def test_tiny_ppo_run_updates_the_network() -> None:
    torch = pytest.importorskip("torch")
    from rl.ppo import PPOConfig, train

    config = PPOConfig(
        total_steps=64,
        num_envs=2,
        rollout_steps=16,
        minibatch_size=16,
        ppo_epochs=1,
        early_steps=32,
        learning_steps=64,
        eval_every=32,
        eval_games=1,
        eval_max_ticks=40,
        max_seconds=120.0,
    )
    result = train(config, torch.device("cpu"))
    assert list(result.checkpoints) == [
        "gen0-untrained.bin",
        "gen1-early.bin",
        "gen2-learning.bin",
        "gen3-master.bin",
    ]
    assert result.checkpoints["gen0-untrained.bin"] != result.checkpoints["gen2-learning.bin"]
    generations = result.manifest["generations"]
    assert [entry["steps"] for entry in generations[:3]] == [0, 32, 64]
    assert set(generations[0]) == {
        "id",
        "label",
        "subtitle",
        "file",
        "steps",
        "avgScore",
        "maxScore",
        "avgStars",
        "avgStage",
    }
