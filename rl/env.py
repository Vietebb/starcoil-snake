"""Python port of ``src/game/engine.ts`` (Classic mode) as an RL environment.

The port consumes the same mulberry32 random stream in the same order as the
TypeScript engine, so a seed plus a list of actions replays identically in both
(see ``rl/parity.py`` and ``tests/ai.test.ts``). Purely cosmetic state such as
particles, shake and hit-stop is left out.

One environment step is one grid step of the serpent: the timers advance by the
length of the step, then the serpent moves.

The agent gets no hints. It sees the board, and its reward is the change in
score divided by 100, less a small time penalty on every step taken below
8,000 points, plus 2.0 for reaching that target, with -1 on death or
starvation (too long without scoring).
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

# --------------------------------------------------------------------------
# Constants mirrored from src/game/types.ts, engine.ts and themes.ts
# --------------------------------------------------------------------------

COLS = 28
ROWS = 20
CELLS = COLS * ROWS

UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3
ACTIONS = ("up", "right", "down", "left")

POWER_UP_ORDER = (
    "gravity",
    "phase",
    "slow",
    "gemini",
    "shield",
    "trim",
    "nova",
    "starfall",
    "wormhole",
)

# None means "held until used".
POWER_DURATIONS: dict[str, Optional[float]] = {
    "gravity": 10000.0,
    "phase": 8000.0,
    "slow": 8000.0,
    "gemini": 12000.0,
    "shield": None,
    "starfall": 7000.0,
    "wormhole": 12000.0,
}

BASE_TICK_MS = 132.0
MIN_TICK_MS = 86.0
TICK_STEP_MS = 5.0
COMBO_WINDOW_MS = 5200.0
START_ASTEROIDS = 2
ASTEROIDS_PER_STAGE = 2
MAX_ASTEROIDS = 16
WAVE_INTERVAL_MS = 28000.0
METEOR_GAP_MS = 850.0

BASE_POINTS = {"star": 10, "golden": 50, "bonus": 10, "crystal": 5}
FOOD_TTL: dict[str, Optional[float]] = {
    "star": None,
    "golden": 9000.0,
    "bonus": 6500.0,
    "crystal": 9000.0,
}

START_LENGTH = 5
MIN_LENGTH = 3
STARS_PER_STAGE = 10
STARS_PER_POWER = 5
COMBO_PER_GOLDEN = 5
MAX_MULTIPLIER = 5
STAGE_COUNT = 8
SAFE_HAZARD_DISTANCE = 4
SAFE_FORWARD_CELLS = 4
FOOD_HEAD_DISTANCE = 4
SLOW_TIME_SCALE = 0.6
GRAVITY_RADIUS = 8
NOVA_RADIUS = 7
TRIM_RATIO = 0.4
SHIELD_GRACE_MS = 900.0

ORB_TTL = 14000.0
METEOR_TTL = 13000.0
TELEGRAPH_MS = 1700.0
WAVE_WARNING_MS = 2400.0
WAVE_ACTIVE_MS = 7000.0
STARFALL_GAP_MS = 550.0
MAX_BONUS_STARS = 10

# --------------------------------------------------------------------------
# Observation layout, mirrored in src/ai/observation.ts
# --------------------------------------------------------------------------

GRID_CHANNELS = 16
GRID_SHAPE = (GRID_CHANNELS, ROWS, COLS)
GRID_SIZE = GRID_CHANNELS * CELLS
SCALAR_COUNT = 14

CH_HEAD = 0
CH_BODY = 1
CH_STAR = 2
CH_GOLDEN = 3
CH_CRYSTAL = 4
CH_ASTEROID = 5
CH_TELEGRAPH = 6
CH_POWER = 7

# Bonus stars from a starfall score exactly like normal stars, so they share a channel.
FOOD_CHANNEL = {
    "star": CH_STAR,
    "bonus": CH_STAR,
    "golden": CH_GOLDEN,
    "crystal": CH_CRYSTAL,
}
TIMER_ORDER = ("gravity", "phase", "slow", "gemini", "shield", "starfall", "wormhole")
BODY_TAIL_VALUE = 0.15
LENGTH_SCALE = 60

TARGET_SCORE = 8000
TIME_PENALTY = 0.0025
TARGET_BONUS = 2.0
STARVATION_PENALTY = 1.0
MAX_STEPS_WITHOUT_SCORE = 180

Observation = dict[str, np.ndarray]

# --------------------------------------------------------------------------
# Precomputed geometry. A cell is the integer ``y * COLS + x``.
# --------------------------------------------------------------------------

_VECTORS = ((0, -1), (1, 0), (0, 1), (-1, 0))
_X = tuple(cell % COLS for cell in range(CELLS))
_Y = tuple(cell // COLS for cell in range(CELLS))


def cell_at(x: int, y: int) -> int:
    return y * COLS + x


def _build_neighbours(wrap: bool) -> tuple[tuple[int, ...], ...]:
    table = []
    for dx, dy in _VECTORS:
        row = []
        for cell in range(CELLS):
            x, y = _X[cell] + dx, _Y[cell] + dy
            if 0 <= x < COLS and 0 <= y < ROWS:
                row.append(cell_at(x, y))
            else:
                row.append(cell_at(x % COLS, y % ROWS) if wrap else -1)
        table.append(tuple(row))
    return tuple(table)


# NEIGHBOUR[direction][cell] is -1 outside the frame; WRAPPED crosses the edges.
NEIGHBOUR = _build_neighbours(wrap=False)
WRAPPED = _build_neighbours(wrap=True)

_XS = np.arange(CELLS) % COLS
_YS = np.arange(CELLS) // COLS
_BASE_EXITS = np.array(
    [sum(NEIGHBOUR[d][cell] >= 0 for d in range(4)) for cell in range(CELLS)], dtype=np.int64
)

_MASK = 0xFFFFFFFF


def _body_gradient(segments: int) -> np.ndarray:
    """Tail-first body values: 0.15 at the tail tip rising to 1.0 at the neck."""
    span = max(1, segments - 1)
    return np.array(
        [1.0 - (1.0 - BODY_TAIL_VALUE) * (i / span) for i in range(segments - 1, -1, -1)],
        dtype=np.float32,
    )


_BODY_GRADIENTS = [_body_gradient(n) for n in range(CELLS + 1)]


# --------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------


class Food:
    __slots__ = ("kind", "cell", "ttl")

    def __init__(self, kind: str, cell: int) -> None:
        self.kind = kind
        self.cell = cell
        self.ttl = FOOD_TTL[kind]


class Orb:
    __slots__ = ("kind", "cell", "ttl")

    def __init__(self, kind: str, cell: int) -> None:
        self.kind = kind
        self.cell = cell
        self.ttl = ORB_TTL


class Asteroid:
    __slots__ = ("cell", "ttl")

    def __init__(self, cell: int, ttl: Optional[float] = None) -> None:
        self.cell = cell
        self.ttl = ttl


class Telegraph:
    __slots__ = ("cell", "source", "remaining")

    def __init__(self, cell: int, source: str) -> None:
        self.cell = cell
        self.source = source
        self.remaining = TELEGRAPH_MS


class StarcoilGame:
    """The Classic simulation. Method names follow ``engine.ts``."""

    def __init__(self, seed: int = 1) -> None:
        self.rng_seed = seed & _MASK
        self.start()

    def random(self) -> float:
        """mulberry32, bit-identical to ``random()`` in engine.ts."""
        s = self.rng_seed = (self.rng_seed + 0x6D2B79F5) & _MASK
        t = ((s ^ (s >> 15)) * (s | 1)) & _MASK
        t = ((t + (t ^ (t >> 7)) * (t | 61)) & _MASK) ^ t
        return (t ^ (t >> 14)) / 4294967296

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        """Begin a fresh run. The random stream carries on, as in the browser."""
        head = cell_at(COLS // 3, ROWS // 2)
        self.snake: list[int] = [head - i for i in range(START_LENGTH)]
        self.direction = RIGHT
        self.pending_growth = 0
        self.grace_ms = 0.0
        self.foods: list[Food] = []
        self.orbs: list[Orb] = []
        self.power_bag: list[str] = []
        # Remaining milliseconds by kind; None while a shield is held.
        self.powers: dict[str, Optional[float]] = {}
        self.power_meter = 0
        self.starfall_spawn_in = 0.0
        self.asteroids: list[Asteroid] = []
        self.telegraphs: list[Telegraph] = []
        self.wave_kind: Optional[str] = None
        self.wave_active = False
        self.wave_remaining = 0.0
        self.wave_next_spawn = 0.0
        self.next_wave_in = WAVE_INTERVAL_MS
        self.wave_count = 0
        self.score = 0
        self.stars_eaten = 0
        self.stage = 0
        self.combo_count = 0
        self.combo_multiplier = 1
        self.combo_remaining = 0.0
        self.max_combo = 0
        self.death_cause: Optional[str] = None

        self.spawn_food("star")
        for _ in range(START_ASTEROIDS):
            self.telegraph_hazard("asteroid")

    @property
    def dead(self) -> bool:
        return self.death_cause is not None

    def is_ghost(self) -> bool:
        return self.grace_ms > 0 or "phase" in self.powers

    def tick_ms(self) -> float:
        base = max(MIN_TICK_MS, BASE_TICK_MS - TICK_STEP_MS * self.stage)
        return base / SLOW_TIME_SCALE if "slow" in self.powers else base

    # -- placement ---------------------------------------------------------

    def distance_to_head(self, cell: int) -> int:
        head = self.snake[0]
        dx = abs(_X[cell] - _X[head])
        dy = abs(_Y[cell] - _Y[head])
        if "wormhole" in self.powers:
            dx = min(dx, COLS - dx)
            dy = min(dy, ROWS - dy)
        return dx + dy

    def forward_cells(self, count: int = SAFE_FORWARD_CELLS) -> list[int]:
        table = (WRAPPED if "wormhole" in self.powers else NEIGHBOUR)[self.direction]
        cells: list[int] = []
        cursor = self.snake[0]
        for _ in range(count):
            cursor = table[cursor]
            if cursor < 0:
                break
            cells.append(cursor)
        return cells

    def occupied(self) -> set[int]:
        taken = set(self.snake)
        for group in (self.foods, self.orbs, self.asteroids, self.telegraphs):
            for item in group:
                taken.add(item.cell)
        return taken

    def pick_empty_cell(self, min_head_distance: int) -> Optional[int]:
        free = np.ones(CELLS, dtype=bool)
        free[list(self.occupied())] = False

        head = self.snake[0]
        dx = np.abs(_XS - _X[head])
        dy = np.abs(_YS - _Y[head])
        if "wormhole" in self.powers:
            dx = np.minimum(dx, COLS - dx)
            dy = np.minimum(dy, ROWS - dy)

        exits = _BASE_EXITS.copy()
        blockers = {rock.cell for rock in self.asteroids}
        blockers.update(mark.cell for mark in self.telegraphs)
        for cell in blockers:
            for table in NEIGHBOUR:
                if table[cell] >= 0:
                    exits[table[cell]] -= 1

        pool = np.flatnonzero(free & (dx + dy >= min_head_distance) & (exits >= 2))
        if pool.size == 0:
            pool = np.flatnonzero(free)
            if pool.size == 0:
                return None
        return int(pool[int(self.random() * pool.size)])

    def place_food(self, kind: str, cell: int) -> Food:
        food = Food(kind, cell)
        self.foods.append(food)
        return food

    def spawn_food(self, kind: str) -> Optional[Food]:
        cell = self.pick_empty_cell(FOOD_HEAD_DISTANCE)
        return None if cell is None else self.place_food(kind, cell)

    def _draw_from_bag(self) -> str:
        if not self.power_bag:
            bag = list(POWER_UP_ORDER)
            for i in range(len(bag) - 1, 0, -1):
                j = int(self.random() * (i + 1))
                bag[i], bag[j] = bag[j], bag[i]
            self.power_bag = bag
        return self.power_bag.pop()

    def spawn_orb(self, kind: Optional[str] = None, at: Optional[int] = None) -> Optional[Orb]:
        cell = self.pick_empty_cell(FOOD_HEAD_DISTANCE) if at is None else at
        if cell is None:
            return None
        orb = Orb(kind or self._draw_from_bag(), cell)
        self.orbs.append(orb)
        return orb

    def is_hazard_cell_safe(self, cell: int) -> bool:
        """Never within four cells of the head, in the four ahead, or on anything else."""
        if self.distance_to_head(cell) <= SAFE_HAZARD_DISTANCE:
            return False
        if cell in self.forward_cells():
            return False
        return cell not in self.occupied()

    def _is_hazard_cell_kind(self, cell: int) -> bool:
        x, y = _X[cell], _Y[cell]
        for group in (self.foods, self.orbs):
            for item in group:
                if abs(_X[item.cell] - x) + abs(_Y[item.cell] - y) == 1:
                    return False
        nearby = 0
        for group in (self.asteroids, self.telegraphs):
            for item in group:
                if max(abs(_X[item.cell] - x), abs(_Y[item.cell] - y)) == 1:
                    nearby += 1
        return nearby < 2

    def telegraph_hazard(self, source: str) -> Optional[Telegraph]:
        if len(self.asteroids) + len(self.telegraphs) >= MAX_ASTEROIDS:
            return None
        for _ in range(80):
            x = int(self.random() * COLS)
            y = int(self.random() * ROWS)
            cell = cell_at(x, y)
            if not self.is_hazard_cell_safe(cell) or not self._is_hazard_cell_kind(cell):
                continue
            self.random()  # The engine draws a cosmetic rock seed here.
            mark = Telegraph(cell, source)
            self.telegraphs.append(mark)
            return mark
        return None

    def _land_telegraph(self, mark: Telegraph) -> None:
        # Checked again on impact, because the serpent has moved since the warning.
        if not self.is_hazard_cell_safe(mark.cell):
            if mark.source == "asteroid":
                self.telegraph_hazard("asteroid")
            return
        self.asteroids.append(
            Asteroid(mark.cell, METEOR_TTL if mark.source == "meteor" else None)
        )

    # -- power-ups ---------------------------------------------------------

    def activate_power(self, kind: str) -> None:
        if kind == "trim":
            self._trim_tail()
        elif kind == "nova":
            self._nova_blast()
        else:
            self.powers[kind] = POWER_DURATIONS[kind]
            if kind == "starfall":
                self.starfall_spawn_in = 0.0

    def _trim_tail(self) -> None:
        length = len(self.snake)
        cut = min(int(length * TRIM_RATIO), length - MIN_LENGTH)
        if cut <= 0:
            return
        removed = self.snake[length - cut :]
        del self.snake[length - cut :]
        self.pending_growth = 0
        taken = self.occupied()
        for cell in removed:
            if cell not in taken:
                taken.add(cell)
                self.place_food("crystal", cell)

    def _nova_blast(self) -> None:
        head_x, head_y = _X[self.snake[0]], _Y[self.snake[0]]

        def in_range(cell: int) -> bool:
            dx, dy = _X[cell] - head_x, _Y[cell] - head_y
            return dx * dx + dy * dy <= NOVA_RADIUS * NOVA_RADIUS

        destroyed = [rock for rock in self.asteroids if in_range(rock.cell)]
        self.asteroids = [rock for rock in self.asteroids if not in_range(rock.cell)]
        self.telegraphs = [mark for mark in self.telegraphs if not in_range(mark.cell)]
        for rock in destroyed:
            self._leave_crystal(rock.cell)

    def _leave_crystal(self, cell: int) -> None:
        if cell not in self.occupied():
            self.place_food("crystal", cell)

    def _apply_gravity(self) -> None:
        head = self.snake[0]
        head_x, head_y = _X[head], _Y[head]
        for food in list(self.foods):
            x, y = _X[food.cell], _Y[food.cell]
            dx, dy = head_x - x, head_y - y
            if abs(dx) + abs(dy) > GRAVITY_RADIUS:
                continue
            along_x = cell_at(x + (dx > 0) - (dx < 0), y)
            along_y = cell_at(x, y + (dy > 0) - (dy < 0))
            options = (along_x, along_y) if abs(dx) >= abs(dy) else (along_y, along_x)
            for target in options:
                if target == food.cell:
                    continue
                if target == head or target not in self.occupied():
                    food.cell = target
                    if target == head:
                        self._collect_food(food)
                    break

    # -- scoring -----------------------------------------------------------

    def _lose_combo(self) -> None:
        self.combo_count = 0
        self.combo_multiplier = 1
        self.combo_remaining = 0.0

    def _collect_food(self, food: Food) -> None:
        self.foods.remove(food)
        is_star = food.kind != "crystal"
        if is_star:
            self.combo_count += 1
            self.combo_multiplier = min(MAX_MULTIPLIER, 1 + self.combo_count // 2)
            self.combo_remaining = COMBO_WINDOW_MS
            self.max_combo = max(self.max_combo, self.combo_count)
        elif self.combo_count > 0:
            self.combo_remaining = min(
                COMBO_WINDOW_MS, self.combo_remaining + COMBO_WINDOW_MS * 0.25
            )

        gemini = 2 if "gemini" in self.powers else 1
        self.score += BASE_POINTS[food.kind] * self.combo_multiplier * gemini
        if not is_star:
            return

        self.stars_eaten += 1
        if food.kind != "bonus":
            self.pending_growth += 1
        if food.kind == "star":
            self.spawn_food("star")
        if self.combo_count % COMBO_PER_GOLDEN == 0:
            self.spawn_food("golden")

        self.power_meter += 1
        if self.power_meter >= STARS_PER_POWER:
            self.power_meter = 0
            self.spawn_orb()

        if self.stars_eaten % STARS_PER_STAGE == 0:
            self.stage += 1
            for _ in range(ASTEROIDS_PER_STAGE):
                self.telegraph_hazard("asteroid")

    # -- movement ----------------------------------------------------------

    def _hits_body(self, cell: int) -> bool:
        # The tail tip moves away this step unless the serpent is growing.
        if self.pending_growth > 0:
            return cell in self.snake
        return cell in self.snake[:-1]

    def _spend_shield(self) -> bool:
        if "shield" not in self.powers:
            return False
        del self.powers["shield"]
        self.grace_ms = SHIELD_GRACE_MS
        return True

    def _deflect_along_wall(self) -> Optional[tuple[int, int]]:
        """Turn along the wall toward the side with more room: (direction, cell)."""
        sides = (UP, DOWN) if self.direction in (LEFT, RIGHT) else (LEFT, RIGHT)
        ghost = self.is_ghost()
        rocks = {rock.cell for rock in self.asteroids}
        best: Optional[tuple[int, int]] = None
        best_room = -1
        for direction in sides:
            table = NEIGHBOUR[direction]
            first = table[self.snake[0]]
            if first < 0 or (not ghost and self._hits_body(first)):
                continue
            room = 0
            cursor = first
            while cursor >= 0 and not self._hits_body(cursor) and cursor not in rocks:
                room += 1
                cursor = table[cursor]
            if room > best_room:
                best, best_room = (direction, first), room
        return best

    def advance_tick(self, turn: Optional[int] = None) -> None:
        """Move one cell. Repeats and reversals are ignored, as for a human player."""
        if turn is not None and turn != (self.direction + 2) % 4:
            self.direction = turn

        head = self.snake[0]
        target = NEIGHBOUR[self.direction][head]
        if target < 0:
            if "wormhole" in self.powers:
                target = WRAPPED[self.direction][head]
            else:
                deflection = self._deflect_along_wall() if self._spend_shield() else None
                if deflection is None:
                    self.death_cause = "wall"
                    return
                self.direction, target = deflection

        rock = next((item for item in self.asteroids if item.cell == target), None)
        if rock is not None and not self.is_ghost():
            if not self._spend_shield():
                self.death_cause = "asteroid"
                return
            self.asteroids.remove(rock)
            self._leave_crystal(target)

        if not self.is_ghost() and self._hits_body(target) and not self._spend_shield():
            self.death_cause = "self"
            return

        self.snake.insert(0, target)
        if self.pending_growth > 0:
            self.pending_growth -= 1
        else:
            self.snake.pop()

        for food in [item for item in self.foods if item.cell == target]:
            self._collect_food(food)
        orb = next((item for item in self.orbs if item.cell == target), None)
        if orb is not None:
            self.orbs.remove(orb)
            self.activate_power(orb.kind)
        if "gravity" in self.powers:
            self._apply_gravity()
        if not any(food.kind == "star" for food in self.foods):
            self.spawn_food("star")

    # -- timers ------------------------------------------------------------

    def _drop_bonus_star(self) -> None:
        if sum(food.kind == "bonus" for food in self.foods) < MAX_BONUS_STARS:
            self.spawn_food("bonus")

    def start_wave(self, kind: str) -> None:
        self.wave_kind = kind
        self.wave_active = False
        self.wave_remaining = WAVE_WARNING_MS
        self.wave_next_spawn = 0.0
        self.wave_count += 1

    def _update_wave(self, dt: float) -> None:
        if self.wave_kind is None:
            self.next_wave_in -= dt
            if self.next_wave_in <= 0:
                self.start_wave("starfall" if self.wave_count % 2 == 0 else "meteor")
            return

        self.wave_remaining -= dt
        if not self.wave_active:
            if self.wave_remaining <= 0:
                self.wave_active = True
                self.wave_remaining = WAVE_ACTIVE_MS
                self.wave_next_spawn = 0.0
            return

        self.wave_next_spawn -= dt
        if self.wave_next_spawn <= 0:
            if self.wave_kind == "meteor":
                self.telegraph_hazard("meteor")
                self.wave_next_spawn += METEOR_GAP_MS
            else:
                self._drop_bonus_star()
                self.wave_next_spawn += STARFALL_GAP_MS
        if self.wave_remaining <= 0:
            self.wave_kind = None
            self.next_wave_in = WAVE_INTERVAL_MS * (0.85 + self.random() * 0.3)

    def update_timers(self, dt: float) -> None:
        # Slow Time stretches every other timer, but always runs out in real time itself.
        scaled = dt * SLOW_TIME_SCALE if "slow" in self.powers else dt
        self.grace_ms = max(0.0, self.grace_ms - dt)

        if "starfall" in self.powers:
            self.starfall_spawn_in -= scaled
            if self.starfall_spawn_in <= 0:
                self._drop_bonus_star()
                self.starfall_spawn_in += STARFALL_GAP_MS

        for kind, remaining in list(self.powers.items()):
            if remaining is None:
                continue
            remaining -= dt if kind == "slow" else scaled
            if remaining <= 0:
                del self.powers[kind]
            else:
                self.powers[kind] = remaining

        if self.combo_count > 0:
            self.combo_remaining -= scaled
            if self.combo_remaining <= 0:
                self._lose_combo()

        for food in self.foods:
            if food.ttl is not None:
                food.ttl -= scaled
        self.foods = [food for food in self.foods if food.ttl is None or food.ttl > 0]

        if self.orbs:
            for orb in self.orbs:
                orb.ttl -= scaled
            self.orbs = [orb for orb in self.orbs if orb.ttl > 0]

        for rock in self.asteroids:
            if rock.ttl is not None:
                rock.ttl -= scaled
        self.asteroids = [rock for rock in self.asteroids if rock.ttl is None or rock.ttl > 0]

        if self.telegraphs:
            for mark in self.telegraphs:
                mark.remaining -= scaled
            landing = [mark for mark in self.telegraphs if mark.remaining <= 0]
            if landing:
                self.telegraphs = [mark for mark in self.telegraphs if mark.remaining > 0]
                for mark in landing:
                    self._land_telegraph(mark)

        self._update_wave(scaled)

    def advance(self, action: int) -> None:
        """One full grid step: timers first, then movement, like ``stepGame``."""
        self.update_timers(self.tick_ms())
        self.advance_tick(action)

    # -- observation -------------------------------------------------------

    def write_observation(self, flat_grid: np.ndarray, scalars: np.ndarray) -> None:
        """Fill a flat ``float32[16 * 20 * 28]`` grid and ``float32[14]`` scalars in place."""
        flat_grid.fill(0.0)
        scalars.fill(0.0)

        snake = self.snake
        flat_grid[CH_HEAD * CELLS + snake[0]] = 1.0
        # Tail first, so where a phasing body overlaps itself the newer segment wins.
        body = np.array(snake[:0:-1], dtype=np.int64)
        gradient = (
            _BODY_GRADIENTS[body.size]
            if body.size < len(_BODY_GRADIENTS)
            else _body_gradient(body.size)
        )
        flat_grid[CH_BODY * CELLS + body] = gradient

        for food in self.foods:
            flat_grid[FOOD_CHANNEL[food.kind] * CELLS + food.cell] = 1.0
        for rock in self.asteroids:
            flat_grid[CH_ASTEROID * CELLS + rock.cell] = 1.0
        for mark in self.telegraphs:
            flat_grid[CH_TELEGRAPH * CELLS + mark.cell] = min(
                1.0, max(0.0, 1.0 - mark.remaining / TELEGRAPH_MS)
            )
        for orb in self.orbs:
            flat_grid[(CH_POWER + POWER_UP_ORDER.index(orb.kind)) * CELLS + orb.cell] = 1.0

        scalars[self.direction] = 1.0
        for kind, remaining in self.powers.items():
            duration = POWER_DURATIONS[kind]
            scalars[4 + TIMER_ORDER.index(kind)] = (
                1.0
                if remaining is None or duration is None
                else min(1.0, max(0.0, remaining / duration))
            )
        if self.combo_count > 0:
            scalars[11] = min(1.0, max(0.0, self.combo_remaining / COMBO_WINDOW_MS))
        scalars[12] = (self.stage % STAGE_COUNT) / STAGE_COUNT
        scalars[13] = min(len(snake), LENGTH_SCALE) / LENGTH_SCALE


# --------------------------------------------------------------------------
# Environments
# --------------------------------------------------------------------------


class StarcoilEnv:
    """Single environment with a Gymnasium-style ``reset`` / ``step`` interface."""

    def __init__(
        self, seed: int = 1, max_steps_without_score: int = MAX_STEPS_WITHOUT_SCORE
    ) -> None:
        self.max_steps_without_score = max_steps_without_score
        self.game = StarcoilGame(seed)
        self.steps = 0
        self.steps_without_score = 0

    def restart(self) -> None:
        """Start the next run without building an observation."""
        self.game.start()
        self.steps = 0
        self.steps_without_score = 0

    def reset(self, seed: Optional[int] = None) -> Observation:
        """Start a run. Without a seed, the current random stream carries on."""
        if seed is not None:
            self.game.rng_seed = seed & _MASK
        self.restart()
        return self.observe()

    def observe(self) -> Observation:
        grid = np.zeros(GRID_SHAPE, dtype=np.float32)
        scalars = np.zeros(SCALAR_COUNT, dtype=np.float32)
        self.game.write_observation(grid.reshape(-1), scalars)
        return {"grid": grid, "scalars": scalars}

    def advance(self, action: int) -> tuple[float, bool, bool]:
        """Play one step and return ``(reward, terminated, truncated)``."""
        game = self.game
        if game.dead:
            raise RuntimeError("The run is over; call reset() first.")
        if not 0 <= action < 4:
            raise ValueError(f"Action must be 0-3, got {action!r}")
        before = game.score
        game.advance(int(action))
        gained = game.score - before

        self.steps += 1
        self.steps_without_score = 0 if gained > 0 else self.steps_without_score + 1
        starved = False
        if not game.dead and self.steps_without_score >= self.max_steps_without_score:
            starved = True
            game.death_cause = "starve"
        terminated = game.dead
        truncated = False
        reward = gained / 100.0
        if before < TARGET_SCORE:
            reward -= TIME_PENALTY
            if game.score >= TARGET_SCORE:
                reward += TARGET_BONUS
        if terminated:
            reward -= STARVATION_PENALTY if starved else 1.0
        return reward, terminated, truncated

    def step(self, action: int) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        reward, terminated, truncated = self.advance(action)
        return self.observe(), reward, terminated, truncated, self.info()

    def info(self) -> dict[str, Any]:
        game = self.game
        return {
            "score": game.score,
            "stars": game.stars_eaten,
            "stage": game.stage,
            "length": len(game.snake),
            "max_combo": game.max_combo,
            "steps": self.steps,
            "cause": game.death_cause,
        }


class VecStarcoilEnv:
    """Synchronous batch of environments that restart themselves when a run ends.

    ``step`` returns observations of the *next* run for finished environments. Each
    entry of ``infos`` describes one finished run; when that run was truncated it
    also holds ``final_observation``, so a trainer can bootstrap from it.

    The returned observation arrays are reused by the next ``step`` or ``reset``.
    """

    def __init__(
        self,
        num_envs: int,
        seed: int = 1,
        max_steps_without_score: int = MAX_STEPS_WITHOUT_SCORE,
    ) -> None:
        self.num_envs = num_envs
        self.envs = [
            StarcoilEnv(seed + 7919 * i, max_steps_without_score) for i in range(num_envs)
        ]
        self.grid = np.zeros((num_envs, *GRID_SHAPE), dtype=np.float32)
        self.scalars = np.zeros((num_envs, SCALAR_COUNT), dtype=np.float32)
        self._flat = self.grid.reshape(num_envs, GRID_SIZE)
        self._write_all()

    def _write_all(self) -> None:
        for i, env in enumerate(self.envs):
            env.game.write_observation(self._flat[i], self.scalars[i])

    def _observation(self) -> Observation:
        return {"grid": self.grid, "scalars": self.scalars}

    def reset(self) -> Observation:
        for env in self.envs:
            env.restart()
        self._write_all()
        return self._observation()

    def step(
        self, actions: np.ndarray
    ) -> tuple[Observation, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        terminated = np.zeros(self.num_envs, dtype=bool)
        truncated = np.zeros(self.num_envs, dtype=bool)
        infos: list[dict[str, Any]] = []
        for i, (env, action) in enumerate(zip(self.envs, np.asarray(actions).tolist())):
            rewards[i], terminated[i], truncated[i] = env.advance(action)
            if terminated[i] or truncated[i]:
                info = env.info()
                info["index"] = i
                info["truncated"] = bool(truncated[i])
                if truncated[i]:
                    info["final_observation"] = env.observe()
                infos.append(info)
                env.restart()
            env.game.write_observation(self._flat[i], self.scalars[i])
        return self._observation(), rewards, terminated, truncated, infos
