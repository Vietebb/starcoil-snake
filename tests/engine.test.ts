import { describe, expect, it } from 'vitest';

import { chooseDirection } from '../src/game/attract.ts';
import {
  DIFFICULTIES,
  MAX_MULTIPLIER,
  MIN_LENGTH,
  NOVA_RADIUS,
  SAFE_FORWARD_CELLS,
  SAFE_HAZARD_DISTANCE,
  SHIELD_GRACE_MS,
  SLOW_TIME_SCALE,
  STARS_PER_STAGE,
  START_LENGTH,
  activatePower,
  advanceTick,
  comboMultiplier,
  createGame,
  directionVector,
  drainEvents,
  forwardCells,
  getStageProgress,
  getTickMs,
  hasPower,
  isHazardCellSafe,
  placeFood,
  queueDirection,
  scoreFor,
  setDifficulty,
  spawnOrb,
  startGame,
  stepGame,
  telegraphHazard,
  togglePause,
} from '../src/game/engine.ts';
import { POWER_UPS, getStageLabel } from '../src/game/themes.ts';
import {
  COLS,
  DIFFICULTY_IDS,
  POWER_UP_IDS,
  ROWS,
  type Asteroid,
  type Cell,
  type DifficultyId,
  type Direction,
  type FoodKind,
  type GameEvent,
  type GameState,
} from '../src/game/types.ts';

/* ------------------------------------------------------------------ */
/* Helpers                                                             */
/* ------------------------------------------------------------------ */

/** A run with an empty board, so each test controls everything on it. */
function openRun(difficulty: DifficultyId = 'classic', seed = 7): GameState {
  const state = createGame({ seed, difficulty });
  startGame(state);
  clearBoard(state);
  drainEvents(state);
  return state;
}

function clearBoard(state: GameState): void {
  state.foods = [];
  state.orbs = [];
  state.asteroids = [];
  state.telegraphs = [];
}

function placeSnake(state: GameState, cells: Cell[], direction: Direction): void {
  state.snake = cells.map((cell) => ({ ...cell }));
  state.previous = cells.map((cell) => ({ ...cell }));
  state.direction = direction;
  state.inputQueue = [];
  state.pendingGrowth = 0;
}

/** A straight serpent heading right, with its head at (x, y). */
function layRight(state: GameState, x: number, y: number, length = START_LENGTH): void {
  placeSnake(
    state,
    Array.from({ length }, (_, i) => ({ x: x - i, y })),
    'right',
  );
}

function addAsteroid(state: GameState, cell: Cell): Asteroid {
  const rock: Asteroid = { ...cell, id: state.nextId, seed: 1, bornAt: state.clock, ttl: null };
  state.nextId += 1;
  state.asteroids.push(rock);
  return rock;
}

/** Put one item directly ahead of the serpent and eat it at (10, row). */
function eat(state: GameState, kind: FoodKind = 'star', row = 10): GameEvent[] {
  clearBoard(state);
  layRight(state, 9, row);
  placeFood(state, kind, { x: 10, y: row });
  drainEvents(state);
  advanceTick(state);
  return drainEvents(state);
}

function eatMany(state: GameState, count: number): GameEvent[] {
  return Array.from({ length: count }, () => eat(state)).flat();
}

const types = (events: GameEvent[]): string[] => events.map((event) => event.type);
const at = (x: number, y: number): Cell => ({ x, y });
const manhattan = (a: Cell, b: Cell): number => Math.abs(a.x - b.x) + Math.abs(a.y - b.y);

/** The head is at (10, 10) facing up and (11, 10) is part of the body, not the tail tip. */
const COIL: Cell[] = [at(10, 10), at(10, 11), at(11, 11), at(11, 10), at(11, 9), at(12, 9)];

/* ------------------------------------------------------------------ */
/* Tests                                                               */
/* ------------------------------------------------------------------ */

describe('input buffer', () => {
  it('rejects a reversal and a repeat of the current heading', () => {
    const state = openRun();
    expect(queueDirection(state, 'left')).toBe(false);
    expect(queueDirection(state, 'right')).toBe(false);
    expect(state.inputQueue).toEqual([]);
  });

  it('compares each turn with the last queued turn, not the current heading', () => {
    const state = openRun();
    expect(queueDirection(state, 'up')).toBe(true);
    expect(queueDirection(state, 'down')).toBe(false);
    expect(queueDirection(state, 'left')).toBe(true);
    expect(state.inputQueue).toEqual(['up', 'left']);
  });

  it('holds two turns at most', () => {
    const state = openRun();
    queueDirection(state, 'up');
    queueDirection(state, 'left');
    expect(queueDirection(state, 'down')).toBe(false);
    expect(state.inputQueue).toHaveLength(2);
  });

  it('plays a fast U-turn over two steps without crashing', () => {
    const state = openRun();
    layRight(state, 9, 10);
    queueDirection(state, 'up');
    queueDirection(state, 'left');
    advanceTick(state);
    expect(state.snake[0]).toEqual(at(9, 9));
    advanceTick(state);
    expect(state.snake[0]).toEqual(at(8, 9));
    expect(state.phase).toBe('playing');
  });

  it('ignores a reversal even if one reaches the queue', () => {
    const state = openRun();
    layRight(state, 9, 10);
    state.inputQueue = ['left'];
    advanceTick(state);
    expect(state.direction).toBe('right');
    expect(state.snake[0]).toEqual(at(10, 10));
  });

  it('ignores steering and time while paused', () => {
    const state = openRun();
    expect(togglePause(state)).toBe(true);
    expect(queueDirection(state, 'up')).toBe(false);
    const { clock, tickCount } = state;
    stepGame(state, 250);
    expect(state.clock).toBe(clock);
    expect(state.tickCount).toBe(tickCount);
    expect(togglePause(state)).toBe(false);
    expect(state.phase).toBe('playing');
  });
});

describe('difficulty', () => {
  it.each([
    ['chill', 10],
    ['classic', 10],
    ['comet', 13],
    ['hyper', 15],
  ] as const)('scores a first star on %s as %i', (difficulty, points) => {
    const state = openRun(difficulty);
    eat(state);
    expect(state.score).toBe(points);
  });

  it('starts faster on each harder setting', () => {
    const speeds = DIFFICULTY_IDS.map((id) => getTickMs(openRun(id)));
    expect(speeds).toEqual([...speeds].sort((a, b) => b - a));
    expect(new Set(speeds).size).toBe(DIFFICULTY_IDS.length);
  });

  it.each(DIFFICULTY_IDS)('speeds up each stage on %s, down to a floor', (id) => {
    const state = openRun(id);
    const { baseTickMs, tickStepMs, minTickMs } = DIFFICULTIES[id];
    expect(getTickMs(state)).toBe(baseTickMs);
    state.stage = 1;
    expect(getTickMs(state)).toBe(baseTickMs - tickStepMs);
    state.stage = 100;
    expect(getTickMs(state)).toBe(minTickMs);
  });

  it('moves one cell only once a full step of time has accumulated', () => {
    const state = openRun();
    layRight(state, 9, 10);
    stepGame(state, 131);
    expect(state.snake[0]).toEqual(at(9, 10));
    stepGame(state, 1);
    expect(state.snake[0]).toEqual(at(10, 10));
  });

  it('is locked during a run', () => {
    const state = createGame();
    expect(setDifficulty(state, 'hyper')).toBe(true);
    startGame(state);
    expect(setDifficulty(state, 'chill')).toBe(false);
    expect(state.difficulty).toBe('hyper');
  });

  it('on Chill, walls turn the serpent and rocks crumble, but its own body still ends the run', () => {
    const wall = openRun('chill');
    layRight(wall, COLS - 1, 10);
    advanceTick(wall);
    expect(wall.phase).toBe('playing');
    expect(wall.snake[0].x).toBe(COLS - 1);

    const rock = openRun('chill');
    layRight(rock, 9, 10);
    addAsteroid(rock, at(10, 10));
    advanceTick(rock);
    expect(rock.phase).toBe('playing');
    expect(rock.asteroids).toEqual([]);

    const self = openRun('chill');
    placeSnake(self, COIL, 'up');
    queueDirection(self, 'right');
    advanceTick(self);
    expect(self.death?.cause).toBe('self');
  });
});

describe('combo', () => {
  it('raises the multiplier every two stars up to the cap', () => {
    expect([0, 1, 2, 3, 4, 6, 8, 50].map(comboMultiplier)).toEqual([1, 1, 2, 2, 3, 4, 5, 5]);
    expect(MAX_MULTIPLIER).toBe(5);
  });

  it('applies the multiplier to each star and refills the bar', () => {
    const state = openRun();
    eat(state);
    state.combo.remaining = 100;
    eat(state);
    expect(state.score).toBe(10 + 20);
    expect(state.combo.remaining).toBe(state.combo.window);
  });

  it('drains to zero and resets the multiplier', () => {
    const state = openRun();
    eatMany(state, 4);
    expect(state.combo.multiplier).toBe(3);
    state.combo.remaining = 10;
    stepGame(state, 20);
    expect(state.combo).toMatchObject({ count: 0, multiplier: 1, remaining: 0 });
    expect(drainEvents(state)).toContainEqual({ type: 'comboLost', combo: 4 });
    expect(state.maxCombo).toBe(4);
  });

  it('lets crystals top up the bar without counting as a star', () => {
    const state = openRun();
    eat(state);
    state.combo.remaining = 1000;
    eat(state, 'crystal');
    expect(state.combo.count).toBe(1);
    expect(state.combo.remaining).toBe(1000 + state.combo.window * 0.25);
    expect(state.starsEaten).toBe(1);
  });

  it('spawns a golden star on every fifth consecutive star only', () => {
    const state = openRun();
    const spawnedAt: number[] = [];
    for (let star = 1; star <= 15; star += 1) {
      const spawned = types(eat(state)).includes('goldenSpawn');
      expect(state.foods.some((food) => food.kind === 'golden')).toBe(spawned);
      if (spawned) spawnedAt.push(star);
    }
    expect(spawnedAt).toEqual([5, 10, 15]);
  });

  it('pays more for a golden star than for a star at the same combo', () => {
    const state = openRun();
    expect(scoreFor(state, 'golden')).toBe(5 * scoreFor(state, 'star'));
    eat(state, 'golden');
    expect(state.score).toBe(50);
  });
});

describe('power meter and orbs', () => {
  it('spawns an orb on every fifth star and empties the meter', () => {
    const state = openRun();
    expect(types(eatMany(state, 4))).not.toContain('orbSpawn');
    expect(state.powerMeter).toBe(4);
    expect(types(eat(state))).toContain('orbSpawn');
    expect(state.powerMeter).toBe(0);
    expect(state.orbs).toHaveLength(1);
  });

  it('deals all nine powers before repeating one', () => {
    const state = openRun();
    const kinds = POWER_UP_IDS.map(() => spawnOrb(state)?.kind);
    expect(new Set(kinds)).toEqual(new Set(POWER_UP_IDS));
  });

  it.each(POWER_UP_IDS)('collects a %s orb by moving onto it', (kind) => {
    const state = openRun();
    layRight(state, 9, 10);
    spawnOrb(state, kind, at(10, 10));
    drainEvents(state);
    advanceTick(state);
    expect(state.orbs).toEqual([]);
    expect(drainEvents(state)).toContainEqual({ type: 'power', kind });
  });

  it.each(POWER_UP_IDS.filter((id) => POWER_UPS[id].durationMs !== null))(
    'runs %s for its full duration, then ends it',
    (kind) => {
      const state = openRun();
      activatePower(state, kind);
      const power = state.activePowers[0];
      expect(power.remaining).toBe(POWER_UPS[kind].durationMs);
      power.remaining = 5;
      drainEvents(state);
      stepGame(state, 20);
      expect(hasPower(state, kind)).toBe(false);
      expect(drainEvents(state)).toContainEqual({ type: 'powerEnd', kind });
    },
  );

  it('restarts the timer instead of stacking the same power', () => {
    const state = openRun();
    activatePower(state, 'gemini');
    state.activePowers[0].remaining = 100;
    activatePower(state, 'gemini');
    expect(state.activePowers).toHaveLength(1);
    expect(state.activePowers[0].remaining).toBe(POWER_UPS.gemini.durationMs);
  });
});

describe('power-up effects', () => {
  it('Gravity pulls nearby food one cell per step and leaves distant food alone', () => {
    const state = openRun();
    layRight(state, 9, 10);
    const near = placeFood(state, 'star', at(10, 14));
    const far = placeFood(state, 'crystal', at(25, 10));
    activatePower(state, 'gravity');
    advanceTick(state);
    expect(near).toMatchObject(at(10, 13));
    expect(far).toMatchObject(at(25, 10));
  });

  it('Phase passes through rocks and through its own body', () => {
    const rock = openRun();
    layRight(rock, 9, 10);
    addAsteroid(rock, at(10, 10));
    activatePower(rock, 'phase');
    advanceTick(rock);
    expect(rock.phase).toBe('playing');
    expect(rock.snake[0]).toEqual(at(10, 10));
    expect(rock.asteroids).toHaveLength(1);

    const body = openRun();
    placeSnake(body, COIL, 'up');
    activatePower(body, 'phase');
    queueDirection(body, 'right');
    advanceTick(body);
    expect(body.phase).toBe('playing');
    expect(body.snake[0]).toEqual(at(11, 10));
  });

  it('Slow Time slows the serpent and other timers, but not its own', () => {
    const state = openRun();
    const normal = getTickMs(state);
    eat(state);
    const golden = placeFood(state, 'golden', at(0, 0));
    const ttl = golden.ttl ?? 0;
    activatePower(state, 'slow');
    activatePower(state, 'gemini');
    expect(getTickMs(state)).toBeCloseTo(normal / SLOW_TIME_SCALE);
    stepGame(state, 100);
    const remaining = Object.fromEntries(state.activePowers.map((p) => [p.kind, p.remaining]));
    expect(remaining.slow).toBe(8000 - 100);
    expect(remaining.gemini).toBeCloseTo(12000 - 60);
    expect(golden.ttl).toBeCloseTo(ttl - 60);
    expect(state.combo.remaining).toBeCloseTo(state.combo.window - 60);
  });

  it('Gemini doubles points', () => {
    const state = openRun();
    activatePower(state, 'gemini');
    eat(state);
    expect(state.score).toBe(20);
  });

  it('Trim cuts 40% of the tail into crystals', () => {
    const state = openRun();
    layRight(state, 15, 10, 10);
    const tail = state.snake.slice(6);
    activatePower(state, 'trim');
    expect(state.snake).toHaveLength(6);
    expect(state.foods.map(({ kind, x, y }) => ({ kind, x, y }))).toEqual(
      tail.map((cell) => ({ kind: 'crystal', ...cell })),
    );
  });

  it('Trim never cuts below the minimum length', () => {
    const state = openRun();
    layRight(state, 9, 10, MIN_LENGTH + 1);
    activatePower(state, 'trim');
    expect(state.snake).toHaveLength(MIN_LENGTH);
    activatePower(state, 'trim');
    expect(state.snake).toHaveLength(MIN_LENGTH);
  });

  it('Nova turns rocks in range into crystals and spares the rest', () => {
    const state = openRun();
    layRight(state, 9, 10);
    addAsteroid(state, at(9 + NOVA_RADIUS, 10));
    addAsteroid(state, at(9, 6));
    const far = addAsteroid(state, at(9 + NOVA_RADIUS + 1, 10));
    activatePower(state, 'nova');
    expect(state.asteroids).toEqual([far]);
    expect(state.foods.map(({ kind, x, y }) => ({ kind, x, y }))).toEqual([
      { kind: 'crystal', ...at(9 + NOVA_RADIUS, 10) },
      { kind: 'crystal', ...at(9, 6) },
    ]);
  });

  it('Starfall rains short-lived bonus stars that score without adding length', () => {
    const state = openRun();
    layRight(state, 9, 10);
    activatePower(state, 'starfall');
    stepGame(state, 16);
    const bonus = state.foods.filter((food) => food.kind === 'bonus');
    expect(bonus).toHaveLength(1);
    expect(bonus[0].ttl).toBeGreaterThan(0);

    const run = openRun();
    eat(run, 'bonus');
    expect(run.score).toBe(10);
    expect(run.starsEaten).toBe(1);
    expect(run.pendingGrowth).toBe(0);
  });

  it.each([
    ['right', at(COLS - 1, 10), at(0, 10)],
    ['left', at(0, 10), at(COLS - 1, 10)],
    ['up', at(10, 0), at(10, ROWS - 1)],
    ['down', at(10, ROWS - 1), at(10, 0)],
  ] as const)('Wormhole wraps past the %s edge', (direction, from, to) => {
    const state = openRun();
    const { x, y } = directionVector(direction);
    placeSnake(
      state,
      Array.from({ length: 3 }, (_, i) => at(from.x - x * i, from.y - y * i)),
      direction,
    );
    activatePower(state, 'wormhole');
    advanceTick(state);
    expect(state.phase).toBe('playing');
    expect(state.snake[0]).toEqual(to);
  });
});

describe('shield', () => {
  it('is held until used', () => {
    const state = openRun();
    activatePower(state, 'shield');
    stepGame(state, 100);
    expect(state.activePowers).toEqual([{ kind: 'shield', remaining: null, duration: null }]);
  });

  it('bounces off a wall toward the side with more room, then is spent', () => {
    const state = openRun();
    layRight(state, COLS - 1, 10);
    activatePower(state, 'shield');
    drainEvents(state);
    advanceTick(state);
    expect(state.phase).toBe('playing');
    expect(state.direction).toBe('up');
    expect(state.snake[0]).toEqual(at(COLS - 1, 9));
    expect(hasPower(state, 'shield')).toBe(false);
    expect(state.graceMs).toBe(SHIELD_GRACE_MS);
    expect(drainEvents(state)).toContainEqual({ type: 'shieldHit', cause: 'wall' });
  });

  it('shatters an asteroid into a crystal and drives through it', () => {
    const state = openRun();
    layRight(state, 9, 10);
    addAsteroid(state, at(10, 10));
    activatePower(state, 'shield');
    drainEvents(state);
    advanceTick(state);
    const events = drainEvents(state);
    expect(state.phase).toBe('playing');
    expect(state.asteroids).toEqual([]);
    expect(state.snake[0]).toEqual(at(10, 10));
    expect(events).toContainEqual({ type: 'shieldHit', cause: 'asteroid' });
    expect(events).toContainEqual(expect.objectContaining({ type: 'eat', kind: 'crystal' }));
  });

  it('absorbs one crash only', () => {
    const state = openRun();
    activatePower(state, 'shield');
    placeSnake(state, COIL, 'up');
    queueDirection(state, 'right');
    advanceTick(state);
    expect(state.phase).toBe('playing');

    state.graceMs = 0;
    placeSnake(state, COIL, 'up');
    queueDirection(state, 'right');
    advanceTick(state);
    expect(state.phase).toBe('dying');
  });
});

describe('hazard fairness', () => {
  it('rejects cells near the head, ahead of it, occupied or off the board', () => {
    const state = openRun();
    layRight(state, 9, 10);
    placeFood(state, 'star', at(20, 3));
    spawnOrb(state, 'nova', at(21, 3));
    addAsteroid(state, at(22, 3));
    for (const cell of [
      at(9 + SAFE_HAZARD_DISTANCE, 10),
      at(9, 10 - SAFE_HAZARD_DISTANCE),
      at(11, 12),
      at(5, 10),
      at(20, 3),
      at(21, 3),
      at(22, 3),
      at(-1, 0),
      at(COLS, 0),
    ]) {
      expect(isHazardCellSafe(state, cell), JSON.stringify(cell)).toBe(false);
    }
    expect(isHazardCellSafe(state, at(9 + SAFE_HAZARD_DISTANCE + 1, 10))).toBe(true);
  });

  it('measures distance across the edges while a wormhole is open', () => {
    const state = openRun();
    layRight(state, COLS - 1, 10);
    expect(isHazardCellSafe(state, at(1, 10))).toBe(true);
    activatePower(state, 'wormhole');
    expect(isHazardCellSafe(state, at(1, 10))).toBe(false);
  });

  it('never telegraphs a hazard on an unsafe cell', () => {
    for (let seed = 1; seed <= 150; seed += 1) {
      const state = openRun('hyper', seed);
      layRight(state, 4 + (seed % (COLS - 4)), seed % ROWS);
      placeFood(state, 'star', at((seed * 5) % COLS, (seed + 7) % ROWS));
      const taken: Cell[] = [...state.snake, ...state.foods];
      for (let i = 0; i < 12; i += 1) {
        const mark = telegraphHazard(state, i % 2 === 0 ? 'asteroid' : 'meteor');
        if (!mark) continue;
        const spot = at(mark.x, mark.y);
        expect(manhattan(spot, state.snake[0])).toBeGreaterThan(SAFE_HAZARD_DISTANCE);
        expect(forwardCells(state)).not.toContainEqual(spot);
        expect(taken.map(({ x, y }) => at(x, y))).not.toContainEqual(spot);
        taken.push(spot);
      }
    }
  });

  it('cancels a meteor when the serpent has moved too close to the ring', () => {
    const state = openRun();
    layRight(state, 13, 10);
    state.telegraphs = [
      { ...at(16, 10), id: 900, source: 'meteor', seed: 1, remaining: 5, total: 1700 },
    ];
    stepGame(state, 10);
    expect(state.telegraphs).toEqual([]);
    expect(state.asteroids).toEqual([]);
  });

  it('keeps every landing fair through whole simulated runs', () => {
    let landings = 0;
    for (const seed of [3, 11, 29]) {
      const state = createGame({ seed, difficulty: 'hyper' });
      startGame(state);
      let known = new Set<number>();
      let plannedTick = -1;
      for (let i = 0; i < 6000; i += 1) {
        if (state.phase === 'gameover') {
          startGame(state);
          known = new Set();
          plannedTick = -1;
        }
        if (state.phase === 'playing' && plannedTick !== state.tickCount) {
          plannedTick = state.tickCount;
          queueDirection(state, chooseDirection(state));
        }
        // Landings resolve before the serpent moves, so compare with where it was.
        const head = { ...state.snake[0] };
        const vector = directionVector(state.direction);
        stepGame(state, 16);
        for (const rock of state.asteroids) {
          if (known.has(rock.id)) continue;
          known.add(rock.id);
          landings += 1;
          expect(manhattan(rock, head)).toBeGreaterThan(SAFE_HAZARD_DISTANCE);
          for (let step = 1; step <= SAFE_FORWARD_CELLS; step += 1) {
            const ahead = at(head.x + vector.x * step, head.y + vector.y * step);
            expect(at(rock.x, rock.y)).not.toEqual(ahead);
          }
        }
        drainEvents(state);
      }
    }
    expect(landings).toBeGreaterThan(10);
  });
});

describe('stages', () => {
  it('advances on every tenth star', () => {
    const state = openRun();
    expect(types(eatMany(state, STARS_PER_STAGE - 1))).not.toContain('stageUp');
    expect(state.stage).toBe(0);
    expect(getStageProgress(state)).toBe(9);

    expect(eat(state)).toContainEqual({ type: 'stageUp', stage: 1 });
    expect(state.stage).toBe(1);
    expect(getStageProgress(state)).toBe(0);
    expect(getTickMs(state)).toBe(DIFFICULTIES.classic.baseTickMs - DIFFICULTIES.classic.tickStepMs);
    expect(state.telegraphs).toHaveLength(DIFFICULTIES.classic.asteroidsPerStage);

    expect(eatMany(state, STARS_PER_STAGE)).toContainEqual({ type: 'stageUp', stage: 2 });
  });

  it('names the eight constellations and loops with a tier', () => {
    const names = Array.from({ length: 8 }, (_, stage) => getStageLabel(stage).name);
    expect(names).toEqual([
      'Serpens',
      'Draco',
      'Hydra',
      'Ophiuchus',
      'Cetus',
      'Scorpius',
      'Orion',
      'Phoenix',
    ]);
    expect(getStageLabel(1).full).toBe('II. Draco the Dragon');
    expect(getStageLabel(8).short).toBe('I. Serpens · Tier II');
  });
});

describe('constellation', () => {
  it('joins consecutive stars in the order they were eaten', () => {
    const state = openRun();
    for (const row of [10, 5, 15]) eat(state, 'star', row);
    const { nodes, edges } = state.constellation;
    expect(nodes.map(({ x, y }) => at(x, y))).toEqual([at(10, 10), at(10, 5), at(10, 15)]);
    expect(edges.map(({ a, b }) => [a, b])).toEqual([
      [at(10, 10), at(10, 5)],
      [at(10, 5), at(10, 15)],
    ]);
  });

  it('marks golden stars and skips crystals', () => {
    const state = openRun();
    eat(state, 'star', 10);
    eat(state, 'crystal', 5);
    eat(state, 'golden', 15);
    expect(state.constellation.nodes.map((node) => node.golden)).toEqual([false, true]);
    expect(state.constellation.edges).toHaveLength(1);
  });

  it('hands the finished figure over to fade when the stage changes', () => {
    const state = openRun();
    for (let i = 0; i < STARS_PER_STAGE; i += 1) eat(state, 'star', 3 + i);
    expect(state.constellation).toEqual({ nodes: [], edges: [] });
    expect(state.fadingConstellation?.nodes).toHaveLength(STARS_PER_STAGE);
    expect(state.fadingConstellation?.edges).toHaveLength(STARS_PER_STAGE - 1);
  });
});

describe('death', () => {
  function crashIntoWall(): GameState {
    const state = openRun();
    eat(state);
    layRight(state, COLS - 1, 10);
    drainEvents(state);
    advanceTick(state);
    return state;
  }

  it('reports what the serpent hit', () => {
    expect(crashIntoWall().death?.cause).toBe('wall');

    const rock = openRun();
    layRight(rock, 9, 10);
    addAsteroid(rock, at(10, 10));
    advanceTick(rock);
    expect(rock.death?.cause).toBe('asteroid');

    const self = openRun();
    placeSnake(self, COIL, 'up');
    queueDirection(self, 'right');
    advanceTick(self);
    expect(self.death?.cause).toBe('self');
  });

  it('lets the head follow into the cell the tail is leaving', () => {
    const state = openRun();
    placeSnake(state, COIL.slice(0, 4), 'up');
    queueDirection(state, 'right');
    advanceTick(state);
    expect(state.phase).toBe('playing');
    expect(state.snake[0]).toEqual(at(11, 10));
  });

  it('holds on impact, shatters head to tail one segment at a time, then ends', () => {
    const state = crashIntoWall();
    const length = state.snake.length;
    expect(state.phase).toBe('dying');
    expect(state.hitStopMs).toBeGreaterThan(0);
    expect(state.shake).toBeGreaterThan(0);

    stepGame(state, 100);
    expect(state.death?.shattered).toBe(0);
    drainEvents(state);

    const log: GameEvent[] = [];
    for (let i = 0; i < 400 && state.phase === 'dying'; i += 1) {
      stepGame(state, 10);
      const events = drainEvents(state);
      expect(events.filter((event) => event.type === 'shatter').length).toBeLessThanOrEqual(1);
      log.push(...events);
    }
    expect(state.phase).toBe('gameover');
    expect(log.slice(0, -1)).toEqual(
      Array.from({ length }, (_, index) => ({ type: 'shatter', index, total: length })),
    );
    expect(log[log.length - 1]).toEqual({
      type: 'gameover',
      stats: {
        score: 10,
        stage: 0,
        length,
        maxCombo: 1,
        stars: 1,
        cause: 'wall',
        difficulty: 'classic',
      },
    });
  });

  it('starts clean on replay', () => {
    const state = crashIntoWall();
    startGame(state);
    expect(state).toMatchObject({ phase: 'playing', score: 0, stage: 0, starsEaten: 0, death: null });
    expect(state.snake).toHaveLength(START_LENGTH);
    expect(state.foods.map((food) => food.kind)).toEqual(['star']);
  });
});

describe('determinism', () => {
  it('replays identically from the same seed and inputs', () => {
    const play = (): GameState => {
      const state = createGame({ seed: 42, difficulty: 'comet' });
      startGame(state);
      for (let i = 0; i < 1500; i += 1) {
        queueDirection(state, chooseDirection(state));
        stepGame(state, 16);
      }
      return state;
    };
    expect(play()).toEqual(play());
  });
});
