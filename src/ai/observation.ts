/**
 * What the agent sees. This must stay identical to `write_observation` in
 * `rl/env.py`: a network trained on one layout is blind on any other.
 */

import { POWER_UPS } from '../game/themes.ts';
import {
  COLS,
  POWER_UP_IDS,
  ROWS,
  type Cell,
  type Direction,
  type FoodKind,
  type GameState,
  type PowerUpId,
} from '../game/types.ts';

export const GRID_CHANNELS = 16;
export const GRID_CELLS = COLS * ROWS;
export const GRID_SIZE = GRID_CHANNELS * GRID_CELLS;
export const SCALAR_COUNT = 14;

/** Network action order. */
export const ACTION_DIRECTIONS = ['up', 'right', 'down', 'left'] as const satisfies readonly Direction[];

export const CHANNEL = {
  head: 0,
  body: 1,
  star: 2,
  golden: 3,
  crystal: 4,
  asteroid: 5,
  telegraph: 6,
  /** First of nine channels, one per power-up in `POWER_UP_IDS` order. */
  power: 7,
} as const;

/** Bonus stars score exactly like normal stars, so they share a channel. */
const FOOD_CHANNEL: Readonly<Record<FoodKind, number>> = {
  star: CHANNEL.star,
  bonus: CHANNEL.star,
  golden: CHANNEL.golden,
  crystal: CHANNEL.crystal,
};

/** Scalars 4 to 10. Trim and Nova are instant, so they have no timer. */
export const TIMER_ORDER: readonly PowerUpId[] = [
  'gravity',
  'phase',
  'slow',
  'gemini',
  'shield',
  'starfall',
  'wormhole',
];

const TIMER_OFFSET = 4;
const BODY_TAIL_VALUE = 0.15;
const LENGTH_SCALE = 60;
const STAGE_COUNT = 8;

export interface Observation {
  /** Channel-major: `channel * 560 + y * 28 + x`. */
  grid: Float32Array;
  scalars: Float32Array;
}

export function createObservation(): Observation {
  return { grid: new Float32Array(GRID_SIZE), scalars: new Float32Array(SCALAR_COUNT) };
}

function unit(value: number): number {
  return Math.min(1, Math.max(0, value));
}

/** Pass `target` to reuse its buffers instead of allocating new ones. */
export function buildObservation(
  state: GameState,
  target: Observation = createObservation(),
): Observation {
  const { grid, scalars } = target;
  grid.fill(0);
  scalars.fill(0);

  const mark = (channel: number, cell: Cell, value: number): void => {
    grid[channel * GRID_CELLS + cell.y * COLS + cell.x] = value;
  };

  const { snake } = state;
  mark(CHANNEL.head, snake[0], 1);
  // Tail first, so where a phasing body overlaps itself the newer segment wins.
  const span = Math.max(1, snake.length - 2);
  for (let i = snake.length - 1; i >= 1; i -= 1) {
    mark(CHANNEL.body, snake[i], 1 - (1 - BODY_TAIL_VALUE) * ((i - 1) / span));
  }

  for (const food of state.foods) mark(FOOD_CHANNEL[food.kind], food, 1);
  for (const rock of state.asteroids) mark(CHANNEL.asteroid, rock, 1);
  for (const warning of state.telegraphs) {
    mark(CHANNEL.telegraph, warning, unit(1 - warning.remaining / warning.total));
  }
  for (const orb of state.orbs) mark(CHANNEL.power + POWER_UP_IDS.indexOf(orb.kind), orb, 1);

  scalars[ACTION_DIRECTIONS.indexOf(state.direction)] = 1;
  for (const power of state.activePowers) {
    const slot = TIMER_ORDER.indexOf(power.kind);
    if (slot < 0) continue;
    const full = POWER_UPS[power.kind].durationMs;
    scalars[TIMER_OFFSET + slot] =
      power.remaining === null || full === null ? 1 : unit(power.remaining / full);
  }
  const { combo } = state;
  scalars[11] = combo.count > 0 ? unit(combo.remaining / combo.window) : 0;
  scalars[12] = (state.stage % STAGE_COUNT) / STAGE_COUNT;
  scalars[13] = Math.min(snake.length, LENGTH_SCALE) / LENGTH_SCALE;
  return target;
}
