/**
 * Autopilot for the title screen. It plays a real game: shortest path to the
 * nearest star, taken only when enough open water remains afterwards.
 */

import {
  createGame,
  directionVector,
  drainEvents,
  hasPower,
  isGhost,
  oppositeDirection,
  queueDirection,
  startGame,
  stepGame,
} from './engine.ts';
import { COLS, ROWS, type Cell, type Direction, type GameState, type ThemeId } from './types.ts';

const DIRECTIONS: readonly Direction[] = ['up', 'right', 'down', 'left'];
/** Keeps the title serpent elegant instead of filling the board. */
const MAX_ATTRACT_LENGTH = 24;

export interface AttractMode {
  game: GameState;
  plannedTick: number;
}

function key(cell: Cell): number {
  return cell.y * COLS + cell.x;
}

function step(state: GameState, cell: Cell, direction: Direction): Cell | null {
  const vector = directionVector(direction);
  const next = { x: cell.x + vector.x, y: cell.y + vector.y };
  if (next.x >= 0 && next.x < COLS && next.y >= 0 && next.y < ROWS) return next;
  if (!hasPower(state, 'wormhole')) return null;
  return { x: (next.x + COLS) % COLS, y: (next.y + ROWS) % ROWS };
}

function blockedCells(state: GameState): Set<number> {
  const blocked = new Set<number>();
  if (isGhost(state)) return blocked;
  // The tail tip will have moved on by the time the head could reach it.
  for (const segment of state.snake.slice(0, -1)) blocked.add(key(segment));
  for (const rock of state.asteroids) blocked.add(key(rock));
  for (const mark of state.telegraphs) blocked.add(key(mark));
  return blocked;
}

/** Straight ahead first, so equal-length routes prefer long, calm lines. */
function orderedDirections(current: Direction): Direction[] {
  return [
    current,
    ...DIRECTIONS.filter((d) => d !== current && d !== oppositeDirection(current)),
  ];
}

function openArea(state: GameState, start: Cell, blocked: ReadonlySet<number>, limit: number): number {
  const seen = new Set<number>([key(start)]);
  const queue: Cell[] = [start];
  for (let i = 0; i < queue.length && seen.size < limit; i += 1) {
    for (const direction of DIRECTIONS) {
      const next = step(state, queue[i], direction);
      if (!next || blocked.has(key(next)) || seen.has(key(next))) continue;
      seen.add(key(next));
      queue.push(next);
    }
  }
  return seen.size;
}

/** First move of the shortest route to any food or power-up, or null when unreachable. */
function routeToFood(state: GameState, blocked: ReadonlySet<number>): Direction | null {
  const head = state.snake[0];
  const targets = new Set<number>([...state.foods, ...state.orbs].map(key));
  if (targets.size === 0) return null;
  const seen = new Set<number>([key(head)]);
  const queue: { cell: Cell; first: Direction; heading: Direction }[] = [];

  for (const direction of orderedDirections(state.direction)) {
    const next = step(state, head, direction);
    if (!next || blocked.has(key(next)) || seen.has(key(next))) continue;
    seen.add(key(next));
    queue.push({ cell: next, first: direction, heading: direction });
  }
  for (let i = 0; i < queue.length; i += 1) {
    const { cell, first, heading } = queue[i];
    if (targets.has(key(cell))) return first;
    for (const direction of orderedDirections(heading)) {
      const next = step(state, cell, direction);
      if (!next || blocked.has(key(next)) || seen.has(key(next))) continue;
      seen.add(key(next));
      queue.push({ cell: next, first, heading: direction });
    }
  }
  return null;
}

/** Choose the serpent's next heading. */
export function chooseDirection(state: GameState): Direction {
  const blocked = blockedCells(state);
  const head = state.snake[0];
  const needed = state.snake.length + 6;

  const route = routeToFood(state, blocked);
  if (route) {
    const landing = step(state, head, route);
    if (landing && openArea(state, landing, blocked, needed) >= needed) return route;
  }

  let best: Direction = state.direction;
  let bestArea = -1;
  for (const direction of orderedDirections(state.direction)) {
    const next = step(state, head, direction);
    if (!next || blocked.has(key(next))) continue;
    const area = openArea(state, next, blocked, COLS * ROWS);
    if (area > bestArea) {
      best = direction;
      bestArea = area;
    }
  }
  return best;
}

export function createAttract(theme: ThemeId, seed: number): AttractMode {
  const game = createGame({ seed, theme, difficulty: 'chill' });
  startGame(game);
  return { game, plannedTick: -1 };
}

export function stepAttract(attract: AttractMode, dt: number): void {
  const { game } = attract;
  if (game.phase === 'gameover') {
    startGame(game);
    attract.plannedTick = -1;
  }
  if (game.phase === 'playing' && attract.plannedTick !== game.tickCount) {
    attract.plannedTick = game.tickCount;
    if (game.snake.length + game.pendingGrowth > MAX_ATTRACT_LENGTH) {
      game.pendingGrowth = 0;
      game.snake.length = Math.min(game.snake.length, MAX_ATTRACT_LENGTH);
      game.previous.length = Math.min(game.previous.length, game.snake.length);
    }
    queueDirection(game, chooseDirection(game));
  }
  // At most one grid step per call, so every step is planned.
  stepGame(game, Math.min(dt, 60));
  drainEvents(game);
}
