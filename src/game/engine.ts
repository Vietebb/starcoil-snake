/**
 * STARCOIL simulation.
 *
 * DOM-free and deterministic: the same seed, inputs and step sizes always
 * produce the same run. Functions mutate the GameState they are given and
 * describe what happened through `state.events`, which the host drains to
 * drive audio and UI.
 */

import { POWER_UPS } from './themes.ts';
import {
  COLS,
  POWER_UP_IDS,
  ROWS,
  type ActivePower,
  type Asteroid,
  type Cell,
  type DeathCause,
  type DifficultyConfig,
  type DifficultyId,
  type Direction,
  type Food,
  type FoodKind,
  type GameEvent,
  type GameState,
  type ParticleTone,
  type PowerUpId,
  type PowerUpOrb,
  type Telegraph,
  type ThemeId,
  type WaveKind,
} from './types.ts';

/* ------------------------------------------------------------------ */
/* Tuning                                                              */
/* ------------------------------------------------------------------ */

export const DIFFICULTIES: Readonly<Record<DifficultyId, DifficultyConfig>> = {
  chill: {
    id: 'chill',
    label: 'Chill',
    blurb: 'Walls turn you, rocks crumble',
    baseTickMs: 172,
    minTickMs: 124,
    tickStepMs: 5,
    scoreMultiplier: 1,
    comboWindowMs: 7000,
    startAsteroids: 0,
    asteroidsPerStage: 1,
    maxAsteroids: 8,
    waveIntervalMs: 36000,
    meteorGapMs: 1300,
    gentle: true,
  },
  classic: {
    id: 'classic',
    label: 'Classic',
    blurb: 'The standard chart',
    baseTickMs: 132,
    minTickMs: 86,
    tickStepMs: 5,
    scoreMultiplier: 1,
    comboWindowMs: 5200,
    startAsteroids: 2,
    asteroidsPerStage: 2,
    maxAsteroids: 16,
    waveIntervalMs: 28000,
    meteorGapMs: 850,
    gentle: false,
  },
  comet: {
    id: 'comet',
    label: 'Comet',
    blurb: 'Fast, scores 1.25×',
    baseTickMs: 108,
    minTickMs: 70,
    tickStepMs: 4.5,
    scoreMultiplier: 1.25,
    comboWindowMs: 4400,
    startAsteroids: 4,
    asteroidsPerStage: 2,
    maxAsteroids: 20,
    waveIntervalMs: 24000,
    meteorGapMs: 650,
    gentle: false,
  },
  hyper: {
    id: 'hyper',
    label: 'Hyper',
    blurb: 'Reckless, scores 1.5×',
    baseTickMs: 86,
    minTickMs: 56,
    tickStepMs: 3.5,
    scoreMultiplier: 1.5,
    comboWindowMs: 3600,
    startAsteroids: 5,
    asteroidsPerStage: 3,
    maxAsteroids: 24,
    waveIntervalMs: 20000,
    meteorGapMs: 500,
    gentle: false,
  },
};

export const BASE_POINTS: Readonly<Record<FoodKind, number>> = {
  star: 10,
  golden: 50,
  bonus: 10,
  crystal: 5,
};

export const START_LENGTH = 5;
export const MIN_LENGTH = 3;
export const STARS_PER_STAGE = 10;
export const STARS_PER_POWER = 5;
export const COMBO_PER_GOLDEN = 5;
export const MAX_MULTIPLIER = 5;
export const MAX_QUEUED_TURNS = 2;
export const SAFE_HAZARD_DISTANCE = 4;
export const SAFE_FORWARD_CELLS = 4;
export const SLOW_TIME_SCALE = 0.6;
export const GRAVITY_RADIUS = 8;
export const NOVA_RADIUS = 7;
export const TRIM_RATIO = 0.4;
export const SHIELD_GRACE_MS = 900;

const GOLDEN_TTL = 9000;
const BONUS_TTL = 6500;
const CRYSTAL_TTL = 9000;
const ORB_TTL = 14000;
const METEOR_TTL = 13000;
const TELEGRAPH_MS = 1700;
const WAVE_WARNING_MS = 2400;
const WAVE_ACTIVE_MS = 7000;
const STARFALL_GAP_MS = 550;
const MAX_BONUS_STARS = 10;
const MAX_PARTICLES = 520;
const MAX_STEP_MS = 250;
const CONSTELLATION_FADE_MS = 3200;

/* ------------------------------------------------------------------ */
/* Small helpers                                                       */
/* ------------------------------------------------------------------ */

const VECTORS: Readonly<Record<Direction, Cell>> = {
  up: { x: 0, y: -1 },
  down: { x: 0, y: 1 },
  left: { x: -1, y: 0 },
  right: { x: 1, y: 0 },
};

const OPPOSITES: Readonly<Record<Direction, Direction>> = {
  up: 'down',
  down: 'up',
  left: 'right',
  right: 'left',
};

const DIRECTIONS: readonly Direction[] = ['up', 'right', 'down', 'left'];

export function directionVector(direction: Direction): Cell {
  return VECTORS[direction];
}

export function oppositeDirection(direction: Direction): Direction {
  return OPPOSITES[direction];
}

function hash(seed: number): number {
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}

function random(state: GameState): number {
  state.rngSeed = (state.rngSeed + 0x6d2b79f5) | 0;
  return hash(state.rngSeed);
}

function fxRandom(state: GameState): number {
  state.fxSeed = (state.fxSeed + 0x6d2b79f5) | 0;
  return hash(state.fxSeed);
}

function takeId(state: GameState): number {
  const id = state.nextId;
  state.nextId += 1;
  return id;
}

function emit(state: GameState, event: GameEvent): void {
  state.events.push(event);
}

function sameCell(a: Cell, b: Cell): boolean {
  return a.x === b.x && a.y === b.y;
}

function inBounds(cell: Cell): boolean {
  return cell.x >= 0 && cell.x < COLS && cell.y >= 0 && cell.y < ROWS;
}

function wrapCell(cell: Cell): Cell {
  return { x: (cell.x + COLS) % COLS, y: (cell.y + ROWS) % ROWS };
}

function cellKey(cell: Cell): number {
  return cell.y * COLS + cell.x;
}

function clamp(value: number, low: number, high: number): number {
  return Math.min(high, Math.max(low, value));
}

/** Grid distance to the head, measured across the edges while a wormhole is open. */
export function distanceToHead(state: GameState, cell: Cell): number {
  const head = state.snake[0];
  let dx = Math.abs(cell.x - head.x);
  let dy = Math.abs(cell.y - head.y);
  if (hasPower(state, 'wormhole')) {
    dx = Math.min(dx, COLS - dx);
    dy = Math.min(dy, ROWS - dy);
  }
  return dx + dy;
}

/** The next cells directly ahead of the serpent. */
export function forwardCells(state: GameState, count = SAFE_FORWARD_CELLS): Cell[] {
  const vector = VECTORS[state.direction];
  const wraps = hasPower(state, 'wormhole');
  const cells: Cell[] = [];
  let cursor = state.snake[0];
  for (let i = 0; i < count; i += 1) {
    const raw = { x: cursor.x + vector.x, y: cursor.y + vector.y };
    if (!inBounds(raw) && !wraps) break;
    cursor = wrapCell(raw);
    cells.push(cursor);
  }
  return cells;
}

export function hasPower(state: GameState, kind: PowerUpId): boolean {
  return state.activePowers.some((power) => power.kind === kind);
}

/** True while the serpent can pass through rocks and its own body. */
export function isGhost(state: GameState): boolean {
  return state.graceMs > 0 || hasPower(state, 'phase');
}

export function getTickMs(state: GameState): number {
  const config = DIFFICULTIES[state.difficulty];
  const base = Math.max(config.minTickMs, config.baseTickMs - config.tickStepMs * state.stage);
  return hasPower(state, 'slow') ? base / SLOW_TIME_SCALE : base;
}

export function getStageProgress(state: GameState): number {
  return state.starsEaten % STARS_PER_STAGE;
}

export function comboMultiplier(count: number): number {
  return Math.min(MAX_MULTIPLIER, 1 + Math.floor(Math.max(0, count) / 2));
}

/** Points for a pickup after combo, Gemini and difficulty multipliers. */
export function scoreFor(state: GameState, kind: FoodKind): number {
  const gemini = hasPower(state, 'gemini') ? 2 : 1;
  const difficulty = DIFFICULTIES[state.difficulty].scoreMultiplier;
  return Math.round(BASE_POINTS[kind] * state.combo.multiplier * gemini * difficulty);
}

/* ------------------------------------------------------------------ */
/* Cosmetic effects                                                    */
/* ------------------------------------------------------------------ */

interface BurstOptions {
  speed?: number;
  size?: number;
  life?: number;
  t?: number;
  power?: PowerUpId | null;
}

function burst(
  state: GameState,
  cell: Cell,
  count: number,
  tone: ParticleTone,
  options: BurstOptions = {},
): void {
  const speed = options.speed ?? 5;
  const size = options.size ?? 0.13;
  const life = options.life ?? 700;
  for (let i = 0; i < count; i += 1) {
    const angle = fxRandom(state) * Math.PI * 2;
    const velocity = speed * (0.25 + fxRandom(state) * 0.75);
    const span = life * (0.6 + fxRandom(state) * 0.6);
    state.particles.push({
      x: cell.x + (fxRandom(state) - 0.5) * 0.5,
      y: cell.y + (fxRandom(state) - 0.5) * 0.5,
      vx: Math.cos(angle) * velocity,
      vy: Math.sin(angle) * velocity,
      life: span,
      maxLife: span,
      size: size * (0.6 + fxRandom(state) * 0.8),
      rotation: fxRandom(state) * Math.PI * 2,
      spin: (fxRandom(state) - 0.5) * 8,
      tone,
      t: options.t ?? 0,
      power: options.power ?? null,
      shape: 'mote',
    });
  }
  trimParticles(state);
}

function ring(
  state: GameState,
  cell: Cell,
  tone: ParticleTone,
  size: number,
  life: number,
  power: PowerUpId | null = null,
): void {
  state.particles.push({
    x: cell.x,
    y: cell.y,
    vx: 0,
    vy: 0,
    life,
    maxLife: life,
    size,
    rotation: 0,
    spin: 0,
    tone,
    t: 0,
    power,
    shape: 'ring',
  });
  trimParticles(state);
}

function trimParticles(state: GameState): void {
  if (state.particles.length > MAX_PARTICLES) {
    state.particles.splice(0, state.particles.length - MAX_PARTICLES);
  }
}

function floatText(
  state: GameState,
  cell: Cell,
  text: string,
  tone: GameState['floatingTexts'][number]['tone'],
  life = 950,
): void {
  state.floatingTexts.push({ x: cell.x, y: cell.y, text, tone, life, maxLife: life });
  if (state.floatingTexts.length > 24) state.floatingTexts.shift();
}

function addShake(state: GameState, amount: number): void {
  state.shake = Math.min(1, Math.max(state.shake, amount));
}

function updateEffects(state: GameState, dt: number): void {
  const seconds = dt / 1000;
  state.clock += dt;
  state.shake = Math.max(0, state.shake - seconds * 1.9);

  const drag = Math.exp(-seconds * 2.4);
  for (const particle of state.particles) {
    particle.life -= dt;
    particle.x += particle.vx * seconds;
    particle.y += particle.vy * seconds;
    particle.vx *= drag;
    particle.vy *= drag;
    particle.rotation += particle.spin * seconds;
  }
  state.particles = state.particles.filter((particle) => particle.life > 0);

  for (const text of state.floatingTexts) {
    text.life -= dt;
    text.y -= seconds * 1.15;
  }
  state.floatingTexts = state.floatingTexts.filter((text) => text.life > 0);

  if (state.fadingConstellation) {
    state.fadingConstellation.remaining -= dt;
    if (state.fadingConstellation.remaining <= 0) state.fadingConstellation = null;
  }
}

/* ------------------------------------------------------------------ */
/* Spawning                                                            */
/* ------------------------------------------------------------------ */

function occupiedKeys(state: GameState): Set<number> {
  const keys = new Set<number>();
  const groups: readonly (readonly Cell[])[] = [
    state.snake,
    state.foods,
    state.orbs,
    state.asteroids,
    state.telegraphs,
  ];
  for (const group of groups) {
    for (const cell of group) keys.add(cellKey(cell));
  }
  return keys;
}

function neighbours(cell: Cell): Cell[] {
  return DIRECTIONS.map((direction) => ({
    x: cell.x + VECTORS[direction].x,
    y: cell.y + VECTORS[direction].y,
  }));
}

/** Neighbouring cells not blocked by the frame, a rock or a rock about to land. */
function openExits(state: GameState, cell: Cell): number {
  return neighbours(cell).filter(
    (next) =>
      inBounds(next) &&
      !state.asteroids.some((rock) => sameCell(rock, next)) &&
      !state.telegraphs.some((mark) => sameCell(mark, next)),
  ).length;
}

/**
 * Pick an empty cell at random. Prefers cells away from the head with at least
 * two ways out, then relaxes to any empty cell.
 */
function pickEmptyCell(state: GameState, minHeadDistance: number): Cell | null {
  const taken = occupiedKeys(state);
  const empty: Cell[] = [];
  for (let y = 0; y < ROWS; y += 1) {
    for (let x = 0; x < COLS; x += 1) {
      const cell = { x, y };
      if (!taken.has(cellKey(cell))) empty.push(cell);
    }
  }
  if (empty.length === 0) return null;
  const preferred = empty.filter(
    (cell) => distanceToHead(state, cell) >= minHeadDistance && openExits(state, cell) >= 2,
  );
  const pool = preferred.length > 0 ? preferred : empty;
  return pool[Math.floor(random(state) * pool.length)];
}

const FOOD_TTL: Readonly<Record<FoodKind, number | null>> = {
  star: null,
  golden: GOLDEN_TTL,
  bonus: BONUS_TTL,
  crystal: CRYSTAL_TTL,
};

/** Place food at a specific cell. */
export function placeFood(state: GameState, kind: FoodKind, cell: Cell): Food {
  const ttl = FOOD_TTL[kind];
  const food: Food = {
    id: takeId(state),
    kind,
    x: cell.x,
    y: cell.y,
    bornAt: state.clock,
    ttl,
    maxTtl: ttl,
    fromX: cell.x,
    fromY: cell.y,
    movedAt: state.clock,
  };
  state.foods.push(food);
  return food;
}

/** Place food on a random empty cell. Returns null when the board is full. */
export function spawnFood(state: GameState, kind: FoodKind): Food | null {
  const cell = pickEmptyCell(state, 4);
  if (!cell) return null;
  const food = placeFood(state, kind, cell);
  if (kind === 'golden') {
    ring(state, cell, 'golden', 1.8, 800);
    emit(state, { type: 'goldenSpawn' });
  }
  return food;
}

function drawFromBag(state: GameState): PowerUpId {
  if (state.powerBag.length === 0) {
    const bag: PowerUpId[] = [...POWER_UP_IDS];
    for (let i = bag.length - 1; i > 0; i -= 1) {
      const j = Math.floor(random(state) * (i + 1));
      [bag[i], bag[j]] = [bag[j], bag[i]];
    }
    state.powerBag = bag;
  }
  return state.powerBag.pop() as PowerUpId;
}

/** Spawn a power-up orb. Kinds come from a shuffled bag so every power shows up. */
export function spawnOrb(state: GameState, kind?: PowerUpId, at?: Cell): PowerUpOrb | null {
  const cell = at ?? pickEmptyCell(state, 4);
  if (!cell) return null;
  const orb: PowerUpOrb = {
    id: takeId(state),
    kind: kind ?? drawFromBag(state),
    x: cell.x,
    y: cell.y,
    bornAt: state.clock,
    ttl: ORB_TTL,
    maxTtl: ORB_TTL,
  };
  state.orbs.push(orb);
  ring(state, cell, 'power', 1.6, 700, orb.kind);
  emit(state, { type: 'orbSpawn', kind: orb.kind });
  return orb;
}

/**
 * The fairness rule for every hazard: never within four cells of the head,
 * never in the four cells ahead, and never on top of anything else.
 */
export function isHazardCellSafe(state: GameState, cell: Cell): boolean {
  if (!inBounds(cell)) return false;
  if (distanceToHead(state, cell) <= SAFE_HAZARD_DISTANCE) return false;
  if (forwardCells(state).some((ahead) => sameCell(ahead, cell))) return false;
  return !occupiedKeys(state).has(cellKey(cell));
}

/** Softer placement rules that keep food reachable and avoid dense rock walls. */
function isHazardCellKind(state: GameState, cell: Cell): boolean {
  const crowdsFood = [...state.foods, ...state.orbs].some(
    (item) => Math.abs(item.x - cell.x) + Math.abs(item.y - cell.y) === 1,
  );
  if (crowdsFood) return false;
  const nearbyRocks = [...state.asteroids, ...state.telegraphs].filter(
    (rock) => Math.max(Math.abs(rock.x - cell.x), Math.abs(rock.y - cell.y)) === 1,
  ).length;
  return nearbyRocks < 2;
}

/** Mark a safe cell where a hazard will land after a visible warning. */
export function telegraphHazard(
  state: GameState,
  source: Telegraph['source'],
): Telegraph | null {
  const limit = DIFFICULTIES[state.difficulty].maxAsteroids;
  if (state.asteroids.length + state.telegraphs.length >= limit) return null;
  for (let attempt = 0; attempt < 80; attempt += 1) {
    const cell = {
      x: Math.floor(random(state) * COLS),
      y: Math.floor(random(state) * ROWS),
    };
    if (!isHazardCellSafe(state, cell) || !isHazardCellKind(state, cell)) continue;
    const mark: Telegraph = {
      id: takeId(state),
      source,
      x: cell.x,
      y: cell.y,
      seed: Math.floor(random(state) * 1e9),
      remaining: TELEGRAPH_MS,
      total: TELEGRAPH_MS,
    };
    state.telegraphs.push(mark);
    return mark;
  }
  return null;
}

/** Fairness is checked again on impact, because the serpent has moved since the warning. */
function landTelegraph(state: GameState, mark: Telegraph): void {
  if (!isHazardCellSafe(state, mark)) {
    burst(state, mark, 8, 'rock', { speed: 2.5, size: 0.09, life: 500 });
    if (mark.source === 'asteroid') telegraphHazard(state, 'asteroid');
    return;
  }
  state.asteroids.push({
    id: takeId(state),
    x: mark.x,
    y: mark.y,
    seed: mark.seed,
    bornAt: state.clock,
    ttl: mark.source === 'meteor' ? METEOR_TTL : null,
  });
  burst(state, mark, 14, 'rock', { speed: 4.5, size: 0.12 });
  ring(state, mark, 'rock', 1.7, 520);
  if (mark.source === 'meteor') {
    addShake(state, 0.16);
    emit(state, { type: 'meteorImpact' });
  }
}

/* ------------------------------------------------------------------ */
/* Lifecycle                                                           */
/* ------------------------------------------------------------------ */

export interface CreateGameOptions {
  seed?: number;
  theme?: ThemeId;
  difficulty?: DifficultyId;
}

export function createGame(options: CreateGameOptions = {}): GameState {
  const difficulty = options.difficulty ?? 'classic';
  const seed = (options.seed ?? 1) | 0;
  const state: GameState = {
    phase: 'title',
    theme: options.theme ?? 'celestial',
    difficulty,
    rngSeed: seed,
    fxSeed: seed ^ 0x5f3759df,
    nextId: 1,
    clock: 0,
    accumulator: 0,
    tickCount: 0,
    snake: [],
    previous: [],
    direction: 'right',
    inputQueue: [],
    pendingGrowth: 0,
    graceMs: 0,
    foods: [],
    orbs: [],
    powerBag: [],
    activePowers: [],
    powerMeter: 0,
    starfallSpawnIn: 0,
    asteroids: [],
    telegraphs: [],
    wave: null,
    nextWaveIn: 0,
    waveCount: 0,
    score: 0,
    starsEaten: 0,
    stage: 0,
    combo: { count: 0, multiplier: 1, remaining: 0, window: 1 },
    maxCombo: 0,
    constellation: { nodes: [], edges: [] },
    fadingConstellation: null,
    particles: [],
    floatingTexts: [],
    shake: 0,
    hitStopMs: 0,
    death: null,
    stats: null,
    events: [],
  };
  resetRun(state);
  return state;
}

function resetRun(state: GameState): void {
  const config = DIFFICULTIES[state.difficulty];
  const headX = Math.floor(COLS / 3);
  const headY = Math.floor(ROWS / 2);
  state.clock = 0;
  state.accumulator = 0;
  state.tickCount = 0;
  state.snake = Array.from({ length: START_LENGTH }, (_, i) => ({ x: headX - i, y: headY }));
  state.previous = state.snake.map((cell) => ({ ...cell }));
  state.direction = 'right';
  state.inputQueue = [];
  state.pendingGrowth = 0;
  state.graceMs = 0;
  state.foods = [];
  state.orbs = [];
  state.powerBag = [];
  state.activePowers = [];
  state.powerMeter = 0;
  state.starfallSpawnIn = 0;
  state.asteroids = [];
  state.telegraphs = [];
  state.wave = null;
  state.nextWaveIn = config.waveIntervalMs;
  state.waveCount = 0;
  state.score = 0;
  state.starsEaten = 0;
  state.stage = 0;
  state.combo = { count: 0, multiplier: 1, remaining: 0, window: config.comboWindowMs };
  state.maxCombo = 0;
  state.constellation = { nodes: [], edges: [] };
  state.fadingConstellation = null;
  state.particles = [];
  state.floatingTexts = [];
  state.shake = 0;
  state.hitStopMs = 0;
  state.death = null;
  state.stats = null;
}

/** Begin a fresh run with the current theme and difficulty. */
export function startGame(state: GameState): void {
  resetRun(state);
  state.events = [];
  state.phase = 'playing';
  spawnFood(state, 'star');
  const { startAsteroids } = DIFFICULTIES[state.difficulty];
  for (let i = 0; i < startAsteroids; i += 1) telegraphHazard(state, 'asteroid');
  emit(state, { type: 'start' });
}

export function returnToTitle(state: GameState): void {
  resetRun(state);
  state.events = [];
  state.phase = 'title';
}

/** Returns true when the game is paused afterwards. */
export function togglePause(state: GameState): boolean {
  if (state.phase === 'playing') {
    state.phase = 'paused';
    return true;
  }
  if (state.phase === 'paused') state.phase = 'playing';
  return false;
}

/** Themes are cosmetic, so they can change at any moment, including mid-run. */
export function setTheme(state: GameState, theme: ThemeId): void {
  state.theme = theme;
}

/** Difficulty is locked during a run. Returns whether the change was accepted. */
export function setDifficulty(state: GameState, difficulty: DifficultyId): boolean {
  if (state.phase !== 'title' && state.phase !== 'gameover') return false;
  state.difficulty = difficulty;
  return true;
}

/**
 * Buffer a turn. Each turn is compared with the last one already queued, so
 * two fast taps can never fold the serpent back onto itself.
 */
export function queueDirection(state: GameState, direction: Direction): boolean {
  if (state.phase !== 'playing') return false;
  if (state.inputQueue.length >= MAX_QUEUED_TURNS) return false;
  const latest = state.inputQueue[state.inputQueue.length - 1] ?? state.direction;
  if (direction === latest || direction === OPPOSITES[latest]) return false;
  state.inputQueue.push(direction);
  return true;
}

export function drainEvents(state: GameState): GameEvent[] {
  const events = state.events;
  state.events = [];
  return events;
}

/* ------------------------------------------------------------------ */
/* Power-ups                                                           */
/* ------------------------------------------------------------------ */

function setActivePower(state: GameState, kind: PowerUpId): void {
  const duration = POWER_UPS[kind].durationMs;
  const next: ActivePower = { kind, remaining: duration, duration };
  const index = state.activePowers.findIndex((power) => power.kind === kind);
  if (index >= 0) state.activePowers[index] = next;
  else state.activePowers.push(next);
}

function trimTail(state: GameState): void {
  const length = state.snake.length;
  const cut = Math.min(Math.floor(length * TRIM_RATIO), length - MIN_LENGTH);
  if (cut <= 0) return;
  const removed = state.snake.slice(length - cut);
  state.snake = state.snake.slice(0, length - cut);
  state.previous = state.previous.slice(0, state.snake.length);
  state.pendingGrowth = 0;
  const taken = occupiedKeys(state);
  for (const cell of removed) {
    burst(state, cell, 3, 'serpent', { speed: 3, t: 0.9 });
    if (taken.has(cellKey(cell))) continue;
    taken.add(cellKey(cell));
    placeFood(state, 'crystal', cell);
  }
}

function novaBlast(state: GameState): void {
  const head = state.snake[0];
  const inRange = (cell: Cell): boolean =>
    Math.hypot(cell.x - head.x, cell.y - head.y) <= NOVA_RADIUS;
  const destroyed = state.asteroids.filter(inRange);
  state.asteroids = state.asteroids.filter((rock) => !inRange(rock));
  state.telegraphs = state.telegraphs.filter((mark) => !inRange(mark));
  for (const rock of destroyed) breakAsteroid(state, rock, true);
  ring(state, head, 'power', NOVA_RADIUS, 750, 'nova');
  burst(state, head, 36, 'power', { speed: 13, size: 0.15, life: 800, power: 'nova' });
  addShake(state, 0.5);
  state.hitStopMs = Math.max(state.hitStopMs, 60);
}

/** Apply a power-up immediately, as if its orb had just been collected. */
export function activatePower(state: GameState, kind: PowerUpId): void {
  const head = { ...state.snake[0] };
  switch (kind) {
    case 'trim':
      trimTail(state);
      break;
    case 'nova':
      novaBlast(state);
      break;
    case 'starfall':
      setActivePower(state, kind);
      state.starfallSpawnIn = 0;
      break;
    default:
      setActivePower(state, kind);
      break;
  }
  ring(state, head, 'power', 2.4, 650, kind);
  burst(state, head, 18, 'power', { speed: 6, power: kind });
  floatText(state, { x: head.x, y: head.y - 0.6 }, POWER_UPS[kind].label.toUpperCase(), 'power', 1300);
  emit(state, { type: 'power', kind });
}

function breakAsteroid(state: GameState, rock: Asteroid, leaveCrystal: boolean): void {
  state.asteroids = state.asteroids.filter((other) => other.id !== rock.id);
  burst(state, rock, 16, 'rock', { speed: 6, size: 0.16 });
  if (leaveCrystal && !occupiedKeys(state).has(cellKey(rock))) {
    placeFood(state, 'crystal', rock);
  }
}

/** Each step, pull nearby food one cell closer to the head. */
function applyGravity(state: GameState): void {
  const head = state.snake[0];
  for (const food of [...state.foods]) {
    const dx = head.x - food.x;
    const dy = head.y - food.y;
    if (Math.abs(dx) + Math.abs(dy) > GRAVITY_RADIUS) continue;
    const alongX = { x: food.x + Math.sign(dx), y: food.y };
    const alongY = { x: food.x, y: food.y + Math.sign(dy) };
    const options = Math.abs(dx) >= Math.abs(dy) ? [alongX, alongY] : [alongY, alongX];
    const target = options.find(
      (cell) =>
        !sameCell(cell, food) &&
        (sameCell(cell, head) || !occupiedKeys(state).has(cellKey(cell))),
    );
    if (!target) continue;
    food.fromX = food.x;
    food.fromY = food.y;
    food.x = target.x;
    food.y = target.y;
    food.movedAt = state.clock;
    if (sameCell(food, head)) collectFood(state, food);
  }
}

/* ------------------------------------------------------------------ */
/* Scoring and progression                                             */
/* ------------------------------------------------------------------ */

function loseCombo(state: GameState): void {
  if (state.combo.count >= 2) emit(state, { type: 'comboLost', combo: state.combo.count });
  state.combo.count = 0;
  state.combo.multiplier = 1;
  state.combo.remaining = 0;
}

function addConstellationStar(state: GameState, cell: Cell, golden: boolean): void {
  const { nodes, edges } = state.constellation;
  const last = nodes[nodes.length - 1];
  nodes.push({ x: cell.x, y: cell.y, bornAt: state.clock, golden });
  if (last && !sameCell(last, cell)) {
    edges.push({
      a: { x: last.x, y: last.y },
      b: { x: cell.x, y: cell.y },
      bornAt: state.clock,
    });
  }
}

function advanceStage(state: GameState): void {
  state.stage += 1;
  state.fadingConstellation = {
    ...state.constellation,
    remaining: CONSTELLATION_FADE_MS,
    total: CONSTELLATION_FADE_MS,
  };
  state.constellation = { nodes: [], edges: [] };
  const { asteroidsPerStage } = DIFFICULTIES[state.difficulty];
  for (let i = 0; i < asteroidsPerStage; i += 1) telegraphHazard(state, 'asteroid');
  ring(state, state.snake[0], 'golden', 5, 1100);
  emit(state, { type: 'stageUp', stage: state.stage });
}

function collectFood(state: GameState, food: Food): void {
  state.foods = state.foods.filter((other) => other.id !== food.id);
  const { combo } = state;
  const isStar = food.kind !== 'crystal';

  if (isStar) {
    combo.count += 1;
    combo.multiplier = comboMultiplier(combo.count);
    combo.remaining = combo.window;
    state.maxCombo = Math.max(state.maxCombo, combo.count);
  } else if (combo.count > 0) {
    combo.remaining = Math.min(combo.window, combo.remaining + combo.window * 0.25);
  }

  const points = scoreFor(state, food.kind);
  state.score += points;
  const textTone =
    food.kind === 'golden' ? 'golden' : food.kind === 'crystal' ? 'crystal' : 'score';
  floatText(state, food, `+${points}`, textTone);
  const particleTone: ParticleTone =
    food.kind === 'golden' ? 'golden' : food.kind === 'crystal' ? 'crystal' : 'star';
  burst(state, food, food.kind === 'golden' ? 34 : 12, particleTone, {
    speed: food.kind === 'golden' ? 9 : 5,
  });
  ring(state, food, particleTone, food.kind === 'golden' ? 2.6 : 1.2, 480);
  if (food.kind === 'golden') state.hitStopMs = Math.max(state.hitStopMs, 45);
  emit(state, { type: 'eat', kind: food.kind, points, combo: combo.count });

  if (!isStar) return;

  state.starsEaten += 1;
  // Bonus stars are a treat: they score and progress, but do not lengthen the serpent.
  if (food.kind !== 'bonus') state.pendingGrowth += 1;
  addConstellationStar(state, food, food.kind === 'golden');

  if (food.kind === 'star') spawnFood(state, 'star');
  if (combo.count % COMBO_PER_GOLDEN === 0) spawnFood(state, 'golden');

  state.powerMeter += 1;
  if (state.powerMeter >= STARS_PER_POWER) {
    state.powerMeter = 0;
    spawnOrb(state);
  }

  if (state.starsEaten % STARS_PER_STAGE === 0) advanceStage(state);
}

/* ------------------------------------------------------------------ */
/* Crashes                                                             */
/* ------------------------------------------------------------------ */

function currentStats(state: GameState, cause: DeathCause): NonNullable<GameState['stats']> {
  return {
    score: state.score,
    stage: state.stage,
    length: state.snake.length,
    maxCombo: state.maxCombo,
    stars: state.starsEaten,
    cause,
    difficulty: state.difficulty,
  };
}

function beginDeath(state: GameState, cause: DeathCause): void {
  state.phase = 'dying';
  state.inputQueue = [];
  state.hitStopMs = 170;
  state.stats = currentStats(state, cause);
  state.death = {
    cause,
    elapsed: 0,
    total: state.snake.length,
    shattered: 0,
    intervalMs: clamp(1500 / state.snake.length, 20, 90),
    timer: 0,
    holdMs: 700,
  };
  addShake(state, 0.8);
  emit(state, { type: 'death', cause });
}

/** Returns true when something softened the crash and the serpent survives. */
function surviveCrash(state: GameState, cause: DeathCause): boolean {
  if (DIFFICULTIES[state.difficulty].gentle && cause !== 'self') {
    addShake(state, 0.12);
    if (cause === 'asteroid') loseCombo(state);
    emit(state, { type: 'bump', cause });
    return true;
  }
  if (hasPower(state, 'shield')) {
    state.activePowers = state.activePowers.filter((power) => power.kind !== 'shield');
    state.graceMs = SHIELD_GRACE_MS;
    state.hitStopMs = Math.max(state.hitStopMs, 90);
    ring(state, state.snake[0], 'shield', 2.8, 600);
    burst(state, state.snake[0], 24, 'shield', { speed: 8 });
    addShake(state, 0.4);
    emit(state, { type: 'shieldHit', cause });
    emit(state, { type: 'powerEnd', kind: 'shield' });
    return true;
  }
  return false;
}

function hitsBody(state: GameState, cell: Cell): boolean {
  // The tail tip moves away this step unless the serpent is growing.
  const solid = state.pendingGrowth > 0 ? state.snake.length : state.snake.length - 1;
  return state.snake.slice(0, solid).some((segment) => sameCell(segment, cell));
}

/** Turn along the wall toward whichever side has more room. */
function deflectAlongWall(state: GameState): { direction: Direction; cell: Cell } | null {
  const head = state.snake[0];
  const sides: Direction[] =
    state.direction === 'left' || state.direction === 'right' ? ['up', 'down'] : ['left', 'right'];
  const ghost = isGhost(state);
  let best: { direction: Direction; cell: Cell; room: number } | null = null;
  for (const direction of sides) {
    const vector = VECTORS[direction];
    const first = { x: head.x + vector.x, y: head.y + vector.y };
    if (!inBounds(first) || (!ghost && hitsBody(state, first))) continue;
    let room = 0;
    let cursor = first;
    while (
      inBounds(cursor) &&
      !hitsBody(state, cursor) &&
      !state.asteroids.some((rock) => sameCell(rock, cursor))
    ) {
      room += 1;
      cursor = { x: cursor.x + vector.x, y: cursor.y + vector.y };
    }
    if (!best || room > best.room) best = { direction, cell: first, room };
  }
  return best;
}

/* ------------------------------------------------------------------ */
/* Stepping                                                            */
/* ------------------------------------------------------------------ */

/** Move the serpent exactly one cell. Exposed so tests can drive single steps. */
export function advanceTick(state: GameState): void {
  if (state.phase !== 'playing') return;
  state.tickCount += 1;
  state.previous = state.snake.map((cell) => ({ ...cell }));

  const queued = state.inputQueue.shift();
  if (queued && queued !== OPPOSITES[state.direction] && queued !== state.direction) {
    state.direction = queued;
    emit(state, { type: 'turn' });
  }

  const head = state.snake[0];
  const vector = VECTORS[state.direction];
  let next: Cell = { x: head.x + vector.x, y: head.y + vector.y };

  if (!inBounds(next)) {
    if (hasPower(state, 'wormhole')) {
      next = wrapCell(next);
    } else {
      if (!surviveCrash(state, 'wall')) {
        beginDeath(state, 'wall');
        return;
      }
      const deflection = deflectAlongWall(state);
      if (!deflection) {
        beginDeath(state, 'wall');
        return;
      }
      state.direction = deflection.direction;
      state.inputQueue = [];
      next = deflection.cell;
    }
  }

  const rock = state.asteroids.find((asteroid) => sameCell(asteroid, next));
  if (rock && !isGhost(state)) {
    const shielded = hasPower(state, 'shield') && !DIFFICULTIES[state.difficulty].gentle;
    if (!surviveCrash(state, 'asteroid')) {
      beginDeath(state, 'asteroid');
      return;
    }
    breakAsteroid(state, rock, shielded);
  }

  if (!isGhost(state) && hitsBody(state, next) && !surviveCrash(state, 'self')) {
    beginDeath(state, 'self');
    return;
  }

  state.snake.unshift(next);
  if (state.pendingGrowth > 0) state.pendingGrowth -= 1;
  else state.snake.pop();

  for (const food of state.foods.filter((item) => sameCell(item, next))) collectFood(state, food);
  const orb = state.orbs.find((item) => sameCell(item, next));
  if (orb) {
    state.orbs = state.orbs.filter((item) => item.id !== orb.id);
    activatePower(state, orb.kind);
  }
  if (hasPower(state, 'gravity')) applyGravity(state);
  if (!state.foods.some((food) => food.kind === 'star')) spawnFood(state, 'star');
}

function dropBonusStar(state: GameState): void {
  const falling = state.foods.filter((food) => food.kind === 'bonus').length;
  if (falling < MAX_BONUS_STARS) spawnFood(state, 'bonus');
}

/** Begin a wave now. Normally driven by the wave timer. */
export function startWave(state: GameState, kind: WaveKind): void {
  state.wave = {
    kind,
    stage: 'warning',
    remaining: WAVE_WARNING_MS,
    total: WAVE_WARNING_MS,
    nextSpawnIn: 0,
  };
  state.waveCount += 1;
  emit(state, { type: 'waveWarning', kind });
}

function updateWave(state: GameState, dt: number): void {
  const config = DIFFICULTIES[state.difficulty];
  const { wave } = state;
  if (!wave) {
    state.nextWaveIn -= dt;
    if (state.nextWaveIn <= 0) {
      // Alternate, opening with the friendly one.
      startWave(state, state.waveCount % 2 === 0 ? 'starfall' : 'meteor');
    }
    return;
  }

  wave.remaining -= dt;
  if (wave.stage === 'warning') {
    if (wave.remaining <= 0) {
      wave.stage = 'active';
      wave.remaining = WAVE_ACTIVE_MS;
      wave.total = WAVE_ACTIVE_MS;
      wave.nextSpawnIn = 0;
      emit(state, { type: 'waveStart', kind: wave.kind });
    }
    return;
  }

  wave.nextSpawnIn -= dt;
  if (wave.nextSpawnIn <= 0) {
    if (wave.kind === 'meteor') {
      telegraphHazard(state, 'meteor');
      wave.nextSpawnIn += config.meteorGapMs;
    } else {
      dropBonusStar(state);
      wave.nextSpawnIn += STARFALL_GAP_MS;
    }
  }
  if (wave.remaining <= 0) {
    state.wave = null;
    state.nextWaveIn = config.waveIntervalMs * (0.85 + random(state) * 0.3);
  }
}

function updateTimers(state: GameState, dt: number): void {
  // Slow Time stretches every other timer, but always runs out in real time itself.
  const scaled = hasPower(state, 'slow') ? dt * SLOW_TIME_SCALE : dt;
  state.graceMs = Math.max(0, state.graceMs - dt);

  if (hasPower(state, 'starfall')) {
    state.starfallSpawnIn -= scaled;
    if (state.starfallSpawnIn <= 0) {
      dropBonusStar(state);
      state.starfallSpawnIn += STARFALL_GAP_MS;
    }
  }

  const stillActive: ActivePower[] = [];
  for (const power of state.activePowers) {
    if (power.remaining !== null) {
      power.remaining -= power.kind === 'slow' ? dt : scaled;
      if (power.remaining <= 0) {
        emit(state, { type: 'powerEnd', kind: power.kind });
        continue;
      }
    }
    stillActive.push(power);
  }
  state.activePowers = stillActive;

  if (state.combo.count > 0) {
    state.combo.remaining -= scaled;
    if (state.combo.remaining <= 0) loseCombo(state);
  }

  for (const food of state.foods) {
    if (food.ttl !== null) food.ttl -= scaled;
  }
  state.foods = state.foods.filter((food) => food.ttl === null || food.ttl > 0);

  for (const orb of state.orbs) orb.ttl -= scaled;
  state.orbs = state.orbs.filter((orb) => orb.ttl > 0);

  for (const rock of state.asteroids) {
    if (rock.ttl === null) continue;
    rock.ttl -= scaled;
    if (rock.ttl <= 0) burst(state, rock, 8, 'rock', { speed: 2, size: 0.1 });
  }
  state.asteroids = state.asteroids.filter((rock) => rock.ttl === null || rock.ttl > 0);

  for (const mark of state.telegraphs) mark.remaining -= scaled;
  const landing = state.telegraphs.filter((mark) => mark.remaining <= 0);
  if (landing.length > 0) {
    state.telegraphs = state.telegraphs.filter((mark) => mark.remaining > 0);
    for (const mark of landing) landTelegraph(state, mark);
  }

  updateWave(state, scaled);
}

function stepPlaying(state: GameState, dt: number): void {
  updateEffects(state, dt);
  if (state.hitStopMs > 0) {
    state.hitStopMs = Math.max(0, state.hitStopMs - dt);
    return;
  }
  updateTimers(state, dt);
  state.accumulator += dt;
  let tickMs = getTickMs(state);
  while (state.phase === 'playing' && state.accumulator >= tickMs) {
    state.accumulator -= tickMs;
    advanceTick(state);
    tickMs = getTickMs(state);
  }
}

function stepDying(state: GameState, dt: number): void {
  const { death } = state;
  if (!death) return;
  if (state.hitStopMs > 0) {
    // Hold the frame on impact before anything breaks.
    state.hitStopMs = Math.max(0, state.hitStopMs - dt);
    return;
  }
  updateEffects(state, dt);
  death.elapsed += dt;

  if (death.shattered < death.total) {
    death.timer += dt;
    while (death.timer >= death.intervalMs && death.shattered < death.total) {
      death.timer -= death.intervalMs;
      const index = death.shattered;
      const t = death.total > 1 ? index / (death.total - 1) : 0;
      burst(state, state.snake[index], index === 0 ? 20 : 8, 'serpent', {
        speed: 4.5,
        size: 0.17,
        life: 950,
        t,
      });
      death.shattered += 1;
      emit(state, { type: 'shatter', index, total: death.total });
    }
    return;
  }

  death.holdMs -= dt;
  if (death.holdMs <= 0 && state.stats) {
    state.phase = 'gameover';
    emit(state, { type: 'gameover', stats: state.stats });
  }
}

/** Advance the simulation by `dt` milliseconds. */
export function stepGame(state: GameState, dt: number): GameState {
  const step = clamp(dt, 0, MAX_STEP_MS);
  switch (state.phase) {
    case 'playing':
      stepPlaying(state, step);
      break;
    case 'dying':
      stepDying(state, step);
      break;
    case 'gameover':
      updateEffects(state, step);
      break;
    default:
      break;
  }
  return state;
}

/** How far the serpent has travelled toward its next cell, 0 to 1. */
export function getInterpolation(state: GameState): number {
  if (state.phase !== 'playing' && state.phase !== 'paused') return 1;
  return clamp(state.accumulator / getTickMs(state), 0, 1);
}
