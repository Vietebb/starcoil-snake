/** Shared, DOM-free type definitions for STARCOIL. */

export const COLS = 28;
export const ROWS = 20;

export const THEME_IDS = ['celestial', 'koi', 'blueprint'] as const;
export type ThemeId = (typeof THEME_IDS)[number];

export const DIFFICULTY_IDS = ['chill', 'classic', 'comet', 'hyper'] as const;
export type DifficultyId = (typeof DIFFICULTY_IDS)[number];

export const POWER_UP_IDS = [
  'gravity',
  'phase',
  'slow',
  'gemini',
  'shield',
  'trim',
  'nova',
  'starfall',
  'wormhole',
] as const;
export type PowerUpId = (typeof POWER_UP_IDS)[number];

export type Direction = 'up' | 'down' | 'left' | 'right';

export type GamePhase = 'title' | 'playing' | 'paused' | 'dying' | 'gameover';

export interface Cell {
  x: number;
  y: number;
}

export interface DifficultyConfig {
  id: DifficultyId;
  label: string;
  blurb: string;
  /** Milliseconds per grid step on stage one. */
  baseTickMs: number;
  /** Fastest the serpent may ever travel. */
  minTickMs: number;
  /** Milliseconds removed from the step per stage climbed. */
  tickStepMs: number;
  scoreMultiplier: number;
  /** How long the combo bar takes to drain after a star. */
  comboWindowMs: number;
  /** Asteroids telegraphed when a run begins. */
  startAsteroids: number;
  /** Additional permanent asteroids telegraphed at each new stage. */
  asteroidsPerStage: number;
  maxAsteroids: number;
  waveIntervalMs: number;
  /** Gap between meteors during a shower. */
  meteorGapMs: number;
  /** Walls turn the serpent and asteroids crumble instead of killing. */
  gentle: boolean;
}

export type FoodKind = 'star' | 'golden' | 'bonus' | 'crystal';

export interface Food extends Cell {
  id: number;
  kind: FoodKind;
  bornAt: number;
  /** Remaining life in ms, or null when it stays until eaten. */
  ttl: number | null;
  maxTtl: number | null;
  /** Previous cell and move time, so the renderer can glide magnetised food. */
  fromX: number;
  fromY: number;
  movedAt: number;
}

export interface PowerUpOrb extends Cell {
  id: number;
  kind: PowerUpId;
  bornAt: number;
  ttl: number;
  maxTtl: number;
}

export interface ActivePower {
  kind: PowerUpId;
  /** Remaining ms. Null means "held until used" (shield). */
  remaining: number | null;
  duration: number | null;
}

export interface Asteroid extends Cell {
  id: number;
  seed: number;
  bornAt: number;
  /** Null for permanent asteroids; meteors burn out after a while. */
  ttl: number | null;
}

/** A warning ring marking where a hazard is about to land. */
export interface Telegraph extends Cell {
  id: number;
  source: 'asteroid' | 'meteor';
  seed: number;
  remaining: number;
  total: number;
}

export type WaveKind = 'meteor' | 'starfall';

export interface WaveEvent {
  kind: WaveKind;
  stage: 'warning' | 'active';
  remaining: number;
  total: number;
  nextSpawnIn: number;
}

export type ParticleTone = 'star' | 'golden' | 'crystal' | 'rock' | 'serpent' | 'power' | 'shield';

/** Positions and velocities are expressed in grid cells (and cells per second). */
export interface Particle extends Cell {
  vx: number;
  vy: number;
  life: number;
  maxLife: number;
  size: number;
  rotation: number;
  spin: number;
  tone: ParticleTone;
  /** Position along the serpent gradient, 0 (head) to 1 (tail). */
  t: number;
  power: PowerUpId | null;
  shape: 'mote' | 'ring';
}

export interface FloatingText extends Cell {
  text: string;
  life: number;
  maxLife: number;
  tone: 'score' | 'golden' | 'crystal' | 'power' | 'warning';
}

export interface ConstellationNode extends Cell {
  bornAt: number;
  golden: boolean;
}

export interface ConstellationEdge {
  a: Cell;
  b: Cell;
  bornAt: number;
}

export interface Constellation {
  nodes: ConstellationNode[];
  edges: ConstellationEdge[];
}

export interface FadingConstellation extends Constellation {
  remaining: number;
  total: number;
}

export interface ComboState {
  /** Consecutive stars eaten before the bar drained. */
  count: number;
  multiplier: number;
  remaining: number;
  window: number;
}

export type DeathCause = 'wall' | 'self' | 'asteroid';

export interface DeathState {
  cause: DeathCause;
  elapsed: number;
  total: number;
  shattered: number;
  intervalMs: number;
  timer: number;
  holdMs: number;
}

export interface RunStats {
  score: number;
  stage: number;
  length: number;
  maxCombo: number;
  stars: number;
  cause: DeathCause;
  difficulty: DifficultyId;
}

export type GameEvent =
  | { type: 'start' }
  | { type: 'turn' }
  | { type: 'eat'; kind: FoodKind; points: number; combo: number }
  | { type: 'comboLost'; combo: number }
  | { type: 'goldenSpawn' }
  | { type: 'orbSpawn'; kind: PowerUpId }
  | { type: 'power'; kind: PowerUpId }
  | { type: 'powerEnd'; kind: PowerUpId }
  | { type: 'shieldHit'; cause: DeathCause }
  | { type: 'bump'; cause: DeathCause }
  | { type: 'waveWarning'; kind: WaveKind }
  | { type: 'waveStart'; kind: WaveKind }
  | { type: 'meteorImpact' }
  | { type: 'stageUp'; stage: number }
  | { type: 'death'; cause: DeathCause }
  | { type: 'shatter'; index: number; total: number }
  | { type: 'gameover'; stats: RunStats };

export interface GameState {
  phase: GamePhase;
  theme: ThemeId;
  difficulty: DifficultyId;

  /** Gameplay random state. Cosmetic randomness uses `fxSeed` so it never alters a run. */
  rngSeed: number;
  fxSeed: number;
  nextId: number;

  /** Milliseconds of simulated animation time. Frozen while paused. */
  clock: number;
  accumulator: number;
  tickCount: number;

  /** Head first. */
  snake: Cell[];
  /** Serpent before the latest step, for render interpolation. */
  previous: Cell[];
  direction: Direction;
  inputQueue: Direction[];
  pendingGrowth: number;
  /** Brief untouchable window after a shield breaks. */
  graceMs: number;

  foods: Food[];
  orbs: PowerUpOrb[];
  powerBag: PowerUpId[];
  activePowers: ActivePower[];
  /** Stars banked toward the next power-up, 0 to 4. */
  powerMeter: number;
  starfallSpawnIn: number;

  asteroids: Asteroid[];
  telegraphs: Telegraph[];
  wave: WaveEvent | null;
  nextWaveIn: number;
  waveCount: number;

  score: number;
  starsEaten: number;
  /** Absolute zero-based stage; wraps through the eight constellations. */
  stage: number;
  combo: ComboState;
  maxCombo: number;

  constellation: Constellation;
  fadingConstellation: FadingConstellation | null;

  particles: Particle[];
  floatingTexts: FloatingText[];
  /** 0 to 1 trauma value that decays over time. */
  shake: number;
  hitStopMs: number;
  death: DeathState | null;
  stats: RunStats | null;

  events: GameEvent[];
}
