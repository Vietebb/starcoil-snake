import { describe, expect, it } from 'vitest';

import {
  ConvLayer,
  StarcoilBrain,
  adaptiveAveragePool,
  decodeFloat16,
  parseLayers,
  parseManifest,
  sampleAction,
  type LayerSpec,
} from '../src/ai/cnn.ts';
import {
  ACTION_DIRECTIONS,
  CHANNEL,
  GRID_CELLS,
  GRID_SIZE,
  buildObservation,
  createObservation,
} from '../src/ai/observation.ts';
import {
  activatePower,
  createGame,
  getTickMs,
  placeFood,
  queueDirection,
  spawnOrb,
  startGame,
  stepGame,
} from '../src/game/engine.ts';
import {
  COLS,
  POWER_UP_IDS,
  ROWS,
  type Cell,
  type Direction,
  type GameState,
} from '../src/game/types.ts';

/* ------------------------------------------------------------------ */
/* Helpers                                                             */
/* ------------------------------------------------------------------ */

const at = (x: number, y: number): Cell => ({ x, y });

function emptyRun(): GameState {
  const state = createGame({ seed: 7, difficulty: 'classic' });
  startGame(state);
  state.foods = [];
  state.orbs = [];
  state.asteroids = [];
  state.telegraphs = [];
  return state;
}

/** Every non-zero cell of a channel as "x,y" to value. */
function cellsOf(grid: Float32Array, channel: number): Record<string, number> {
  const found: Record<string, number> = {};
  for (let i = 0; i < GRID_CELLS; i += 1) {
    const value = grid[channel * GRID_CELLS + i];
    if (value !== 0) found[`${i % COLS},${Math.floor(i / COLS)}`] = value;
  }
  return found;
}

/** Repeatable noise in [-1, 1). */
function noise(seed: number): () => number {
  let state = seed;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) | 0;
    return state / 2 ** 31;
  };
}

function maxDifference(actual: ArrayLike<number>, expected: ArrayLike<number>): number {
  expect(actual.length).toBe(expected.length);
  let worst = 0;
  for (let i = 0; i < expected.length; i += 1) {
    worst = Math.max(worst, Math.abs(actual[i] - expected[i]));
  }
  return worst;
}

/* ------------------------------------------------------------------ */
/* Observation                                                         */
/* ------------------------------------------------------------------ */

describe('buildObservation', () => {
  it('has the shapes the network was trained on', () => {
    const { grid, scalars } = buildObservation(emptyRun());
    expect(grid).toBeInstanceOf(Float32Array);
    expect(grid).toHaveLength(16 * 20 * 28);
    expect(scalars).toHaveLength(14);
  });

  it('draws the head and a body that fades toward the tail', () => {
    const state = emptyRun();
    state.snake = [at(9, 10), at(8, 10), at(7, 10), at(6, 10), at(5, 10)];
    const { grid } = buildObservation(state);
    expect(cellsOf(grid, CHANNEL.head)).toEqual({ '9,10': 1 });
    const body = cellsOf(grid, CHANNEL.body);
    expect(Object.keys(body)).toHaveLength(4);
    expect(body['8,10']).toBe(1);
    expect(body['7,10']).toBeCloseTo(1 - 0.85 / 3, 6);
    expect(body['6,10']).toBeCloseTo(1 - 1.7 / 3, 6);
    expect(body['5,10']).toBeCloseTo(0.15, 6);
  });

  it('gives every kind of item its own channel', () => {
    const state = emptyRun();
    placeFood(state, 'star', at(1, 2));
    placeFood(state, 'bonus', at(2, 2));
    placeFood(state, 'golden', at(3, 2));
    placeFood(state, 'crystal', at(4, 2));
    state.asteroids.push({ id: 90, x: 5, y: 2, seed: 1, bornAt: 0, ttl: null });
    state.telegraphs.push({
      id: 91,
      x: 6,
      y: 2,
      source: 'meteor',
      seed: 1,
      remaining: 425,
      total: 1700,
    });
    POWER_UP_IDS.forEach((kind, i) => spawnOrb(state, kind, at(10 + i, 4)));

    const { grid } = buildObservation(state);
    expect(cellsOf(grid, 2)).toEqual({ '1,2': 1, '2,2': 1 });
    expect(cellsOf(grid, 3)).toEqual({ '3,2': 1 });
    expect(cellsOf(grid, 4)).toEqual({ '4,2': 1 });
    expect(cellsOf(grid, 5)).toEqual({ '5,2': 1 });
    expect(cellsOf(grid, 6)).toEqual({ '6,2': 0.75 });
    POWER_UP_IDS.forEach((_, i) => {
      expect(cellsOf(grid, 7 + i)).toEqual({ [`${10 + i},4`]: 1 });
    });
  });

  it('orders direction, timers, combo, stage and length', () => {
    const state = emptyRun();
    (['up', 'right', 'down', 'left'] as const).forEach((direction, i) => {
      state.direction = direction;
      const expected = [0, 0, 0, 0];
      expected[i] = 1;
      expect(Array.from(buildObservation(state).scalars.slice(0, 4))).toEqual(expected);
    });

    const timers = ['gravity', 'phase', 'slow', 'gemini', 'shield', 'starfall', 'wormhole'] as const;
    for (const kind of timers) activatePower(state, kind);
    state.activePowers.forEach((power, i) => {
      if (power.remaining !== null) power.remaining *= (i + 1) / 8;
    });
    state.combo = { count: 3, multiplier: 2, remaining: 1300, window: 5200 };
    state.stage = 10;
    const { scalars } = buildObservation(state);
    const expected = [1 / 8, 2 / 8, 3 / 8, 4 / 8, 1, 6 / 8, 7 / 8, 0.25, 2 / 8, 5 / 60];
    expect(maxDifference(scalars.slice(4), expected)).toBeLessThan(1e-6);
  });

  it('clears reused buffers', () => {
    const target = createObservation();
    target.grid.fill(9);
    target.scalars.fill(9);
    const state = emptyRun();
    expect(buildObservation(state, target)).toEqual(buildObservation(state));
  });
});

/* ------------------------------------------------------------------ */
/* Tensors                                                             */
/* ------------------------------------------------------------------ */

describe('decodeFloat16', () => {
  it.each([
    [0x0000, 0],
    [0x3c00, 1],
    [0xc000, -2],
    [0x3555, 0.333251953125],
    [0x7bff, 65504],
    [0x0400, 2 ** -14],
    [0x0001, 2 ** -24],
    [0x83ff, -1023 * 2 ** -24],
    [0x7c00, Infinity],
    [0xfc00, -Infinity],
  ])('decodes bits %i as %d', (half, expected) => {
    expect(decodeFloat16(half)).toBe(expected);
  });

  it('keeps negative zero and NaN', () => {
    expect(Object.is(decodeFloat16(0x8000), -0)).toBe(true);
    expect(decodeFloat16(0x7e00)).toBeNaN();
  });
});

/** The textbook dense convolution on [channel][row][column] data, with ReLU. */
function denseConv(
  input: Float32Array,
  rows: number,
  cols: number,
  weight: Float32Array,
  bias: Float32Array,
  stride: number,
): number[] {
  const outChannels = bias.length;
  const inChannels = weight.length / (outChannels * 9);
  const out: number[] = [];
  for (let o = 0; o < outChannels; o += 1) {
    for (let y = -1; y + 2 <= rows; y += stride) {
      for (let x = -1; x + 2 <= cols; x += stride) {
        let sum = bias[o];
        for (let i = 0; i < inChannels; i += 1) {
          for (let k = 0; k < 9; k += 1) {
            const row = y + Math.floor(k / 3);
            const col = x + (k % 3);
            if (row < 0 || row >= rows || col < 0 || col >= cols) continue;
            sum += input[(i * rows + row) * cols + col] * weight[(o * inChannels + i) * 9 + k];
          }
        }
        out.push(Math.max(0, sum));
      }
    }
  }
  return out;
}

function channelsLast(input: Float32Array, channels: number): Float32Array {
  const cells = input.length / channels;
  return Float32Array.from(input, (_, i) => input[(i % channels) * cells + Math.floor(i / channels)]);
}

function channelsFirst(input: Float32Array, channels: number): Float32Array {
  const cells = input.length / channels;
  return Float32Array.from(input, (_, i) => input[(i % cells) * channels + Math.floor(i / cells)]);
}

describe('ConvLayer', () => {
  it.each([
    [1, 6, 8],
    [2, 6, 8],
    [2, 5, 7],
  ])('matches a dense convolution (stride %i on %i×%i)', (stride, rows, cols) => {
    const random = noise(stride * 100 + rows);
    const fill = (size: number): Float32Array => Float32Array.from({ length: size }, random);
    const [inChannels, outChannels] = [3, 4];
    const weight = fill(outChannels * inChannels * 9);
    const bias = fill(outChannels);
    const resting = fill(inChannels * rows * cols);
    const input = resting.map((value) => (random() > 0 ? value : random()));

    const layer = new ConvLayer(
      { inChannels, outChannels, inRows: rows, inCols: cols, stride },
      weight,
      bias,
      channelsLast(resting, inChannels),
    );
    layer.forward(channelsLast(input.map((value, i) => value - resting[i]), inChannels));

    const expected = denseConv(input, rows, cols, weight, bias, stride);
    expect(maxDifference(channelsFirst(layer.output, outChannels), expected)).toBeLessThan(1e-5);
  });

  it('shrinks the board to 10×14 and then 5×7', () => {
    const build = (inRows: number, inCols: number): ConvLayer =>
      new ConvLayer(
        { inChannels: 1, outChannels: 1, inRows, inCols, stride: 2 },
        new Float32Array(9),
        new Float32Array(1),
        null,
      );
    const second = build(ROWS, COLS);
    expect([second.outRows, second.outCols]).toEqual([10, 14]);
    const third = build(10, 14);
    expect([third.outRows, third.outCols]).toEqual([5, 7]);
  });
});

describe('adaptiveAveragePool', () => {
  it('uses the same overlapping windows as PyTorch for 5×7 to 3×4', () => {
    const input = Float32Array.from({ length: 35 }, (_, i) => i);
    const output = new Float32Array(12);
    adaptiveAveragePool(input, 5, 7, 1, 3, 4, output);
    // Rows 0-1, 1-3, 3-4 and columns 0-1, 1-3, 3-5, 5-6.
    const rows = [3.5, 14, 24.5];
    const cols = [0.5, 2, 4, 5.5];
    expect(Array.from(output)).toEqual(rows.flatMap((row) => cols.map((col) => row + col)));
  });
});

/* ------------------------------------------------------------------ */
/* Brain                                                               */
/* ------------------------------------------------------------------ */

const SHAPES: readonly (readonly [string, readonly number[]])[] = [
  ['conv1.weight', [32, 16, 3, 3]],
  ['conv1.bias', [32]],
  ['conv2.weight', [48, 32, 3, 3]],
  ['conv2.bias', [48]],
  ['conv3.weight', [64, 48, 3, 3]],
  ['conv3.bias', [64]],
  ['fc1.weight', [128, 782]],
  ['fc1.bias', [128]],
  ['policy.weight', [4, 128]],
  ['policy.bias', [4]],
  ['value.weight', [1, 128]],
  ['value.bias', [1]],
];

/** A checkpoint of random halves with magnitudes around 1/16. */
function syntheticCheckpoint(seed: number): { bytes: Uint8Array; layers: LayerSpec[] } {
  let offset = 0;
  const layers = SHAPES.map(([name, shape]): LayerSpec => {
    const count = shape.reduce((product, side) => product * side, 1);
    const layer: LayerSpec = { name, shape: [...shape], dtype: 'float16', offset, count };
    offset += count * 2;
    return layer;
  });
  const bytes = new Uint8Array(offset);
  const view = new DataView(bytes.buffer);
  const random = noise(seed);
  for (let i = 0; i < offset; i += 2) {
    const sign = random() < 0 ? 0x8000 : 0;
    view.setUint16(i, sign | 0x2c00 | Math.floor(Math.abs(random()) * 1023), true);
  }
  return { bytes, layers };
}

describe('StarcoilBrain', () => {
  it('matches a dense forward pass on synthetic weights', () => {
    const { bytes, layers } = syntheticCheckpoint(5);
    const view = new DataView(bytes.buffer);
    const tensor = (name: string): Float32Array => {
      const layer = layers.find((item) => item.name === name);
      if (!layer) throw new Error(name);
      return Float32Array.from({ length: layer.count }, (_, i) =>
        decodeFloat16(view.getUint16(layer.offset + i * 2, true)),
      );
    };
    const dense = (input: ArrayLike<number>, name: string): number[] => {
      const weight = tensor(`${name}.weight`);
      return Array.from(tensor(`${name}.bias`), (bias, o) => {
        let sum = bias;
        for (let i = 0; i < input.length; i += 1) sum += input[i] * weight[o * input.length + i];
        return sum;
      });
    };

    const observation = createObservation();
    const random = noise(9);
    for (let i = 0; i < GRID_SIZE; i += 1) {
      const value = random();
      observation.grid[i] = value > 0.8 ? value : 0;
    }
    observation.scalars.forEach((_, i) => {
      observation.scalars[i] = Math.abs(random());
    });

    let planes = observation.grid;
    let [rows, cols] = [ROWS, COLS];
    for (const [name, stride] of [
      ['conv1', 1],
      ['conv2', 2],
      ['conv3', 2],
    ] as const) {
      const weight = tensor(`${name}.weight`);
      planes = Float32Array.from(
        denseConv(planes, rows, cols, weight, tensor(`${name}.bias`), stride),
      );
      rows = Math.ceil(rows / stride);
      cols = Math.ceil(cols / stride);
    }
    const pooled = new Float32Array(768);
    adaptiveAveragePool(channelsLast(planes, 64), 5, 7, 64, 3, 4, pooled);
    const hidden = dense([...pooled, ...observation.scalars], 'fc1').map((v) => Math.max(0, v));
    const logits = dense(hidden, 'policy');
    const [value] = dense(hidden, 'value');

    const decision = new StarcoilBrain(bytes, layers).evaluate(observation);
    const scale = Math.max(1, ...logits.map(Math.abs), Math.abs(value));
    expect(maxDifference(decision.logits, logits) / scale).toBeLessThan(1e-4);
    expect(Math.abs(decision.value - value) / scale).toBeLessThan(1e-4);
  });

  it('returns a consistent decision for a live game', () => {
    const { bytes, layers } = syntheticCheckpoint(3);
    const brain = new StarcoilBrain(bytes, layers);
    const decision = brain.decide(emptyRun());
    expect(decision.probs).toHaveLength(4);
    expect(decision.probs.reduce((sum, p) => sum + p, 0)).toBeCloseTo(1, 6);
    expect(decision.probs[decision.action]).toBe(Math.max(...decision.probs));
    expect(decision.direction).toBe(ACTION_DIRECTIONS[decision.action]);
    // No state leaks from one decision to the next.
    expect(brain.decide(emptyRun())).toEqual(decision);
  });

  it('rejects truncated files and unexpected shapes', () => {
    const { bytes, layers } = syntheticCheckpoint(3);
    expect(() => new StarcoilBrain(bytes.slice(0, 1000), layers)).toThrow(/ends inside/);
    const wrong = layers.map((layer) =>
      layer.name === 'fc1.bias' ? { ...layer, shape: [64], count: 64 } : layer,
    );
    expect(() => new StarcoilBrain(bytes, wrong)).toThrow(/fc1\.bias/);
  });
});

describe('sampleAction', () => {
  it('follows the cumulative distribution', () => {
    const probs = [0.1, 0.2, 0.3, 0.4];
    expect([0, 0.15, 0.35, 0.7, 0.9999].map((roll) => sampleAction(probs, roll))).toEqual([
      0, 1, 2, 3, 3,
    ]);
  });
});

describe('parseManifest', () => {
  const generation = {
    id: 'gen0',
    label: 'Gen 0',
    subtitle: 'Untrained',
    file: 'gen0-untrained.bin',
    steps: 0,
    avgScore: 1.5,
    maxScore: 10,
    avgStars: 0.2,
    avgStage: 1,
  };

  it('accepts the exported schema', () => {
    const { layers } = syntheticCheckpoint(1);
    const manifest = parseManifest({
      version: 1,
      architecture: { name: 'StarcoilNet' },
      layers,
      generations: [generation],
    });
    expect(manifest).toEqual({ version: 1, layers, generations: [generation] });
  });

  it('rejects malformed input with a reason', () => {
    expect(() => parseManifest(null)).toThrow(/not an object/);
    expect(() => parseManifest({ version: 2 })).toThrow(/version/);
    expect(() =>
      parseManifest({ version: 1, layers: [], generations: [{ ...generation, steps: 'many' }] }),
    ).toThrow(/steps/);
  });
});

/* ------------------------------------------------------------------ */
/* Parity with Python                                                  */
/* ------------------------------------------------------------------ */

interface Trace {
  seed: number;
  /** One digit per step, indexing [up, right, down, left]. */
  actions: string;
  /** [score, head cell, length, random state] after each step. */
  states: [number, number, number, number][];
  observations: { tick: number; indices: number[]; values: number[]; scalars: number[] }[];
  dead: boolean;
}

interface Fixture {
  layers: unknown;
  weightsBase64: string;
  grid: number[];
  scalars: number[];
  logits: number[];
  probs: number[];
  value: number;
  traces: Trace[];
}

/**
 * Written by `modal run rl/modal_train.py`, or by its local smoke run. A glob
 * yields nothing when a file is missing, so a fresh clone skips these tests.
 */
const fixtures = Object.entries(
  import.meta.glob<Fixture>(
    ['./fixtures/cnn-parity.json', '../rl/checkpoints/smoke/tests/fixtures/cnn-parity.json'],
    { eager: true, import: 'default' },
  ),
);

describe('parity with Python', () => {
  if (fixtures.length === 0) {
    it.skip('needs a fixture: run `python rl/modal_train.py --local-smoke`', () => undefined);
  }

  describe.each(fixtures)('%s', (_, fixture) => {
    it('reproduces the PyTorch forward pass', () => {
      const bytes = Uint8Array.from(atob(fixture.weightsBase64), (char) => char.charCodeAt(0));
      const brain = new StarcoilBrain(bytes, parseLayers(fixture.layers));
      const decision = brain.evaluate({
        grid: Float32Array.from(fixture.grid),
        scalars: Float32Array.from(fixture.scalars),
      });
      expect(maxDifference(decision.logits, fixture.logits)).toBeLessThan(1e-2);
      expect(maxDifference(decision.probs, fixture.probs)).toBeLessThan(1e-2);
      expect(Math.abs(decision.value - fixture.value)).toBeLessThan(1e-2);
    });

    it('replays every Python run in the live engine', () => {
      for (const trace of fixture.traces) {
        const state = createGame({ seed: trace.seed, difficulty: 'classic' });
        startGame(state);
        const samples = new Map(trace.observations.map((sample) => [sample.tick, sample]));

        const checkObservation = (tick: number): void => {
          const sample = samples.get(tick);
          if (!sample) return;
          const expected = new Float32Array(GRID_SIZE);
          sample.indices.forEach((index, i) => {
            expected[index] = sample.values[i];
          });
          const { grid, scalars } = buildObservation(state);
          const where = `seed ${trace.seed}, step ${tick}`;
          expect(maxDifference(grid, expected), `grid at ${where}`).toBeLessThan(1e-5);
          expect(maxDifference(scalars, sample.scalars), `scalars at ${where}`).toBeLessThan(1e-5);
        };

        checkObservation(0);
        trace.states.forEach((expected, i) => {
          const direction: Direction = ACTION_DIRECTIONS[Number(trace.actions[i])];
          queueDirection(state, direction);
          // Exactly one grid step, without the cosmetic hit-stop pauses.
          state.hitStopMs = 0;
          state.accumulator = 0;
          stepGame(state, getTickMs(state));
          const head = state.snake[0];
          expect(
            [state.score, head.y * COLS + head.x, state.snake.length, state.rngSeed >>> 0],
            `seed ${trace.seed}, step ${i + 1}`,
          ).toEqual(expected);
          checkObservation(i + 1);
        });
        expect(state.phase === 'dying').toBe(trace.dead);
      }
    });
  });
});
