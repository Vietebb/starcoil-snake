/**
 * StarcoilNet inference in plain TypeScript: no dependencies, WebGL or WASM.
 *
 * The board is almost empty, so most of a dense convolution would only recompute
 * what an empty board produces. Each layer caches that resting response once and
 * adds the contribution of the inputs that differ from it. Convolution is linear,
 * so the result is the same as the dense sum, for a fraction of the work.
 */

import { COLS, ROWS, type Direction, type GameState } from '../game/types.ts';
import {
  ACTION_DIRECTIONS,
  GRID_CELLS,
  GRID_CHANNELS,
  SCALAR_COUNT,
  buildObservation,
  createObservation,
  type Observation,
} from './observation.ts';

/* ------------------------------------------------------------------ */
/* Manifest                                                            */
/* ------------------------------------------------------------------ */

export interface LayerSpec {
  name: string;
  shape: number[];
  dtype: 'float16';
  /** Byte offset into the checkpoint. */
  offset: number;
  /** Number of elements. */
  count: number;
}

export interface Generation {
  id: string;
  label: string;
  subtitle: string;
  file: string;
  steps: number;
  avgScore: number;
  maxScore: number;
  avgStars: number;
  avgStage: number;
}

export interface BrainManifest {
  version: number;
  layers: LayerSpec[];
  generations: Generation[];
}

const MANIFEST_VERSION = 1;

type Fields = Record<string, unknown>;

function asRecord(value: unknown, what: string): Fields {
  if (typeof value !== 'object' || value === null) throw new Error(`${what} is not an object`);
  return value as Fields;
}

function asArray(value: unknown, what: string): unknown[] {
  if (!Array.isArray(value)) throw new Error(`${what} is not a list`);
  return value;
}

function text(fields: Fields, key: string): string {
  const value = fields[key];
  if (typeof value !== 'string') throw new Error(`"${key}" is not text`);
  return value;
}

function count(fields: Fields, key: string): number {
  const value = fields[key];
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) {
    throw new Error(`"${key}" is not a valid number`);
  }
  return value;
}

export function parseLayers(value: unknown): LayerSpec[] {
  return asArray(value, 'layers').map((item) => {
    const fields = asRecord(item, 'layer');
    if (fields.dtype !== 'float16') throw new Error('Only float16 checkpoints are supported');
    return {
      name: text(fields, 'name'),
      shape: asArray(fields.shape, 'shape').map(Number),
      dtype: 'float16',
      offset: count(fields, 'offset'),
      count: count(fields, 'count'),
    };
  });
}

/** Validate `/ai/manifest.json`. Throws with a readable reason when it is malformed. */
export function parseManifest(value: unknown): BrainManifest {
  const fields = asRecord(value, 'manifest');
  const version = count(fields, 'version');
  if (version !== MANIFEST_VERSION) throw new Error(`Unsupported manifest version ${version}`);
  return {
    version,
    layers: parseLayers(fields.layers),
    generations: asArray(fields.generations, 'generations').map((item) => {
      const entry = asRecord(item, 'generation');
      return {
        id: text(entry, 'id'),
        label: text(entry, 'label'),
        subtitle: text(entry, 'subtitle'),
        file: text(entry, 'file'),
        steps: count(entry, 'steps'),
        avgScore: count(entry, 'avgScore'),
        maxScore: count(entry, 'maxScore'),
        avgStars: count(entry, 'avgStars'),
        avgStage: count(entry, 'avgStage'),
      };
    }),
  };
}

/* ------------------------------------------------------------------ */
/* Tensors                                                             */
/* ------------------------------------------------------------------ */

/** Decode one IEEE-754 half. Avoids `Float16Array`, which older browsers lack. */
export function decodeFloat16(half: number): number {
  const sign = half & 0x8000 ? -1 : 1;
  const exponent = (half >> 10) & 0x1f;
  const fraction = half & 0x3ff;
  if (exponent === 0) return sign * fraction * 2 ** -24;
  if (exponent === 31) return fraction === 0 ? sign * Infinity : NaN;
  return sign * (1 + fraction / 1024) * 2 ** (exponent - 15);
}

const KERNEL = 3;
const PAD = 1;
const POOL_ROWS = 3;
const POOL_COLS = 4;
const HIDDEN = 128;
const FEATURES = 64 * POOL_ROWS * POOL_COLS;

const EXPECTED_SHAPES: Readonly<Record<string, readonly number[]>> = {
  'conv1.weight': [32, GRID_CHANNELS, KERNEL, KERNEL],
  'conv1.bias': [32],
  'conv2.weight': [48, 32, KERNEL, KERNEL],
  'conv2.bias': [48],
  'conv3.weight': [64, 48, KERNEL, KERNEL],
  'conv3.bias': [64],
  'fc1.weight': [HIDDEN, FEATURES + SCALAR_COUNT],
  'fc1.bias': [HIDDEN],
  'policy.weight': [ACTION_DIRECTIONS.length, HIDDEN],
  'policy.bias': [ACTION_DIRECTIONS.length],
  'value.weight': [1, HIDDEN],
  'value.bias': [1],
};

function readTensors(bytes: Uint8Array, layers: readonly LayerSpec[]): Map<string, Float32Array> {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const tensors = new Map<string, Float32Array>();
  for (const [name, shape] of Object.entries(EXPECTED_SHAPES)) {
    const layer = layers.find((item) => item.name === name);
    if (!layer) throw new Error(`Checkpoint has no ${name}`);
    const size = shape.reduce((product, side) => product * side, 1);
    if (layer.shape.join() !== shape.join() || layer.count !== size) {
      throw new Error(`${name} has shape ${layer.shape.join('×')}, expected ${shape.join('×')}`);
    }
    if (layer.offset + size * 2 > bytes.byteLength) throw new Error(`Checkpoint ends inside ${name}`);
    const values = new Float32Array(size);
    for (let i = 0; i < size; i += 1) {
      values[i] = decodeFloat16(view.getUint16(layer.offset + i * 2, true));
    }
    tensors.set(name, values);
  }
  return tensors;
}

/* ------------------------------------------------------------------ */
/* Layers                                                              */
/* ------------------------------------------------------------------ */

interface ConvShape {
  inChannels: number;
  outChannels: number;
  inRows: number;
  inCols: number;
  stride: number;
}

/**
 * 3×3 convolution with padding 1, followed by ReLU. Activations are stored with
 * channels last, so the inner loop walks memory in order.
 */
export class ConvLayer {
  readonly outRows: number;
  readonly outCols: number;
  /** Activations after the latest `forward`, channels last. */
  readonly output: Float32Array;
  /** Activations for the resting input this layer was built with. */
  readonly resting: Float32Array;
  /** `output - resting`, which is what the next layer consumes. */
  readonly delta: Float32Array;

  private readonly shape: ConvShape;
  /** Weights reordered to [row][column][in][out]. */
  private readonly kernel: Float32Array;
  /** Sums before ReLU for the resting input. */
  private readonly base: Float32Array;
  /** For each input position, pairs of (output offset, kernel offset) it feeds. */
  private readonly links: readonly Int32Array[];

  /** `weight` uses PyTorch's [out][in][row][column] order. */
  constructor(
    shape: ConvShape,
    weight: Float32Array,
    bias: Float32Array,
    restingInput: Float32Array | null,
  ) {
    const { inChannels, outChannels, inRows, inCols, stride } = shape;
    this.shape = shape;
    this.outRows = Math.floor((inRows + 2 * PAD - KERNEL) / stride) + 1;
    this.outCols = Math.floor((inCols + 2 * PAD - KERNEL) / stride) + 1;

    this.kernel = new Float32Array(weight.length);
    for (let o = 0; o < outChannels; o += 1) {
      for (let i = 0; i < inChannels; i += 1) {
        for (let k = 0; k < KERNEL * KERNEL; k += 1) {
          this.kernel[(k * inChannels + i) * outChannels + o] =
            weight[(o * inChannels + i) * KERNEL * KERNEL + k];
        }
      }
    }

    const links: Int32Array[] = [];
    for (let y = 0; y < inRows; y += 1) {
      for (let x = 0; x < inCols; x += 1) {
        const pairs: number[] = [];
        for (let ky = 0; ky < KERNEL; ky += 1) {
          const top = y + PAD - ky;
          if (top < 0 || top % stride !== 0 || top / stride >= this.outRows) continue;
          for (let kx = 0; kx < KERNEL; kx += 1) {
            const left = x + PAD - kx;
            if (left < 0 || left % stride !== 0 || left / stride >= this.outCols) continue;
            pairs.push(
              ((top / stride) * this.outCols + left / stride) * outChannels,
              (ky * KERNEL + kx) * inChannels * outChannels,
            );
          }
        }
        links.push(Int32Array.from(pairs));
      }
    }
    this.links = links;

    const size = this.outRows * this.outCols * outChannels;
    this.output = new Float32Array(size);
    this.delta = new Float32Array(size);
    this.base = new Float32Array(size);
    for (let i = 0; i < size; i += 1) this.base[i] = bias[i % outChannels];
    if (restingInput) this.accumulate(restingInput, this.base);
    this.resting = this.base.map((value) => (value > 0 ? value : 0));
  }

  /** `input` is the difference from the resting input, channels last. */
  forward(input: Float32Array): void {
    const { output, delta, resting } = this;
    output.set(this.base);
    this.accumulate(input, output);
    for (let i = 0; i < output.length; i += 1) {
      const value = output[i] > 0 ? output[i] : 0;
      output[i] = value;
      delta[i] = value - resting[i];
    }
  }

  private accumulate(input: Float32Array, target: Float32Array): void {
    const { inChannels, outChannels } = this.shape;
    const { kernel, links } = this;
    for (let position = 0; position < links.length; position += 1) {
      const pairs = links[position];
      const start = position * inChannels;
      for (let channel = 0; channel < inChannels; channel += 1) {
        const value = input[start + channel];
        if (value === 0) continue;
        for (let p = 0; p < pairs.length; p += 2) {
          const out = pairs[p];
          const from = pairs[p + 1] + channel * outChannels;
          for (let o = 0; o < outChannels; o += 1) {
            target[out + o] += value * kernel[from + o];
          }
        }
      }
    }
  }
}

/** PyTorch's `AdaptiveAvgPool2d`: channels-last in, channel-major out. */
export function adaptiveAveragePool(
  input: Float32Array,
  rows: number,
  cols: number,
  channels: number,
  outRows: number,
  outCols: number,
  target: Float32Array,
): void {
  for (let oy = 0; oy < outRows; oy += 1) {
    const top = Math.floor((oy * rows) / outRows);
    const bottom = Math.ceil(((oy + 1) * rows) / outRows);
    for (let ox = 0; ox < outCols; ox += 1) {
      const left = Math.floor((ox * cols) / outCols);
      const right = Math.ceil(((ox + 1) * cols) / outCols);
      const area = (bottom - top) * (right - left);
      for (let c = 0; c < channels; c += 1) {
        let sum = 0;
        for (let y = top; y < bottom; y += 1) {
          for (let x = left; x < right; x += 1) sum += input[(y * cols + x) * channels + c];
        }
        target[(c * outRows + oy) * outCols + ox] = sum / area;
      }
    }
  }
}

export function linear(
  input: Float32Array,
  weight: Float32Array,
  bias: Float32Array,
  target: Float32Array,
): void {
  const width = input.length;
  for (let o = 0; o < target.length; o += 1) {
    const row = o * width;
    let sum = bias[o];
    for (let i = 0; i < width; i += 1) sum += input[i] * weight[row + i];
    target[o] = sum;
  }
}

export function softmax(logits: ArrayLike<number>): number[] {
  const values = Array.from(logits);
  const top = Math.max(...values);
  const weights = values.map((value) => Math.exp(value - top));
  const total = weights.reduce((sum, value) => sum + value, 0);
  return weights.map((value) => value / total);
}

/* ------------------------------------------------------------------ */
/* Brain                                                               */
/* ------------------------------------------------------------------ */

export interface Decision {
  /** Index into [up, right, down, left]. */
  action: number;
  direction: Direction;
  /** Probabilities for [up, right, down, left]. */
  probs: number[];
  /** Expected discounted reward, where 1 is 100 points. */
  value: number;
  logits: number[];
}

/** Draw an action from `probs` with a uniform `roll` in [0, 1). */
export function sampleAction(probs: readonly number[], roll: number): number {
  let cumulative = 0;
  for (let i = 0; i < probs.length; i += 1) {
    cumulative += probs[i];
    if (roll < cumulative) return i;
  }
  return probs.length - 1;
}

export class StarcoilBrain {
  private readonly conv1: ConvLayer;
  private readonly conv2: ConvLayer;
  private readonly conv3: ConvLayer;
  private readonly tensors: ReadonlyMap<string, Float32Array>;

  private readonly observation = createObservation();
  private readonly cells = new Float32Array(GRID_CELLS * GRID_CHANNELS);
  private readonly pooled = new Float32Array(FEATURES);
  private readonly features = new Float32Array(FEATURES + SCALAR_COUNT);
  private readonly hidden = new Float32Array(HIDDEN);
  private readonly logits = new Float32Array(ACTION_DIRECTIONS.length);
  private readonly value = new Float32Array(1);

  /** `layers` is the manifest's layer table. Throws when the file does not match it. */
  constructor(checkpoint: Uint8Array, layers: readonly LayerSpec[]) {
    this.tensors = readTensors(checkpoint, layers);
    this.conv1 = new ConvLayer(
      { inChannels: GRID_CHANNELS, outChannels: 32, inRows: ROWS, inCols: COLS, stride: 1 },
      this.tensor('conv1.weight'),
      this.tensor('conv1.bias'),
      null,
    );
    this.conv2 = new ConvLayer(
      {
        inChannels: 32,
        outChannels: 48,
        inRows: this.conv1.outRows,
        inCols: this.conv1.outCols,
        stride: 2,
      },
      this.tensor('conv2.weight'),
      this.tensor('conv2.bias'),
      this.conv1.resting,
    );
    this.conv3 = new ConvLayer(
      {
        inChannels: 48,
        outChannels: 64,
        inRows: this.conv2.outRows,
        inCols: this.conv2.outCols,
        stride: 2,
      },
      this.tensor('conv3.weight'),
      this.tensor('conv3.bias'),
      this.conv2.resting,
    );
  }

  /** The greedy decision for a live game. */
  decide(state: GameState): Decision {
    return this.evaluate(buildObservation(state, this.observation));
  }

  evaluate({ grid, scalars }: Observation): Decision {
    const { cells, conv1, conv2, conv3, pooled, features, hidden, logits, value } = this;
    for (let c = 0; c < GRID_CHANNELS; c += 1) {
      const plane = c * GRID_CELLS;
      for (let i = 0; i < GRID_CELLS; i += 1) cells[i * GRID_CHANNELS + c] = grid[plane + i];
    }
    conv1.forward(cells);
    conv2.forward(conv1.delta);
    conv3.forward(conv2.delta);
    adaptiveAveragePool(
      conv3.output,
      conv3.outRows,
      conv3.outCols,
      64,
      POOL_ROWS,
      POOL_COLS,
      pooled,
    );
    features.set(pooled);
    features.set(scalars, FEATURES);
    linear(features, this.tensor('fc1.weight'), this.tensor('fc1.bias'), hidden);
    for (let i = 0; i < HIDDEN; i += 1) if (hidden[i] < 0) hidden[i] = 0;
    linear(hidden, this.tensor('policy.weight'), this.tensor('policy.bias'), logits);
    linear(hidden, this.tensor('value.weight'), this.tensor('value.bias'), value);

    if (!logits.every(Number.isFinite) || !Number.isFinite(value[0])) {
      throw new Error('The network produced a value that is not finite');
    }
    const action = logits.indexOf(Math.max(...logits));
    return {
      action,
      direction: ACTION_DIRECTIONS[action],
      probs: softmax(logits),
      value: value[0],
      logits: Array.from(logits),
    };
  }

  private tensor(name: string): Float32Array {
    const values = this.tensors.get(name);
    if (!values) throw new Error(`Checkpoint has no ${name}`);
    return values;
  }
}

/* ------------------------------------------------------------------ */
/* Loading                                                             */
/* ------------------------------------------------------------------ */

async function fetchAsset(url: string): Promise<Response> {
  // Checkpoints keep their names between training runs, so always revalidate.
  const response = await fetch(url, { cache: 'no-cache' });
  if (!response.ok) throw new Error(`${url} answered ${response.status}`);
  return response;
}

/** `baseUrl` is the folder that holds `manifest.json`, with a trailing slash. */
export async function loadManifest(baseUrl: string): Promise<BrainManifest> {
  const response = await fetchAsset(`${baseUrl}manifest.json`);
  return parseManifest(await response.json());
}

export async function loadBrain(
  baseUrl: string,
  manifest: BrainManifest,
  generation: Generation,
): Promise<StarcoilBrain> {
  const response = await fetchAsset(`${baseUrl}${encodeURIComponent(generation.file)}`);
  return new StarcoilBrain(new Uint8Array(await response.arrayBuffer()), manifest.layers);
}
