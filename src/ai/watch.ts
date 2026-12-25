/**
 * The Neural Brain panel. It loads checkpoints, plays the game it is given and
 * shows what the network is thinking. The page decides when runs begin and end.
 */

import { queueDirection, stepGame } from '../game/engine.ts';
import type { GameState } from '../game/types.ts';
import {
  loadBrain,
  loadManifest,
  sampleAction,
  type BrainManifest,
  type Decision,
  type Generation,
  type StarcoilBrain,
} from './cnn.ts';
import { ACTION_DIRECTIONS } from './observation.ts';

const ASSETS_URL = `${import.meta.env.BASE_URL}ai/`;

/** Shown until the manifest arrives, so the selector never jumps. */
const GENERATIONS = [
  { id: 'gen0', label: 'Gen 0', subtitle: 'Untrained' },
  { id: 'gen1', label: 'Gen 1', subtitle: 'Early' },
  { id: 'gen2', label: 'Gen 2', subtitle: 'Learning' },
  { id: 'gen3', label: 'Gen 3', subtitle: 'Master' },
] as const;
const DEFAULT_GENERATION = 'gen3';

const SPEEDS = [1, 2, 4] as const;

/** Shorter than the fastest Classic step, so every step gets its own decision. */
const SLICE_MS = 40;

/**
 * After this many steps without scoring, sample from the policy instead of taking
 * its top choice, which breaks endless loops. `STALL_TICKS` in rl/ppo.py applies
 * the same rule when measuring the averages shown here.
 */
const STALL_TICKS = 120;

const ARROWS = { up: '↑', right: '→', down: '↓', left: '←' } as const;

const compactFormat = new Intl.NumberFormat('en-US', {
  notation: 'compact',
  maximumFractionDigits: 1,
});
const scoreFormat = new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 });

interface Bar {
  root: HTMLElement;
  fill: HTMLElement;
  percent: HTMLElement;
}

export interface WatchHandlers {
  /** The chosen generation is ready and a fresh run should begin. */
  onReady: () => void;
}

export class WatchPanel {
  private readonly root: HTMLElement;
  private readonly note: HTMLElement;
  private readonly valueText: HTMLElement;
  private readonly bars: Bar[];
  private readonly generationInputs = new Map<string, HTMLInputElement>();
  private readonly speedInputs: HTMLInputElement[] = [];
  private readonly handlers: WatchHandlers;

  private manifest: BrainManifest | null = null;
  private readonly brains = new Map<string, StarcoilBrain>();
  private brain: StarcoilBrain | null = null;
  private selected: string = DEFAULT_GENERATION;
  /** Identifies the newest selection, so a slow download cannot replace it. */
  private request = 0;

  private speed = 1;
  private plannedTick = -1;
  private lastScore = 0;
  private lastScoreTick = 0;

  constructor(root: HTMLElement, handlers: WatchHandlers) {
    this.root = root;
    this.handlers = handlers;
    this.note = this.find('#brain-note');
    this.valueText = this.find('#brain-value');
    this.bars = this.buildBars(this.find('#brain-bars'));
    this.buildGenerations(this.find('#brain-generations'));
    this.buildSpeeds(this.find('#brain-speeds'));
  }

  /** The selected generation, for example "Gen 3 · Master". */
  get title(): string {
    const { label, subtitle } =
      this.generation(this.selected) ??
      GENERATIONS.find((item) => item.id === this.selected) ??
      GENERATIONS[0];
    return `${label} · ${subtitle}`;
  }

  /** Show the panel and load the current generation. */
  open(): void {
    this.root.hidden = false;
    this.setSpeed(1);
    void this.select(this.selected);
  }

  close(): void {
    this.request += 1;
    this.brain = null;
    this.root.hidden = true;
  }

  /** Forget everything about the previous run. */
  beginRun(): void {
    this.plannedTick = -1;
    this.lastScore = 0;
    this.lastScoreTick = 0;
  }

  /** Advance a run by `dt` real milliseconds. The board holds still without a brain. */
  step(game: GameState, dt: number): void {
    if (game.phase !== 'playing') {
      // The shatter always plays at normal speed.
      stepGame(game, dt);
      return;
    }
    let left = dt * this.speed;
    while (left > 0 && game.phase === 'playing') {
      if (!this.brain) return;
      if (this.plannedTick !== game.tickCount) this.plan(game, this.brain);
      const slice = Math.min(left, SLICE_MS);
      stepGame(game, slice);
      left -= slice;
    }
  }

  /* ---------------------------------------------------------------- */

  private plan(game: GameState, brain: StarcoilBrain): void {
    this.plannedTick = game.tickCount;
    if (game.score !== this.lastScore) {
      this.lastScore = game.score;
      this.lastScoreTick = game.tickCount;
    }
    try {
      const decision = brain.decide(game);
      const stalled = game.tickCount - this.lastScoreTick >= STALL_TICKS;
      const action = stalled ? sampleAction(decision.probs, Math.random()) : decision.action;
      // The engine ignores repeats and reversals, exactly as in training.
      queueDirection(game, ACTION_DIRECTIONS[action]);
      this.showDecision(decision, action);
    } catch (error) {
      this.fail('This generation could not play', error);
    }
  }

  private async select(id: string): Promise<void> {
    this.request += 1;
    const { request } = this;
    this.selected = id;
    this.brain = null;
    this.clearDecision();
    const input = this.generationInputs.get(id);
    if (input) input.checked = true;
    this.setNote('Loading weights…');

    try {
      if (!this.manifest) {
        const manifest = await loadManifest(ASSETS_URL);
        this.manifest = manifest;
        this.describeGenerations();
      }
      const generation = this.generation(id);
      if (!generation) throw new Error(`The manifest has no ${id}`);
      const brain = this.brains.get(id) ?? (await loadBrain(ASSETS_URL, this.manifest, generation));
      this.brains.set(id, brain);
      if (request !== this.request) return;
      this.brain = brain;
      this.setNote(this.describe(generation));
      this.handlers.onReady();
    } catch (error) {
      if (request === this.request) this.fail('Weights not available yet', error);
    }
  }

  private fail(message: string, error: unknown): void {
    console.warn(`STARCOIL AI: ${message}.`, error);
    this.brain = null;
    this.clearDecision();
    this.setNote(message, true);
  }

  private generation(id: string): Generation | undefined {
    return this.manifest?.generations.find((item) => item.id === id);
  }

  private describe({ steps, avgScore }: Generation): string {
    return `${compactFormat.format(steps)} steps · avg ${scoreFormat.format(avgScore)}`;
  }

  private describeGenerations(): void {
    for (const [id, input] of this.generationInputs) {
      const generation = this.generation(id);
      const label = input.parentElement;
      if (generation && label) label.title = this.describe(generation);
    }
  }

  private setNote(message: string, warning = false): void {
    this.note.textContent = message;
    this.note.dataset.warning = String(warning);
  }

  private setSpeed(speed: number): void {
    this.speed = speed;
    for (const input of this.speedInputs) input.checked = Number(input.value) === speed;
  }

  /* ---------------------------------------------------------------- */

  private showDecision(decision: Decision, action: number): void {
    this.bars.forEach((bar, i) => {
      bar.fill.style.transform = `scaleX(${decision.probs[i]})`;
      bar.percent.textContent = `${Math.round(decision.probs[i] * 100)}%`;
      bar.root.dataset.chosen = String(i === action);
    });
    const { value } = decision;
    this.valueText.textContent = `${value < 0 ? '−' : '+'}${Math.abs(value).toFixed(2)}`;
  }

  private clearDecision(): void {
    for (const bar of this.bars) {
      bar.fill.style.transform = 'scaleX(0)';
      bar.percent.textContent = '–';
      bar.root.dataset.chosen = 'false';
    }
    this.valueText.textContent = '–';
  }

  private find(selector: string): HTMLElement {
    const element = this.root.querySelector(selector);
    if (!(element instanceof HTMLElement)) throw new Error(`Missing page element ${selector}`);
    return element;
  }

  private span(className: string, content = ''): HTMLElement {
    const element = document.createElement('span');
    element.className = className;
    element.textContent = content;
    return element;
  }

  private option(name: string, value: string, onChoose: () => void): [HTMLElement, HTMLInputElement] {
    const label = document.createElement('label');
    label.className = 'brain-option';
    const input = document.createElement('input');
    input.type = 'radio';
    input.className = 'sr-only';
    input.name = name;
    input.value = value;
    input.addEventListener('change', onChoose);
    label.append(input);
    return [label, input];
  }

  private buildGenerations(host: HTMLElement): void {
    for (const { id, label, subtitle } of GENERATIONS) {
      const [option, input] = this.option('brain-generation', id, () => void this.select(id));
      option.append(this.span('brain-option-name', label), this.span('brain-option-sub', subtitle));
      this.generationInputs.set(id, input);
      host.append(option);
    }
  }

  private buildSpeeds(host: HTMLElement): void {
    for (const speed of SPEEDS) {
      const [option, input] = this.option('brain-speed', String(speed), () => this.setSpeed(speed));
      option.append(this.span('brain-option-name', `${speed}×`));
      this.speedInputs.push(input);
      host.append(option);
    }
  }

  private buildBars(host: HTMLElement): Bar[] {
    return ACTION_DIRECTIONS.map((direction) => {
      const root = document.createElement('li');
      root.className = 'brain-bar';
      const arrow = this.span('brain-arrow', ARROWS[direction]);
      arrow.setAttribute('aria-hidden', 'true');
      const track = this.span('brain-track');
      const fill = this.span('brain-fill');
      track.append(fill);
      const percent = this.span('brain-percent', '–');
      root.append(arrow, this.span('sr-only', direction), track, percent);
      host.append(root);
      return { root, fill, percent };
    });
  }
}
