/**
 * Procedural soundtrack and effects on the Web Audio API. No audio files.
 *
 * Nothing is created until `unlock()` runs inside a user gesture, so browsers
 * never block it. Without Web Audio support every method is a quiet no-op.
 */

import type { FoodKind, GameEvent, PowerUpId, ThemeId } from '../game/types.ts';

interface Mood {
  /** MIDI note of the tonic. */
  root: number;
  bpm: number;
  /** Semitones above the tonic, five or more notes, used by arpeggio and chimes. */
  scale: readonly number[];
  /** Four chords as semitone offsets, two bars each. */
  chords: readonly (readonly number[])[];
  pad: OscillatorType;
  pluck: OscillatorType;
  padCutoff: number;
  pluckDecay: number;
  reverb: number;
}

const MOODS: Readonly<Record<ThemeId, Mood>> = {
  // Lydian shimmer, slow and wide.
  celestial: {
    root: 50,
    bpm: 76,
    scale: [0, 2, 4, 7, 9],
    chords: [
      [0, 7, 14, 16],
      [-5, 2, 11, 16],
      [-3, 4, 12, 19],
      [2, 6, 9, 16],
    ],
    pad: 'sawtooth',
    pluck: 'triangle',
    padCutoff: 720,
    pluckDecay: 0.9,
    reverb: 0.5,
  },
  // Yo-scale pentatonic, rounder and brighter, like a koto over water.
  koi: {
    root: 53,
    bpm: 84,
    scale: [0, 2, 5, 7, 9],
    chords: [
      [0, 7, 12, 17],
      [-3, 4, 9, 14],
      [-7, 5, 9, 12],
      [-5, 2, 7, 14],
    ],
    pad: 'triangle',
    pluck: 'sine',
    padCutoff: 1300,
    pluckDecay: 0.6,
    reverb: 0.38,
  },
  // Dorian music box in a draughtsman's study.
  blueprint: {
    root: 45,
    bpm: 92,
    scale: [0, 3, 5, 7, 10],
    chords: [
      [0, 7, 15, 22],
      [5, 9, 12, 19],
      [-2, 5, 14, 17],
      [3, 7, 10, 17],
    ],
    pad: 'triangle',
    pluck: 'square',
    padCutoff: 900,
    pluckDecay: 0.28,
    reverb: 0.24,
  },
};

const MASTER_LEVEL = 0.75;
const LOOKAHEAD_S = 0.18;
const SCHEDULER_MS = 45;
const STEPS_PER_CHORD = 32;

function frequency(midi: number): number {
  return 440 * 2 ** ((midi - 69) / 12);
}

interface ToneOptions {
  at?: number;
  type?: OscillatorType;
  gain?: number;
  attack?: number;
  decay?: number;
  slideTo?: number;
  cutoff?: number;
  wet?: number;
  detune?: number;
  bus?: GainNode;
}

interface NoiseOptions {
  at?: number;
  gain?: number;
  decay?: number;
  filter?: BiquadFilterType;
  from?: number;
  to?: number;
  q?: number;
  wet?: number;
  bus?: GainNode;
}

interface Graph {
  ctx: AudioContext;
  master: GainNode;
  music: GainNode;
  sfx: GainNode;
  reverb: GainNode;
  noise: AudioBuffer;
}

export class Synth {
  private graph: Graph | null = null;
  private muted: boolean;
  private theme: ThemeId = 'celestial';
  private stage = 0;
  private playing = false;
  private paused = false;
  private stepIndex = 0;
  private nextStepAt = 0;
  private timer: ReturnType<typeof setInterval> | null = null;

  constructor(muted = false) {
    this.muted = muted;
  }

  get isMuted(): boolean {
    return this.muted;
  }

  /** Call from any user gesture. Safe to call repeatedly. */
  unlock(): void {
    if (!this.graph) {
      try {
        this.graph = this.buildGraph();
      } catch {
        // No audio device or blocked by policy: the game stays playable in silence.
        this.graph = null;
        return;
      }
      this.nextStepAt = this.graph.ctx.currentTime + 0.08;
      this.timer = setInterval(() => this.schedule(), SCHEDULER_MS);
      this.applyMusicLevel();
    }
    if (this.graph.ctx.state !== 'running') {
      this.graph.ctx.resume().catch(() => undefined);
    }
  }

  setMuted(muted: boolean): void {
    this.muted = muted;
    if (!this.graph) return;
    const { ctx, master } = this.graph;
    master.gain.cancelScheduledValues(ctx.currentTime);
    master.gain.setTargetAtTime(muted ? 0 : MASTER_LEVEL, ctx.currentTime, 0.03);
  }

  setTheme(theme: ThemeId): void {
    if (theme === this.theme) return;
    this.theme = theme;
    // Start the new mood on a fresh chord.
    this.stepIndex = 0;
  }

  setStage(stage: number): void {
    this.stage = stage;
  }

  /** The title plays the bare ambient bed; a run brings in the layers. */
  setPlaying(playing: boolean): void {
    this.playing = playing;
    this.applyMusicLevel();
  }

  setPaused(paused: boolean): void {
    this.paused = paused;
    this.applyMusicLevel();
  }

  /** Stop the audio clock while the tab is hidden. */
  setHidden(hidden: boolean): void {
    if (!this.graph) return;
    const { ctx } = this.graph;
    const change = hidden ? ctx.suspend() : ctx.resume();
    change.catch(() => undefined);
  }

  dispose(): void {
    if (this.timer !== null) clearInterval(this.timer);
    this.timer = null;
    this.graph?.ctx.close().catch(() => undefined);
    this.graph = null;
  }

  /** Map one game event to sound. */
  handle(event: GameEvent): void {
    switch (event.type) {
      case 'start':
        this.arpeggio([0, 2, 4, 5], 0.07, 0.15, 'triangle');
        break;
      case 'turn':
        this.tone(frequency(this.note(9)), { gain: 0.018, decay: 0.05, type: 'sine' });
        break;
      case 'eat':
        this.eat(event.kind, event.combo);
        break;
      case 'comboLost':
        this.tone(frequency(this.note(3)), {
          gain: 0.05,
          decay: 0.35,
          type: 'triangle',
          slideTo: frequency(this.note(0)),
        });
        break;
      case 'goldenSpawn':
        this.arpeggio([7, 9, 11], 0.06, 0.07, 'sine', 0.8);
        break;
      case 'orbSpawn':
        this.arpeggio([5, 8], 0.09, 0.08, 'triangle', 0.6);
        break;
      case 'power':
        this.power(event.kind);
        break;
      case 'powerEnd':
        if (event.kind !== 'shield') this.arpeggio([4, 2], 0.08, 0.05, 'sine', 0.3);
        break;
      case 'shieldHit':
        this.shieldHit();
        break;
      case 'bump':
        this.tone(130, { gain: 0.16, decay: 0.16, slideTo: 80, type: 'sine' });
        this.hiss({ gain: 0.05, decay: 0.09, from: 900 });
        break;
      case 'waveWarning':
        if (event.kind === 'meteor') this.meteorWarning();
        else this.arpeggio([5, 7, 9, 10, 12], 0.09, 0.07, 'sine', 0.8);
        break;
      case 'waveStart':
        this.hiss({ gain: 0.07, decay: 1.4, filter: 'bandpass', from: 2600, to: 300, q: 1.5, wet: 0.5 });
        break;
      case 'meteorImpact':
        this.tone(95, { gain: 0.2, decay: 0.3, slideTo: 38, type: 'sine' });
        this.hiss({ gain: 0.09, decay: 0.22, filter: 'lowpass', from: 1100, to: 140 });
        break;
      case 'stageUp':
        this.stageUp();
        break;
      case 'death':
        this.tone(220, { gain: 0.24, decay: 0.8, slideTo: 42, type: 'sawtooth', cutoff: 900, wet: 0.4 });
        this.hiss({ gain: 0.18, decay: 0.32, filter: 'lowpass', from: 2400, to: 160 });
        break;
      case 'shatter':
        this.shatter(event.index, event.total);
        break;
      case 'gameover':
        this.chord([0, 3, 5], 0.06, 2.2);
        break;
    }
  }

  /* ---------------------------------------------------------------- */
  /* Graph                                                             */
  /* ---------------------------------------------------------------- */

  private buildGraph(): Graph {
    const ctx = new AudioContext();
    const master = ctx.createGain();
    master.gain.value = this.muted ? 0 : MASTER_LEVEL;
    const limiter = ctx.createDynamicsCompressor();
    limiter.threshold.value = -14;
    limiter.ratio.value = 6;
    limiter.attack.value = 0.004;
    limiter.release.value = 0.22;
    master.connect(limiter);
    limiter.connect(ctx.destination);

    const music = ctx.createGain();
    music.gain.value = 0;
    music.connect(master);
    const sfx = ctx.createGain();
    sfx.gain.value = 0.9;
    sfx.connect(master);

    const reverb = ctx.createGain();
    reverb.gain.value = 0.9;
    const convolver = ctx.createConvolver();
    convolver.buffer = this.impulse(ctx, 2.8);
    reverb.connect(convolver);
    convolver.connect(master);

    const noise = ctx.createBuffer(1, ctx.sampleRate, ctx.sampleRate);
    const samples = noise.getChannelData(0);
    for (let i = 0; i < samples.length; i += 1) samples[i] = Math.random() * 2 - 1;

    return { ctx, master, music, sfx, reverb, noise };
  }

  /** Decaying stereo noise makes a serviceable hall. */
  private impulse(ctx: AudioContext, seconds: number): AudioBuffer {
    const length = Math.floor(ctx.sampleRate * seconds);
    const buffer = ctx.createBuffer(2, length, ctx.sampleRate);
    for (let channel = 0; channel < 2; channel += 1) {
      const data = buffer.getChannelData(channel);
      for (let i = 0; i < length; i += 1) {
        data[i] = (Math.random() * 2 - 1) * (1 - i / length) ** 3.2;
      }
    }
    return buffer;
  }

  private applyMusicLevel(): void {
    if (!this.graph) return;
    const { ctx, music } = this.graph;
    const level = this.paused ? 0.16 : this.playing ? 0.62 : 0.5;
    music.gain.cancelScheduledValues(ctx.currentTime);
    music.gain.setTargetAtTime(level, ctx.currentTime, 0.4);
  }

  /** MIDI note for a scale degree, continuing upward through octaves. */
  private note(degree: number, octave = 1): number {
    const { root, scale } = MOODS[this.theme];
    const wrapped = ((degree % scale.length) + scale.length) % scale.length;
    return root + octave * 12 + scale[wrapped] + 12 * Math.floor(degree / scale.length);
  }

  private tone(freq: number, options: ToneOptions = {}): void {
    if (!this.graph || this.muted) return;
    const { ctx, sfx, reverb } = this.graph;
    const at = options.at ?? ctx.currentTime;
    const attack = options.attack ?? 0.005;
    const decay = options.decay ?? 0.3;
    const peak = options.gain ?? 0.1;

    const oscillator = ctx.createOscillator();
    oscillator.type = options.type ?? 'sine';
    oscillator.frequency.setValueAtTime(freq, at);
    if (options.slideTo) {
      oscillator.frequency.exponentialRampToValueAtTime(Math.max(20, options.slideTo), at + attack + decay);
    }
    oscillator.detune.value = options.detune ?? 0;

    const envelope = ctx.createGain();
    envelope.gain.setValueAtTime(0.0001, at);
    envelope.gain.linearRampToValueAtTime(peak, at + attack);
    envelope.gain.exponentialRampToValueAtTime(0.0001, at + attack + decay);

    let tail: AudioNode = oscillator;
    if (options.cutoff) {
      const filter = ctx.createBiquadFilter();
      filter.type = 'lowpass';
      filter.frequency.value = options.cutoff;
      filter.Q.value = 0.6;
      oscillator.connect(filter);
      tail = filter;
    }
    tail.connect(envelope);
    envelope.connect(options.bus ?? sfx);
    this.sendToReverb(envelope, reverb, options.wet ?? 0.25);

    oscillator.start(at);
    oscillator.stop(at + attack + decay + 0.05);
  }

  private hiss(options: NoiseOptions = {}): void {
    if (!this.graph || this.muted) return;
    const { ctx, sfx, reverb, noise } = this.graph;
    const at = options.at ?? ctx.currentTime;
    const decay = options.decay ?? 0.2;
    const source = ctx.createBufferSource();
    source.buffer = noise;
    source.loop = true;
    const filter = ctx.createBiquadFilter();
    filter.type = options.filter ?? 'bandpass';
    filter.Q.value = options.q ?? 0.9;
    filter.frequency.setValueAtTime(options.from ?? 1800, at);
    if (options.to) filter.frequency.exponentialRampToValueAtTime(options.to, at + decay);
    const envelope = ctx.createGain();
    envelope.gain.setValueAtTime(options.gain ?? 0.08, at);
    envelope.gain.exponentialRampToValueAtTime(0.0001, at + decay);
    source.connect(filter);
    filter.connect(envelope);
    envelope.connect(options.bus ?? sfx);
    this.sendToReverb(envelope, reverb, options.wet ?? 0.15);
    source.start(at, Math.random() * 0.5);
    source.stop(at + decay + 0.05);
  }

  private sendToReverb(from: AudioNode, reverb: GainNode, amount: number): void {
    if (!this.graph || amount <= 0) return;
    const send = this.graph.ctx.createGain();
    send.gain.value = amount * MOODS[this.theme].reverb;
    from.connect(send);
    send.connect(reverb);
  }

  private now(): number {
    return this.graph?.ctx.currentTime ?? 0;
  }

  private arpeggio(
    degrees: readonly number[],
    gap: number,
    gain: number,
    type: OscillatorType,
    wet = 0.5,
  ): void {
    const start = this.now();
    degrees.forEach((degree, i) => {
      this.tone(frequency(this.note(degree, 2)), {
        at: start + i * gap,
        gain,
        decay: 0.42,
        type,
        wet,
      });
    });
  }

  private chord(degrees: readonly number[], gain: number, decay: number): void {
    for (const degree of degrees) {
      this.tone(frequency(this.note(degree, 1)), {
        gain,
        decay,
        attack: 0.02,
        type: 'triangle',
        wet: 0.9,
      });
    }
  }

  /* ---------------------------------------------------------------- */
  /* Effects                                                           */
  /* ---------------------------------------------------------------- */

  private eat(kind: FoodKind, combo: number): void {
    if (kind === 'crystal') {
      this.tone(frequency(this.note(10 + (combo % 3), 2)), { gain: 0.06, decay: 0.2, type: 'sine', wet: 0.6 });
      this.hiss({ gain: 0.02, decay: 0.06, from: 6500 });
      return;
    }
    if (kind === 'golden') {
      const start = this.now();
      [0, 2, 4, 5, 7].forEach((degree, i) => {
        this.tone(frequency(this.note(degree, 2)), {
          at: start + i * 0.035,
          gain: 0.11,
          decay: 1.1,
          type: 'triangle',
          wet: 0.9,
        });
      });
      this.hiss({ gain: 0.04, decay: 0.5, filter: 'highpass', from: 5000, wet: 0.7 });
      return;
    }
    // Each star in a combo climbs one pentatonic step, topping out two octaves up.
    const degree = Math.min(10, Math.max(0, combo - 1));
    const pitch = frequency(this.note(degree, 2));
    this.tone(pitch, { gain: 0.14, decay: 0.38, type: 'triangle', wet: 0.5 });
    this.tone(pitch * 2, { gain: 0.045, decay: 0.24, type: 'sine', wet: 0.6 });
  }

  private power(kind: PowerUpId): void {
    const start = this.now();
    const at = (seconds: number): number => start + seconds;
    switch (kind) {
      case 'gravity':
        this.tone(420, { gain: 0.13, decay: 0.75, slideTo: 90, type: 'sine', wet: 0.5 });
        this.tone(424, { gain: 0.08, decay: 0.75, slideTo: 60, type: 'triangle', wet: 0.5 });
        break;
      case 'phase':
        for (const detune of [-18, 0, 18]) {
          this.tone(frequency(this.note(4, 2)), {
            gain: 0.06,
            attack: 0.12,
            decay: 0.9,
            detune,
            type: 'sawtooth',
            cutoff: 1500,
            wet: 1,
          });
        }
        break;
      case 'slow':
        [8, 6, 4, 2, 0].forEach((degree, i) => {
          this.tone(frequency(this.note(degree, 1)), {
            at: at(i * 0.1 + i * i * 0.018),
            gain: 0.09,
            decay: 0.5,
            type: 'triangle',
            wet: 0.7,
          });
        });
        break;
      case 'gemini':
        for (const offset of [0, 0.13]) {
          this.tone(frequency(this.note(5, 2)), { at: at(offset), gain: 0.1, decay: 0.45, type: 'triangle' });
          this.tone(frequency(this.note(7, 2)), { at: at(offset), gain: 0.1, decay: 0.45, type: 'triangle' });
        }
        break;
      case 'shield':
        this.tone(frequency(this.note(0, 1)), { gain: 0.12, attack: 0.05, decay: 0.9, type: 'triangle', wet: 0.7 });
        this.tone(frequency(this.note(3, 2)), { at: at(0.09), gain: 0.09, decay: 0.8, type: 'sine', wet: 0.8 });
        break;
      case 'trim':
        // Two snips, then the scattered pieces.
        this.hiss({ gain: 0.13, decay: 0.05, filter: 'highpass', from: 3800 });
        this.hiss({ at: at(0.09), gain: 0.13, decay: 0.05, filter: 'highpass', from: 4600 });
        [9, 7, 10, 6, 11].forEach((degree, i) => {
          this.tone(frequency(this.note(degree, 2)), {
            at: at(0.15 + i * 0.045),
            gain: 0.05,
            decay: 0.22,
            type: 'sine',
            wet: 0.7,
          });
        });
        break;
      case 'nova':
        this.tone(170, { gain: 0.3, decay: 0.9, slideTo: 32, type: 'sine', wet: 0.4 });
        this.hiss({ gain: 0.24, decay: 0.85, filter: 'lowpass', from: 5200, to: 130, wet: 0.7 });
        this.chord([0, 2, 4], 0.05, 1.3);
        break;
      case 'starfall':
        [12, 10, 9, 7, 5, 4, 2].forEach((degree, i) => {
          this.tone(frequency(this.note(degree, 2)), {
            at: at(i * 0.055),
            gain: 0.055,
            decay: 0.45,
            type: 'sine',
            wet: 0.9,
          });
        });
        break;
      case 'wormhole':
        this.tone(110, { gain: 0.11, decay: 0.6, slideTo: 880, type: 'sawtooth', cutoff: 1300, wet: 0.8 });
        this.tone(880, { at: at(0.22), gain: 0.07, decay: 0.7, slideTo: 165, type: 'sine', wet: 0.9 });
        break;
    }
  }

  private shieldHit(): void {
    this.tone(740, { gain: 0.15, decay: 0.45, slideTo: 370, type: 'square', cutoff: 2400, wet: 0.7 });
    this.tone(196, { gain: 0.2, decay: 0.24, slideTo: 92, type: 'sine' });
    this.hiss({ gain: 0.13, decay: 0.3, filter: 'highpass', from: 3000, wet: 0.6 });
  }

  private meteorWarning(): void {
    const start = this.now();
    for (let i = 0; i < 3; i += 1) {
      this.tone(frequency(this.note(0, 1)), {
        at: start + i * 0.3,
        gain: 0.11,
        decay: 0.24,
        type: 'square',
        cutoff: 850,
      });
      this.tone(frequency(this.note(0, 1) + 6), {
        at: start + i * 0.3 + 0.13,
        gain: 0.08,
        decay: 0.2,
        type: 'square',
        cutoff: 850,
      });
    }
  }

  private stageUp(): void {
    const start = this.now();
    [0, 2, 4, 5, 7, 10].forEach((degree, i) => {
      this.tone(frequency(this.note(degree, 1)), {
        at: start + i * 0.085,
        gain: 0.12,
        decay: i === 5 ? 1.5 : 0.5,
        type: 'triangle',
        wet: 0.7,
      });
    });
    for (const degree of [0, 2, 4]) {
      this.tone(frequency(this.note(degree, 1)), {
        at: start + 0.46,
        gain: 0.07,
        attack: 0.04,
        decay: 1.6,
        type: 'sawtooth',
        cutoff: 1400,
        wet: 0.9,
      });
    }
  }

  private shatter(index: number, total: number): void {
    // Long serpents break quickly, so thin the voices out.
    if (total > 30 && index % 2 === 1) return;
    const fall = 12 - (index / Math.max(1, total)) * 14;
    this.tone(frequency(this.note(Math.round(fall), 2)), {
      gain: 0.055,
      decay: 0.26,
      type: 'triangle',
      wet: 0.8,
    });
    this.hiss({ gain: 0.03, decay: 0.07, filter: 'highpass', from: 4200, wet: 0.4 });
  }

  /* ---------------------------------------------------------------- */
  /* Soundtrack                                                        */
  /* ---------------------------------------------------------------- */

  private schedule(): void {
    if (!this.graph || this.graph.ctx.state !== 'running') return;
    const { ctx } = this.graph;
    const sixteenth = 60 / MOODS[this.theme].bpm / 4;
    // After a stall, skip ahead instead of rushing through missed notes.
    if (this.nextStepAt < ctx.currentTime - 0.25) this.nextStepAt = ctx.currentTime + 0.05;
    while (this.nextStepAt < ctx.currentTime + LOOKAHEAD_S) {
      if (!this.muted) this.playStep(this.stepIndex, this.nextStepAt, sixteenth);
      this.stepIndex += 1;
      this.nextStepAt += sixteenth;
    }
  }

  /** Layers accumulate with each stage: pad, plucks, bass, pulse, bells, counter-line. */
  private playStep(index: number, at: number, sixteenth: number): void {
    if (!this.graph) return;
    const bus = this.graph.music;
    const mood = MOODS[this.theme];
    const layers = this.playing ? 2 + this.stage : 1;
    const step = index % STEPS_PER_CHORD;
    const chord = mood.chords[Math.floor(index / STEPS_PER_CHORD) % mood.chords.length];

    if (step === 0) {
      const length = sixteenth * STEPS_PER_CHORD;
      for (const offset of chord) {
        for (const detune of [-7, 6]) {
          this.tone(frequency(mood.root + 12 + offset), {
            at,
            bus,
            type: mood.pad,
            detune,
            gain: 0.034,
            attack: length * 0.35,
            decay: length * 0.95,
            cutoff: mood.padCutoff + Math.min(this.stage, 8) * 70,
            wet: 0.8,
          });
        }
      }
    }

    // Plucks start sparse and fill in as the constellations climb.
    const spacing = layers >= 5 ? 2 : layers >= 2 ? 4 : 8;
    if (step % spacing === 0) {
      const pattern = [0, 2, 1, 3, 2, 0, 3, 1];
      const tone = chord[pattern[(index / spacing) % pattern.length]];
      const lift = layers >= 4 && step % 16 >= 8 ? 24 : 12;
      this.tone(frequency(mood.root + lift + tone + 12), {
        at,
        bus,
        type: mood.pluck,
        gain: step % 16 === 0 ? 0.06 : 0.042,
        decay: mood.pluckDecay,
        cutoff: 2600,
        wet: 0.7,
      });
    }

    if (layers >= 3 && (step % 16 === 0 || step % 16 === 10)) {
      this.tone(frequency(mood.root - 12 + chord[0]), {
        at,
        bus,
        type: 'triangle',
        gain: 0.13,
        decay: sixteenth * 7,
        cutoff: 420,
        wet: 0.1,
      });
    }

    if (layers >= 4) {
      if (step % 8 === 0) {
        this.tone(118, { at, bus, gain: 0.13, decay: 0.17, slideTo: 44, wet: 0.05 });
      }
      if (step % 8 === 4 || (layers >= 6 && step % 4 === 2)) {
        this.hiss({ at, bus, gain: 0.02, decay: 0.05, filter: 'highpass', from: 7000, wet: 0.2 });
      }
    }

    if (layers >= 5 && step % 16 === 6) {
      this.tone(frequency(mood.root + 48 + mood.scale[(index * 3) % mood.scale.length]), {
        at,
        bus,
        type: 'sine',
        gain: 0.026,
        decay: 1.5,
        wet: 1,
      });
    }

    if (layers >= 7 && step % 8 === 3) {
      const degree = [4, 3, 1, 2][Math.floor(index / 8) % 4];
      this.tone(frequency(mood.root + 24 + mood.scale[degree]), {
        at,
        bus,
        type: 'sawtooth',
        gain: 0.026,
        attack: 0.03,
        decay: sixteenth * 5,
        cutoff: 1500,
        wet: 0.6,
      });
    }
  }
}
