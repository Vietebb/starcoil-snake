import type { PowerUpId, ThemeId } from './types.ts';

/* ------------------------------------------------------------------ */
/* Constellation stages                                                */
/* ------------------------------------------------------------------ */

export interface StageDefinition {
  name: string;
  epithet: string;
}

export const STAGES: readonly StageDefinition[] = [
  { name: 'Serpens', epithet: 'the Serpent' },
  { name: 'Draco', epithet: 'the Dragon' },
  { name: 'Hydra', epithet: 'the Water Snake' },
  { name: 'Ophiuchus', epithet: 'the Serpent Bearer' },
  { name: 'Cetus', epithet: 'the Sea Monster' },
  { name: 'Scorpius', epithet: 'the Scorpion' },
  { name: 'Orion', epithet: 'the Hunter' },
  { name: 'Phoenix', epithet: 'the Firebird' },
];

const ROMAN: readonly (readonly [number, string])[] = [
  [100, 'C'],
  [90, 'XC'],
  [50, 'L'],
  [40, 'XL'],
  [10, 'X'],
  [9, 'IX'],
  [5, 'V'],
  [4, 'IV'],
  [1, 'I'],
];

export function toRoman(value: number): string {
  let rest = Math.max(1, Math.floor(value));
  let out = '';
  for (const [size, glyph] of ROMAN) {
    while (rest >= size) {
      out += glyph;
      rest -= size;
    }
  }
  return out;
}

export interface StageLabel {
  numeral: string;
  name: string;
  epithet: string;
  /** 1 for the first trip through the sky, 2 for the second, and so on. */
  tier: number;
  tierLabel: string;
  /** For example "II. Draco" or "I. Serpens · Tier II". */
  short: string;
  /** For example "II. Draco the Dragon". */
  full: string;
}

/** Resolve an absolute zero-based stage to its looping constellation and mythic tier. */
export function getStageLabel(stage: number): StageLabel {
  const index = ((stage % STAGES.length) + STAGES.length) % STAGES.length;
  const tier = Math.floor(stage / STAGES.length) + 1;
  const definition = STAGES[index];
  const numeral = toRoman(index + 1);
  const tierLabel = tier > 1 ? `Tier ${toRoman(tier)}` : '';
  const suffix = tierLabel ? ` · ${tierLabel}` : '';
  return {
    numeral,
    name: definition.name,
    epithet: definition.epithet,
    tier,
    tierLabel,
    short: `${numeral}. ${definition.name}${suffix}`,
    full: `${numeral}. ${definition.name} ${definition.epithet}${suffix}`,
  };
}

/* ------------------------------------------------------------------ */
/* Power-ups                                                           */
/* ------------------------------------------------------------------ */

export interface PowerUpMeta {
  id: PowerUpId;
  label: string;
  /** Medallion colour on the two dark plates. */
  color: string;
  /** Deeper version that stays legible on parchment. */
  ink: string;
  /** Null for instant effects and for the shield, which is held until used. */
  durationMs: number | null;
  legend: string;
  /** Stroked SVG path in a 24 × 24 box, shared by the canvas medallions and the DOM legend. */
  icon: string;
}

export const POWER_UPS: Readonly<Record<PowerUpId, PowerUpMeta>> = {
  gravity: {
    id: 'gravity',
    label: 'Gravity',
    color: '#8fb8ff',
    ink: '#2f5fa8',
    durationMs: 10000,
    legend: 'Pulls nearby stars and crystals to you',
    icon: 'M6 4v8a6 6 0 0 0 12 0V4M10 4v8a2 2 0 0 0 4 0V4M6 4h4M14 4h4M6 8h4M14 8h4',
  },
  phase: {
    id: 'phase',
    label: 'Phase',
    color: '#c6a4ff',
    ink: '#6f4aa8',
    durationMs: 8000,
    legend: 'Pass through rocks and your own body',
    icon: 'M9 5a7 7 0 1 0 0 14a7 7 0 1 0 0-14M15 5a7 7 0 1 0 0 14a7 7 0 1 0 0-14',
  },
  slow: {
    id: 'slow',
    label: 'Slow Time',
    color: '#8ce0d8',
    ink: '#1f7a78',
    durationMs: 8000,
    legend: 'The sky slows, and so do its timers',
    icon: 'M7 4h10M7 20h10M8 4c0 5 8 6 8 8s-8 3-8 8M16 4c0 5-8 6-8 8s8 3 8 8',
  },
  gemini: {
    id: 'gemini',
    label: 'Gemini',
    color: '#ffd76e',
    ink: '#946812',
    durationMs: 12000,
    legend: 'Every point counts twice',
    icon: 'M5 4c4 3 10 3 14 0M5 20c4-3 10-3 14 0M9 6v12M15 6v12',
  },
  shield: {
    id: 'shield',
    label: 'Shield',
    color: '#9fe3ff',
    ink: '#24708f',
    durationMs: null,
    legend: 'Survives one crash, held until used',
    icon: 'M12 3l7 3v5c0 5-3 8-7 10c-4-2-7-5-7-10V6z',
  },
  trim: {
    id: 'trim',
    label: 'Trim',
    color: '#ff9fb4',
    ink: '#ab3d58',
    durationMs: null,
    legend: 'Cuts 40% of your tail into crystals',
    icon: 'M8.5 8.5L19 19M8.5 15.5L19 5M6.5 9.5a2.5 2.5 0 1 0 0-5a2.5 2.5 0 1 0 0 5M6.5 19.5a2.5 2.5 0 1 0 0-5a2.5 2.5 0 1 0 0 5',
  },
  nova: {
    id: 'nova',
    label: 'Nova',
    color: '#ffb072',
    ink: '#b0511b',
    durationMs: null,
    legend: 'Blasts nearby rocks into crystals',
    icon: 'M12 3v5M12 16v5M3 12h5M16 12h5M5.6 5.6l3.5 3.5M14.9 14.9l3.5 3.5M18.4 5.6l-3.5 3.5M9.1 14.9l-3.5 3.5',
  },
  starfall: {
    id: 'starfall',
    label: 'Starfall',
    color: '#fff0b8',
    ink: '#85691a',
    durationMs: 7000,
    legend: 'Rains short-lived bonus stars',
    icon: 'M14 3l1.6 4.4l4.4 1.6l-4.4 1.6l-1.6 4.4l-1.6-4.4l-4.4-1.6l4.4-1.6zM9 15l-5 6M14 17l-3 4M7 11l-3 3',
  },
  wormhole: {
    id: 'wormhole',
    label: 'Wormhole',
    color: '#8df0b8',
    ink: '#237a4e',
    durationMs: 12000,
    legend: 'Leave one edge, return from the other',
    icon: 'M12 12a2 2 0 0 1 2 2a4 4 0 0 1-6.500-1a5.500 5.500 0 0 1 7-6.500a7 7 0 0 1 4 9a8.500 8.500 0 0 1-13 2.500',
  },
};

/* ------------------------------------------------------------------ */
/* Theme plates                                                        */
/* ------------------------------------------------------------------ */

export interface ThemePalette {
  /** Backdrop wash, from the middle outwards. */
  backdrop: readonly [string, string, string];
  /** Two colours for soft clouds, light shafts or paper stains. */
  wash: readonly [string, string];
  boardTint: string;
  boardTintAlpha: number;
  grid: string;
  gridAlpha: number;
  gridMajorAlpha: number;
  frame: string;
  label: string;

  /** Head, middle, tail. */
  serpent: readonly [string, string, string];
  serpentEdge: string;
  halo: string;
  haloAlpha: number;
  eyeWhite: string;
  eye: string;
  eyeGlint: string;
  tongue: string;

  star: string;
  starCore: string;
  golden: string;
  goldenCore: string;
  bonus: string;
  crystal: readonly [string, string];

  rock: string;
  rockLight: string;
  rockDark: string;

  constellation: string;
  warning: string;
  shield: string;
  medallion: string;

  textScore: string;
  textGolden: string;
  textCrystal: string;
  textPower: string;
  textWarning: string;
  textOutline: string;
}

/** How many of each ambient element the renderer scatters. */
export interface AmbientProps {
  staticStars: number;
  twinklers: number;
  shootingStars: boolean;
  lilyPads: number;
  petals: number;
  ripples: number;
  grain: number;
  motes: number;
}

export interface ThemeTypography {
  display: string;
  sans: string;
  mono: string;
}

export interface ThemeDefinition {
  id: ThemeId;
  numeral: string;
  plate: string;
  name: string;
  tagline: string;
  /** Three swatches for the picker: world, serpent, accent. */
  swatch: readonly [string, string, string];
  /** True when the plate is light, so glows switch from additive to plain ink. */
  light: boolean;
  metaColor: string;
  palette: ThemePalette;
  typography: ThemeTypography;
  rulerTop: readonly string[];
  rulerSide: readonly string[];
  ambient: AmbientProps;
  copy: {
    food: string;
    hazard: string;
    death: Readonly<Record<'wall' | 'self' | 'asteroid', string>>;
    meteorWarning: string;
    starfallWarning: string;
  };
}

const TYPOGRAPHY: ThemeTypography = {
  display: '"Cormorant Garamond", "Playfair Display", Georgia, serif',
  sans: '"Space Grotesk", Inter, system-ui, sans-serif',
  mono: '"JetBrains Mono", ui-monospace, Consolas, monospace',
};

const RULER_TOP = ['24h', '19h', '14h', '9h', '4h'] as const;
const RULER_SIDE = ['+60°', '+41°', '+22°', '+3°', '-16°', '-35°', '-54°'] as const;

export const THEMES: Readonly<Record<ThemeId, ThemeDefinition>> = {
  celestial: {
    id: 'celestial',
    numeral: 'I',
    plate: 'PLATE I',
    name: 'Celestial Atlas',
    tagline: 'A serpent loose among the fixed stars.',
    swatch: ['#13162b', '#f49c6e', '#c9a66b'],
    light: false,
    metaColor: '#070b11',
    palette: {
      backdrop: ['#1d1734', '#13162b', '#070b11'],
      wash: ['#4a2f63', '#24456e'],
      boardTint: '#080b18',
      boardTintAlpha: 0.38,
      grid: '#dab874',
      gridAlpha: 0.05,
      gridMajorAlpha: 0.1,
      frame: '#c9a66b',
      label: '#c9a66b',
      serpent: ['#fff4cf', '#f49c6e', '#b86ec7'],
      serpentEdge: '#2a1838',
      halo: '#ffb98a',
      haloAlpha: 0.13,
      eyeWhite: '#fffdf4',
      eye: '#1a1024',
      eyeGlint: '#ffffff',
      tongue: '#e0405a',
      star: '#fff3c4',
      starCore: '#ffffff',
      golden: '#ffd15c',
      goldenCore: '#fff6d8',
      bonus: '#bfe3ff',
      crystal: ['#8fe9f5', '#b18cf0'],
      rock: '#7e748d',
      rockLight: '#aba0bb',
      rockDark: '#453d54',
      constellation: '#dab874',
      warning: '#ff7d5e',
      shield: '#9fe3ff',
      medallion: '#151a30',
      textScore: '#fff3c4',
      textGolden: '#ffd15c',
      textCrystal: '#9fecf6',
      textPower: '#ffffff',
      textWarning: '#ff9a80',
      textOutline: '#070b11',
    },
    typography: TYPOGRAPHY,
    rulerTop: RULER_TOP,
    rulerSide: RULER_SIDE,
    ambient: {
      staticStars: 420,
      twinklers: 90,
      shootingStars: true,
      lilyPads: 0,
      petals: 0,
      ripples: 0,
      grain: 0,
      motes: 0,
    },
    copy: {
      food: 'Stars',
      hazard: 'Asteroids',
      death: {
        wall: 'You ran off the edge of the chart.',
        self: 'You crossed your own coil.',
        asteroid: 'An asteroid stood in the way.',
      },
      meteorWarning: 'Meteor shower: watch the rings',
      starfallWarning: 'Starfall: bonus stars incoming',
    },
  },

  koi: {
    id: 'koi',
    numeral: 'II',
    plate: 'PLATE II',
    name: 'Sunlit Koi Pond',
    tagline: 'A long koi in warm, green water.',
    swatch: ['#247a6c', '#ff884d', '#f8f1dc'],
    light: false,
    metaColor: '#124444',
    palette: {
      backdrop: ['#247a6c', '#1a5c58', '#124444'],
      wash: ['#7cc79a', '#0d3a40'],
      boardTint: '#0e4644',
      boardTintAlpha: 0.22,
      grid: '#f8f1dc',
      gridAlpha: 0.045,
      gridMajorAlpha: 0.09,
      frame: '#d7c598',
      label: '#f0e3bd',
      serpent: ['#fff7e6', '#ff884d', '#e04c34'],
      serpentEdge: '#5a1f1a',
      halo: '#0a2f30',
      haloAlpha: 0.12,
      eyeWhite: '#fffdf6',
      eye: '#1c1512',
      eyeGlint: '#ffffff',
      tongue: '#fff0d0',
      star: '#ffc4d2',
      starCore: '#ffe9a8',
      golden: '#ffcf52',
      goldenCore: '#fff8dc',
      bonus: '#fff1f4',
      crystal: ['#b9f5d4', '#5fc7a4'],
      rock: '#7d8a80',
      rockLight: '#b4bfae',
      rockDark: '#3f5049',
      constellation: '#f8f1dc',
      warning: '#ffd0a0',
      shield: '#d8fbff',
      medallion: '#0f3f3f',
      textScore: '#fff7e0',
      textGolden: '#ffdf80',
      textCrystal: '#ccffe4',
      textPower: '#ffffff',
      textWarning: '#ffe0c2',
      textOutline: '#0c3233',
    },
    typography: TYPOGRAPHY,
    rulerTop: RULER_TOP,
    rulerSide: RULER_SIDE,
    ambient: {
      staticStars: 0,
      twinklers: 0,
      shootingStars: false,
      lilyPads: 11,
      petals: 22,
      ripples: 6,
      grain: 0,
      motes: 0,
    },
    copy: {
      food: 'Lotus lanterns',
      hazard: 'River stones',
      death: {
        wall: 'You swam into the bank.',
        self: 'You tangled in your own tail.',
        asteroid: 'A river stone stood in the way.',
      },
      meteorWarning: 'Falling stones: watch the rings',
      starfallWarning: 'Lotus rain: bonus blooms incoming',
    },
  },

  blueprint: {
    id: 'blueprint',
    numeral: 'III',
    plate: 'PLATE III',
    name: 'Warm Ivory Blueprint',
    tagline: 'A serpent drafted in ink on old paper.',
    swatch: ['#f6f0e2', '#1f3f72', '#c85b3a'],
    light: true,
    metaColor: '#f6f0e2',
    palette: {
      backdrop: ['#f9f4e8', '#f6f0e2', '#ede4cf'],
      wash: ['#e2cfa4', '#d9c9a6'],
      boardTint: '#fffaf0',
      boardTintAlpha: 0.35,
      grid: '#2c3e60',
      gridAlpha: 0.1,
      gridMajorAlpha: 0.19,
      frame: '#2c3e60',
      label: '#2c3e60',
      serpent: ['#1f3f72', '#6a4a62', '#c85b3a'],
      serpentEdge: '#fffaf0',
      halo: '#2c3e60',
      haloAlpha: 0.05,
      eyeWhite: '#fffaf0',
      eye: '#14223c',
      eyeGlint: '#fffaf0',
      tongue: '#c23f2c',
      star: '#b5862c',
      starCore: '#f3d58a',
      golden: '#d99a1c',
      goldenCore: '#ffe6a0',
      bonus: '#c85b3a',
      crystal: ['#e0a23c', '#b8691f'],
      rock: '#cfc5b0',
      rockLight: '#e9e0cc',
      rockDark: '#3a3d47',
      constellation: '#8a5a34',
      warning: '#c23f2c',
      shield: '#2f6f96',
      medallion: '#fffaf0',
      textScore: '#1f3f72',
      textGolden: '#8a5a08',
      textCrystal: '#8f4f12',
      textPower: '#14223c',
      textWarning: '#a83322',
      textOutline: '#fffaf0',
    },
    typography: TYPOGRAPHY,
    rulerTop: RULER_TOP,
    rulerSide: RULER_SIDE,
    ambient: {
      staticStars: 0,
      twinklers: 0,
      shootingStars: false,
      lilyPads: 0,
      petals: 0,
      ripples: 0,
      grain: 5200,
      motes: 18,
    },
    copy: {
      food: 'Compass stars',
      hazard: 'Drafting boulders',
      death: {
        wall: 'You ran off the edge of the sheet.',
        self: 'You inked over your own line.',
        asteroid: 'A boulder stood in the way.',
      },
      meteorWarning: 'Falling boulders: watch the rings',
      starfallWarning: 'Starfall: bonus stars incoming',
    },
  },
};

export function powerColor(theme: ThemeId, kind: PowerUpId): string {
  return THEMES[theme].light ? POWER_UPS[kind].ink : POWER_UPS[kind].color;
}
