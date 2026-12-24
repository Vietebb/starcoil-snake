/** Board entities: food, crystals, medallions, rocks and telegraphs. All sizes derive from the cell. */

import {
  TAU,
  circle,
  clamp01,
  drawGlow,
  easeOut,
  easeOutBack,
  ellipse,
  line,
  noise,
  petalPath,
  polygonPath,
  rgba,
  starPath,
  type Ctx,
} from './draw.ts';
import { POWER_UPS, powerColor, type ThemeDefinition } from './themes.ts';
import type { Asteroid, Food, PowerUpId, PowerUpOrb, Telegraph } from './types.ts';

/** Blink during the last two seconds of anything that is about to vanish. */
function expiryAlpha(ttl: number | null, clock: number): number {
  if (ttl === null || ttl > 2000) return 1;
  return 0.35 + 0.65 * Math.abs(Math.sin(clock / 110));
}

/* ------------------------------------------------------------------ */
/* Food                                                                */
/* ------------------------------------------------------------------ */

export function drawFood(
  ctx: Ctx,
  theme: ThemeDefinition,
  food: Food,
  x: number,
  y: number,
  cell: number,
  clock: number,
): void {
  const appear = easeOutBack((clock - food.bornAt) / 380);
  if (appear <= 0) return;
  const pulse = 1 + Math.sin(clock / 260 + food.id) * 0.06;
  const size = cell * appear * pulse;

  ctx.save();
  ctx.globalAlpha *= expiryAlpha(food.ttl, clock);
  if (food.kind === 'crystal') drawCrystal(ctx, theme, food.id, x, y, size, clock);
  else if (theme.id === 'celestial') drawCelestialStar(ctx, theme, food, x, y, size, clock);
  else if (theme.id === 'koi') drawLotus(ctx, theme, food, x, y, size, clock);
  else drawCompassStar(ctx, theme, food, x, y, size, clock);

  if (food.kind === 'golden' && food.ttl !== null && food.maxTtl) {
    ctx.strokeStyle = rgba(theme.palette.golden, 0.85);
    ctx.lineWidth = Math.max(1, cell * 0.05);
    ctx.beginPath();
    ctx.arc(x, y, cell * 0.78, -Math.PI / 2, -Math.PI / 2 + TAU * clamp01(food.ttl / food.maxTtl));
    ctx.stroke();
  }
  ctx.restore();
}

function drawCelestialStar(
  ctx: Ctx,
  theme: ThemeDefinition,
  food: Food,
  x: number,
  y: number,
  size: number,
  clock: number,
): void {
  const { palette } = theme;
  const sway = Math.sin(clock / 900 + food.id) * 0.16;

  if (food.kind === 'golden') {
    drawGlow(ctx, palette.golden, x, y, size * 1.6, 0.8);
    ctx.fillStyle = rgba(palette.golden, 0.35);
    starPath(ctx, x, y, 8, size * 0.88, size * 0.2, clock / 1400);
    ctx.fill();
    ctx.fillStyle = palette.golden;
    starPath(ctx, x, y, 5, size * 0.56, size * 0.25, -Math.PI / 2 + sway);
    ctx.fill();
    ctx.strokeStyle = palette.goldenCore;
    ctx.lineWidth = Math.max(0.8, size * 0.04);
    ctx.stroke();
    ctx.fillStyle = palette.goldenCore;
    circle(ctx, x, y, size * 0.13);
    ctx.fill();
    return;
  }

  const bonus = food.kind === 'bonus';
  const color = bonus ? palette.bonus : palette.star;
  const radius = size * (bonus ? 0.4 : 0.52);
  drawGlow(ctx, color, x, y, radius * 2, bonus ? 0.5 : 0.65);
  ctx.strokeStyle = rgba(color, 0.4);
  ctx.lineWidth = Math.max(0.6, size * 0.03);
  line(ctx, x - radius * 1.35, y, x + radius * 1.35, y);
  line(ctx, x, y - radius * 1.35, x, y + radius * 1.35);
  ctx.fillStyle = color;
  starPath(ctx, x, y, 4, radius, radius * 0.28, -Math.PI / 2 + sway);
  ctx.fill();
  ctx.fillStyle = palette.starCore;
  starPath(ctx, x, y, 4, radius * 0.45, radius * 0.2, -Math.PI / 4 + sway);
  ctx.fill();
}

function drawLotus(
  ctx: Ctx,
  theme: ThemeDefinition,
  food: Food,
  x: number,
  y: number,
  size: number,
  clock: number,
): void {
  const { palette } = theme;
  const golden = food.kind === 'golden';
  const bonus = food.kind === 'bonus';
  const outer = golden ? palette.golden : bonus ? palette.bonus : palette.star;
  const inner = golden ? palette.goldenCore : '#fff3f4';
  const radius = size * (golden ? 0.72 : bonus ? 0.42 : 0.56);
  const petals = bonus ? 5 : 8;
  const turn = clock / 3800 + food.id;

  // Reflection and glow on the water.
  ctx.fillStyle = 'rgba(6,40,40,0.28)';
  ellipse(ctx, x + size * 0.08, y + size * 0.14, radius * 1.02, radius * 0.92);
  ctx.fill();
  drawGlow(ctx, palette.starCore, x, y, radius * 1.9, golden ? 0.8 : 0.42);

  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(turn);
  ctx.lineWidth = Math.max(0.6, size * 0.025);
  ctx.strokeStyle = rgba('#a03c50', golden ? 0.25 : 0.4);
  for (let i = 0; i < petals; i += 1) {
    ctx.fillStyle = outer;
    petalPath(ctx, radius, radius * 0.42);
    ctx.fill();
    ctx.stroke();
    ctx.rotate(TAU / petals);
  }
  if (!bonus) {
    ctx.rotate(TAU / (petals * 2));
    for (let i = 0; i < petals; i += 1) {
      ctx.fillStyle = inner;
      petalPath(ctx, radius * 0.66, radius * 0.27);
      ctx.fill();
      ctx.rotate(TAU / petals);
    }
  }
  ctx.restore();

  ctx.fillStyle = golden ? '#ffffff' : palette.starCore;
  circle(ctx, x, y, radius * 0.24);
  ctx.fill();
  ctx.fillStyle = rgba('#c07a1a', 0.7);
  for (let i = 0; i < 5; i += 1) {
    const angle = turn + (i * TAU) / 5;
    circle(ctx, x + Math.cos(angle) * radius * 0.13, y + Math.sin(angle) * radius * 0.13, radius * 0.035);
    ctx.fill();
  }
}

/** Engraved star whose points are split into a light and a dark facet. */
function facetedStar(
  ctx: Ctx,
  x: number,
  y: number,
  radius: number,
  waist: number,
  rotation: number,
  light: string,
  dark: string,
): void {
  for (let i = 0; i < 4; i += 1) {
    const angle = rotation + (i * Math.PI) / 2;
    const tipX = x + Math.cos(angle) * radius;
    const tipY = y + Math.sin(angle) * radius;
    for (const side of [-1, 1]) {
      const waistAngle = angle + (side * Math.PI) / 4;
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(tipX, tipY);
      ctx.lineTo(x + Math.cos(waistAngle) * waist, y + Math.sin(waistAngle) * waist);
      ctx.closePath();
      ctx.fillStyle = side < 0 ? light : dark;
      ctx.fill();
    }
  }
}

function drawCompassStar(
  ctx: Ctx,
  theme: ThemeDefinition,
  food: Food,
  x: number,
  y: number,
  size: number,
  clock: number,
): void {
  const { palette } = theme;
  const ink = palette.eye;
  ctx.lineWidth = Math.max(0.8, size * 0.04);

  if (food.kind === 'golden') {
    const turn = clock / 2600;
    drawGlow(ctx, palette.golden, x, y, size * 1.3, 0.5);
    ctx.strokeStyle = ink;
    for (let i = 0; i < 16; i += 1) {
      const angle = turn + (i * TAU) / 16;
      const reach = i % 2 === 0 ? 0.74 : 0.62;
      line(
        ctx,
        x + Math.cos(angle) * size * 0.5,
        y + Math.sin(angle) * size * 0.5,
        x + Math.cos(angle) * size * reach,
        y + Math.sin(angle) * size * reach,
      );
    }
    ctx.fillStyle = palette.goldenCore;
    circle(ctx, x, y, size * 0.48);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = palette.golden;
    circle(ctx, x, y, size * 0.38);
    ctx.fill();
    ctx.stroke();
    facetedStar(ctx, x, y, size * 0.32, size * 0.12, -Math.PI / 2 - turn * 0.5, '#fffaf0', '#8a5a08');
    return;
  }

  const bonus = food.kind === 'bonus';
  const radius = size * (bonus ? 0.42 : 0.56);
  const dark = bonus ? palette.bonus : palette.star;
  const light = bonus ? '#f0b49a' : palette.starCore;
  const sway = Math.sin(clock / 1100 + food.id) * 0.1;
  if (!bonus) {
    ctx.strokeStyle = rgba(ink, 0.75);
    ctx.lineWidth = Math.max(0.7, size * 0.03);
    circle(ctx, x, y, size * 0.36);
    ctx.stroke();
    facetedStar(ctx, x, y, radius * 0.62, radius * 0.2, -Math.PI / 4 + sway, light, dark);
  }
  facetedStar(ctx, x, y, radius, radius * 0.3, -Math.PI / 2 + sway, light, dark);
  ctx.strokeStyle = ink;
  ctx.lineWidth = Math.max(0.7, size * 0.032);
  starPath(ctx, x, y, 4, radius, radius * 0.3, -Math.PI / 2 + sway);
  ctx.stroke();
  ctx.fillStyle = ink;
  circle(ctx, x, y, size * 0.05);
  ctx.fill();
}

function drawCrystal(
  ctx: Ctx,
  theme: ThemeDefinition,
  id: number,
  x: number,
  y: number,
  size: number,
  clock: number,
): void {
  const { palette } = theme;
  const [pale, deep] = palette.crystal;
  const height = size * 0.42;
  const width = size * 0.27;
  if (!theme.light) drawGlow(ctx, pale, x, y, size * 0.85, 0.45);

  ctx.save();
  ctx.translate(x, y + Math.sin(clock / 420 + id) * size * 0.04);
  ctx.rotate(Math.sin(clock / 700 + id * 1.7) * 0.22);

  const outline: readonly (readonly [number, number])[] = [
    [0, -height],
    [width, -height * 0.32],
    [width * 0.72, height * 0.5],
    [0, height],
    [-width * 0.72, height * 0.5],
    [-width, -height * 0.32],
  ];
  const shades = [0.75, 0.25, 0, 0.35, 0.6, 1];
  outline.forEach((point, i) => {
    const next = outline[(i + 1) % outline.length];
    ctx.beginPath();
    ctx.moveTo(-width * 0.12, -height * 0.12);
    ctx.lineTo(point[0], point[1]);
    ctx.lineTo(next[0], next[1]);
    ctx.closePath();
    ctx.fillStyle = deep;
    ctx.fill();
    ctx.fillStyle = rgba(pale, shades[i]);
    ctx.fill();
  });
  ctx.beginPath();
  outline.forEach(([px, py], i) => (i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py)));
  ctx.closePath();
  ctx.lineJoin = 'round';
  ctx.lineWidth = Math.max(0.7, size * 0.035);
  ctx.strokeStyle = theme.light ? palette.eye : 'rgba(255,255,255,0.8)';
  ctx.stroke();
  ctx.restore();
}

/* ------------------------------------------------------------------ */
/* Power-up medallions                                                 */
/* ------------------------------------------------------------------ */

const iconPaths = new Map<PowerUpId, Path2D>();

function iconPath(kind: PowerUpId): Path2D {
  const cached = iconPaths.get(kind);
  if (cached) return cached;
  const path = new Path2D(POWER_UPS[kind].icon);
  iconPaths.set(kind, path);
  return path;
}

export function drawOrb(
  ctx: Ctx,
  theme: ThemeDefinition,
  orb: PowerUpOrb,
  x: number,
  y: number,
  cell: number,
  clock: number,
): void {
  const color = powerColor(theme.id, orb.kind);
  const appear = easeOutBack((clock - orb.bornAt) / 420);
  if (appear <= 0) return;
  const radius = cell * 0.68 * appear;
  const cy = y + Math.sin(clock / 380 + orb.id) * cell * 0.06;

  ctx.save();
  ctx.globalAlpha *= expiryAlpha(orb.ttl, clock);
  drawGlow(ctx, color, x, cy, radius * 2, theme.light ? 0.3 : 0.6 + Math.sin(clock / 240) * 0.12);

  ctx.fillStyle = theme.palette.medallion;
  circle(ctx, x, cy, radius);
  ctx.fill();
  ctx.fillStyle = rgba(color, 0.18);
  ctx.fill();

  // Engraved minute marks turn slowly around the rim.
  ctx.strokeStyle = rgba(color, 0.65);
  ctx.lineWidth = Math.max(0.7, cell * 0.035);
  for (let i = 0; i < 12; i += 1) {
    const angle = clock / 2400 + (i * TAU) / 12;
    line(
      ctx,
      x + Math.cos(angle) * radius * 0.84,
      cy + Math.sin(angle) * radius * 0.84,
      x + Math.cos(angle) * radius * 0.96,
      cy + Math.sin(angle) * radius * 0.96,
    );
  }

  ctx.strokeStyle = rgba(color, 0.35);
  ctx.lineWidth = Math.max(1, cell * 0.06);
  circle(ctx, x, cy, radius);
  ctx.stroke();
  ctx.strokeStyle = color;
  ctx.beginPath();
  ctx.arc(x, cy, radius, -Math.PI / 2, -Math.PI / 2 + TAU * clamp01(orb.ttl / orb.maxTtl));
  ctx.stroke();

  const scale = (radius * 1.22) / 24;
  if (scale > 0) {
    ctx.translate(x, cy);
    ctx.scale(scale, scale);
    ctx.translate(-12, -12);
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.lineWidth = 2;
    ctx.strokeStyle = color;
    ctx.stroke(iconPath(orb.kind));
  }
  ctx.restore();
}

/* ------------------------------------------------------------------ */
/* Rocks                                                               */
/* ------------------------------------------------------------------ */

/** Trace a seeded, irregular outline. `roughness` 0 is a circle. */
function rockPath(
  ctx: Ctx,
  seed: number,
  x: number,
  y: number,
  radius: number,
  vertices: number,
  roughness: number,
  rotation: number,
  smooth: boolean,
): void {
  const points: [number, number][] = [];
  for (let i = 0; i < vertices; i += 1) {
    const angle = rotation + (i * TAU) / vertices;
    const reach = radius * (1 - roughness * noise((seed % 9973) + i * 3.3));
    points.push([x + Math.cos(angle) * reach, y + Math.sin(angle) * reach]);
  }
  ctx.beginPath();
  if (!smooth) {
    points.forEach(([px, py], i) => (i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py)));
  } else {
    const last = points[points.length - 1];
    ctx.moveTo((last[0] + points[0][0]) / 2, (last[1] + points[0][1]) / 2);
    points.forEach(([px, py], i) => {
      const next = points[(i + 1) % points.length];
      ctx.quadraticCurveTo(px, py, (px + next[0]) / 2, (py + next[1]) / 2);
    });
  }
  ctx.closePath();
}

export function drawAsteroid(
  ctx: Ctx,
  theme: ThemeDefinition,
  rock: Asteroid,
  x: number,
  y: number,
  cell: number,
  clock: number,
): void {
  const { palette } = theme;
  const age = clock - rock.bornAt;
  const scale = 1 + (1 - easeOut(age / 240)) * 0.7;
  const radius = cell * 0.52 * scale;
  const seed = rock.seed % 9973;

  ctx.save();
  if (rock.ttl !== null && rock.ttl < 1500) ctx.globalAlpha *= Math.max(0, rock.ttl / 1500);

  if (theme.id === 'celestial') {
    const spin = noise(seed) * TAU + (clock / 5200) * (noise(seed + 1) > 0.5 ? 1 : -1);
    rockPath(ctx, seed, x, y, radius, 11, 0.26, spin, false);
    const shade = ctx.createRadialGradient(
      x - radius * 0.4,
      y - radius * 0.45,
      radius * 0.1,
      x,
      y,
      radius * 1.15,
    );
    shade.addColorStop(0, palette.rockLight);
    shade.addColorStop(0.5, palette.rock);
    shade.addColorStop(1, palette.rockDark);
    ctx.fillStyle = shade;
    ctx.fill();
    ctx.lineJoin = 'round';
    ctx.lineWidth = Math.max(0.8, cell * 0.04);
    ctx.strokeStyle = rgba(palette.rockLight, 0.45);
    ctx.stroke();
    for (let i = 0; i < 4; i += 1) {
      const angle = spin + noise(seed + i * 7) * TAU;
      const reach = radius * (0.18 + noise(seed + i * 5) * 0.4);
      const pit = radius * (0.1 + noise(seed + i * 9) * 0.13);
      const px = x + Math.cos(angle) * reach;
      const py = y + Math.sin(angle) * reach;
      ctx.fillStyle = rgba(palette.rockDark, 0.75);
      circle(ctx, px, py, pit);
      ctx.fill();
      ctx.strokeStyle = rgba(palette.rockLight, 0.5);
      ctx.lineWidth = Math.max(0.5, cell * 0.025);
      ctx.beginPath();
      ctx.arc(px, py, pit, 0.2, Math.PI * 0.8);
      ctx.stroke();
    }
  } else if (theme.id === 'koi') {
    // Foam laps around the stone.
    for (let i = 0; i < 2; i += 1) {
      const wave = Math.sin(clock / 620 + seed + i * 1.8);
      ctx.strokeStyle = rgba('#f8f1dc', 0.42 - i * 0.16 + wave * 0.08);
      ctx.lineWidth = Math.max(0.8, cell * (0.06 - i * 0.02));
      rockPath(ctx, seed + 40, x, y, radius * (1.2 + i * 0.2 + wave * 0.04), 9, 0.1, seed, true);
      ctx.stroke();
    }
    ctx.fillStyle = 'rgba(5,38,38,0.35)';
    ellipse(ctx, x + cell * 0.07, y + cell * 0.12, radius, radius * 0.92);
    ctx.fill();
    rockPath(ctx, seed, x, y, radius * 1.06, 9, 0.16, seed, true);
    const shade = ctx.createRadialGradient(
      x - radius * 0.35,
      y - radius * 0.45,
      radius * 0.1,
      x,
      y,
      radius * 1.2,
    );
    shade.addColorStop(0, palette.rockLight);
    shade.addColorStop(0.55, palette.rock);
    shade.addColorStop(1, palette.rockDark);
    ctx.fillStyle = shade;
    ctx.fill();
    ctx.save();
    ctx.clip();
    for (let i = 0; i < 4; i += 1) {
      const angle = noise(seed + i * 4) * TAU;
      ctx.fillStyle = rgba(i % 2 === 0 ? '#6f9a4c' : '#8fb560', 0.62);
      ellipse(
        ctx,
        x + Math.cos(angle) * radius * 0.62,
        y + Math.sin(angle) * radius * 0.62,
        radius * (0.26 + noise(seed + i) * 0.16),
        radius * 0.2,
        angle,
      );
      ctx.fill();
    }
    ctx.restore();
  } else {
    const rotation = noise(seed) * TAU;
    rockPath(ctx, seed, x, y, radius, 8, 0.24, rotation, false);
    ctx.fillStyle = palette.rock;
    ctx.fill();
    ctx.save();
    ctx.clip();
    ctx.strokeStyle = rgba(palette.rockDark, 0.7);
    ctx.lineWidth = Math.max(0.6, cell * 0.03);
    const gap = Math.max(2.6, cell * 0.14);
    for (let d = -radius * 0.7; d < radius * 2; d += gap) {
      line(ctx, x + d - radius, y + radius, x + d + radius, y - radius);
    }
    for (let d = radius * 0.2; d < radius * 2; d += gap) {
      line(ctx, x + d - radius, y - radius * 0.2, x + d, y + radius * 1.2);
    }
    ctx.restore();
    rockPath(ctx, seed, x, y, radius, 8, 0.24, rotation, false);
    ctx.lineJoin = 'round';
    ctx.lineWidth = Math.max(1.2, cell * 0.07);
    ctx.strokeStyle = palette.rockDark;
    ctx.stroke();
  }
  ctx.restore();
}

/** Closing ring that shows exactly where, and roughly when, a rock lands. */
export function drawTelegraph(
  ctx: Ctx,
  theme: ThemeDefinition,
  mark: Telegraph,
  x: number,
  y: number,
  cell: number,
  clock: number,
): void {
  const { warning, rock } = theme.palette;
  const progress = clamp01(1 - mark.remaining / mark.total);
  const pulse = 0.5 + 0.5 * Math.sin(clock / (130 - progress * 70));

  ctx.save();
  ctx.fillStyle = rgba(warning, 0.1 + progress * 0.22);
  circle(ctx, x, y, cell * 0.5);
  ctx.fill();
  ctx.strokeStyle = rgba(warning, 0.55 + pulse * 0.45);
  ctx.lineWidth = Math.max(1.2, cell * 0.07);
  circle(ctx, x, y, cell * 0.5);
  ctx.stroke();

  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(progress * 2.4);
  ctx.setLineDash([cell * 0.32, cell * 0.2]);
  ctx.lineWidth = Math.max(1, cell * 0.05);
  circle(ctx, 0, 0, cell * (1.45 - progress * 0.85));
  ctx.stroke();
  ctx.restore();

  const reach = cell * 0.2;
  line(ctx, x - reach, y, x + reach, y);
  line(ctx, x, y - reach, x, y + reach);

  // The rock itself streaks in over the last part of the warning.
  const fall = clamp01((progress - 0.6) / 0.4);
  if (mark.source === 'meteor' && fall > 0) {
    const distance = (1 - fall * fall) * cell * 7;
    const mx = x + distance * 0.75;
    const my = y - distance;
    const trail = ctx.createLinearGradient(mx, my, mx + cell * 1.8, my - cell * 2.4);
    trail.addColorStop(0, rgba(warning, 0.85));
    trail.addColorStop(1, rgba(warning, 0));
    ctx.strokeStyle = trail;
    ctx.lineCap = 'round';
    ctx.lineWidth = cell * 0.36;
    line(ctx, mx, my, mx + cell * 1.8, my - cell * 2.4);
    ctx.fillStyle = rock;
    polygonPath(ctx, mx, my, 7, cell * 0.36, clock / 160);
    ctx.fill();
  }
  ctx.restore();
}
