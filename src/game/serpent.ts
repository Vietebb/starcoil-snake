/** The serpent (or koi): a smooth tapered body, an expressive face, and its auras. */

import {
  TAU,
  circle,
  clamp01,
  ellipse,
  gradientAt,
  lerp,
  line,
  petalPath,
  polygonPath,
  rgba,
  type Ctx,
} from './draw.ts';
import { getInterpolation } from './engine.ts';
import type { ThemeDefinition } from './themes.ts';
import { COLS, ROWS, type Cell, type GameState, type ThemeId } from './types.ts';

interface Sample {
  x: number;
  y: number;
  /** 0 at the head, 1 at the tail tip. */
  t: number;
}

const GRADIENT_STEPS = 64;
const gradients = new Map<ThemeId, string[]>();

function bodyGradient(theme: ThemeDefinition): string[] {
  let colors = gradients.get(theme.id);
  if (!colors) {
    colors = Array.from({ length: GRADIENT_STEPS + 1 }, (_, i) =>
      gradientAt(theme.palette.serpent, i / GRADIENT_STEPS),
    );
    gradients.set(theme.id, colors);
  }
  return colors;
}

/* ------------------------------------------------------------------ */
/* Path                                                                */
/* ------------------------------------------------------------------ */

/** Shift `point` by whole boards until it sits beside `reference`. */
function near(point: Cell, reference: Cell): Cell {
  let { x, y } = point;
  if (x - reference.x > COLS / 2) x -= COLS;
  else if (reference.x - x > COLS / 2) x += COLS;
  if (y - reference.y > ROWS / 2) y -= ROWS;
  else if (reference.y - y > ROWS / 2) y += ROWS;
  return { x, y };
}

/** Where the head is right now, between its last two cells. Can sit just outside the board while wrapping. */
export function headPosition(state: GameState): Cell {
  const head = state.snake[0];
  const from = state.phase === 'dying' ? head : near(state.snake[1] ?? head, head);
  const progress = getInterpolation(state);
  return { x: lerp(from.x, head.x, progress), y: lerp(from.y, head.y, progress) };
}

/** Body centreline split into separate runs wherever it crosses the board's edge. */
function bodyRuns(state: GameState): Sample[][] {
  const { snake, previous } = state;
  const count = snake.length;
  const skip = state.death?.shattered ?? 0;
  if (skip >= count) return [];

  const progress = getInterpolation(state);
  const points: Sample[] = [];
  if (skip === 0) points.push({ ...headPosition(state), t: 0 });
  // `t` follows distance from the moving head, so colours and markings glide between steps.
  const span = Math.max(1, count - 1);
  for (let i = Math.max(1, skip); i < count; i += 1) {
    points.push({ x: snake[i].x, y: snake[i].y, t: (i - 1 + progress) / span });
  }
  const last = snake[count - 1];
  const tailFrom = previous.length === count ? previous[count - 1] : last;
  const start = near(tailFrom, last);
  points.push({ x: lerp(start.x, last.x, progress), y: lerp(start.y, last.y, progress), t: 1 });

  const runs: Sample[][] = [];
  let run: Sample[] = [points[0]];
  for (let i = 1; i < points.length; i += 1) {
    const a = points[i - 1];
    const b = points[i];
    if (Math.abs(a.x - b.x) > 2 || Math.abs(a.y - b.y) > 2) {
      run.push({ ...near(b, a), t: b.t });
      runs.push(run);
      run = [{ ...near(a, b), t: a.t }];
    }
    run.push(b);
  }
  runs.push(run);
  return runs.map(smooth);
}

/** Round every corner with a quadratic curve through the segment midpoints. */
function smooth(points: Sample[]): Sample[] {
  if (points.length < 3) return points;
  const middle = (a: Sample, b: Sample): Sample => ({
    x: (a.x + b.x) / 2,
    y: (a.y + b.y) / 2,
    t: (a.t + b.t) / 2,
  });
  const out: Sample[] = [points[0]];
  for (let i = 1; i < points.length - 1; i += 1) {
    const from = middle(points[i - 1], points[i]);
    const control = points[i];
    const to = middle(points[i], points[i + 1]);
    const steps = 5;
    for (let s = 0; s <= steps; s += 1) {
      const k = s / steps;
      const a = (1 - k) * (1 - k);
      const b = 2 * k * (1 - k);
      const c = k * k;
      out.push({
        x: a * from.x + b * control.x + c * to.x,
        y: a * from.y + b * control.y + c * to.y,
        t: a * from.t + b * control.t + c * to.t,
      });
    }
  }
  out.push(points[points.length - 1]);
  return out;
}

/** Body radius in cells: full behind the head, tapering over the last third. */
function radiusAt(t: number, theme: ThemeId): number {
  const taper = clamp01((t - 0.55) / 0.45);
  const eased = taper * taper * (3 - 2 * taper);
  const full = theme === 'koi' ? 0.42 : 0.385;
  return full * (1 - eased * 0.74);
}

/* ------------------------------------------------------------------ */
/* Drawing                                                             */
/* ------------------------------------------------------------------ */

function strokeRun(ctx: Ctx, run: Sample[], cell: number, dx = 0, dy = 0): void {
  ctx.beginPath();
  run.forEach((point, i) => {
    const x = (point.x + 0.5) * cell + dx;
    const y = (point.y + 0.5) * cell + dy;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
}

function strokeTapered(
  ctx: Ctx,
  run: Sample[],
  cell: number,
  theme: ThemeId,
  extra: number,
  color: (t: number) => string,
): void {
  for (let i = run.length - 1; i > 0; i -= 1) {
    const a = run[i - 1];
    const b = run[i];
    const t = (a.t + b.t) / 2;
    ctx.strokeStyle = color(t);
    ctx.lineWidth = radiusAt(t, theme) * 2 * cell + extra;
    line(ctx, (a.x + 0.5) * cell, (a.y + 0.5) * cell, (b.x + 0.5) * cell, (b.y + 0.5) * cell);
  }
}

/** Draw the whole serpent in board space (origin at the board's top-left corner). */
export function drawSerpent(
  ctx: Ctx,
  theme: ThemeDefinition,
  state: GameState,
  cell: number,
): void {
  const runs = bodyRuns(state);
  if (runs.length === 0) return;
  const { palette } = theme;
  const colors = bodyGradient(theme);

  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  // Halo on the night sky, soft shadow in water, faint offset wash on paper.
  if (theme.id === 'celestial') {
    ctx.globalCompositeOperation = 'lighter';
    ctx.strokeStyle = rgba(palette.halo, palette.haloAlpha);
    for (const width of [2.1, 1.55, 1.15]) {
      ctx.lineWidth = cell * width;
      for (const run of runs) strokeRun(ctx, run, cell);
    }
    ctx.globalCompositeOperation = 'source-over';
  } else {
    const offset = theme.id === 'koi' ? 0.2 : 0.1;
    ctx.strokeStyle = rgba(palette.halo, palette.haloAlpha * 1.6);
    for (const width of theme.id === 'koi' ? [0.98, 0.7] : [0.9]) {
      ctx.lineWidth = cell * width;
      for (const run of runs) strokeRun(ctx, run, cell, cell * offset * 0.6, cell * offset);
    }
  }

  const tailRun = runs[runs.length - 1];
  drawTailTip(ctx, theme, tailRun, cell, state.clock);

  const edge = Math.max(1.6, cell * 0.12);
  for (const run of runs) strokeTapered(ctx, run, cell, theme.id, edge, () => palette.serpentEdge);
  for (const run of runs) {
    strokeTapered(ctx, run, cell, theme.id, 0, (t) => colors[Math.round(clamp01(t) * GRADIENT_STEPS)]);
  }
  for (const run of runs) drawMarkings(ctx, theme, run, cell, state.snake.length - 1);

  // One continuous highlight keeps the body glossy without blotches at the joints.
  ctx.strokeStyle = theme.light ? 'rgba(255,250,240,0.2)' : 'rgba(255,255,255,0.26)';
  ctx.lineWidth = cell * 0.09;
  for (const run of runs) {
    const visible = run.filter((point) => point.t < 0.8);
    if (visible.length > 1) strokeRun(ctx, visible, cell, -cell * 0.1, -cell * 0.13);
  }

  if (!state.death || state.death.shattered === 0) drawHeads(ctx, theme, state, runs[0], cell);
  ctx.restore();
}

function drawTailTip(
  ctx: Ctx,
  theme: ThemeDefinition,
  run: Sample[],
  cell: number,
  clock: number,
): void {
  if (run.length < 2) return;
  const tip = run[run.length - 1];
  const before = run.find((point, i) => i > run.length - 5 && Math.hypot(point.x - tip.x, point.y - tip.y) > 0.02) ?? run[0];
  const angle = Math.atan2(tip.y - before.y, tip.x - before.x);
  ctx.save();
  ctx.translate((tip.x + 0.5) * cell, (tip.y + 0.5) * cell);
  ctx.rotate(angle);
  if (theme.id === 'koi') {
    const wag = Math.sin(clock / 170) * 0.3;
    for (const side of [-1, 1]) {
      ctx.save();
      ctx.rotate(side * 0.42 + wag);
      petalPath(ctx, cell * 0.95, cell * 0.26);
      ctx.fillStyle = 'rgba(255,214,186,0.78)';
      ctx.fill();
      ctx.strokeStyle = rgba(theme.palette.serpent[2], 0.6);
      ctx.lineWidth = Math.max(0.6, cell * 0.03);
      ctx.stroke();
      ctx.restore();
    }
  } else {
    ctx.fillStyle = theme.id === 'blueprint' ? '#c9962e' : theme.palette.golden;
    ctx.strokeStyle = theme.palette.serpentEdge;
    ctx.lineWidth = Math.max(0.8, cell * 0.05);
    polygonPath(ctx, cell * 0.16, 0, 4, cell * 0.17);
    ctx.fill();
    ctx.stroke();
  }
  ctx.restore();
}

/** Star specks, koi patches or drafting ticks along the spine. */
function drawMarkings(
  ctx: Ctx,
  theme: ThemeDefinition,
  run: Sample[],
  cell: number,
  length: number,
): void {
  // One mark per cell, at half positions, starting clear of the head.
  let nextMark = Math.max(1, Math.ceil(run[0].t * length - 0.5)) + 0.5;
  for (let i = 1; i < run.length; i += 1) {
    const point = run[i];
    const before = run[i - 1];
    const position = point.t * length;
    if (position < nextMark || point.t > 0.92) continue;
    const start = before.t * length;
    const k = position > start ? clamp01((nextMark - start) / (position - start)) : 1;
    const index = Math.floor(nextMark);
    nextMark += 1;
    const x = (lerp(before.x, point.x, k) + 0.5) * cell;
    const y = (lerp(before.y, point.y, k) + 0.5) * cell;
    const radius = radiusAt(point.t, theme.id) * cell;
    const angle = Math.atan2(point.y - before.y, point.x - before.x);

    if (theme.id === 'celestial') {
      ctx.fillStyle = rgba('#fffaf0', 0.75);
      circle(ctx, x, y, radius * (index % 3 === 0 ? 0.24 : 0.13));
      ctx.fill();
    } else if (theme.id === 'koi') {
      ctx.fillStyle = index % 3 === 0 ? 'rgba(255,250,238,0.85)' : 'rgba(196,48,32,0.4)';
      ellipse(
        ctx,
        x + Math.cos(angle + Math.PI / 2) * radius * (index % 2 === 0 ? 0.25 : -0.25),
        y + Math.sin(angle + Math.PI / 2) * radius * (index % 2 === 0 ? 0.25 : -0.25),
        radius * 0.62,
        radius * 0.4,
        angle,
      );
      ctx.fill();
    } else {
      ctx.strokeStyle = 'rgba(255,250,240,0.7)';
      ctx.lineWidth = Math.max(0.8, cell * 0.045);
      const reach = radius * (index % 4 === 0 ? 0.8 : 0.45);
      const dx = Math.cos(angle + Math.PI / 2) * reach;
      const dy = Math.sin(angle + Math.PI / 2) * reach;
      line(ctx, x - dx, y - dy, x + dx, y + dy);
    }
  }
}

function nearestFood(state: GameState, from: Cell): Cell | null {
  let best: Cell | null = null;
  let bestDistance = Number.POSITIVE_INFINITY;
  for (const item of [...state.foods, ...state.orbs]) {
    const distance = Math.hypot(item.x - from.x, item.y - from.y);
    if (distance < bestDistance) {
      best = item;
      bestDistance = distance;
    }
  }
  return best;
}

function drawHeads(
  ctx: Ctx,
  theme: ThemeDefinition,
  state: GameState,
  run: Sample[],
  cell: number,
): void {
  const head = headPosition(state);
  const neck = run.find((point) => Math.hypot(point.x - head.x, point.y - head.y) > 0.3);
  const fallback = { up: -Math.PI / 2, down: Math.PI / 2, left: Math.PI, right: 0 }[state.direction];
  const angle = neck ? Math.atan2(head.y - neck.y, head.x - neck.x) : fallback;
  const target = nearestFood(state, head);
  const look = target ? Math.atan2(target.y - head.y, target.x - head.x) - angle : 0;

  // While wrapping, the head shows on both edges at once.
  const xs = [head.x];
  const ys = [head.y];
  if (head.x < 0) xs.push(head.x + COLS);
  if (head.x > COLS - 1) xs.push(head.x - COLS);
  if (head.y < 0) ys.push(head.y + ROWS);
  if (head.y > ROWS - 1) ys.push(head.y - ROWS);
  for (const x of xs) {
    for (const y of ys) {
      ctx.save();
      ctx.translate((x + 0.5) * cell, (y + 0.5) * cell);
      ctx.rotate(angle);
      drawFace(ctx, theme, state, cell, look);
      ctx.restore();
    }
  }
}

/** Face in local space, looking along +x. */
function drawFace(
  ctx: Ctx,
  theme: ThemeDefinition,
  state: GameState,
  cell: number,
  look: number,
): void {
  const { palette } = theme;
  const { clock } = state;
  const koi = theme.id === 'koi';

  if (koi) {
    // Pectoral fins row gently.
    for (const side of [-1, 1]) {
      ctx.save();
      ctx.translate(-cell * 0.3, side * cell * 0.3);
      ctx.rotate(side * (2.05 + Math.sin(clock / 210) * 0.24));
      petalPath(ctx, cell * 0.68, cell * 0.2);
      ctx.fillStyle = 'rgba(255,222,196,0.8)';
      ctx.fill();
      ctx.restore();
    }
    ctx.strokeStyle = palette.tongue;
    ctx.lineWidth = Math.max(1, cell * 0.05);
    for (const side of [-1, 1]) {
      const sway = Math.sin(clock / 260 + side) * cell * 0.08;
      ctx.beginPath();
      ctx.moveTo(cell * 0.46, side * cell * 0.14);
      ctx.quadraticCurveTo(
        cell * 0.82,
        side * cell * 0.26 + sway,
        cell * 0.66,
        side * cell * 0.54 + sway,
      );
      ctx.stroke();
    }
  } else if (!state.death) {
    const flick = (clock % 2300) / 520;
    if (flick < 1) {
      const reach = Math.sin(flick * Math.PI) * (0.46 + 0.08 * Math.sin(clock / 28));
      const start = cell * 0.46;
      const fork = start + cell * reach * 0.6;
      const tip = start + cell * reach;
      ctx.strokeStyle = palette.tongue;
      ctx.lineWidth = Math.max(1, cell * 0.06);
      line(ctx, start, 0, fork, 0);
      line(ctx, fork, 0, tip, -cell * 0.1);
      line(ctx, fork, 0, tip, cell * 0.1);
    }
  }

  const skin = ctx.createRadialGradient(
    cell * 0.16,
    -cell * 0.14,
    cell * 0.04,
    cell * 0.04,
    0,
    cell * 0.62,
  );
  skin.addColorStop(0, theme.light ? '#3d659f' : '#ffffff');
  skin.addColorStop(0.55, palette.serpent[0]);
  skin.addColorStop(1, theme.light ? palette.serpent[0] : koi ? '#ffc48e' : '#fbd49c');
  ctx.beginPath();
  ctx.moveTo(-cell * 0.42, -cell * 0.34);
  ctx.quadraticCurveTo(cell * 0.06, -cell * 0.56, cell * 0.42, -cell * 0.24);
  ctx.quadraticCurveTo(cell * 0.62, 0, cell * 0.42, cell * 0.24);
  ctx.quadraticCurveTo(cell * 0.06, cell * 0.56, -cell * 0.42, cell * 0.34);
  ctx.quadraticCurveTo(-cell * 0.52, 0, -cell * 0.42, -cell * 0.34);
  ctx.closePath();
  ctx.strokeStyle = palette.serpentEdge;
  ctx.lineWidth = Math.max(1.6, cell * 0.12);
  ctx.stroke();
  ctx.fillStyle = skin;
  ctx.fill();

  if (koi) {
    ctx.fillStyle = 'rgba(255,112,62,0.75)';
    ellipse(ctx, -cell * 0.12, 0, cell * 0.2, cell * 0.17);
    ctx.fill();
  } else if (!theme.light) {
    ctx.fillStyle = 'rgba(244,140,110,0.45)';
    for (const side of [-1, 1]) {
      circle(ctx, cell * 0.3, side * cell * 0.21, cell * 0.07);
      ctx.fill();
    }
  }

  const eyeRadius = cell * 0.15;
  const blinking = clock % 3700 < 130;
  for (const side of [-1, 1]) {
    const ex = cell * 0.1;
    const ey = side * cell * 0.24;
    if (state.death) {
      ctx.strokeStyle = theme.light ? palette.eyeWhite : palette.eye;
      ctx.lineWidth = Math.max(1.2, cell * 0.07);
      const reach = eyeRadius * 0.7;
      line(ctx, ex - reach, ey - reach, ex + reach, ey + reach);
      line(ctx, ex - reach, ey + reach, ex + reach, ey - reach);
      continue;
    }
    if (blinking) {
      ctx.strokeStyle = theme.light ? palette.eyeWhite : palette.eye;
      ctx.lineWidth = Math.max(1, cell * 0.06);
      line(ctx, ex, ey - eyeRadius * 0.8, ex, ey + eyeRadius * 0.8);
      continue;
    }
    ctx.fillStyle = palette.eyeWhite;
    circle(ctx, ex, ey, eyeRadius);
    ctx.fill();
    ctx.strokeStyle = rgba(palette.eye, 0.55);
    ctx.lineWidth = Math.max(0.6, cell * 0.03);
    ctx.stroke();
    const px = ex + Math.cos(look) * eyeRadius * 0.34;
    const py = ey + Math.sin(look) * eyeRadius * 0.34;
    ctx.fillStyle = palette.eye;
    circle(ctx, px, py, eyeRadius * 0.64);
    ctx.fill();
    ctx.fillStyle = palette.eyeGlint;
    circle(ctx, px + eyeRadius * 0.2, py - eyeRadius * 0.22, eyeRadius * 0.23);
    ctx.fill();
  }
}

/** Hexagonal shield around the head. */
export function drawShieldAura(
  ctx: Ctx,
  theme: ThemeDefinition,
  state: GameState,
  cell: number,
): void {
  const head = headPosition(state);
  const x = (head.x + 0.5) * cell;
  const y = (head.y + 0.5) * cell;
  const pulse = 1 + Math.sin(state.clock / 260) * 0.05;
  const { shield } = theme.palette;
  ctx.save();
  ctx.lineJoin = 'round';
  polygonPath(ctx, x, y, 6, cell * 1.05 * pulse, state.clock / 1600);
  ctx.fillStyle = rgba(shield, 0.13);
  ctx.fill();
  ctx.strokeStyle = rgba(shield, 0.9);
  ctx.lineWidth = Math.max(1.4, cell * 0.08);
  ctx.stroke();
  polygonPath(ctx, x, y, 6, cell * 1.28 * pulse, -state.clock / 2100);
  ctx.strokeStyle = rgba(shield, 0.38);
  ctx.lineWidth = Math.max(0.8, cell * 0.04);
  ctx.stroke();
  ctx.restore();
}

/** Rings that contract toward the head while Gravity is active. */
export function drawGravityField(
  ctx: Ctx,
  color: string,
  state: GameState,
  cell: number,
  radius: number,
): void {
  const head = headPosition(state);
  const x = (head.x + 0.5) * cell;
  const y = (head.y + 0.5) * cell;
  ctx.save();
  ctx.lineWidth = Math.max(0.8, cell * 0.045);
  for (let i = 0; i < 3; i += 1) {
    const progress = (state.clock / 1500 + i / 3) % 1;
    ctx.strokeStyle = rgba(color, 0.34 * Math.sin(progress * Math.PI));
    ctx.beginPath();
    ctx.arc(x, y, cell * radius * (1 - progress), 0, TAU);
    ctx.stroke();
  }
  ctx.restore();
}
