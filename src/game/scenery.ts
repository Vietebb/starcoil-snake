/** World scenery: cached backdrops, the ruled frame, and animated ambience for each plate. */

import {
  TAU,
  circle,
  clamp01,
  createLayer,
  drawGlow,
  ellipse,
  line,
  noise,
  petalPath,
  rgba,
  starPath,
  type Ctx,
  type Layer,
} from './draw.ts';
import type { ThemeDefinition } from './themes.ts';
import { COLS, ROWS } from './types.ts';

export interface BoardRect {
  x: number;
  y: number;
  width: number;
  height: number;
  cell: number;
}

export interface Viewport {
  width: number;
  height: number;
  dpr: number;
  board: BoardRect;
}

/** Depth of the ruled band between the two frame lines. */
export function rulerSize(board: BoardRect): number {
  return Math.max(5, Math.min(14, board.cell * 0.45));
}

/* ------------------------------------------------------------------ */
/* Backdrops                                                           */
/* ------------------------------------------------------------------ */

export function buildBackdrop(theme: ThemeDefinition, view: Viewport): Layer {
  const layer = createLayer(view.width, view.height, view.dpr);
  const { ctx } = layer;
  const { width, height } = view;
  const { backdrop } = theme.palette;
  const reach = Math.max(width, height) * 0.78;
  const wash = ctx.createRadialGradient(
    width * 0.52,
    height * 0.44,
    0,
    width * 0.52,
    height * 0.44,
    reach,
  );
  wash.addColorStop(0, backdrop[0]);
  wash.addColorStop(0.45, backdrop[1]);
  wash.addColorStop(1, backdrop[2]);
  ctx.fillStyle = wash;
  ctx.fillRect(0, 0, width, height);

  if (theme.id === 'celestial') paintNebula(ctx, theme, view);
  else if (theme.id === 'koi') paintPondBed(ctx, theme, view);
  else paintParchment(ctx, theme, view);
  return layer;
}

function softBlob(ctx: Ctx, color: string, x: number, y: number, radius: number, alpha: number): void {
  const gradient = ctx.createRadialGradient(x, y, 0, x, y, radius);
  gradient.addColorStop(0, rgba(color, alpha));
  gradient.addColorStop(0.5, rgba(color, alpha * 0.4));
  gradient.addColorStop(1, rgba(color, 0));
  ctx.fillStyle = gradient;
  ctx.fillRect(x - radius, y - radius, radius * 2, radius * 2);
}

function paintNebula(ctx: Ctx, theme: ThemeDefinition, view: Viewport): void {
  const { width, height } = view;
  const { palette, ambient } = theme;
  const size = Math.max(width, height);

  // Two families of cloud laid along a diagonal band, like a stretch of Milky Way.
  ctx.globalCompositeOperation = 'lighter';
  for (let i = 0; i < 20; i += 1) {
    const along = noise(i + 1);
    const spread = (noise(i + 31) - 0.5) * height * 0.55;
    softBlob(
      ctx,
      palette.wash[i % 2],
      width * along,
      height * (0.92 - along * 0.84) + spread,
      size * (0.1 + noise(i + 61) * 0.2),
      0.1 + noise(i + 91) * 0.12,
    );
  }
  softBlob(ctx, '#7a3f5e', width * 0.8, height * 0.22, size * 0.24, 0.16);
  ctx.globalCompositeOperation = 'source-over';

  const density = Math.min(1.4, (width * height) / 1_000_000 + 0.25);
  const count = Math.round(ambient.staticStars * density);
  for (let i = 0; i < count; i += 1) {
    const inBand = i % 3 !== 0;
    const along = noise(i * 1.37 + 5);
    const x = along * width;
    const y = inBand
      ? height * (0.92 - along * 0.84) + (noise(i * 2.11 + 9) - 0.5) * height * 0.5
      : noise(i * 3.7 + 2) * height;
    ctx.fillStyle = rgba(i % 7 === 0 ? '#ffd9b0' : i % 5 === 0 ? '#bcd4ff' : '#fff6e0', 0.16 + noise(i + 400) * 0.5);
    circle(ctx, x, y, 0.35 + noise(i + 700) ** 3 * 1.1);
    ctx.fill();
  }

  // Engraved celestial sphere: right ascension spokes and declination circles.
  const cx = width * 0.5;
  const cy = height * 1.12;
  ctx.strokeStyle = rgba(palette.frame, 0.06);
  ctx.lineWidth = 1;
  for (let i = 1; i <= 9; i += 1) {
    circle(ctx, cx, cy, size * 0.13 * i);
    ctx.stroke();
  }
  for (let i = 0; i <= 16; i += 1) {
    const angle = Math.PI + (i * Math.PI) / 16;
    line(
      ctx,
      cx + Math.cos(angle) * size * 0.13,
      cy + Math.sin(angle) * size * 0.13,
      cx + Math.cos(angle) * size * 1.2,
      cy + Math.sin(angle) * size * 1.2,
    );
  }
}

function paintPondBed(ctx: Ctx, theme: ThemeDefinition, view: Viewport): void {
  const { width, height } = view;
  const { palette } = theme;
  const size = Math.max(width, height);
  for (let i = 0; i < 16; i += 1) {
    softBlob(
      ctx,
      palette.wash[i % 2],
      noise(i + 3) * width,
      noise(i + 43) * height,
      size * (0.1 + noise(i + 83) * 0.18),
      i % 2 === 0 ? 0.13 : 0.26,
    );
  }
  // Pebbles, softened by depth.
  const count = Math.round(Math.min(260, (width * height) / 4200));
  for (let i = 0; i < count; i += 1) {
    const x = noise(i * 1.9 + 7) * width;
    const y = noise(i * 2.7 + 13) * height;
    const radius = 3 + noise(i + 210) * 9;
    ctx.fillStyle = rgba(i % 3 === 0 ? '#9cc7a4' : '#0b3a3c', 0.05 + noise(i + 510) * 0.06);
    ellipse(ctx, x, y, radius, radius * (0.6 + noise(i + 310) * 0.3), noise(i + 610) * Math.PI);
    ctx.fill();
  }
  softBlob(ctx, '#fff3c0', width * 0.2, height * 0.05, size * 0.5, 0.2);
}

function paintParchment(ctx: Ctx, theme: ThemeDefinition, view: Viewport): void {
  const { width, height, board } = view;
  const { palette, ambient } = theme;
  const size = Math.max(width, height);
  for (let i = 0; i < 12; i += 1) {
    softBlob(
      ctx,
      palette.wash[i % 2],
      noise(i + 17) * width,
      noise(i + 57) * height,
      size * (0.08 + noise(i + 97) * 0.18),
      0.16,
    );
  }

  const count = Math.round(ambient.grain * Math.min(1.3, (width * height) / 1_200_000 + 0.15));
  for (let i = 0; i < count; i += 1) {
    ctx.fillStyle = rgba(i % 2 === 0 ? '#7a5c34' : '#fffdf6', 0.05 + noise(i + 77) * 0.12);
    const speck = 0.5 + noise(i + 177) * 0.9;
    ctx.fillRect(noise(i * 1.31) * width, noise(i * 2.17 + 3) * height, speck, speck);
  }
  ctx.lineWidth = 0.6;
  for (let i = 0; i < 90; i += 1) {
    const x = noise(i + 800) * width;
    const y = noise(i + 900) * height;
    const angle = noise(i + 1000) * Math.PI;
    const length = 6 + noise(i + 1100) * 14;
    ctx.strokeStyle = rgba('#8a6a3c', 0.1);
    line(ctx, x, y, x + Math.cos(angle) * length, y + Math.sin(angle) * length);
  }

  // Construction arcs left on the sheet.
  ctx.strokeStyle = rgba(palette.frame, 0.07);
  ctx.lineWidth = 1;
  for (let i = 1; i <= 5; i += 1) {
    circle(ctx, width * 0.04, height * 0.96, size * 0.11 * i);
    ctx.stroke();
    circle(ctx, width * 0.97, height * 0.05, size * 0.09 * i);
    ctx.stroke();
  }
  paintCompassRose(ctx, theme, board);
}

function paintCompassRose(ctx: Ctx, theme: ThemeDefinition, board: BoardRect): void {
  const { frame } = theme.palette;
  const cx = board.x + board.width / 2;
  const cy = board.y + board.height / 2;
  const radius = board.height * 0.41;
  ctx.save();
  ctx.translate(cx, cy);
  ctx.strokeStyle = rgba(frame, 0.13);
  ctx.lineWidth = 1;
  for (const scale of [1, 0.965, 0.72, 0.34, 0.31]) {
    circle(ctx, 0, 0, radius * scale);
    ctx.stroke();
  }
  for (let i = 0; i < 72; i += 1) {
    const angle = (i * TAU) / 72;
    const inner = i % 6 === 0 ? 0.9 : 0.94;
    line(
      ctx,
      Math.cos(angle) * radius * inner,
      Math.sin(angle) * radius * inner,
      Math.cos(angle) * radius * 0.965,
      Math.sin(angle) * radius * 0.965,
    );
  }
  // Sixteen points, longest on the cardinals, each split into light and dark halves.
  for (const [offset, length, waist] of [
    [Math.PI / 8, 0.5, 0.1],
    [Math.PI / 4, 0.7, 0.13],
    [0, 0.9, 0.16],
  ] as const) {
    const points = offset === Math.PI / 8 ? 8 : 4;
    for (let i = 0; i < points; i += 1) {
      const angle = offset + (i * TAU) / points - Math.PI / 2;
      for (const side of [-1, 1]) {
        const waistAngle = angle + side * (Math.PI / 4);
        ctx.beginPath();
        ctx.moveTo(0, 0);
        ctx.lineTo(Math.cos(angle) * radius * length, Math.sin(angle) * radius * length);
        ctx.lineTo(Math.cos(waistAngle) * radius * waist, Math.sin(waistAngle) * radius * waist);
        ctx.closePath();
        ctx.fillStyle = rgba(frame, side < 0 ? 0.075 : 0.02);
        ctx.fill();
        ctx.stroke();
      }
    }
  }
  ctx.fillStyle = rgba(frame, 0.26);
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.font = `600 ${Math.round(radius * 0.09)}px ${theme.typography.display}`;
  ctx.fillText('N', 0, -radius * 0.83);
  ctx.fillText('S', 0, radius * 0.83);
  ctx.fillText('E', radius * 0.83, 0);
  ctx.fillText('W', -radius * 0.83, 0);
  ctx.restore();
}

/* ------------------------------------------------------------------ */
/* Frame, grid and rulers                                              */
/* ------------------------------------------------------------------ */

export function buildFrame(theme: ThemeDefinition, view: Viewport): Layer {
  const layer = createLayer(view.width, view.height, view.dpr);
  const { ctx } = layer;
  const { board } = view;
  const { palette } = theme;
  const { x, y, width, height, cell } = board;
  const ruler = rulerSize(board);

  ctx.fillStyle = rgba(palette.boardTint, palette.boardTintAlpha);
  ctx.fillRect(x, y, width, height);

  // Gentle inner shading so the plate feels set into the page.
  const depth = ctx.createRadialGradient(
    x + width / 2,
    y + height / 2,
    height * 0.35,
    x + width / 2,
    y + height / 2,
    width * 0.68,
  );
  depth.addColorStop(0, rgba(palette.backdrop[2], 0));
  depth.addColorStop(1, theme.light ? rgba('#8a6a3c', 0.13) : rgba(palette.backdrop[2], 0.5));
  ctx.fillStyle = depth;
  ctx.fillRect(x, y, width, height);

  ctx.lineWidth = 1 / view.dpr >= 0.75 ? 1 : 0.75;
  for (let column = 1; column < COLS; column += 1) {
    ctx.strokeStyle = rgba(palette.grid, column % 4 === 0 ? palette.gridMajorAlpha : palette.gridAlpha);
    line(ctx, x + column * cell, y, x + column * cell, y + height);
  }
  for (let row = 1; row < ROWS; row += 1) {
    ctx.strokeStyle = rgba(palette.grid, row % 4 === 0 ? palette.gridMajorAlpha : palette.gridAlpha);
    line(ctx, x, y + row * cell, x + width, y + row * cell);
  }
  // Fine crosses where the major lines meet.
  ctx.strokeStyle = rgba(palette.grid, palette.gridMajorAlpha * 2.2);
  for (let column = 4; column < COLS; column += 4) {
    for (let row = 4; row < ROWS; row += 4) {
      const px = x + column * cell;
      const py = y + row * cell;
      line(ctx, px - cell * 0.14, py, px + cell * 0.14, py);
      line(ctx, px, py - cell * 0.14, px, py + cell * 0.14);
    }
  }

  // Double rule.
  ctx.strokeStyle = rgba(palette.frame, 0.95);
  ctx.lineWidth = 1.4;
  ctx.strokeRect(x, y, width, height);
  ctx.strokeStyle = rgba(palette.frame, 0.7);
  ctx.lineWidth = 1;
  ctx.strokeRect(x - ruler, y - ruler, width + ruler * 2, height + ruler * 2);
  if (cell >= 18) {
    ctx.strokeStyle = rgba(palette.frame, 0.3);
    const gap = ruler + 3.5;
    ctx.strokeRect(x - gap, y - gap, width + gap * 2, height + gap * 2);
  }

  // Ticks: two per cell, longer on each cell and longest on each fourth.
  ctx.lineWidth = 0.8;
  const tick = (index: number): number => (index % 8 === 0 ? 0.92 : index % 2 === 0 ? 0.55 : 0.3);
  for (let i = 0; i <= COLS * 2; i += 1) {
    const px = x + (i * cell) / 2;
    const length = ruler * tick(i);
    ctx.strokeStyle = rgba(palette.frame, i % 8 === 0 ? 0.95 : 0.55);
    line(ctx, px, y, px, y - length);
    line(ctx, px, y + height, px, y + height + length);
  }
  for (let i = 0; i <= ROWS * 2; i += 1) {
    const py = y + (i * cell) / 2;
    const length = ruler * tick(i);
    ctx.strokeStyle = rgba(palette.frame, i % 8 === 0 ? 0.95 : 0.55);
    line(ctx, x, py, x - length, py);
    line(ctx, x + width, py, x + width + length, py);
  }

  paintRulerLabels(ctx, theme, view, ruler);
  paintCorners(ctx, theme, board, ruler);
  return layer;
}

function paintRulerLabels(ctx: Ctx, theme: ThemeDefinition, view: Viewport, ruler: number): void {
  const { board } = view;
  const { x, y, width, height } = board;
  const size = Math.max(8, Math.min(10.5, board.cell * 0.36));
  ctx.font = `500 ${size}px ${theme.typography.mono}`;
  ctx.fillStyle = rgba(theme.palette.label, theme.light ? 0.85 : 0.8);
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'center';

  if (y - ruler > 14) {
    theme.rulerTop.forEach((text, i) => {
      const px = x + (width * (i + 0.5)) / theme.rulerTop.length;
      ctx.fillText(text, px, y - ruler - size * 0.95);
    });
  }
  // Side labels need real margin, so narrow screens keep only the ticks.
  if (x - ruler > size * 3.2) {
    theme.rulerSide.forEach((text, i) => {
      const py = y + (height * (i + 0.5)) / theme.rulerSide.length;
      ctx.textAlign = 'right';
      ctx.fillText(text, x - ruler - 7, py);
      ctx.textAlign = 'left';
      ctx.fillText(text, x + width + ruler + 7, py);
    });
  }
}

function paintCorners(ctx: Ctx, theme: ThemeDefinition, board: BoardRect, ruler: number): void {
  const { frame } = theme.palette;
  const size = Math.max(5, board.cell * 0.42);
  const corners: readonly (readonly [number, number, number])[] = [
    [board.x - ruler, board.y - ruler, 0],
    [board.x + board.width + ruler, board.y - ruler, Math.PI / 2],
    [board.x + board.width + ruler, board.y + board.height + ruler, Math.PI],
    [board.x - ruler, board.y + board.height + ruler, -Math.PI / 2],
  ];
  for (const [cx, cy, angle] of corners) {
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(angle);
    ctx.strokeStyle = rgba(frame, 0.9);
    ctx.fillStyle = frame;
    ctx.lineWidth = 1;
    if (theme.id === 'koi') {
      // A sprig of three leaves reaching inward along the frame.
      for (const lean of [0, Math.PI / 4, Math.PI / 2]) {
        ctx.save();
        ctx.rotate(lean);
        petalPath(ctx, size * 1.6, size * 0.42);
        ctx.fillStyle = lean === Math.PI / 4 ? '#8fb560' : frame;
        ctx.fill();
        ctx.restore();
      }
      circle(ctx, 0, 0, size * 0.24);
      ctx.fillStyle = '#ffc4d2';
      ctx.fill();
    } else if (theme.id === 'blueprint') {
      circle(ctx, 0, 0, size * 0.62);
      ctx.fillStyle = '#f6f0e2';
      ctx.fill();
      ctx.stroke();
      line(ctx, -size, 0, size, 0);
      line(ctx, 0, -size, 0, size);
      circle(ctx, 0, 0, size * 0.2);
      ctx.fillStyle = theme.palette.serpent[2];
      ctx.fill();
    } else {
      ctx.fillStyle = theme.palette.backdrop[2];
      circle(ctx, 0, 0, size * 0.7);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = frame;
      starPath(ctx, 0, 0, 4, size * 0.95, size * 0.24);
      ctx.fill();
    }
    ctx.restore();
  }
}

/* ------------------------------------------------------------------ */
/* Animated ambience                                                   */
/* ------------------------------------------------------------------ */

/** Positions parallax against the serpent. Both values run from about -1 to 1. */
export interface Focus {
  x: number;
  y: number;
}

/** Drawn between the backdrop and the frame. */
export function drawAmbience(
  ctx: Ctx,
  theme: ThemeDefinition,
  view: Viewport,
  time: number,
  focus: Focus,
  reducedMotion: boolean,
): void {
  if (theme.id === 'celestial') drawSky(ctx, theme, view, time, focus, reducedMotion);
  else if (theme.id === 'koi') drawWater(ctx, theme, view, time, reducedMotion);
  else drawMotes(ctx, theme, view, time);
}

/** Drawn over the board: petals on the water's surface. */
export function drawForeground(
  ctx: Ctx,
  theme: ThemeDefinition,
  view: Viewport,
  time: number,
): void {
  const { petals } = theme.ambient;
  const { width, height } = view;
  for (let i = 0; i < petals; i += 1) {
    const speed = 0.012 + noise(i + 5) * 0.016;
    const spanX = width + 80;
    const spanY = height + 80;
    const x = ((noise(i + 1) * spanX + time * speed + Math.sin(time / 2300 + i) * 24) % spanX) - 40;
    const y = ((noise(i + 2) * spanY + time * speed * 0.72 + Math.cos(time / 2700 + i) * 16) % spanY) - 40;
    const length = 7 + noise(i + 9) * 6;
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(time / (2600 + i * 90) + i);
    ctx.fillStyle = 'rgba(5,40,40,0.2)';
    ctx.translate(1.5, 3);
    petalPath(ctx, length, length * 0.42);
    ctx.fill();
    ctx.translate(-1.5, -3);
    ctx.fillStyle = rgba(i % 3 === 0 ? '#ffe3ea' : '#ffc2d1', 0.82);
    petalPath(ctx, length, length * (0.3 + 0.14 * Math.sin(time / 900 + i)));
    ctx.fill();
    ctx.restore();
  }
}

function drawSky(
  ctx: Ctx,
  theme: ThemeDefinition,
  view: Viewport,
  time: number,
  focus: Focus,
  reducedMotion: boolean,
): void {
  const { width, height } = view;
  const { twinklers, shootingStars } = theme.ambient;
  for (let i = 0; i < twinklers; i += 1) {
    const depth = 0.25 + noise(i + 20) * 0.75;
    const shift = reducedMotion ? 0 : depth * 18;
    const drift = reducedMotion ? 0 : time * 0.0012 * depth;
    const x = (noise(i + 100) * (width + 40) + drift) % (width + 40) - 20 - focus.x * shift;
    const y = noise(i + 200) * height - focus.y * shift;
    const twinkle = 0.5 + 0.5 * Math.sin(time / (700 + noise(i + 300) * 1500) + i * 2.1);
    const radius = 0.6 + depth * 1.1;
    const color = i % 6 === 0 ? '#ffd2a8' : i % 4 === 0 ? '#c2d8ff' : '#fff6e0';
    ctx.fillStyle = rgba(color, 0.22 + twinkle * 0.7);
    circle(ctx, x, y, radius);
    ctx.fill();
    if (i % 9 === 0) {
      const flare = radius * (3 + twinkle * 4);
      ctx.strokeStyle = rgba(color, 0.16 + twinkle * 0.3);
      ctx.lineWidth = 0.7;
      line(ctx, x - flare, y, x + flare, y);
      line(ctx, x, y - flare, x, y + flare);
    }
  }

  if (!shootingStars || reducedMotion) return;
  const period = 4600;
  const index = Math.floor(time / period);
  const progress = (time % period) / 950;
  if (progress >= 1) return;
  const startX = width * (0.35 + noise(index + 3) * 0.7);
  const startY = height * (noise(index + 8) * 0.4 - 0.05);
  const travel = Math.max(width, height) * 0.42;
  const x = startX - travel * progress * 0.86;
  const y = startY + travel * progress * 0.5;
  const tail = 150 * Math.sin(Math.PI * progress);
  const streak = ctx.createLinearGradient(x, y, x + tail * 0.86, y - tail * 0.5);
  const alpha = Math.sin(Math.PI * progress);
  streak.addColorStop(0, rgba('#fffbe8', alpha));
  streak.addColorStop(1, rgba('#ffd7a0', 0));
  ctx.strokeStyle = streak;
  ctx.lineWidth = 1.7;
  ctx.lineCap = 'round';
  line(ctx, x, y, x + tail * 0.86, y - tail * 0.5);
  drawGlow(ctx, '#fff3c4', x, y, 9, alpha);
}

let causticTiles: readonly [HTMLCanvasElement, HTMLCanvasElement] | null = null;
const CAUSTIC_SIZE = 192;

/** Light bent through moving water, computed once per tile and then drifted. */
function buildCausticTile(moment: number): HTMLCanvasElement {
  const { canvas, ctx } = createLayer(CAUSTIC_SIZE, CAUSTIC_SIZE, 1);
  const image = ctx.createImageData(CAUSTIC_SIZE, CAUSTIC_SIZE);
  const intensity = 0.005;
  for (let py = 0; py < CAUSTIC_SIZE; py += 1) {
    for (let px = 0; px < CAUSTIC_SIZE; px += 1) {
      const x = (px / CAUSTIC_SIZE) * TAU - 250;
      const y = (py / CAUSTIC_SIZE) * TAU - 250;
      let ix = x;
      let iy = y;
      let sum = 1;
      for (let n = 0; n < 5; n += 1) {
        const t = moment * (1 - 3.5 / (n + 1));
        const nextX = x + Math.cos(t - ix) + Math.sin(t + iy);
        const nextY = y + Math.sin(t - iy) + Math.cos(t + ix);
        ix = nextX;
        iy = nextY;
        sum += 1 / Math.hypot(x / (Math.sin(ix + t) / intensity), y / (Math.cos(iy + t) / intensity));
      }
      const value = Math.abs(1.17 - (sum / 5) ** 1.4) ** 8;
      const offset = (py * CAUSTIC_SIZE + px) * 4;
      image.data[offset] = 255;
      image.data[offset + 1] = 250;
      image.data[offset + 2] = 214;
      image.data[offset + 3] = Math.round(clamp01(value) * 255);
    }
  }
  ctx.putImageData(image, 0, 0);
  return canvas;
}

function drawCausticLayer(
  ctx: Ctx,
  tile: HTMLCanvasElement,
  view: Viewport,
  size: number,
  offsetX: number,
  offsetY: number,
): void {
  const startX = -((((offsetX % size) + size) % size));
  const startY = -((((offsetY % size) + size) % size));
  for (let x = startX; x < view.width; x += size) {
    for (let y = startY; y < view.height; y += size) {
      ctx.drawImage(tile, x, y, size + 0.5, size + 0.5);
    }
  }
}

function drawWater(
  ctx: Ctx,
  theme: ThemeDefinition,
  view: Viewport,
  time: number,
  reducedMotion: boolean,
): void {
  causticTiles ??= [buildCausticTile(23), buildCausticTile(29.5)];
  const { width, height, board } = view;
  const flow = reducedMotion ? 0 : time;
  ctx.save();
  ctx.globalCompositeOperation = 'lighter';
  ctx.globalAlpha = 0.17 + Math.sin(flow / 1900) * 0.03;
  drawCausticLayer(ctx, causticTiles[0], view, 340, flow * 0.011, flow * 0.007);
  ctx.globalAlpha = 0.13 + Math.cos(flow / 1500) * 0.03;
  drawCausticLayer(ctx, causticTiles[1], view, 430, -flow * 0.009, flow * 0.01);
  ctx.restore();

  for (let i = 0; i < theme.ambient.ripples; i += 1) {
    const period = 5200 + i * 830;
    const cycle = Math.floor(flow / period + i * 0.37);
    const progress = (flow / period + i * 0.37) % 1;
    const x = noise(cycle * 3.1 + i) * width;
    const y = noise(cycle * 5.3 + i * 2) * height;
    ctx.lineWidth = 1.2;
    for (let n = 0; n < 3; n += 1) {
      const local = progress * 1.25 - n * 0.12;
      if (local <= 0 || local >= 1) continue;
      ctx.strokeStyle = rgba('#f8f1dc', (1 - local) * 0.26);
      ellipse(ctx, x, y, local * 74, local * 62);
      ctx.stroke();
    }
  }

  // Pads float at full strength around the plate and stay faint beneath the playfield,
  // so they are never mistaken for stones.
  ctx.save();
  ctx.beginPath();
  ctx.rect(0, 0, width, height);
  ctx.rect(board.x, board.y, board.width, board.height);
  ctx.clip('evenodd');
  drawLilyPads(ctx, theme.ambient.lilyPads, view, flow);
  ctx.restore();
  ctx.save();
  ctx.beginPath();
  ctx.rect(board.x, board.y, board.width, board.height);
  ctx.clip();
  ctx.globalAlpha = 0.16;
  drawLilyPads(ctx, theme.ambient.lilyPads, view, flow);
  ctx.restore();
}

function drawLilyPads(ctx: Ctx, count: number, view: Viewport, time: number): void {
  const { width, height } = view;
  const unit = Math.min(width, height);
  for (let i = 0; i < count; i += 1) {
    // Walk the perimeter so pads gather at the banks.
    const along = (i + noise(i + 71) * 0.7) / count;
    const edge = along * 4;
    const side = Math.floor(edge);
    const local = edge - side;
    const inset = noise(i + 131) * 0.07;
    let x = local * width;
    let y = height * inset;
    if (side === 1) {
      x = width * (1 - inset);
      y = local * height;
    } else if (side === 2) {
      x = (1 - local) * width;
      y = height * (1 - inset);
    } else if (side === 3) {
      x = width * inset;
      y = (1 - local) * height;
    }
    x += Math.sin(time / 4300 + i * 1.3) * 7;
    y += Math.cos(time / 5100 + i * 2.1) * 6;
    const radius = unit * (0.045 + noise(i + 171) * 0.05);
    const rotation = noise(i + 211) * TAU + Math.sin(time / 6000 + i) * 0.12;

    ctx.save();
    ctx.translate(x, y);
    ctx.fillStyle = 'rgba(4,34,34,0.3)';
    circle(ctx, radius * 0.08, radius * 0.14, radius);
    ctx.fill();
    ctx.rotate(rotation);
    const leaf = ctx.createRadialGradient(-radius * 0.2, -radius * 0.2, 0, 0, 0, radius);
    leaf.addColorStop(0, '#79b86a');
    leaf.addColorStop(0.75, '#3f8f58');
    leaf.addColorStop(1, '#2a6e4b');
    ctx.fillStyle = leaf;
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.arc(0, 0, radius, 0.22, TAU - 0.22);
    ctx.closePath();
    ctx.fill();
    ctx.strokeStyle = 'rgba(214,240,180,0.45)';
    ctx.lineWidth = Math.max(0.7, radius * 0.025);
    ctx.stroke();
    ctx.strokeStyle = 'rgba(214,240,180,0.25)';
    for (let vein = 1; vein < 9; vein += 1) {
      const angle = 0.22 + (vein * (TAU - 0.44)) / 9;
      line(ctx, 0, 0, Math.cos(angle) * radius * 0.86, Math.sin(angle) * radius * 0.86);
    }
    if (i % 4 === 1) {
      for (let petal = 0; petal < 7; petal += 1) {
        ctx.fillStyle = petal % 2 === 0 ? '#ffd3dd' : '#ffeaf0';
        petalPath(ctx, radius * 0.42, radius * 0.14);
        ctx.fill();
        ctx.rotate(TAU / 7);
      }
      ctx.fillStyle = '#ffd774';
      circle(ctx, 0, 0, radius * 0.1);
      ctx.fill();
    }
    ctx.restore();
  }
}

function drawMotes(ctx: Ctx, theme: ThemeDefinition, view: Viewport, time: number): void {
  const { width, height } = view;
  for (let i = 0; i < theme.ambient.motes; i += 1) {
    const x = (noise(i + 1) * width + time * (0.004 + noise(i + 4) * 0.006)) % width;
    const y = noise(i + 2) * height + Math.sin(time / 3100 + i) * 12;
    ctx.fillStyle = rgba('#a87a34', 0.14 + 0.1 * Math.sin(time / 1700 + i));
    circle(ctx, x, y, 1 + noise(i + 7) * 1.6);
    ctx.fill();
  }
}
