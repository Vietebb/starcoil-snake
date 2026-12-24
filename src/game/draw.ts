/** Colour maths, cached glow sprites and small canvas path helpers. */

export type Ctx = CanvasRenderingContext2D;
export type Rgb = readonly [number, number, number];

export interface Layer {
  canvas: HTMLCanvasElement;
  ctx: Ctx;
}

export const TAU = Math.PI * 2;

export function getContext(canvas: HTMLCanvasElement): Ctx {
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Canvas 2D is not available in this browser.');
  return ctx;
}

/** Offscreen canvas whose context already works in CSS pixels. */
export function createLayer(width: number, height: number, dpr: number): Layer {
  const canvas = document.createElement('canvas');
  canvas.width = Math.max(1, Math.round(width * dpr));
  canvas.height = Math.max(1, Math.round(height * dpr));
  const ctx = getContext(canvas);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { canvas, ctx };
}

const rgbCache = new Map<string, Rgb>();

export function toRgb(hex: string): Rgb {
  const cached = rgbCache.get(hex);
  if (cached) return cached;
  const value = Number.parseInt(hex.slice(1), 16);
  const rgb: Rgb = [(value >> 16) & 255, (value >> 8) & 255, value & 255];
  rgbCache.set(hex, rgb);
  return rgb;
}

export function rgba(hex: string, alpha: number): string {
  const [r, g, b] = toRgb(hex);
  return `rgba(${r},${g},${b},${Math.max(0, Math.min(1, alpha)).toFixed(3)})`;
}

export function mix(a: string, b: string, t: number): string {
  const from = toRgb(a);
  const to = toRgb(b);
  const k = Math.max(0, Math.min(1, t));
  const channel = (i: 0 | 1 | 2): number => Math.round(from[i] + (to[i] - from[i]) * k);
  return `rgb(${channel(0)},${channel(1)},${channel(2)})`;
}

/** Colour along a head, middle, tail gradient. */
export function gradientAt(stops: readonly [string, string, string], t: number): string {
  return t < 0.5 ? mix(stops[0], stops[1], t * 2) : mix(stops[1], stops[2], t * 2 - 1);
}

export function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

export function clamp01(value: number): number {
  return Math.max(0, Math.min(1, value));
}

export function easeOut(t: number): number {
  return 1 - (1 - clamp01(t)) ** 3;
}

export function easeOutBack(t: number): number {
  const k = clamp01(t) - 1;
  return 1 + 2.7 * k * k * k + 1.7 * k * k;
}

/** Stable pseudo-random value in [0, 1) for decorative placement. */
export function noise(n: number): number {
  const value = Math.sin(n * 127.1 + 11.7) * 43758.5453;
  return value - Math.floor(value);
}

const glowCache = new Map<string, HTMLCanvasElement>();
const GLOW_SIZE = 64;

function glowSprite(color: string): HTMLCanvasElement {
  const cached = glowCache.get(color);
  if (cached) return cached;
  const { canvas, ctx } = createLayer(GLOW_SIZE, GLOW_SIZE, 1);
  const half = GLOW_SIZE / 2;
  const gradient = ctx.createRadialGradient(half, half, 0, half, half, half);
  gradient.addColorStop(0, rgba(color, 0.9));
  gradient.addColorStop(0.35, rgba(color, 0.32));
  gradient.addColorStop(1, rgba(color, 0));
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, GLOW_SIZE, GLOW_SIZE);
  glowCache.set(color, canvas);
  return canvas;
}

export function drawGlow(
  ctx: Ctx,
  color: string,
  x: number,
  y: number,
  radius: number,
  alpha: number,
): void {
  const before = ctx.globalAlpha;
  ctx.globalAlpha = before * clamp01(alpha);
  ctx.drawImage(glowSprite(color), x - radius, y - radius, radius * 2, radius * 2);
  ctx.globalAlpha = before;
}

export function circle(ctx: Ctx, x: number, y: number, radius: number): void {
  ctx.beginPath();
  ctx.arc(x, y, Math.max(0, radius), 0, TAU);
}

export function ellipse(ctx: Ctx, x: number, y: number, rx: number, ry: number, angle = 0): void {
  ctx.beginPath();
  ctx.ellipse(x, y, Math.max(0, rx), Math.max(0, ry), angle, 0, TAU);
}

/** Star outline alternating between two radii. */
export function starPath(
  ctx: Ctx,
  x: number,
  y: number,
  points: number,
  outer: number,
  inner: number,
  rotation = -Math.PI / 2,
): void {
  ctx.beginPath();
  for (let i = 0; i < points * 2; i += 1) {
    const radius = i % 2 === 0 ? outer : inner;
    const angle = rotation + (i * Math.PI) / points;
    const px = x + Math.cos(angle) * radius;
    const py = y + Math.sin(angle) * radius;
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.closePath();
}

export function polygonPath(
  ctx: Ctx,
  x: number,
  y: number,
  sides: number,
  radius: number,
  rotation = 0,
): void {
  ctx.beginPath();
  for (let i = 0; i < sides; i += 1) {
    const angle = rotation + (i * TAU) / sides;
    const px = x + Math.cos(angle) * radius;
    const py = y + Math.sin(angle) * radius;
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.closePath();
}

/** A petal growing from the origin along +x. */
export function petalPath(ctx: Ctx, length: number, width: number): void {
  ctx.beginPath();
  ctx.moveTo(0, 0);
  ctx.quadraticCurveTo(length * 0.45, -width, length, 0);
  ctx.quadraticCurveTo(length * 0.45, width, 0, 0);
  ctx.closePath();
}

export function line(ctx: Ctx, x1: number, y1: number, x2: number, y2: number): void {
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();
}
