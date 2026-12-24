/** High-DPI Canvas 2D renderer. Reads game state and never changes it. */

import {
  circle,
  clamp01,
  createLayer,
  drawGlow,
  easeOut,
  getContext,
  gradientAt,
  lerp,
  line,
  petalPath,
  rgba,
  starPath,
  type Ctx,
  type Layer,
} from './draw.ts';
import { GRAVITY_RADIUS, getTickMs, hasPower } from './engine.ts';
import {
  buildBackdrop,
  buildFrame,
  drawAmbience,
  drawForeground,
  type BoardRect,
  type Focus,
  type Viewport,
} from './scenery.ts';
import { drawGravityField, drawSerpent, drawShieldAura } from './serpent.ts';
import { drawAsteroid, drawFood, drawOrb, drawTelegraph } from './sprites.ts';
import { THEMES, powerColor, type ThemeDefinition } from './themes.ts';
import {
  COLS,
  ROWS,
  type Constellation,
  type FloatingText,
  type GameState,
  type Particle,
  type ThemeId,
} from './types.ts';

interface Scenery {
  theme: ThemeId;
  backdrop: Layer;
  frame: Layer;
}

const THEME_FADE_MS = 520;

/** Fit a 28 × 20 board into an area, keeping cells on whole device pixels. */
export function fitBoard(
  area: { x: number; y: number; width: number; height: number },
  dpr: number,
): BoardRect {
  const raw = Math.min(area.width / COLS, area.height / ROWS);
  const cell = Math.max(4, Math.floor(raw * dpr) / dpr);
  const width = cell * COLS;
  const height = cell * ROWS;
  const snap = (value: number): number => Math.round(value * dpr) / dpr;
  return {
    x: snap(area.x + (area.width - width) / 2),
    y: snap(area.y + (area.height - height) / 2),
    width,
    height,
    cell,
  };
}

export class Renderer {
  reducedMotion = false;

  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: Ctx;
  private view: Viewport | null = null;
  private scenery: Scenery | null = null;
  private outgoing: Scenery | null = null;
  private fade = 1;
  private time = 0;
  private focus: Focus = { x: 0, y: 0 };
  private phaseLayer: Layer | null = null;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.ctx = getContext(canvas);
  }

  resize(width: number, height: number, dpr: number, board: BoardRect): void {
    this.view = { width, height, dpr, board };
    this.canvas.width = Math.max(1, Math.round(width * dpr));
    this.canvas.height = Math.max(1, Math.round(height * dpr));
    this.scenery = null;
    this.outgoing = null;
    this.phaseLayer = null;
    this.fade = 1;
  }

  /** Rebuild cached scenery, for example once web fonts have loaded. */
  invalidate(): void {
    this.scenery = null;
    this.outgoing = null;
  }

  render(state: GameState, dt: number): void {
    const { view, ctx } = this;
    if (!view) return;
    const theme = THEMES[state.theme];
    this.time += dt;
    this.prepareScenery(theme, view, dt);
    this.trackFocus(state, dt);

    ctx.setTransform(view.dpr, 0, 0, view.dpr, 0, 0);
    ctx.globalAlpha = 1;
    ctx.globalCompositeOperation = 'source-over';
    this.paintLayer((scenery) => scenery.backdrop);
    drawAmbience(ctx, theme, view, this.time, this.focus, this.reducedMotion);

    const { board } = view;
    ctx.save();
    if (!this.reducedMotion && state.shake > 0) {
      const strength = state.shake * state.shake * board.cell * 0.42;
      ctx.translate(Math.sin(this.time / 17) * strength, Math.cos(this.time / 13) * strength);
    }
    this.paintLayer((scenery) => scenery.frame);

    ctx.save();
    ctx.translate(board.x, board.y);
    this.drawBoard(theme, state, board);
    ctx.restore();
    ctx.restore();

    drawForeground(ctx, theme, view, this.reducedMotion ? 0 : this.time);
  }

  /* ---------------------------------------------------------------- */

  private prepareScenery(theme: ThemeDefinition, view: Viewport, dt: number): void {
    if (this.scenery?.theme !== theme.id) {
      this.outgoing = this.scenery;
      this.fade = this.outgoing && !this.reducedMotion ? 0 : 1;
      this.scenery = {
        theme: theme.id,
        backdrop: buildBackdrop(theme, view),
        frame: buildFrame(theme, view),
      };
    }
    this.fade = Math.min(1, this.fade + dt / THEME_FADE_MS);
    if (this.fade >= 1) this.outgoing = null;
  }

  /** Paint a cached full-view layer, cross-fading while the theme changes. */
  private paintLayer(pick: (scenery: Scenery) => Layer): void {
    const { ctx, view } = this;
    if (!view || !this.scenery) return;
    if (this.outgoing) {
      ctx.drawImage(pick(this.outgoing).canvas, 0, 0, view.width, view.height);
      ctx.globalAlpha = this.fade;
    }
    ctx.drawImage(pick(this.scenery).canvas, 0, 0, view.width, view.height);
    ctx.globalAlpha = 1;
  }

  private trackFocus(state: GameState, dt: number): void {
    const head = state.snake[0];
    const ease = 1 - Math.exp(-dt / 900);
    this.focus.x = lerp(this.focus.x, (head.x / COLS) * 2 - 1, ease);
    this.focus.y = lerp(this.focus.y, (head.y / ROWS) * 2 - 1, ease);
  }

  private drawBoard(theme: ThemeDefinition, state: GameState, board: BoardRect): void {
    const { ctx } = this;
    const { cell } = board;
    const { clock } = state;
    const center = (value: number): number => (value + 0.5) * cell;

    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, board.width, board.height);
    ctx.clip();

    this.drawPowerWash(theme, state, board);
    if (state.fadingConstellation) {
      const left = state.fadingConstellation.remaining / state.fadingConstellation.total;
      this.drawConstellation(theme, state.fadingConstellation, cell, clock, Math.min(1, left * 1.5), true);
    }
    this.drawConstellation(theme, state.constellation, cell, clock, 1, false);

    for (const mark of state.telegraphs) {
      drawTelegraph(ctx, theme, mark, center(mark.x), center(mark.y), cell, clock);
    }
    for (const rock of state.asteroids) {
      drawAsteroid(ctx, theme, rock, center(rock.x), center(rock.y), cell, clock);
    }
    const tickMs = getTickMs(state);
    for (const food of state.foods) {
      const glide = clamp01((clock - food.movedAt) / tickMs);
      drawFood(
        ctx,
        theme,
        food,
        center(lerp(food.fromX, food.x, glide)),
        center(lerp(food.fromY, food.y, glide)),
        cell,
        clock,
      );
    }
    for (const orb of state.orbs) {
      drawOrb(ctx, theme, orb, center(orb.x), center(orb.y), cell, clock);
    }

    if (hasPower(state, 'gravity')) {
      drawGravityField(ctx, powerColor(theme.id, 'gravity'), state, cell, GRAVITY_RADIUS);
    }
    this.drawSerpentLayer(theme, state, board);
    if (hasPower(state, 'shield')) drawShieldAura(ctx, theme, state, cell);
    ctx.restore();

    this.drawEdges(theme, state, board);
    for (const particle of state.particles) this.drawParticle(theme, particle, cell);
    for (const text of state.floatingTexts) this.drawFloatingText(theme, text, board);
  }

  /** Phase renders to its own layer first so overlapping coils fade as one shape. */
  private drawSerpentLayer(theme: ThemeDefinition, state: GameState, board: BoardRect): void {
    const { ctx, view } = this;
    if (!view) return;
    const phasing = hasPower(state, 'phase');
    if (!phasing && state.graceMs <= 0) {
      drawSerpent(ctx, theme, state, board.cell);
      return;
    }
    this.phaseLayer ??= createLayer(board.width, board.height, view.dpr);
    const layer = this.phaseLayer;
    layer.ctx.clearRect(0, 0, board.width, board.height);
    drawSerpent(layer.ctx, theme, state, board.cell);
    ctx.save();
    ctx.globalAlpha = phasing
      ? 0.5 + Math.sin(state.clock / 180) * 0.1
      : 0.65 + Math.sin(state.clock / 45) * 0.25;
    ctx.drawImage(layer.canvas, 0, 0, board.width, board.height);
    ctx.restore();
  }

  /** Faint tint while Slow Time or Starfall is running. */
  private drawPowerWash(theme: ThemeDefinition, state: GameState, board: BoardRect): void {
    const { ctx } = this;
    if (hasPower(state, 'slow')) {
      ctx.fillStyle = rgba(powerColor(theme.id, 'slow'), 0.07 + Math.sin(state.clock / 700) * 0.02);
      ctx.fillRect(0, 0, board.width, board.height);
    }
    const starfall = hasPower(state, 'starfall') || state.wave?.kind === 'starfall';
    if (starfall) {
      const shower = ctx.createLinearGradient(0, 0, 0, board.height * 0.6);
      shower.addColorStop(0, rgba(theme.palette.golden, 0.16));
      shower.addColorStop(1, rgba(theme.palette.golden, 0));
      ctx.fillStyle = shower;
      ctx.fillRect(0, 0, board.width, board.height);
    }
  }

  private drawConstellation(
    theme: ThemeDefinition,
    figure: Constellation,
    cell: number,
    clock: number,
    alpha: number,
    complete: boolean,
  ): void {
    const { ctx } = this;
    const color = theme.palette.constellation;
    const strength = complete ? 0.85 : 0.5;
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.lineCap = 'round';

    for (const edge of figure.edges) {
      const drawn = easeOut((clock - edge.bornAt) / 520);
      const ax = (edge.a.x + 0.5) * cell;
      const ay = (edge.a.y + 0.5) * cell;
      const bx = (edge.b.x + 0.5) * cell;
      const by = (edge.b.y + 0.5) * cell;
      const length = Math.hypot(bx - ax, by - ay);
      // Plate III drafts its links as shallow arcs, the others stay straight.
      const bulge = theme.id === 'blueprint' ? 0.13 : 0;
      const cx = (ax + bx) / 2 - (by - ay) * bulge;
      const cy = (ay + by) / 2 + (bx - ax) * bulge;
      const trace = (): void => {
        ctx.beginPath();
        ctx.moveTo(ax, ay);
        ctx.quadraticCurveTo(cx, cy, bx, by);
        ctx.stroke();
      };
      // An oversized dash reveals the line from the older star to the newer one.
      const reach = length * 1.1 + 1;
      ctx.setLineDash([reach * drawn, reach * 2]);
      ctx.strokeStyle = rgba(color, theme.light ? 0.1 : 0.15);
      ctx.lineWidth = cell * (theme.id === 'koi' ? 0.36 : 0.24);
      trace();
      ctx.strokeStyle = rgba(color, strength);
      ctx.lineWidth = Math.max(1, cell * 0.05);
      trace();
    }
    ctx.setLineDash([]);

    for (const node of figure.nodes) {
      const appear = easeOut((clock - node.bornAt) / 400);
      const x = (node.x + 0.5) * cell;
      const y = (node.y + 0.5) * cell;
      const tone = node.golden ? theme.palette.golden : color;
      if (!theme.light) drawGlow(ctx, tone, x, y, cell * 0.7 * appear, 0.4);
      ctx.fillStyle = rgba(tone, 0.8);
      circle(ctx, x, y, cell * (node.golden ? 0.13 : 0.09) * appear);
      ctx.fill();
      ctx.strokeStyle = rgba(tone, 0.5);
      ctx.lineWidth = Math.max(0.7, cell * 0.03);
      circle(ctx, x, y, cell * 0.23 * appear);
      ctx.stroke();
    }
    ctx.restore();
  }

  /** Wormhole shimmer and wave warnings live on the board's edge. */
  private drawEdges(theme: ThemeDefinition, state: GameState, board: BoardRect): void {
    const { ctx } = this;
    const { cell } = board;
    ctx.save();
    if (hasPower(state, 'wormhole')) {
      const color = powerColor(theme.id, 'wormhole');
      for (let i = 0; i < 3; i += 1) {
        ctx.strokeStyle = rgba(color, 0.16 + 0.08 * Math.sin(state.clock / 230 + i));
        ctx.lineWidth = cell * (0.2 + i * 0.24);
        ctx.strokeRect(0, 0, board.width, board.height);
      }
      ctx.strokeStyle = rgba(color, 0.95);
      ctx.lineWidth = Math.max(1.6, cell * 0.09);
      ctx.setLineDash([cell * 0.9, cell * 0.45]);
      ctx.lineDashOffset = -state.clock / 26;
      ctx.strokeRect(0, 0, board.width, board.height);
      ctx.setLineDash([]);
    }
    if (state.wave?.kind === 'meteor') {
      const urgency = state.wave.stage === 'warning' ? 1 : 0.55;
      const pulse = 0.5 + 0.5 * Math.sin(state.clock / 170);
      ctx.strokeStyle = rgba(theme.palette.warning, (0.25 + pulse * 0.55) * urgency);
      ctx.lineWidth = Math.max(2, cell * 0.14);
      ctx.strokeRect(0, 0, board.width, board.height);
    }
    ctx.restore();
  }

  private particleColor(theme: ThemeDefinition, particle: Particle): string {
    const { palette } = theme;
    switch (particle.tone) {
      case 'star':
        return palette.star;
      case 'golden':
        return palette.golden;
      case 'crystal':
        return palette.crystal[0];
      case 'rock':
        return theme.light ? palette.rockDark : palette.rockLight;
      case 'shield':
        return palette.shield;
      case 'power':
        return particle.power ? powerColor(theme.id, particle.power) : palette.golden;
      case 'serpent':
        return palette.serpent[particle.t < 0.34 ? 0 : particle.t < 0.67 ? 1 : 2];
    }
  }

  private drawParticle(theme: ThemeDefinition, particle: Particle, cell: number): void {
    const { ctx } = this;
    const left = clamp01(particle.life / particle.maxLife);
    const x = (particle.x + 0.5) * cell;
    const y = (particle.y + 0.5) * cell;
    const color = this.particleColor(theme, particle);

    if (particle.shape === 'ring') {
      const spread = easeOut(1 - left);
      ctx.strokeStyle = rgba(color, left * 0.8);
      ctx.lineWidth = Math.max(0.8, cell * 0.12 * left);
      circle(ctx, x, y, particle.size * cell * spread);
      ctx.stroke();
      return;
    }

    const size = particle.size * cell * (0.4 + left * 0.6);
    ctx.save();
    ctx.globalAlpha = Math.min(1, left * 1.6);
    if (theme.id === 'celestial') {
      drawGlow(ctx, color, x, y, size * 2.6, 0.55);
      ctx.fillStyle =
        particle.tone === 'serpent' ? gradientAt(theme.palette.serpent, particle.t) : color;
      starPath(ctx, x, y, 4, size * 1.25, size * 0.4, particle.rotation);
      ctx.fill();
    } else if (theme.id === 'koi') {
      ctx.translate(x, y);
      ctx.rotate(particle.rotation);
      ctx.fillStyle = particle.tone === 'serpent' && particle.t < 0.3 ? '#ffc4d2' : color;
      petalPath(ctx, size * 2.3, size * 0.95);
      ctx.fill();
    } else {
      ctx.fillStyle = color;
      circle(ctx, x, y, size * 0.6);
      ctx.fill();
      // Ink flicks trail each droplet.
      ctx.strokeStyle = color;
      ctx.lineCap = 'round';
      ctx.lineWidth = Math.max(0.7, size * 0.4);
      const trail = 0.045 * cell;
      line(ctx, x, y, x - particle.vx * trail, y - particle.vy * trail);
    }
    ctx.restore();
  }

  private drawFloatingText(theme: ThemeDefinition, text: FloatingText, board: BoardRect): void {
    const { ctx } = this;
    const { palette, typography } = theme;
    const colors: Record<FloatingText['tone'], string> = {
      score: palette.textScore,
      golden: palette.textGolden,
      crystal: palette.textCrystal,
      power: palette.textPower,
      warning: palette.textWarning,
    };
    const left = clamp01(text.life / text.maxLife);
    const prominent = text.tone === 'golden' || text.tone === 'power';
    const pop = 1 + 0.35 * (1 - easeOut((1 - left) * 5));
    const size = Math.max(prominent ? 13 : 11, board.cell * (prominent ? 0.66 : 0.54)) * pop;
    ctx.save();
    ctx.globalAlpha = Math.min(1, left * 2.2);
    ctx.font = `700 ${size.toFixed(1)}px ${typography.mono}`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.lineJoin = 'round';
    const half = ctx.measureText(text.text).width / 2;
    // Keep labels inside the plate when a pickup happens at the edge.
    const x = Math.max(half + 2, Math.min(board.width - half - 2, (text.x + 0.5) * board.cell));
    const y = Math.max(size * 0.7, (text.y + 0.1) * board.cell);
    ctx.strokeStyle = rgba(palette.textOutline, 0.85);
    ctx.lineWidth = Math.max(2.5, size * 0.24);
    ctx.strokeText(text.text, x, y);
    ctx.fillStyle = colors[text.tone];
    ctx.fillText(text.text, x, y);
    ctx.restore();
  }
}
