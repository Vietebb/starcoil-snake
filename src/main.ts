/** Browser host: connects the simulation, renderer, synth and storage to the page. */

import './ui/styles.css';

import { WatchPanel } from './ai/watch.ts';
import { Synth } from './audio/synth.ts';
import { createAttract, stepAttract } from './game/attract.ts';
import {
  DIFFICULTIES,
  STARS_PER_POWER,
  STARS_PER_STAGE,
  createGame,
  drainEvents,
  getStageProgress,
  queueDirection,
  setTheme,
  startGame,
  stepGame,
  togglePause,
} from './game/engine.ts';
import { Renderer, fitBoard } from './game/renderer.ts';
import { rulerSize } from './game/scenery.ts';
import { loadSave, recordScore, writeSave } from './game/storage.ts';
import { POWER_UPS, THEMES, getStageLabel, powerColor } from './game/themes.ts';
import {
  DIFFICULTY_IDS,
  POWER_UP_IDS,
  THEME_IDS,
  type DifficultyId,
  type Direction,
  type GameEvent,
  type GamePhase,
  type GameState,
  type PowerUpId,
  type RunStats,
  type ThemeId,
} from './game/types.ts';

/* ------------------------------------------------------------------ */
/* DOM helpers                                                         */
/* ------------------------------------------------------------------ */

function byId<T extends Element>(id: string, type: new () => T): T {
  const element = document.getElementById(id);
  if (!(element instanceof type)) throw new Error(`Missing page element #${id}`);
  return element;
}

const textOf = (id: string): HTMLElement => byId(id, HTMLElement);
const buttonOf = (id: string): HTMLButtonElement => byId(id, HTMLButtonElement);

function make(tag: string, className: string, text = ''): HTMLElement {
  const element = document.createElement(tag);
  element.className = className;
  if (text) element.textContent = text;
  return element;
}

function powerIcon(kind: PowerUpId): SVGSVGElement {
  const namespace = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(namespace, 'svg');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('aria-hidden', 'true');
  const path = document.createElementNS(namespace, 'path');
  path.setAttribute('d', POWER_UPS[kind].icon);
  svg.append(path);
  return svg;
}

/** The HUD refreshes every frame, so only touch the DOM when something changed. */
function setText(element: Element, value: string): void {
  if (element.textContent !== value) element.textContent = value;
}

function setData(element: HTMLElement, key: string, value: string): void {
  if (element.dataset[key] !== value) element.dataset[key] = value;
}

const numberFormat = new Intl.NumberFormat('en-US');
const formatNumber = (value: number): string => numberFormat.format(value);
const randomSeed = (): number => Math.floor(Math.random() * 0x7fffffff);

function buildDiamonds(host: HTMLElement, count: number): (filled: number) => void {
  const diamonds = Array.from({ length: count }, () => make('span', 'diamond'));
  host.replaceChildren(...diamonds);
  let shown = -1;
  return (filled) => {
    if (filled === shown) return;
    shown = filled;
    diamonds.forEach((diamond, i) => setData(diamond, 'on', String(i < filled)));
    host.setAttribute('aria-label', `${filled} of ${count} stars`);
  };
}

/* ------------------------------------------------------------------ */
/* Input tables                                                        */
/* ------------------------------------------------------------------ */

/** Physical positions, so steering stays a cross on any keyboard layout. */
const STEER_KEYS: Readonly<Record<string, Direction>> = {
  ArrowUp: 'up',
  ArrowDown: 'down',
  ArrowLeft: 'left',
  ArrowRight: 'right',
  KeyW: 'up',
  KeyS: 'down',
  KeyA: 'left',
  KeyD: 'right',
};

const DIRECTIONS: readonly Direction[] = ['up', 'down', 'left', 'right'];

const SWIPE_PX = 24;
const MAX_FRAME_MS = 100;
const MAX_DPR = 2;
const BANNER_MS = 2100;
const MAX_LABELLED_PILLS = 4;
/** Added to the 700 ms the engine holds after the last segment shatters, for about 1.8 s. */
const WATCH_RESTART_MS = 1100;

/* ------------------------------------------------------------------ */
/* App                                                                 */
/* ------------------------------------------------------------------ */

function boot(): void {
  const app = textOf('app');
  const shell = textOf('shell');
  const boardSlot = textOf('board-slot');
  const overlays = {
    title: textOf('overlay-title'),
    paused: textOf('overlay-pause'),
    gameover: textOf('overlay-gameover'),
  };
  const hud = {
    score: textOf('hud-score'),
    combo: textOf('hud-combo'),
    multiplier: textOf('hud-multiplier'),
    comboFill: textOf('hud-combo-fill'),
    stage: textOf('hud-stage'),
    length: textOf('hud-length'),
    best: textOf('hud-best'),
    pills: textOf('pills'),
  };
  const banner = textOf('banner');
  const bannerKicker = textOf('banner-kicker');
  const bannerTitle = textOf('banner-title');
  const announcer = textOf('announcer');
  const beginButton = buttonOf('begin-button');
  const resumeButton = buttonOf('resume-button');
  const againButton = buttonOf('again-button');
  const pauseButton = buttonOf('pause-button');
  const muteButton = buttonOf('mute-button');
  const takeOverButton = buttonOf('take-over-button');
  const dpadToggle = byId('dpad-toggle', HTMLInputElement);
  const themeMeta = document.querySelector<HTMLMetaElement>('meta[name="theme-color"]');
  const showStageProgress = buildDiamonds(textOf('hud-progress'), STARS_PER_STAGE);
  const showPowerMeter = buildDiamonds(textOf('hud-power'), STARS_PER_POWER);

  const save = loadSave();
  const persist = (): void => {
    // Blocked storage only costs persistence; the session carries on in memory.
    writeSave(save);
  };

  const renderer = new Renderer(byId('sky', HTMLCanvasElement));
  const synth = new Synth(save.muted);
  const attract = createAttract(save.theme, randomSeed());
  let game: GameState = createGame({
    seed: randomSeed(),
    theme: save.theme,
    difficulty: save.difficulty,
  });
  let shownPhase: GamePhase | null = null;

  const brainPanel = new WatchPanel(textOf('brain'), {
    onReady: () => beginWatchRun(game.phase === 'paused'),
  });
  /** The network is steering. */
  let watching = false;
  /** The network steered at least part of this run, so its score is not the player's. */
  let assisted = false;
  let watchRestartIn = 0;

  /* ---------------------------------------------------------------- */
  /* Banner and announcements                                          */
  /* ---------------------------------------------------------------- */

  let bannerQueue: { kicker: string; title: string }[] = [];
  let bannerLeft = 0;

  function announce(message: string): void {
    announcer.textContent = message;
  }

  function showBanner(kicker: string, title: string): void {
    bannerQueue.push({ kicker, title });
    announce(`${kicker}. ${title}`);
  }

  function clearBanner(): void {
    bannerQueue = [];
    bannerLeft = 0;
    setData(banner, 'visible', 'false');
  }

  function updateBanner(dt: number): void {
    if (bannerLeft > 0) {
      bannerLeft -= dt;
      if (bannerLeft > 0) return;
      setData(banner, 'visible', 'false');
    }
    const next = bannerQueue.shift();
    if (!next) return;
    bannerKicker.textContent = next.kicker;
    bannerTitle.textContent = next.title;
    bannerLeft = BANNER_MS;
    setData(banner, 'visible', 'true');
  }

  /* ---------------------------------------------------------------- */
  /* Run lifecycle                                                     */
  /* ---------------------------------------------------------------- */

  /** Keep the score of a run, including one abandoned from the pause screen. */
  function bankScore(): boolean {
    if (assisted) return false;
    const isBest = recordScore(save, game.difficulty, game.score);
    if (isBest) persist();
    return isBest;
  }

  function beginRun(): void {
    if (game.phase === 'paused') bankScore();
    setWatching(false);
    assisted = false;
    game = createGame({ seed: randomSeed(), theme: save.theme, difficulty: save.difficulty });
    startGame(game);
    clearBanner();
    synth.setStage(0);
    showBanner(DIFFICULTIES[game.difficulty].label, getStageLabel(0).full);
    syncPhase();
  }

  function goToTitle(): void {
    if (game.phase === 'paused') bankScore();
    setWatching(false);
    assisted = false;
    game = createGame({ seed: randomSeed(), theme: save.theme, difficulty: save.difficulty });
    clearBanner();
    syncPhase();
  }

  function setWatching(on: boolean): void {
    if (on === watching) return;
    watching = on;
    app.dataset.watching = String(on);
    if (on) brainPanel.open();
    else brainPanel.close();
  }

  function startWatching(): void {
    // Lay out the board first; the run restarts as soon as the weights are ready.
    beginWatchRun();
    setWatching(true);
  }

  /** The network trained on Classic, so it always plays Classic. */
  function beginWatchRun(startPaused = false): void {
    assisted = true;
    game = createGame({ seed: randomSeed(), theme: save.theme, difficulty: 'classic' });
    startGame(game);
    if (startPaused) togglePause(game);
    brainPanel.beginRun();
    clearBanner();
    synth.setStage(0);
    showBanner(brainPanel.title, getStageLabel(0).full);
    syncPhase();
  }

  /** Hand the live run to the player, without the network's last queued turn. */
  function takeOver(): void {
    if (!watching || game.phase !== 'playing') return;
    game.inputQueue = [];
    // Without weights the serpent never moved, so the whole run is the player's.
    assisted = game.tickCount > 0;
    setWatching(false);
    clearBanner();
    showBanner('Take over', 'You have control');
  }

  function restartRun(): void {
    if (watching) beginWatchRun();
    else beginRun();
  }

  function switchPause(): void {
    togglePause(game);
    syncPhase();
  }

  function pauseIfPlaying(): void {
    if (game.phase === 'playing') switchPause();
  }

  /** Bring overlays, focus and audio in line with the simulation's phase. */
  function syncPhase(): void {
    const { phase } = game;
    if (phase === shownPhase) return;
    const previous = shownPhase;
    shownPhase = phase;
    // While watching, the next run follows on its own instead of a game-over card.
    const showsGameOver = phase === 'gameover' && !watching;
    app.dataset.phase = phase;
    overlays.title.hidden = phase !== 'title';
    overlays.paused.hidden = phase !== 'paused';
    overlays.gameover.hidden = !showsGameOver;
    shell.inert = phase === 'paused' || showsGameOver;
    pauseButton.disabled = phase !== 'playing';
    takeOverButton.disabled = phase !== 'playing';
    synth.setPlaying(phase === 'playing' || phase === 'paused');
    synth.setPaused(phase === 'paused');

    if (phase === 'title') {
      refreshTitle();
      if (previous) beginButton.focus({ preventScroll: true });
    } else if (phase === 'paused') {
      resumeButton.focus({ preventScroll: true });
    } else if (showsGameOver) {
      againButton.focus({ preventScroll: true });
    }
  }

  function showGameOver(stats: RunStats): void {
    const isBest = bankScore();
    const theme = THEMES[game.theme];
    const mode = DIFFICULTIES[stats.difficulty].label.toUpperCase();
    const suffix = assisted ? ' · AI ASSISTED' : '';
    textOf('gameover-kicker').textContent = `${mode} · ${theme.plate}${suffix}`;
    textOf('gameover-cause').textContent = theme.copy.death[stats.cause];
    textOf('final-score').textContent = formatNumber(stats.score);
    textOf('new-best').hidden = !isBest;
    textOf('final-best').textContent = formatNumber(save.best[stats.difficulty]);
    textOf('final-stage').textContent = getStageLabel(stats.stage).short;
    textOf('final-length').textContent = formatNumber(stats.length);
    textOf('final-combo').textContent = formatNumber(stats.maxCombo);
    textOf('final-stars').textContent = formatNumber(stats.stars);
    clearBanner();
    announce(`Game over. Score ${formatNumber(stats.score)}.${isBest ? ' New best.' : ''}`);
  }

  function handleEvent(event: GameEvent): void {
    synth.handle(event);
    switch (event.type) {
      case 'stageUp':
        synth.setStage(event.stage);
        showBanner('New constellation', getStageLabel(event.stage).full);
        break;
      case 'waveWarning': {
        const { copy } = THEMES[game.theme];
        showBanner('Incoming', event.kind === 'meteor' ? copy.meteorWarning : copy.starfallWarning);
        break;
      }
      case 'power':
        announce(`${POWER_UPS[event.kind].label}. ${POWER_UPS[event.kind].legend}.`);
        break;
      case 'shieldHit':
        announce('Shield broken.');
        break;
      case 'gameover':
        if (watching) watchRestartIn = WATCH_RESTART_MS;
        else showGameOver(event.stats);
        break;
      default:
        break;
    }
  }

  /* ---------------------------------------------------------------- */
  /* Settings                                                          */
  /* ---------------------------------------------------------------- */

  function refreshTitle(): void {
    const config = DIFFICULTIES[save.difficulty];
    textOf('title-best-mode').textContent = config.label;
    textOf('title-best').textContent = formatNumber(save.best[save.difficulty]);
    textOf('difficulty-note').textContent = `${config.blurb}.`;
  }

  function applyTheme(id: ThemeId): void {
    const theme = THEMES[id];
    save.theme = id;
    setTheme(game, id);
    setTheme(attract.game, id);
    synth.setTheme(id);
    app.dataset.theme = id;
    document.body.style.background = theme.metaColor;
    themeMeta?.setAttribute('content', theme.metaColor);
    textOf('title-plate-label').textContent = `URANOGRAPHIA · ${theme.plate}`;
    textOf('title-tagline').textContent = theme.tagline;
    textOf('pause-plate-label').textContent = theme.plate;
    for (const input of document.querySelectorAll<HTMLInputElement>('.theme-option input')) {
      input.checked = input.value === id;
    }
    for (const item of app.querySelectorAll<HTMLElement>('[data-power]')) {
      const kind = POWER_UP_IDS.find((power) => power === item.dataset.power);
      if (kind) item.style.setProperty('--power', powerColor(id, kind));
    }
  }

  function applyMuted(muted: boolean): void {
    save.muted = muted;
    synth.setMuted(muted);
    muteButton.setAttribute('aria-pressed', String(muted));
  }

  function toggleMuted(): void {
    applyMuted(!save.muted);
    persist();
  }

  function applyDpad(visible: boolean): void {
    save.dpad = visible;
    app.dataset.dpad = String(visible);
    dpadToggle.checked = visible;
  }

  function radio(name: string, value: string, checked: boolean): HTMLInputElement {
    const input = document.createElement('input');
    input.type = 'radio';
    input.className = 'sr-only';
    input.name = name;
    input.value = value;
    input.checked = checked;
    return input;
  }

  function buildDifficultyPicker(): void {
    const options = DIFFICULTY_IDS.map((id: DifficultyId) => {
      const config = DIFFICULTIES[id];
      const label = make('label', 'difficulty-option');
      const input = radio('difficulty', id, id === save.difficulty);
      input.addEventListener('change', () => {
        save.difficulty = id;
        persist();
        refreshTitle();
      });
      label.append(
        input,
        make('span', 'option-name', config.label),
        make('span', 'option-rate', `×${config.scoreMultiplier}`),
      );
      return label;
    });
    textOf('difficulty-options').replaceChildren(...options);
  }

  function buildThemePickers(): void {
    for (const host of app.querySelectorAll<HTMLElement>('[data-theme-picker]')) {
      const options = THEME_IDS.map((id) => {
        const theme = THEMES[id];
        const label = make('label', 'theme-option');
        const input = radio(`theme-${host.dataset.themePicker}`, id, id === save.theme);
        input.addEventListener('change', () => {
          applyTheme(id);
          persist();
        });
        const swatch = make('span', 'swatch');
        swatch.setAttribute('aria-hidden', 'true');
        for (const color of theme.swatch) {
          const chip = make('span', 'swatch-chip');
          chip.style.background = color;
          swatch.append(chip);
        }
        label.append(input, swatch, make('span', 'theme-name', `${theme.numeral}. ${theme.name}`));
        return label;
      });
      host.replaceChildren(...options);
    }
  }

  function buildLegend(): void {
    const items = POWER_UP_IDS.map((kind) => {
      const item = make('li', 'legend-item');
      item.dataset.power = kind;
      item.append(
        powerIcon(kind),
        make('span', 'legend-name', POWER_UPS[kind].label),
        make('span', 'legend-copy', POWER_UPS[kind].legend),
      );
      return item;
    });
    textOf('legend-list').replaceChildren(...items);
  }

  /* ---------------------------------------------------------------- */
  /* HUD                                                               */
  /* ---------------------------------------------------------------- */

  interface Pill {
    root: HTMLElement;
    time: HTMLElement;
    fill: HTMLElement;
  }
  const pills = new Map<PowerUpId, Pill>();

  function createPill(kind: PowerUpId): Pill {
    const root = make('li', 'pill');
    root.dataset.power = kind;
    root.style.setProperty('--power', powerColor(game.theme, kind));
    root.title = POWER_UPS[kind].label;
    const label = make('span', 'pill-label', POWER_UPS[kind].label);
    // Compact pills hide the visible label, so the name is repeated for screen readers.
    label.setAttribute('aria-hidden', 'true');
    const time = make('span', 'pill-time');
    const fill = make('span', 'pill-fill');
    root.append(powerIcon(kind), make('span', 'sr-only', POWER_UPS[kind].label), label, time, fill);
    return { root, time, fill };
  }

  function updatePills(): void {
    const active = new Set(game.activePowers.map((power) => power.kind));
    for (const [kind, pill] of pills) {
      if (active.has(kind)) continue;
      pill.root.remove();
      pills.delete(kind);
    }
    for (const power of game.activePowers) {
      let pill = pills.get(power.kind);
      if (!pill) {
        pill = createPill(power.kind);
        pills.set(power.kind, pill);
        hud.pills.append(pill.root);
      }
      const { remaining, duration } = power;
      const timed = remaining !== null && duration !== null;
      setText(pill.time, timed ? `${Math.ceil(remaining / 1000)}` : '∞');
      pill.fill.style.transform = `scaleX(${timed ? Math.max(0, remaining / duration) : 1})`;
    }
    setData(hud.pills, 'crowded', String(pills.size > MAX_LABELLED_PILLS));
  }

  function updateHud(): void {
    const { combo } = game;
    setText(hud.score, formatNumber(game.score));
    const ownScore = assisted ? 0 : game.score;
    setText(hud.best, formatNumber(Math.max(ownScore, save.best[game.difficulty])));
    setText(hud.length, String(game.snake.length));
    setText(hud.stage, getStageLabel(game.stage).short);
    setText(hud.multiplier, `×${combo.multiplier}`);
    setData(hud.combo, 'active', String(combo.count > 0));
    const left = combo.count > 0 ? Math.max(0, combo.remaining / combo.window) : 0;
    hud.comboFill.style.transform = `scaleX(${left})`;
    showStageProgress(getStageProgress(game));
    showPowerMeter(game.powerMeter);
    updatePills();
  }

  /* ---------------------------------------------------------------- */
  /* Layout                                                            */
  /* ---------------------------------------------------------------- */

  let layoutDirty = true;
  let layoutKey = '';

  function layout(): void {
    layoutDirty = false;
    const width = app.clientWidth;
    const height = app.clientHeight;
    const dpr = Math.min(window.devicePixelRatio || 1, MAX_DPR);
    const slot = boardSlot.getBoundingClientRect();
    // Room for the ruled frame and its hour and degree labels.
    const insetX = width <= 640 ? 8 : 56;
    const insetY = height <= 520 ? 14 : 32;
    const board = fitBoard(
      {
        x: slot.left + insetX,
        y: slot.top + insetY,
        width: slot.width - insetX * 2,
        height: slot.height - insetY * 2,
      },
      dpr,
    );
    const key = [width, height, dpr, board.x, board.y, board.cell].join('/');
    if (key === layoutKey) return;
    layoutKey = key;
    app.style.setProperty('--plate-width', `${board.width + rulerSize(board) * 2}px`);
    app.style.setProperty('--board-top', `${board.y}px`);
    renderer.resize(width, height, dpr, board);
  }

  const requestLayout = (): void => {
    layoutDirty = true;
  };
  new ResizeObserver(requestLayout).observe(boardSlot);
  // Also covers zooming and moving to a display with another pixel ratio.
  window.addEventListener('resize', requestLayout);
  document.fonts?.ready.then(
    () => renderer.invalidate(),
    () => undefined,
  );

  /* ---------------------------------------------------------------- */
  /* Input                                                             */
  /* ---------------------------------------------------------------- */

  // Browsers count these as activation; a touch pointerdown is not enough.
  for (const type of ['pointerup', 'keydown', 'click'] as const) {
    window.addEventListener(type, () => synth.unlock(), { capture: true });
  }

  window.addEventListener('keydown', (event) => {
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    const { phase } = game;
    const running = phase === 'playing' || phase === 'dying';

    const direction = STEER_KEYS[event.code || event.key];
    if (direction) {
      // Elsewhere the arrows belong to the radio groups and to scrolling.
      if (!running || watching) return;
      event.preventDefault();
      if (!event.repeat) queueDirection(game, direction);
      return;
    }

    const isSpace = event.key === ' ';
    const isEnter = event.key === 'Enter';
    if (event.repeat) {
      // A held key must not press whichever button has just received focus.
      if (isSpace || isEnter) event.preventDefault();
      return;
    }

    const { target } = event;
    const onButton = target instanceof HTMLButtonElement;
    const onInput = target instanceof HTMLInputElement;
    if ((isEnter && onButton) || (isSpace && (onButton || onInput))) return;

    if (isSpace || event.key === 'Escape') {
      if (phase !== 'playing' && phase !== 'paused') return;
      event.preventDefault();
      switchPause();
      return;
    }
    if (isEnter) {
      if (phase === 'paused') switchPause();
      else if (phase === 'title' || phase === 'gameover') restartRun();
      else return;
      event.preventDefault();
      return;
    }
    switch (event.key.toLowerCase()) {
      case 'm':
        toggleMuted();
        break;
      case 'r':
        // Ignored mid-run so a stray key cannot throw a good run away.
        if (!running) restartRun();
        break;
      default:
        break;
    }
  });

  let swipe: { id: number; x: number; y: number } | null = null;

  app.addEventListener('pointerdown', (event) => {
    if (event.pointerType === 'mouse' || !event.isPrimary) return;
    if (game.phase !== 'playing' || watching) return;
    if (event.target instanceof Element && event.target.closest('button')) return;
    swipe = { id: event.pointerId, x: event.clientX, y: event.clientY };
  });
  app.addEventListener('pointermove', (event) => {
    if (!swipe || swipe.id !== event.pointerId) return;
    const dx = event.clientX - swipe.x;
    const dy = event.clientY - swipe.y;
    if (Math.max(Math.abs(dx), Math.abs(dy)) < SWIPE_PX) return;
    const horizontal = Math.abs(dx) > Math.abs(dy);
    queueDirection(game, horizontal ? (dx > 0 ? 'right' : 'left') : dy > 0 ? 'down' : 'up');
    // Restart from here so one continuous stroke can make several turns.
    swipe.x = event.clientX;
    swipe.y = event.clientY;
  });
  for (const type of ['pointerup', 'pointercancel'] as const) {
    app.addEventListener(type, (event) => {
      if (swipe?.id === event.pointerId) swipe = null;
    });
  }

  for (const key of app.querySelectorAll<HTMLButtonElement>('.dpad-key')) {
    const direction = DIRECTIONS.find((id) => id === key.dataset.direction);
    if (!direction) continue;
    key.addEventListener('pointerdown', () => queueDirection(game, direction));
    key.addEventListener('click', (event) => {
      // Pointer presses were handled on the way down; this is keyboard or assistive input.
      if (event.detail === 0) queueDirection(game, direction);
    });
    key.addEventListener('contextmenu', (event) => event.preventDefault());
  }

  beginButton.addEventListener('click', beginRun);
  againButton.addEventListener('click', beginRun);
  buttonOf('watch-button').addEventListener('click', startWatching);
  buttonOf('watch-title-button').addEventListener('click', goToTitle);
  takeOverButton.addEventListener('click', takeOver);
  buttonOf('restart-button').addEventListener('click', restartRun);
  buttonOf('pause-title-button').addEventListener('click', goToTitle);
  buttonOf('gameover-title-button').addEventListener('click', goToTitle);
  resumeButton.addEventListener('click', switchPause);
  pauseButton.addEventListener('click', pauseIfPlaying);
  muteButton.addEventListener('click', (event) => {
    toggleMuted();
    // After a mouse or touch press, hand Space back to the pause shortcut.
    if (event.detail > 0) muteButton.blur();
  });
  dpadToggle.addEventListener('change', () => {
    applyDpad(dpadToggle.checked);
    persist();
  });

  // Spectators lose nothing by looking away, so only a player's run pauses itself.
  const pauseForPlayer = (): void => {
    if (!watching) pauseIfPlaying();
  };
  window.addEventListener('blur', pauseForPlayer);
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) pauseForPlayer();
    synth.setHidden(document.hidden);
  });

  /* ---------------------------------------------------------------- */
  /* Frame loop                                                        */
  /* ---------------------------------------------------------------- */

  const motionQuery = window.matchMedia('(prefers-reduced-motion: reduce)');
  const applyMotion = (): void => {
    renderer.reducedMotion = motionQuery.matches;
  };
  motionQuery.addEventListener('change', applyMotion);

  let lastFrame = performance.now();

  /**
   * The engine owns the fixed timestep: it banks `dt` and moves the serpent in
   * whole grid steps, and the renderer interpolates with what is left over.
   */
  function tick(now: number): void {
    const dt = Math.min(MAX_FRAME_MS, Math.max(0, now - lastFrame));
    lastFrame = now;
    if (layoutDirty) layout();

    if (game.phase === 'title') {
      // With reduced motion the title keeps a still serpent.
      if (!renderer.reducedMotion) stepAttract(attract, dt);
      renderer.render(attract.game, dt);
      return;
    }
    if (watching) brainPanel.step(game, dt);
    else stepGame(game, dt);
    for (const event of drainEvents(game)) handleEvent(event);
    syncPhase();
    if (watching && game.phase === 'gameover') {
      watchRestartIn -= dt;
      if (watchRestartIn <= 0) beginWatchRun();
    }
    if (game.phase === 'playing') updateBanner(dt);
    updateHud();
    renderer.render(game, dt);
  }

  function frame(now: number): void {
    try {
      tick(now);
    } catch (error) {
      showError(error);
      return;
    }
    requestAnimationFrame(frame);
  }

  /* ---------------------------------------------------------------- */

  buildDifficultyPicker();
  buildThemePickers();
  buildLegend();
  applyTheme(save.theme);
  applyMuted(save.muted);
  applyDpad(save.dpad);
  applyMotion();
  // Let the title serpent find its stride so the first frame is already alive.
  for (let i = 0; i < 200; i += 1) stepAttract(attract, 33);
  syncPhase();
  requestAnimationFrame(frame);
}

function showError(error: unknown): void {
  console.error(error);
  const overlay = document.getElementById('overlay-error');
  const message = document.getElementById('error-message');
  if (!overlay || !message) return;
  for (const other of document.querySelectorAll<HTMLElement>('.overlay')) other.hidden = true;
  message.textContent =
    'Something went wrong while drawing the chart. Reload the page, or try a current version of Chrome, Edge, Firefox or Safari.';
  overlay.hidden = false;
}

try {
  boot();
} catch (error) {
  showError(error);
}
