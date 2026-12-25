# STARCOIL

An arcade Snake game rendered as an antique star chart in TypeScript, HTML5 Canvas 2D, and the Web Audio API. No backend, no build-time audio or image assets — everything is drawn and synthesized in the browser.

**Live:** [starcoil-snake.vercel.app](https://starcoil-snake.vercel.app)

## Features

- **Three visual plates** switchable from the title screen or pause menu with a smooth cross-fade:
  - *Plate I · Celestial Atlas* — deep indigo sky, brass degree rulers, parallax stars, asteroids, and a glowing gradient serpent.
  - *Plate II · Sunlit Koi Pond* — daylight watercolor caustics, lily pads, drifting sakura petals, and a koi serpent with whiskers.
  - *Plate III · Warm Ivory Blueprint* — archival parchment, sepia/cobalt drafting grid, compass rose, and cross-hatched boulders.
- **Four difficulty modes** (`Chill`, `Classic`, `Comet 1.25x`, `Hyper 1.5x`) with separate `localStorage` best scores.
- **Nine power-ups** dealt from a shuffled bag every 5 stars: Gravity, Phase, Slow Time, Gemini (2x), Shield, Trim, Nova, Starfall, and Wormhole.
- **Constellation stages & hazard waves** — every 10 stars advances through 8 looping constellations, sketches lines between eaten stars behind the board, speeds up the pace, and triggers telegraphed Meteor Shower or Starfall waves. Hazards are checked against a 4-cell safety zone around the head and forward path both on spawn and on landing.
- **Procedural Web Audio synth** — evolving ambient soundtrack that adapts scale and timbre per theme plate, layers voices as stages progress, and generates all combo chimes and SFX with zero external audio files.
- **Controls** — Arrow keys / WASD (with a 2-turn input buffer so rapid turns don't self-collide), `Space` to pause, `M` to mute, `Enter`/`R` to replay, plus touch swipe and a mobile D-pad.

- **Watch AI** — a small CNN trained from scratch with PPO plays Classic live on any plate. Pick one of four training generations, watch its move probabilities and value estimate, change speed, or take over mid-run. Runs the network steered never count toward your best score.

## The agent

The agent sees the board (16 channels of 20×28 cells plus 14 scalars) and is rewarded only with score gained / 100, and −1 for dying. No distances, wall warnings or scripted moves are given to it.

- `rl/env.py` — Python port of the Classic engine. It shares the engine's random stream, so recorded runs replay step for step in both.
- `rl/model.py`, `rl/ppo.py` — the 147,093-parameter network, its float16 export, and PPO.
- `rl/modal_train.py` — full training on a Modal L4, or a local smoke run.
- `src/ai/` — the observation builder, dependency-free CNN inference, and the Watch AI panel.

```bash
pip install -r rl/requirements.txt
python -m pytest rl                      # environment, export and PPO tests
python rl/modal_train.py --local-smoke   # 200 CPU steps, writes rl/checkpoints/smoke
npm test                                 # also checks parity with the smoke fixture
modal run rl/modal_train.py              # trains, then writes public/ai and tests/fixtures
```

## Stack

- Vite, TypeScript (strict), HTML5 Canvas 2D, Web Audio API
- Vitest for simulation and inference tests (`tests/`)
- Python, PyTorch and Modal for training only

## Running Locally

```bash
npm install
npm run dev
```

Other scripts:

```bash
npm run typecheck   # tsc --noEmit
npm test            # vitest run
npm run build       # production bundle (~30 kB gzipped JS)
```
