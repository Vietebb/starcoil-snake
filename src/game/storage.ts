/** Local persistence. Any storage failure falls back to in-memory defaults. */

import {
  DIFFICULTY_IDS,
  THEME_IDS,
  type DifficultyId,
  type ThemeId,
} from './types.ts';

export const STORAGE_KEY = 'starcoil:v1';

export type BestScores = Record<DifficultyId, number>;

export interface SavedState {
  best: BestScores;
  theme: ThemeId;
  difficulty: DifficultyId;
  muted: boolean;
  /** Whether the on-screen D-pad shows on touch devices. */
  dpad: boolean;
}

/** The subset of the Web Storage API this module needs, so tests can pass a stub. */
export type StorageLike = Pick<Storage, 'getItem' | 'setItem'>;

export function defaultSave(): SavedState {
  return {
    best: { chill: 0, classic: 0, comet: 0, hyper: 0 },
    theme: 'celestial',
    difficulty: 'classic',
    muted: false,
    dpad: true,
  };
}

function browserStorage(): StorageLike | null {
  try {
    // Reading the property itself throws when storage is blocked.
    return globalThis.localStorage ?? null;
  } catch {
    return null;
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}

export function loadSave(storage: StorageLike | null = browserStorage()): SavedState {
  const save = defaultSave();
  if (!storage) return save;
  try {
    const raw = storage.getItem(STORAGE_KEY);
    if (!raw) return save;
    const data: unknown = JSON.parse(raw);
    if (!isRecord(data)) return save;

    if (isRecord(data.best)) {
      for (const id of DIFFICULTY_IDS) {
        const value = data.best[id];
        if (typeof value === 'number' && Number.isFinite(value) && value >= 0) {
          save.best[id] = Math.floor(value);
        }
      }
    }
    save.theme = THEME_IDS.find((id) => id === data.theme) ?? save.theme;
    save.difficulty = DIFFICULTY_IDS.find((id) => id === data.difficulty) ?? save.difficulty;
    if (typeof data.muted === 'boolean') save.muted = data.muted;
    if (typeof data.dpad === 'boolean') save.dpad = data.dpad;
  } catch {
    return save;
  }
  return save;
}

/** Returns false when the browser refused the write (private mode, full quota). */
export function writeSave(
  save: SavedState,
  storage: StorageLike | null = browserStorage(),
): boolean {
  if (!storage) return false;
  try {
    storage.setItem(STORAGE_KEY, JSON.stringify(save));
    return true;
  } catch {
    return false;
  }
}

/** Record a finished run. Returns true when it set a new best for that difficulty. */
export function recordScore(save: SavedState, difficulty: DifficultyId, score: number): boolean {
  if (score <= save.best[difficulty]) return false;
  save.best[difficulty] = score;
  return true;
}
