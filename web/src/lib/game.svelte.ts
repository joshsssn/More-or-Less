// Game state. The Rust engine does the thinking; this file keeps track of the current
// puzzle, the formula being typed, the tries, and what is saved between visits.

import { STRINGS, type Strings } from './i18n';
import { loadManifest, loadPack, type Lang, type Manifest, type Pack, type TargetDef } from './pack';

export type Mode = 'daily' | 'free' | 'challenge';
export type Sign = 1 | -1;
export type Medal = 'gold' | 'silver' | 'bronze' | null;

export interface Term {
  id: number;
  word: string;
  sign: Sign;
}
export interface Hit {
  id: number;
  word: string;
  sim: number;
  zone: boolean;
  x: number;
  y: number;
}
export interface TargetInfo {
  id: number;
  word: string;
  par: number;
  banned: number;
  zone_r: number;
  /** True when the target is a name or an expression rather than a common word. */
  entity: boolean;
  /** Size of the target's category: the ranking happens among those entries. */
  scope: number;
}
export interface Suggestion {
  id: number;
  word: string;
  /** 0 free · 1 taboo · 2 same family · 3 the target */
  ban: number;
}
export interface Attempt {
  terms: Term[];
  top: Hit[];
  /** Closest entry of the other category, when it beats the whole podium. */
  closest: Hit | null;
  /** Cosine of each word of the formula with the target: which words pull their weight. */
  pull: number[];
  rank: number;
  sim: number;
  x: number;
  y: number;
  win: boolean;
  ms: number;
}
interface Evaluation {
  ok: boolean;
  error?: string;
  bad_id?: number;
  top: Hit[];
  closest?: Hit;
  target_rank: number;
  target_sim: number;
  win: boolean;
  x: number;
  y: number;
}
interface Stats {
  played: number;
  won: number;
  streak: number;
  bestStreak: number;
  lastWonDay: number;
  gold: number;
  silver: number;
  bronze: number;
  freeSolved: number;
}
interface Saved {
  target: number;
  tries: [number, number][][];
  revealed: boolean;
  counted?: boolean;
}

/** Daily puzzle no. 1 is 3 December 2026 (UTC). */
const EPOCH_DAY = Date.UTC(2026, 11, 3) / 86_400_000;
const PREFIX = 'mol.v1.';

function read<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(PREFIX + key);
    return raw ? (JSON.parse(raw) as T) : fallback;
  } catch {
    return fallback;
  }
}
function write(key: string, value: unknown) {
  try {
    localStorage.setItem(PREFIX + key, JSON.stringify(value));
  } catch {
    /* storage full or blocked: the game still works for this visit */
  }
}

const EMPTY_STATS: Stats = {
  played: 0, won: 0, streak: 0, bestStreak: 0, lastWonDay: -1, gold: 0, silver: 0, bronze: 0, freeSolved: 0,
};

export function medalFor(rank: number, winRank: number): Medal {
  if (rank === 1) return 'gold';
  if (rank <= 3) return 'silver';
  if (rank <= winRank) return 'bronze';
  return null;
}

class Game {
  lang = $state<Lang>('fr');
  mode = $state<Mode>('daily');
  status = $state<'loading' | 'ready' | 'error'>('loading');
  /** Download progress 0..1, or null when nothing is being downloaded. */
  progress = $state<number | null>(null);
  manifest = $state<Manifest>({});

  target = $state<TargetInfo | null>(null);
  targetDef = $state<TargetDef | null>(null);
  taboo = $state<Hit[]>([]);
  terms = $state<Term[]>([]);
  pendingSign = $state<Sign>(1);
  attempts = $state<Attempt[]>([]);
  revealed = $state(false);
  /** Short feedback under the formula (refused word, invalid formula). */
  notice = $state<{ text: string; tone: 'warm' | 'error'; key: number } | null>(null);
  /** Bumped on every successful computation, so the result panel can replay its animation. */
  pulse = $state(0);
  stats = $state<Stats>({ ...EMPTY_STATS });
  theme = $state<'light' | 'dark'>('light');

  #pack: Pack | null = null;
  #challengeWord: string | null = null;
  #counted = false;

  get t(): Strings {
    return STRINGS[this.lang];
  }
  get day(): number {
    return Math.floor(Date.now() / 86_400_000);
  }
  get puzzleNumber(): number {
    return this.day - EPOCH_DAY + 1;
  }
  get size(): number {
    return this.#pack?.info.n ?? 0;
  }
  /** Number of entries the target competes with (its own category). */
  get scope(): number {
    return this.target?.scope ?? this.size;
  }
  get winRank(): number {
    return this.#pack?.engine.winRank ?? 10;
  }
  get maxTerms(): number {
    return this.#pack?.engine.maxTerms ?? 6;
  }
  get last(): Attempt | null {
    return this.attempts.at(-1) ?? null;
  }
  get previous(): Attempt | null {
    return this.attempts.at(-2) ?? null;
  }
  /** Best try: lowest rank, then fewest words. */
  get best(): Attempt | null {
    let best: Attempt | null = null;
    for (const a of this.attempts) {
      if (!best || a.rank < best.rank || (a.rank === best.rank && a.terms.length < best.terms.length)) best = a;
    }
    return best;
  }
  get won(): boolean {
    return this.attempts.some((a) => a.win);
  }
  get medal(): Medal {
    return this.best ? medalFor(this.best.rank, this.winRank) : null;
  }
  get solution(): Term[] {
    const pack = this.#pack;
    if (!pack || !this.targetDef) return [];
    return this.targetDef.sol.map(([id, sign]) => ({
      id,
      word: pack.engine.word(id) ?? '?',
      sign: sign < 0 ? -1 : 1,
    }));
  }

  // ---------------------------------------------------------------- start-up

  async start() {
    const prefs = read<{ lang?: Lang; theme?: 'light' | 'dark' }>('prefs', {});
    const params = new URLSearchParams(location.search);
    const urlLang = params.get('lang');
    this.theme = prefs.theme ?? (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
    document.documentElement.dataset.theme = this.theme;
    const browser: Lang = navigator.language.toLowerCase().startsWith('fr') ? 'fr' : 'en';
    this.lang = urlLang === 'fr' || urlLang === 'en' ? urlLang : (prefs.lang ?? browser);
    this.#challengeWord = params.get('w');
    if (this.#challengeWord) this.mode = 'challenge';
    try {
      this.manifest = await loadManifest();
      if (!this.manifest[this.lang]) this.lang = this.lang === 'fr' ? 'en' : 'fr';
    } catch {
      this.status = 'error';
      return;
    }
    await this.#load();
  }

  async #load() {
    this.status = 'loading';
    this.progress = null;
    document.documentElement.lang = this.lang;
    try {
      this.#pack?.engine.free();
      this.#pack = null;
      this.#pack = await loadPack(this.lang, (f) => (this.progress = f));
    } catch (e) {
      console.error(e);
      this.status = 'error';
      return;
    }
    this.progress = null;
    this.stats = read(`stats.${this.lang}`, { ...EMPTY_STATS });
    this.#openPuzzle();
    this.status = 'ready';
  }

  retry() {
    void (Object.keys(this.manifest).length ? this.#load() : this.start());
  }

  setTheme(theme: 'light' | 'dark') {
    this.theme = theme;
    document.documentElement.dataset.theme = theme;
    this.#savePrefs();
  }

  async setLang(lang: Lang) {
    if (lang === this.lang || !this.manifest[lang]) return;
    this.lang = lang;
    if (this.mode === 'challenge') this.mode = 'daily';
    this.#savePrefs();
    await this.#load();
  }

  setMode(mode: Mode) {
    if (mode === this.mode || !this.#pack) return;
    this.mode = mode;
    this.#openPuzzle();
  }

  #savePrefs() {
    write('prefs', { lang: this.lang, theme: this.theme });
  }

  // ---------------------------------------------------------------- puzzles

  #saveKey(): string | null {
    if (this.mode === 'daily') return `daily.${this.lang}.${this.day}`;
    if (this.mode === 'free') return `free.${this.lang}`;
    return null;
  }

  #openPuzzle(): void {
    const engine = this.#pack!.engine;
    const key = this.#saveKey();
    const saved = key ? read<Saved | null>(key, null) : null;
    let id = -1;
    if (this.mode === 'daily') id = engine.dailyTarget(this.puzzleNumber - 1);
    else if (this.mode === 'challenge') id = engine.find((this.#challengeWord ?? '').replace(/-/g, ' '));
    else if (saved) id = saved.target;
    if (id < 0 && this.mode === 'challenge') {
      this.mode = 'daily';
      return this.#openPuzzle();
    }
    if (id < 0) id = engine.randomTarget((Math.random() * 2 ** 32) >>> 0);
    this.#setTarget(id);
    if (saved && saved.target === id) {
      this.revealed = saved.revealed;
      this.#counted = saved.counted ?? false;
      for (const tries of saved.tries) {
        const terms = tries.map(([tid, sign]) => ({
          id: tid,
          word: engine.word(tid) ?? '?',
          sign: (sign < 0 ? -1 : 1) as Sign,
        }));
        const attempt = this.#evaluate(terms);
        if (attempt) this.attempts.push(attempt);
      }
    }
    if (this.mode === 'free') this.#persist();
  }

  #setTarget(id: number) {
    const pack = this.#pack!;
    this.target = JSON.parse(pack.engine.setTarget(id)) as TargetInfo;
    this.taboo = JSON.parse(pack.engine.tabooWords()) as Hit[];
    this.targetDef = pack.targets.get(id) ?? null;
    this.terms = [];
    this.pendingSign = 1;
    this.attempts = [];
    this.revealed = false;
    this.notice = null;
    this.#counted = false;
  }

  newFreeTarget() {
    if (!this.#pack) return;
    this.mode = 'free';
    let id = this.target?.id ?? -1;
    for (let i = 0; i < 5 && id === this.target?.id; i++) {
      id = this.#pack.engine.randomTarget((Math.random() * 2 ** 32) >>> 0);
    }
    this.#setTarget(id);
    this.#persist();
  }

  #persist() {
    const key = this.#saveKey();
    if (!key || !this.target) return;
    write(key, {
      target: this.target.id,
      tries: this.attempts.map((a) => a.terms.map((t) => [t.id, t.sign] as [number, number])),
      revealed: this.revealed,
      counted: this.#counted,
    } satisfies Saved);
  }

  // ---------------------------------------------------------------- formula

  suggest(query: string): Suggestion[] {
    if (!this.#pack || !query.trim()) return [];
    return JSON.parse(this.#pack.engine.search(query, 7)) as Suggestion[];
  }

  #say(text: string, tone: 'warm' | 'error') {
    this.notice = { text, tone, key: (this.notice?.key ?? 0) + 1 };
  }

  /** Adds a word to the formula. Returns false (and explains why) when it is refused. */
  addTerm(s: Suggestion): boolean {
    const t = this.t;
    if (s.ban === 3) return this.#say(t.errTarget, 'warm'), false;
    if (s.ban === 2) return this.#say(t.errFamily(s.word), 'warm'), false;
    if (s.ban === 1) {
      const check = JSON.parse(this.#pack!.engine.checkWord(s.id)) as { sim: number };
      return this.#say(t.errTaboo(s.word, Math.round(check.sim * 100)), 'warm'), false;
    }
    if (this.terms.some((x) => x.id === s.id)) return this.#say(t.errDuplicate(s.word), 'error'), false;
    if (this.terms.length >= this.maxTerms) return this.#say(t.errTooMany(this.maxTerms), 'error'), false;
    this.terms.push({ id: s.id, word: s.word, sign: this.pendingSign });
    this.pendingSign = 1;
    this.notice = null;
    return true;
  }

  removeTerm(index: number) {
    this.terms.splice(index, 1);
    this.notice = null;
  }

  toggleSign(index: number) {
    this.terms[index].sign = this.terms[index].sign === 1 ? -1 : 1;
  }

  clear() {
    this.terms = [];
    this.pendingSign = 1;
    this.notice = null;
  }

  reuse(attempt: Attempt) {
    this.terms = attempt.terms.map((t) => ({ ...t }));
    this.pendingSign = 1;
    this.notice = null;
  }

  #evaluate(terms: Term[]): Attempt | null {
    const engine = this.#pack!.engine;
    const t0 = performance.now();
    const raw = engine.evaluate(
      Uint32Array.from(terms, (t) => t.id),
      Int8Array.from(terms, (t) => t.sign),
    );
    const ms = performance.now() - t0;
    const ev = JSON.parse(raw) as Evaluation;
    if (!ev.ok) {
      const t = this.t;
      const messages: Record<string, string> = {
        too_few: t.errTooFew,
        too_many: t.errTooMany(this.maxTerms),
        all_negative: t.errAllNegative,
        null_vector: t.errNull,
      };
      this.#say(messages[ev.error ?? ''] ?? t.errTooFew, 'error');
      return null;
    }
    return {
      terms: terms.map((t) => ({ ...t })),
      top: ev.top,
      closest: ev.closest ?? null,
      pull: terms.map((t) => (JSON.parse(engine.checkWord(t.id)) as { sim: number }).sim),
      rank: ev.target_rank,
      sim: ev.target_sim,
      x: ev.x,
      y: ev.y,
      win: ev.win,
      ms,
    };
  }

  /** Computes the current formula. Returns true when a new try was recorded. */
  submit(): boolean {
    if (!this.#pack || !this.target) return false;
    const same = (a: Attempt) =>
      a.terms.length === this.terms.length &&
      a.terms.every((t) => this.terms.some((u) => u.id === t.id && u.sign === t.sign));
    const attempt = this.#evaluate(this.terms);
    if (!attempt) return false;
    const wonBefore = this.won;
    const bestBefore = this.best?.rank ?? Infinity;
    // re-submitting an identical formula just replays its result
    const dup = this.attempts.findIndex(same);
    if (dup >= 0) this.attempts.splice(dup, 1);
    this.attempts.push(attempt);
    this.notice = null;
    this.pulse++;
    this.#recordStats(wonBefore, bestBefore);
    this.#persist();
    return true;
  }

  reveal() {
    this.revealed = true;
    this.#persist();
  }

  #recordStats(wonBefore: boolean, bestBefore: number) {
    if (this.revealed && !wonBefore) return; // a revealed game no longer counts
    const s = { ...this.stats };
    if (this.mode === 'daily') {
      if (!this.#counted) {
        s.played++;
        this.#counted = true;
      }
      if (this.won && !wonBefore) {
        s.won++;
        s.streak = s.lastWonDay === this.day - 1 ? s.streak + 1 : 1;
        s.bestStreak = Math.max(s.bestStreak, s.streak);
        s.lastWonDay = this.day;
      }
      // medals follow the best rank of the day: upgrade bronze to silver, silver to gold
      const before = medalFor(bestBefore, this.winRank);
      const after = this.medal;
      if (after && after !== before) {
        if (before) s[before]--;
        s[after]++;
      }
    } else if (this.won && !wonBefore) {
      s.freeSolved++;
    }
    this.stats = s;
    write(`stats.${this.lang}`, s);
  }

  /** Streak as it stands today: it is lost once a day has been skipped. */
  get liveStreak(): number {
    return this.stats.lastWonDay >= this.day - 1 ? this.stats.streak : 0;
  }

  // ---------------------------------------------------------------- sharing

  get challengeUrl(): string {
    const url = new URL(location.href);
    url.search = '';
    url.hash = '';
    if (!this.target) return url.href;
    const slug = this.target.word.toLowerCase().replace(/\s+/g, '-');
    return `${url.href}?lang=${this.lang}&w=${encodeURIComponent(slug)}`;
  }

  shareText(): string {
    const best = this.best;
    const t = this.t;
    if (!best || !this.target) return '';
    const url = new URL(location.href);
    url.search = '';
    url.hash = '';
    const medal = { gold: '🥇', silver: '🥈', bronze: '🥉' }[this.medal ?? 'bronze'];
    const formula = best.terms
      .map((term, i) => `${i === 0 && term.sign === 1 ? '' : term.sign === 1 ? '+ ' : '− '}${term.sign === 1 ? '🟦' : '🟥'}`)
      .join(' ');
    const upTo = this.attempts.indexOf(best);
    const ranks = this.attempts.slice(0, upTo + 1).map((a) => `#${a.rank}`);
    const path = ranks.length > 7 ? [...ranks.slice(0, 3), '…', ...ranks.slice(-3)] : ranks;
    const daily = this.mode === 'daily';
    return [
      t.shareTitle(this.lang.toUpperCase(), daily ? this.puzzleNumber : null),
      `${medal} ${t.shareRank(best.rank, best.terms.length, this.target.par)}`,
      `${formula} = 🎯`,
      path.join(' → '),
      daily ? url.href : `${t.shareChallenge(this.target.word)} ${this.challengeUrl}`,
    ].join('\n');
  }
}

export const game = new Game();
