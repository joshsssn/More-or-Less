// Downloads a language pack once, keeps it in IndexedDB, and hands it to the Rust engine.

import init, { Engine } from '../wasm/engine.js';

export type Lang = 'fr' | 'en';

export interface PackInfo {
  build: string;
  n: number;
  dim: number;
  targets: number;
  bytes: number;
}
export type Manifest = Partial<Record<Lang, PackInfo>>;

export interface TargetDef {
  id: number;
  par: number;
  density: number;
  /** One known solution: [word id, sign] pairs. */
  sol: [number, number][];
}

export interface Pack {
  lang: Lang;
  info: PackInfo;
  engine: Engine;
  targets: Map<number, TargetDef>;
}

interface Cached {
  build: string;
  vectors: ArrayBuffer;
  vocab: string;
}

const DB_NAME = 'more-or-less';
const STORE = 'packs';
const BASE = import.meta.env.BASE_URL;

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => req.result.createObjectStore(STORE);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function cacheGet(lang: Lang): Promise<Cached | undefined> {
  try {
    const db = await openDb();
    return await new Promise((resolve, reject) => {
      const req = db.transaction(STORE).objectStore(STORE).get(lang);
      req.onsuccess = () => resolve(req.result as Cached | undefined);
      req.onerror = () => reject(req.error);
    });
  } catch {
    return undefined; // private browsing, quota… the game still works, it just re-downloads
  }
}

async function cachePut(lang: Lang, value: Cached): Promise<void> {
  try {
    const db = await openDb();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE, 'readwrite');
      tx.objectStore(STORE).put(value, lang);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  } catch {
    /* not fatal */
  }
}

/** Fetches a file while reporting how many bytes have arrived. */
async function download(url: string, onBytes: (n: number) => void): Promise<Uint8Array> {
  const res = await fetch(url);
  if (!res.ok || !res.body) throw new Error(`${url}: HTTP ${res.status}`);
  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    total += value.length;
    onBytes(value.length);
  }
  const out = new Uint8Array(total);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.length;
  }
  return out;
}

/** GitHub Pages serves .gz files as-is; some dev servers decompress them on the fly. Handle both. */
async function gunzip(bytes: Uint8Array): Promise<ArrayBuffer> {
  if (bytes[0] !== 0x1f || bytes[1] !== 0x8b) return bytes.buffer as ArrayBuffer;
  const stream = new Blob([bytes as BlobPart]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Response(stream).arrayBuffer();
}

let manifestPromise: Promise<Manifest> | undefined;
export function loadManifest(): Promise<Manifest> {
  manifestPromise ??= fetch(`${BASE}data/manifest.json`, { cache: 'no-cache' }).then((r) => {
    if (!r.ok) throw new Error(`manifest: HTTP ${r.status}`);
    return r.json() as Promise<Manifest>;
  });
  return manifestPromise;
}

let wasmReady: Promise<unknown> | undefined;

/**
 * Loads a pack and builds the engine. `onProgress` receives a 0..1 fraction, or stays silent
 * when the pack comes straight from the local cache.
 */
export async function loadPack(lang: Lang, onProgress: (fraction: number) => void): Promise<Pack> {
  wasmReady ??= init();
  const manifest = await loadManifest();
  const info = manifest[lang];
  if (!info) throw new Error(`no pack for "${lang}"`);

  let cached = await cacheGet(lang);
  if (!cached || cached.build !== info.build) {
    let got = 0;
    const tick = (n: number) => {
      got += n;
      onProgress(Math.min(got / info.bytes, 1));
    };
    onProgress(0);
    const q = `?v=${info.build}`;
    const [vec, voc] = await Promise.all([
      download(`${BASE}data/${lang}/vectors.bin.gz${q}`, tick),
      download(`${BASE}data/${lang}/vocab.json.gz${q}`, tick),
    ]);
    const [vectors, vocabBuf] = await Promise.all([gunzip(vec), gunzip(voc)]);
    cached = { build: info.build, vectors, vocab: new TextDecoder().decode(vocabBuf) };
    void cachePut(lang, cached);
  }

  await wasmReady;
  const engine = new Engine(new Uint8Array(cached.vectors), info.dim, cached.vocab);
  const parsed = JSON.parse(cached.vocab) as { targets: TargetDef[] };
  return { lang, info, engine, targets: new Map(parsed.targets.map((t) => [t.id, t])) };
}
