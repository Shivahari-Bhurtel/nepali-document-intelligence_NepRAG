import type { ChatThread } from "../types";

const DB_NAME = "neprag_pdf_cache";
const DB_VERSION = 1;
const STORE_NAME = "pdfs";

const THREADS_KEY = "neprag_chat_threads_v1";

function openPdfDatabase(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === "undefined") {
      reject(new Error("IndexedDB is unavailable in this browser."));
      return;
    }
    const request = indexedDB.open(DB_NAME, DB_VERSION);
    request.onupgradeneeded = () => {
      const db = request.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        db.createObjectStore(STORE_NAME);
      }
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error ?? new Error("Could not open PDF cache."));
  });
}

export async function savePdfToCache(keys: string[], file: Blob): Promise<void> {
  const uniqueKeys = [...new Set(keys.filter(Boolean))];
  if (uniqueKeys.length === 0) return;
  try {
    const db = await openPdfDatabase();
    const buffer = await file.arrayBuffer();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, "readwrite");
      const store = tx.objectStore(STORE_NAME);
      for (const key of uniqueKeys) {
        store.put({ buffer, type: file.type || "application/pdf", savedAt: Date.now() }, key);
      }
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error("Failed to cache PDF."));
    });
    db.close();
  } catch {
    // Non-fatal: in-memory object URLs still work during the active session.
  }
}

export async function getPdfFromCache(keys: string[]): Promise<Blob | null> {
  const uniqueKeys = [...new Set(keys.filter(Boolean))];
  if (uniqueKeys.length === 0) return null;
  try {
    const db = await openPdfDatabase();
    const record = await new Promise<{ buffer: ArrayBuffer; type: string } | null>((resolve) => {
      const tx = db.transaction(STORE_NAME, "readonly");
      const store = tx.objectStore(STORE_NAME);
      let index = 0;
      const tryNext = () => {
        if (index >= uniqueKeys.length) {
          resolve(null);
          return;
        }
        const req = store.get(uniqueKeys[index++]);
        req.onsuccess = () => {
          const val = req.result as { buffer?: ArrayBuffer; type?: string } | undefined;
          if (val && val.buffer) {
            resolve({ buffer: val.buffer, type: val.type || "application/pdf" });
          } else {
            tryNext();
          }
        };
        req.onerror = () => tryNext();
      };
      tryNext();
    });
    db.close();
    if (!record) return null;
    return new Blob([record.buffer], { type: record.type });
  } catch {
    return null;
  }
}

export async function deletePdfFromCache(keys: string[]): Promise<void> {
  const uniqueKeys = [...new Set(keys.filter(Boolean))];
  if (uniqueKeys.length === 0) return;
  try {
    const db = await openPdfDatabase();
    await new Promise<void>((resolve) => {
      const tx = db.transaction(STORE_NAME, "readwrite");
      const store = tx.objectStore(STORE_NAME);
      for (const key of uniqueKeys) {
        store.delete(key);
      }
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    });
    db.close();
  } catch {
    // Ignore cache cleanup errors.
  }
}

export async function clearAllCachedPdfs(): Promise<void> {
  try {
    const db = await openPdfDatabase();
    await new Promise<void>((resolve) => {
      const tx = db.transaction(STORE_NAME, "readwrite");
      tx.objectStore(STORE_NAME).clear();
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    });
    db.close();
  } catch {
    // Ignore cache cleanup errors.
  }
}

function readJson<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key);
    if (!raw) return fallback;
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}

function writeJson<T>(key: string, value: T): void {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    // Ignore storage quota errors cleanly.
  }
}

export function loadChatThreads(): ChatThread[] {
  return readJson<ChatThread[]>(THREADS_KEY, []);
}

export function saveChatThreads(threads: ChatThread[]): void {
  writeJson(THREADS_KEY, threads);
}
