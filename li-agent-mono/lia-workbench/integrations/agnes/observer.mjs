import { createHash, randomUUID } from 'node:crypto';
import { mkdir, readFile, rename, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { mapEvent } from './mapping.mjs';

export class CheckpointStore {
  constructor(directory, { instanceId, monitorUrl }) {
    Object.assign(this, { directory, instanceId, monitorUrl });
  }

  path(sessionId) {
    const name = createHash('sha256').update(JSON.stringify([this.instanceId, sessionId])).digest('hex');
    return join(this.directory, `${name}.json`);
  }

  async load(sessionId) {
    let value;
    try { value = JSON.parse(await readFile(this.path(sessionId), 'utf8')); }
    catch (error) { if (error.code === 'ENOENT') return null; throw error; }
    const cursor = value.cursor;
    if (value.version !== 1 || value.instanceId !== this.instanceId || value.sessionId !== sessionId
        || value.monitorUrl !== this.monitorUrl || !Number.isSafeInteger(cursor?.fromSeq)
        || cursor.fromSeq < 0 || !Number.isSafeInteger(cursor.generation) || cursor.generation < 1) {
      throw new Error('Invalid or incompatible observation checkpoint');
    }
    return cursor;
  }

  async save(sessionId, cursor) {
    await mkdir(this.directory, { recursive: true, mode: 0o700 });
    const path = this.path(sessionId);
    const temporary = `${path}.${randomUUID()}.tmp`;
    await writeFile(temporary, JSON.stringify({
      version: 1, instanceId: this.instanceId, sessionId, monitorUrl: this.monitorUrl, cursor,
    }), { mode: 0o600, flag: 'wx' });
    await rename(temporary, path);
  }
}

export async function observeSession({ open, sender, checkpoint, instanceId, sessionId, signal,
  batchSize = 64, flushMs = 100, maxReorder = 4096, onReceipt = () => {} }) {
  if (![batchSize, flushMs, maxReorder].every((value) => Number.isSafeInteger(value) && value > 0)) {
    throw new Error('Invalid observation limits');
  }
  signal?.throwIfAborted();
  const cursor = await checkpoint.load(sessionId);
  const source = await open(cursor, signal);
  const iterator = source.events[Symbol.asyncIterator]();
  const received = new Set();
  let fromSeq = cursor?.fromSeq ?? 0;
  let generation = cursor?.generation ?? 1;
  let rows = [];
  let timer;
  let pending;
  let onAbort;
  const aborted = new Promise((resolve) => {
    onAbort = () => resolve({ aborted: true });
    signal?.addEventListener('abort', onAbort, { once: true });
    if (signal?.aborted) onAbort();
  });
  const flush = async () => {
    if (!rows.length) return;
    const events = rows.map((row) => mapEvent(row, { instanceId, sessionId })).filter(Boolean);
    const receipt = events.length ? await sender.send(events, signal) : null;
    for (const row of rows) {
      if (row.seq > fromSeq) received.add(row.seq);
      if (Number.isSafeInteger(row._meta?.generation)) generation = Math.max(generation, row._meta.generation);
    }
    while (received.delete(fromSeq + 1)) fromSeq++;
    if (received.size > maxReorder) throw new Error('Source sequence gap exceeds reorder limit');
    await checkpoint.save(sessionId, { fromSeq, generation });
    if (receipt) onReceipt({ sessionId, ...receipt });
    rows = [];
  };
  try {
    for (;;) {
      pending ??= Promise.resolve(iterator.next()).then((value) => ({ value }), (error) => ({ error }));
      const races = [pending, aborted];
      if (rows.length) races.push(new Promise((resolve) => { timer = setTimeout(() => resolve({ flush: true }), flushMs); }));
      const result = await Promise.race(races);
      clearTimeout(timer);
      if (result.aborted) return;
      if (result.flush) { await flush(); continue; }
      pending = undefined;
      if (result.error) throw result.error;
      if (result.value.done) { await flush(); return; }
      rows.push(result.value.value);
      if (rows.length >= batchSize) await flush();
    }
  } catch (error) {
    if (!signal?.aborted) throw error;
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener('abort', onAbort);
    await source.close();
    await iterator.return?.();
  }
}
