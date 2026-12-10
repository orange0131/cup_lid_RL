import assert from 'node:assert/strict';
import test from 'node:test';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { CheckpointStore, observeSession } from '../observer.mjs';

const row = (seq, type = 'turn/start') => ({
  id: `event-${seq}`, seq, type, ts: null, data: { turn: 1 }, _meta: { generation: 1 },
});
const state = () => ({
  value: null,
  async load() { return this.value; },
  async save(_, value) { this.value = structuredClone(value); },
});
const source = (rows) => ({ events: (async function* () { yield* rows; })(), close: async () => {} });
const options = (extra = {}) => ({
  instanceId: 'a', sessionId: 's', checkpoint: state(), batchSize: 1,
  open: async () => source([row(1)]), sender: { send: async () => ({ persisted: false, cursor: 4 }) },
  ...extra,
});

test('checkpoints only acknowledged contiguous events despite duplicates and disorder', async () => {
  const checkpoint = state();
  const positions = [];
  const save = checkpoint.save.bind(checkpoint);
  checkpoint.save = async (_, value) => { positions.push(value.fromSeq); await save(_, value); };
  await observeSession(options({ checkpoint, open: async () => source([row(1), row(3), row(1), row(2)]) }));
  assert.deepEqual(positions, [1, 1, 1, 3]);
});

test('failed delivery never advances cursor and restart replays with exclusive saved cursor', async () => {
  const checkpoint = state();
  await assert.rejects(observeSession(options({
    checkpoint, open: async () => source([row(1), row(2)]),
    sender: { send: async (events) => { if (events[0].source_sequence === 2) throw new Error('503'); } },
  })), /503/);
  assert.equal(checkpoint.value.fromSeq, 1);
  let cursor;
  await observeSession(options({ checkpoint, open: async (position) => { cursor = position; return source([row(2)]); } }));
  assert.deepEqual(cursor, { fromSeq: 1, generation: 1 });
  assert.equal(checkpoint.value.fromSeq, 2);
});

test('ignored private rows advance the source cursor without publishing their contents', async () => {
  const checkpoint = state();
  const events = [];
  await observeSession(options({ checkpoint,
    open: async () => source([row(1, 'assistant/output'), row(2)]),
    sender: { send: async (batch) => { events.push(...batch); } },
  }));
  assert.equal(events.length, 1);
  assert.equal(checkpoint.value.fromSeq, 2);
});

test('flushes a partial batch while source is idle and cancellation closes observation only', async () => {
  const abort = new AbortController();
  let closed = false;
  let count = 0;
  const checkpoint = state();
  await observeSession(options({ checkpoint, signal: abort.signal, batchSize: 8, flushMs: 2,
    open: async () => ({
      events: { [Symbol.asyncIterator]: () => ({
        next: () => ++count === 1 ? Promise.resolve({ value: row(1), done: false }) : new Promise(() => {}),
        return: async () => ({ done: true }),
      }) },
      close: async () => { closed = true; },
    }),
    sender: { send: async () => { setTimeout(() => abort.abort(), 10); return { persisted: false, cursor: 1 }; } },
  }));
  assert.equal(checkpoint.value.fromSeq, 1);
  assert.equal(closed, true);
});

test('checkpoint files bind source instance, source session and monitor destination', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lia-agnes-checkpoint-'));
  try {
    const store = new CheckpointStore(directory, { instanceId: 'a', monitorUrl: 'http://localhost/api/monitor/events' });
    assert.equal(await store.load('s'), null);
    await store.save('s', { fromSeq: 7, generation: 2 });
    assert.deepEqual(await store.load('s'), { fromSeq: 7, generation: 2 });
    assert.equal(await store.load('different-session'), null);
    const differentInstance = new CheckpointStore(directory, { instanceId: 'b', monitorUrl: store.monitorUrl });
    assert.equal(await differentInstance.load('s'), null);
    const differentMonitor = new CheckpointStore(directory, { instanceId: 'a', monitorUrl: 'https://new.example/api/monitor/events' });
    await assert.rejects(differentMonitor.load('s'), /incompatible/);
  } finally { await rm(directory, { recursive: true }); }
});
