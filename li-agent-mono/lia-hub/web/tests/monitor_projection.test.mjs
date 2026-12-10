import assert from 'node:assert/strict';
import { test } from 'node:test';
import { mergeMonitor, watchMonitor } from '../src/api.ts';

const empty = () => ({ cursor: 0, epoch: 'one', sources: [], calls: [], events: [] });
const event = (cursor, type, sequence, data = {}, source = 'external', correlation = {}) => ({
  cursor, type, source_sequence: sequence, data, source, correlation,
  source_instance_id: 'instance', source_session_id: 'session', received_at: cursor,
});
const apply = (snapshot, events) => mergeMonitor(snapshot, { events, cursor: events.at(-1).cursor, epoch: 'one' });

test('independent source fields accept out-of-order updates without rolling back status', () => {
  let snapshot = apply(empty(), [event(1, 'task.status', 1, { status: 'running' })]);
  snapshot = apply(snapshot, [event(2, 'task.progress', 3, { stage: 'done' })]);
  snapshot = apply(snapshot, [event(3, 'task.status', 2, { status: 'completed' })]);
  snapshot = apply(snapshot, [event(4, 'task.status', 1, { status: 'running' })]);
  assert.equal(snapshot.sources[0].status, 'completed');
  assert.equal(snapshot.sources[0].progress.stage, 'done');
  assert.equal(snapshot.sources[0].source_sequence, 3);
});

test('external operation identity remains a source claim in either arrival order', () => {
  for (const reverse of [false, true]) {
    const local = event(1, 'tool.started', null, {}, 'lia', { call_id: 'C', operation_id: 'O1' });
    const external = event(2, 'tool.result', 1, {}, 'external', { call_id: 'C', operation_id: 'O2' });
    const events = reverse ? [{ ...external, cursor: 1 }, { ...local, cursor: 2 }] : [local, external];
    const snapshot = apply(empty(), events);
    assert.equal(snapshot.calls[0].operation_id, 'O1');
    assert.equal(snapshot.calls[0].events.find(item => item.source === 'external').correlation.operation_id, 'O2');
  }
  assert.equal(apply(empty(), [event(1, 'tool.result', 1, {}, 'external', { call_id: 'C', operation_id: 'O2' })]).calls[0].operation_id, undefined);
});

test('persistent gaps rebuild with bounded retry frequency and cleanup', async () => {
  let subscriptions = 0, snapshots = 0;
  const originalFetch = globalThis.fetch, originalStream = globalThis.EventSource;
  globalThis.fetch = async path => ({ ok: true, json: async () => {
    if (path.includes('snapshot')) { snapshots++; return empty(); }
    return { events: [], cursor: 0, epoch: 'one', gap: true };
  } });
  globalThis.EventSource = class {
    constructor() { subscriptions++; }
    addEventListener(_name, callback) {
      this.timer = setTimeout(() => callback({ data: JSON.stringify({ events: [], cursor: 0, epoch: 'one', gap: true }) }), 0);
    }
    close() { clearTimeout(this.timer); }
  };
  const updates = [];
  const stop = watchMonitor((...args) => updates.push(args));
  try {
    await new Promise(resolve => setTimeout(resolve, 3200));
    stop();
    assert.ok(subscriptions >= 2 && subscriptions <= 3, `subscriptions: ${subscriptions}`);
    assert.ok(snapshots <= 3, `snapshots: ${snapshots}`);
    assert.ok(updates.some(update => update[3].includes('缺口')));
    const before = subscriptions;
    await new Promise(resolve => setTimeout(resolve, 1600));
    assert.equal(subscriptions, before);
  } finally {
    stop(); globalThis.fetch = originalFetch; globalThis.EventSource = originalStream;
  }
});
