import assert from 'node:assert/strict';
import test from 'node:test';
import { loadSdk, openSdkSession } from '../sdk.mjs';

const sdk = await loadSdk(process.env.LIA_AGNES_UPSTREAM ?? '.lia/agnes-upstream');

function notification(seq) {
  return {
    jsonrpc: '2.0', method: '_agnes/v1/session.event',
    params: {
      sessionId: 'selected',
      event: {
        id: `01J6ZM2Q3R4S5T6V7W8X9Y0ZA${seq}`, seq, ts: '2026-10-22T00:00:00Z',
        type: 'turn/start', data: { turn: seq, trigger: 'prompt' },
        actor: { id: 'test', org: 'local', role: 'owner', deptPath: [], attrs: {} },
        origin: 'principal', trust: 'trusted',
      },
      _meta: { 'ai.agnes.harness': {
        promptTurnId: String(seq), eventSequence: seq, generation: 1, lane: 'main', phase: 'event',
      } },
    },
  };
}

function fakeTransport({ gapOnReconnect = false } = {}) {
  const connections = [];
  const calls = [];
  return {
    connections, calls,
    factory: async (handlers) => {
      const connection = { handlers };
      connections.push(connection);
      return {
        kind: 'unix',
        async send(message) {
          calls.push(message);
          let result;
          if (message.method === 'initialize') {
            result = { protocolVersion: 1, agentCapabilities: {}, _meta: { agnes: { agnesVersion: 'synthetic-test' } } };
          } else if (message.method === '_agnes/v1/session.attach') {
            assert.equal(message.params.sessionId, 'selected');
            if (gapOnReconnect && connections.length > 1) {
              handlers.onMessage({ jsonrpc: '2.0', id: message.id, error: {
                code: -32005, message: 'CURSOR_OUT_OF_RANGE', data: { code: 'CURSOR_OUT_OF_RANGE', earliestSeq: 3 },
              } });
              return;
            }
            result = { generation: 1, lastSeq: connections.length, resolvedProfileHash: null };
            if (message.params.filter.types === undefined) {
              handlers.onMessage(notification(connections.length));
            } else assert.deepEqual(message.params.filter.types, []);
          } else {
            throw new Error(`Unexpected SDK method: ${message.method}`);
          }
          handlers.onMessage({ jsonrpc: '2.0', id: message.id, result });
        },
        async close() { handlers.onClose({ reason: 'closed' }); },
      };
    },
  };
}

test('official SDK synthetic transport: no initial replay loss, exclusive reconnect, only reads', { timeout: 3000 }, async () => {
  const fake = fakeTransport();
  const status = [];
  const source = await openSdkSession(sdk, {
    sessionId: 'selected', transport: { kind: 'unix', path: '/not-connected' },
    onStatus: (value) => status.push(value.status),
    clientOptions: { transportFactories: { unix: () => fake.factory }, reconnect: { baseMs: 1, maxMs: 1, jitter: 0 } },
  });
  const events = source.events[Symbol.asyncIterator]();
  try {
    assert.equal((await events.next()).value.seq, 1);
    const next = events.next();
    fake.connections[0].handlers.onClose({ reason: 'eof' });
    assert.equal((await next).value.seq, 2);
    const attaches = fake.calls.filter((call) => call.method === '_agnes/v1/session.attach');
    assert.deepEqual(attaches.at(-1).params.cursor, { fromSeq: 1, generation: 1 });
    assert.ok(status.includes('reconnecting'));
    assert.deepEqual([...new Set(fake.calls.map((call) => call.method))], ['initialize', '_agnes/v1/session.attach']);
  } finally { await source.close(); await events.return(); }
});

test('official SDK synthetic transport: supplied cursor is exclusive and abort closes client', { timeout: 3000 }, async () => {
  const fake = fakeTransport();
  const abort = new AbortController();
  const source = await openSdkSession(sdk, {
    sessionId: 'selected', transport: { kind: 'unix', path: '/not-connected' },
    clientOptions: { transportFactories: { unix: () => fake.factory } },
  }, { fromSeq: 0, generation: 1 }, abort.signal);
  const events = source.events[Symbol.asyncIterator]();
  try {
    assert.equal((await events.next()).value.seq, 1);
    assert.deepEqual(fake.calls.find((call) => call.method === '_agnes/v1/session.attach').params.cursor,
      { fromSeq: 0, generation: 1 });
    const pending = events.next();
    abort.abort();
    assert.equal((await pending).done, true);
  } finally { await source.close(); await events.return(); }
});

test('official SDK synthetic transport: invalid source rows fail visibly', { timeout: 3000 }, async () => {
  const fake = fakeTransport();
  const source = await openSdkSession(sdk, {
    sessionId: 'selected', transport: { kind: 'unix', path: '/not-connected' },
    clientOptions: { transportFactories: { unix: () => fake.factory } },
  });
  const events = source.events[Symbol.asyncIterator]();
  try {
    await events.next();
    const invalid = notification(2);
    invalid.params.event.data = {};
    const pending = events.next();
    fake.connections[0].handlers.onMessage(invalid);
    await assert.rejects(pending, /invalid-event/);
  } finally { await source.close(); await events.return(); }
});

test('official SDK synthetic transport: a cursor gap fails instead of silently skipping history', { timeout: 3000 }, async () => {
  const fake = fakeTransport({ gapOnReconnect: true });
  const source = await openSdkSession(sdk, {
    sessionId: 'selected', transport: { kind: 'unix', path: '/not-connected' },
    clientOptions: { transportFactories: { unix: () => fake.factory }, reconnect: { baseMs: 1, maxMs: 1, jitter: 0 } },
  });
  const events = source.events[Symbol.asyncIterator]();
  try {
    await events.next();
    const pending = events.next();
    fake.connections[0].handlers.onClose({ reason: 'eof' });
    await assert.rejects(pending, /SOURCE_GAP/);
  } finally { await source.close(); await events.return(); }
});
