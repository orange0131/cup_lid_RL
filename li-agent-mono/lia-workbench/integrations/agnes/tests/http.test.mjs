import assert from 'node:assert/strict';
import { once } from 'node:events';
import { createServer } from 'node:http';
import test from 'node:test';
import { MonitorSender, eventIdentity } from '../delivery.mjs';
import { mapEvent } from '../mapping.mjs';

test('synthetic loopback HTTP: ambiguous acceptance is retried and acknowledged as duplicates', { timeout: 3000 }, async () => {
  const received = [];
  const stored = new Map();
  const server = createServer(async (request, response) => {
    assert.equal(request.method, 'POST');
    assert.equal(request.url, '/api/monitor/events');
    assert.equal(request.headers.authorization, 'Bearer synthetic-test-token');
    let body = '';
    for await (const chunk of request) body += chunk;
    received.push(body);
    const { events } = JSON.parse(body);
    const accepted = [];
    const duplicates = [];
    for (const event of events) {
      const identity = eventIdentity(event);
      const key = JSON.stringify(identity);
      if (stored.has(key)) {
        assert.deepEqual(stored.get(key), event);
        duplicates.push(identity);
      } else {
        stored.set(key, event);
        accepted.push(identity);
      }
    }
    if (received.length === 1) { request.socket.destroy(); return; }
    response.writeHead(200, { 'content-type': 'application/json' });
    response.end(JSON.stringify({ accepted, duplicates, persisted: false, cursor: stored.size }));
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  try {
    const monitor = new MonitorSender({
      url: `http://127.0.0.1:${server.address().port}/api/monitor/events`,
      credential: async () => 'synthetic-test-token', sleep: async () => {},
    });
    const completed = mapEvent({
      id: 'event-result', seq: 2, ts: null, type: 'tool/result', data: {
        toolUseId: 'tool-1', isError: false,
        content: [{ type: 'text', text: '{"call_id":"lia-call","operation_id":"lia-op"}' }],
      },
    }, { instanceId: 'a', sessionId: 's' });
    const started = mapEvent({
      id: 'event-start', seq: 1, ts: null, type: 'tool/call',
      data: { toolUseId: 'tool-1', name: 'move', args: {} },
    }, { instanceId: 'a', sessionId: 's' });
    const receipt = await monitor.send([completed, started]);
    assert.equal(receipt.accepted.length, 0);
    assert.equal(receipt.duplicates.length, 2);
    assert.equal(receipt.persisted, false);
    assert.equal(new Set(received).size, 1);
    assert.equal(stored.size, 2);
    assert.equal(completed.correlation.call_id, 'lia-call');
    assert.equal(started.correlation.call_id, undefined);
  } finally {
    server.closeAllConnections();
    await new Promise((resolve) => server.close(resolve));
  }
});
