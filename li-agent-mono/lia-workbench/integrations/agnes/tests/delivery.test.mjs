import assert from 'node:assert/strict';
import { mkdtemp, writeFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { MonitorSender, eventIdentity, readCredential } from '../delivery.mjs';

const event = (id) => ({ source: 'agnes', source_instance_id: 'a', source_session_id: 's', source_event_id: id });
const receipt = (events, duplicates = false) => ({
  accepted: duplicates ? [] : events.map(eventIdentity),
  duplicates: duplicates ? events.map(eventIdentity) : [], persisted: false, cursor: 12,
});
const response = (status, body = {}) => new Response(JSON.stringify(body), { status });
const sender = (fetch, options = {}) => new MonitorSender({
  url: 'http://127.0.0.1:8080/api/monitor/events', credential: async () => 'test-token',
  fetch, sleep: async () => {}, ...options,
});

test('503 and lost response retransmit identical batches and accept duplicate identities', async () => {
  const bodies = [];
  const events = [event('one'), event('two')];
  const monitor = sender(async (url, request) => {
    assert.equal(request.headers.authorization, 'Bearer test-token');
    assert.equal(request.redirect, 'error');
    bodies.push(request.body);
    if (bodies.length === 1) return response(503);
    if (bodies.length === 2) throw new TypeError('connection lost after acceptance');
    return response(200, receipt(events, true));
  });
  assert.equal((await monitor.send(events)).cursor, 12);
  assert.equal(bodies.length, 3);
  assert.equal(new Set(bodies).size, 1);
});

test('409 fails without retries or overwrite', async () => {
  let calls = 0;
  await assert.rejects(sender(async () => { calls++; return response(409); }).send([event('one')]),
    (error) => error.code === 'CONFLICT');
  assert.equal(calls, 1);
});

test('413 splits a batch but reports a single oversized event', async () => {
  const sizes = [];
  const monitor = sender(async (_, request) => {
    const events = JSON.parse(request.body).events;
    sizes.push(events.length);
    return events.length > 1 ? response(413) : response(200, receipt(events));
  });
  await monitor.send([event('one'), event('two')]);
  assert.deepEqual(sizes, [2, 1, 1]);
  await assert.rejects(sender(async () => response(413)).send([event('one')]),
    (error) => error.code === 'TOO_LARGE');
});

test('missing, extra, duplicated and invalid receipt identities are not acknowledgements', async () => {
  const events = [event('one')];
  for (const body of [
    { ...receipt(events), accepted: [] },
    { ...receipt(events), duplicates: events.map(eventIdentity) },
    receipt([event('other')]),
    { ...receipt(events), cursor: -1 },
    { ...receipt(events), persisted: 'yes' },
  ]) {
    await assert.rejects(sender(async () => response(200, body)).send(events),
      (error) => error.code === 'INVALID_RECEIPT');
  }
});

test('batch limits split before transport; authorization failures are terminal', async () => {
  const sizes = [];
  const monitor = sender(async (_, request) => {
    const events = JSON.parse(request.body).events;
    sizes.push(events.length);
    return response(200, receipt(events));
  }, { maxEvents: 2 });
  await monitor.send([event('one'), event('two'), event('three')]);
  assert.deepEqual(sizes, [2, 1]);
  await assert.rejects(sender(async () => response(401)).send([event('one')]),
    (error) => error.code === 'HTTP_401');
});

test('reads bearer credential from file and rejects unsafe transport targets', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lia-agnes-'));
  try {
    const path = join(directory, 'token');
    await writeFile(path, 'file-token\n', { mode: 0o600 });
    assert.equal(await readCredential(path), 'file-token');
    await writeFile(path, 'one\ntwo');
    await assert.rejects(readCredential(path));
  } finally { await rm(directory, { recursive: true }); }
  for (const url of ['http://example.com/api/monitor/events', 'https://u:p@host/api/monitor/events', 'https://host/mcp']) {
    assert.throws(() => sender(async () => {}, { url }));
  }
});

test('deduplicates identical identities within a batch and rejects changed content', async () => {
  let bodies = [];
  const monitor = sender(async (_, request) => {
    const events = JSON.parse(request.body).events;
    bodies.push(events);
    return response(200, receipt(events));
  });
  await monitor.send([event('one'), event('one')]);
  assert.equal(bodies[0].length, 1);
  bodies = [];
  await assert.rejects(monitor.send([event('one'), { ...event('one'), data: { changed: true } }]),
    (error) => error.code === 'CONFLICT');
  assert.equal(bodies.length, 0);
});
