import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { validateConfig } from '../config.mjs';

const config = JSON.parse(await readFile(new URL('../config.example.json', import.meta.url)));

test('only explicit session allowlist, source ID and read-only transports are configurable', () => {
  const result = validateConfig(config, '/adapter');
  assert.deepEqual(result.sessions, ['explicitly-selected-agnes-session']);
  assert.equal(result.instanceId, 'lab-agent');
  for (const invalid of [
    { ...config, source: 'lia' },
    { ...config, sessions: [] },
    { ...config, sessions: ['a', 'a'] },
    { ...config, agnes: { ...config.agnes, transport: { kind: 'stdio', cmd: ['agnes'] } } },
    { ...config, monitor: { ...config.monitor, token: 'inline-token' } },
    { ...config, agnes: { ...config.agnes, auth: { kind: 'jwt', token: 'inline-token' } } },
  ]) assert.throws(() => validateConfig(invalid, '/adapter'));
});

test('remote observation requires secure transport and credentials from a file', () => {
  const remote = structuredClone(config);
  remote.agnes = { transport: { kind: 'ws', url: 'wss://example.com/observe' }, auth: { kind: 'jwt', token_file: 'token' } };
  assert.equal(validateConfig(remote, '/adapter').transport.url, 'wss://example.com/observe');
  remote.agnes.transport.url = 'ws://example.com/observe';
  assert.throws(() => validateConfig(remote, '/adapter'));
});
