import assert from 'node:assert/strict';
import test from 'node:test';
import { mapEvent } from '../mapping.mjs';

const context = { instanceId: 'agent-a', sessionId: 'agnes-session' };
const row = (type, data, seq = 1) => ({
  id: `event-${seq}`, seq, ts: '2026-10-22T08:30:00Z', type, data,
  _meta: { promptTurnId: 'turn-1', generation: 1 },
});

test('maps only exact envelope fields with separate source and Lia session IDs', () => {
  const event = mapEvent(row('tool/result', {
    toolUseId: 'tool-1', isError: false, content: [],
    structured: { call_id: 'lia-call', session_id: 'control', operation_id: 'op', recording_id: 'rec' },
  }), context);
  assert.deepEqual(Object.keys(event).sort(), [
    'schema_version', 'source', 'source_instance_id', 'source_session_id', 'source_event_id',
    'source_sequence', 'type', 'timestamp', 'correlation', 'data', 'extensions',
  ].sort());
  assert.equal(event.source, 'agnes');
  assert.equal(event.source_session_id, 'agnes-session');
  assert.equal(event.type, 'tool.completed');
  assert.deepEqual(event.correlation, {
    tool_call_id: 'tool-1', call_id: 'lia-call',
    session_id: 'control', operation_id: 'op', recording_id: 'rec',
  });
});

test('maps public task status, plan and final text without thinking or invented percent', () => {
  assert.equal(mapEvent(row('turn/start', { turn: 1 }), context).data.status, 'running');
  assert.equal(mapEvent(row('turn/end', { reason: 'aborted' }), context).data.status, 'cancelled');
  const progress = mapEvent(row('plan.items', { items: [{ id: 'a', text: 'Observe', status: 'doing' }] }), context);
  assert.equal(progress.type, 'task.progress');
  assert.equal(progress.data.items[0].text, 'Observe');
  assert.equal(progress.data.percent, undefined);
  const result = mapEvent(row('assistant/message', {
    stopReason: 'end_turn', content: [{ type: 'thinking', text: 'private' }, { type: 'text', text: 'Done' }],
  }), context);
  assert.equal(result.type, 'task.result');
  assert.equal(result.data.text, 'Done');
  assert.ok(!JSON.stringify(result).includes('private'));
  assert.equal(mapEvent(row('assistant/output', { thinking: 'private' }), context), null);
});

test('late association and out-of-order delivery never change an earlier identity', () => {
  const started = row('tool/call', { name: 'move', toolUseId: 'tool-1', args: {} }, 3);
  const before = mapEvent(started, context);
  const completed = mapEvent(row('tool/result', {
    toolUseId: 'tool-1', isError: false,
    content: [{ type: 'text', text: JSON.stringify({ call_id: 'lia-call', operation_id: 'op' }) }],
  }, 4), context);
  assert.equal(completed.correlation.call_id, 'lia-call');
  assert.deepEqual(mapEvent(started, context), before);
  assert.equal(before.correlation.call_id, undefined);
  assert.equal(completed.correlation.tool_call_id, before.correlation.tool_call_id);
  assert.equal(before.source_sequence, 3);
});

test('does not infer Lia identity from tool names, arguments, partial JSON, or conflicting claims', () => {
  const started = mapEvent(row('tool/call', {
    name: 'lia_move', toolUseId: 'call-1', args: { session_id: 'fake', call_id: 'fake' },
  }), context);
  assert.equal(started.correlation.session_id, undefined);
  const result = mapEvent(row('tool/result', {
    toolUseId: 'call-1', isError: true,
    content: [{ type: 'text', text: 'result: {"call_id":"fake"}' }],
  }), context);
  assert.equal(result.type, 'tool.failed');
  assert.equal(result.correlation.call_id, undefined);
  const conflict = mapEvent(row('tool/result', {
    toolUseId: 'call-1', isError: false, structured: { call_id: 'a' },
    content: [{ type: 'text', text: '{"call_id":"b"}' }],
  }), context);
  assert.equal(conflict.correlation.call_id, undefined);
  assert.equal(conflict.extensions.agnes.correlation_conflict, true);
});

test('redacts sensitive structured fields and does not promote unknown source events', () => {
  const event = mapEvent(row('tool/call', {
    name: 'ordinary', toolUseId: 'tool-1', args: { password: 'secret', nested: { access_token: 'secret' }, value: 4 },
  }), context);
  assert.ok(!JSON.stringify(event).includes('secret'));
  const unknown = mapEvent(row('x/agnes/future', { status: 'completed', private: 'secret' }), context);
  assert.equal(unknown.type, 'source.event');
  assert.deepEqual(unknown.data, {});
  assert.equal(unknown.extensions.agnes.type, 'x/agnes/future');
  assert.ok(!JSON.stringify(unknown).includes('secret'));
});

test('generation changes do not mutate immutable normalized ledger rows', () => {
  const event = row('turn/start', { turn: 1 });
  const first = mapEvent(event, context);
  event._meta.generation = 2;
  assert.deepEqual(mapEvent(event, context), first);
});

test('connection-local turn metadata changes cannot cause content conflicts on replay', () => {
  const event = row('tool/call', { name: 'move', toolUseId: 't', args: {} });
  const first = mapEvent(event, context);
  event._meta.promptTurnId = '0';
  assert.deepEqual(mapEvent(event, context), first);
  const start = mapEvent(row('turn/start', { turn: 2 }, 5), context);
  assert.equal(start.correlation.turn_id, '5');
});

test('sensitive fields in JSON text tool results are filtered like structured results', () => {
  const event = mapEvent(row('tool/result', {
    toolUseId: 't', isError: false,
    content: [{ type: 'text', text: '{"call_id":"call","password":"do-not-export"}' }],
  }), context);
  assert.equal(event.correlation.call_id, 'call');
  assert.ok(!JSON.stringify(event).includes('do-not-export'));
});
