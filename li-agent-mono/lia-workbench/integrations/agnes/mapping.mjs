const identityFields = ['call_id', 'session_id', 'operation_id', 'recording_id'];
const sensitive = /^(authorization|cookie|password|secret|token|api[_-]?key|access[_-]?token|refresh[_-]?token|credential)s?$/i;
const object = (value) => value !== null && typeof value === 'object' && !Array.isArray(value);
const identifier = (value) => typeof value === 'string' && value.length > 0 && value.length <= 512;

export function redact(value, depth = 0) {
  if (depth > 32) return '[depth limit]';
  if (typeof value === 'string') return value.replace(/\bBearer\s+[^\s"']+/gi, 'Bearer [redacted]');
  if (Array.isArray(value)) return value.map((item) => redact(item, depth + 1));
  if (!object(value)) return value;
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [
    key, sensitive.test(key) ? '[redacted]' : redact(item, depth + 1),
  ]));
}

function publicText(content, json = false) {
  return (Array.isArray(content) ? content : [])
    .filter((block) => block.type === 'text' && typeof block.text === 'string')
    .map((block) => {
      if (json) {
        try { return JSON.stringify(redact(JSON.parse(block.text))); } catch {}
      }
      return block.text;
    }).join('\n');
}

function liaCorrelation(data) {
  const candidates = [];
  if (object(data.structured)) candidates.push(data.structured);
  for (const block of data.content ?? []) {
    if (block.type !== 'text' || typeof block.text !== 'string') continue;
    try {
      const parsed = JSON.parse(block.text);
      if (object(parsed)) candidates.push(parsed);
    } catch {}
  }
  const correlation = {};
  for (const value of candidates) {
    if (!identifier(value.call_id)) continue;
    for (const key of identityFields) {
      if (!identifier(value[key])) continue;
      if (correlation[key] !== undefined && correlation[key] !== value[key]) {
        return { correlation: {}, conflict: true };
      }
      correlation[key] = value[key];
    }
  }
  return { correlation, conflict: false };
}

export function mapEvent(row, { instanceId, sessionId }) {
  if (!identifier(instanceId) || !identifier(sessionId) || !identifier(row.id)
      || !Number.isSafeInteger(row.seq) || row.seq < 1 || typeof row.type !== 'string') {
    throw new Error('Invalid Agnes event identity');
  }
  const input = row.data ?? {};
  const correlation = {};
  const extensions = { agnes: { type: row.type } };
  let type;
  let data;
  switch (row.type) {
    case 'session/start':
      type = 'task.status';
      data = { status: 'started' };
      break;
    case 'turn/start':
      type = 'task.status';
      correlation.turn_id = String(row.seq);
      data = { status: 'running' };
      break;
    case 'turn/end': {
      type = 'task.status';
      const statuses = {
        completed: 'completed', aborted: 'cancelled', error: 'failed',
        parked: 'waiting', blocked: 'blocked', budget: 'blocked',
        max_steps: 'blocked', interrupted: 'interrupted',
      };
      data = { status: statuses[input.reason] ?? 'unknown' };
      extensions.agnes.reason = input.reason ?? null;
      if (input.error) data.error = input.error;
      break;
    }
    case 'plan.items':
      type = 'task.progress';
      data = { items: input.items?.map(({ id, text, status }) => ({ id, text, status })) ?? [] };
      break;
    case 'approval/asked':
      type = 'task.status';
      data = { status: 'waiting_approval' };
      break;
    case 'tool/call':
      type = 'tool.started';
      correlation.tool_call_id = input.toolUseId;
      data = { name: input.name, arguments: input.args };
      break;
    case 'tool/result': {
      type = input.isError ? 'tool.failed' : 'tool.completed';
      correlation.tool_call_id = input.toolUseId;
      const association = liaCorrelation(input);
      Object.assign(correlation, association.correlation);
      if (association.conflict) extensions.agnes.correlation_conflict = true;
      data = { text: publicText(input.content, true), is_error: input.isError };
      if (input.structured !== undefined) data.result = input.structured;
      if (input.code !== undefined) data.code = input.code;
      break;
    }
    case 'assistant/message': {
      const text = publicText(input.content);
      if (!text) return null;
      type = input.stopReason === 'end_turn' ? 'task.result' : 'task.progress';
      data = { text };
      break;
    }
    case 'assistant/output':
    case 'request/header':
    case 'request/sent':
    case 'user/message':
      return null;
    default:
      type = 'source.event';
      data = {};
  }
  return {
    schema_version: 1,
    source: 'agnes',
    source_instance_id: instanceId,
    source_session_id: sessionId,
    source_event_id: row.id,
    source_sequence: row.seq,
    type,
    timestamp: row.ts ?? null,
    correlation,
    data: redact(data),
    extensions,
  };
}
