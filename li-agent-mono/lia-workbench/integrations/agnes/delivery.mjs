import { readFile } from 'node:fs/promises';
import { setTimeout } from 'node:timers/promises';

export class DeliveryError extends Error {
  constructor(code) {
    super(`Monitor delivery failed: ${code}`);
    this.code = code;
  }
}

export function eventIdentity(event) {
  return Object.fromEntries(['source', 'source_instance_id', 'source_session_id', 'source_event_id']
    .map((key) => [key, event[key]]));
}

function canonical(value) {
  if (Array.isArray(value)) return value.map(canonical);
  if (!value || typeof value !== 'object') return value;
  return Object.fromEntries(Object.keys(value).sort().map((key) => [key, canonical(value[key])]));
}

export async function readCredential(path) {
  const token = (await readFile(path, 'utf8')).trim();
  if (!token || /\s/.test(token)) throw new Error('Credential file must contain one nonempty token');
  return token;
}

export function validateUrl(value, path) {
  const url = new URL(value);
  const loopback = ['127.0.0.1', 'localhost', '[::1]'].includes(url.hostname);
  if (url.username || url.password || url.hash || url.search
      || (url.protocol !== 'https:' && !(url.protocol === 'http:' && loopback))
      || url.pathname !== path) throw new Error('Invalid monitor URL');
  return url.href;
}

function validateReceipt(body, events) {
  const expected = new Set(events.map((event) => JSON.stringify(eventIdentity(event))));
  if (!body || !Array.isArray(body.accepted) || !Array.isArray(body.duplicates)
      || typeof body.persisted !== 'boolean' || !Number.isSafeInteger(body.cursor) || body.cursor < 0) {
    throw new DeliveryError('INVALID_RECEIPT');
  }
  const seen = new Set();
  for (const identity of [...body.accepted, ...body.duplicates]) {
    if (!identity || typeof identity !== 'object') throw new DeliveryError('INVALID_RECEIPT');
    const key = JSON.stringify(eventIdentity(identity));
    if (!expected.has(key) || seen.has(key)) throw new DeliveryError('INVALID_RECEIPT');
    seen.add(key);
  }
  if (seen.size !== expected.size) throw new DeliveryError('INVALID_RECEIPT');
  return body;
}

export class MonitorSender {
  constructor({ url, credential, fetch = globalThis.fetch,
    sleep = (ms, signal) => setTimeout(ms, undefined, { signal }),
    maxEvents = 64, maxBytes = 262144, maxAttempts = 8, timeoutMs = 10000 }) {
    this.url = validateUrl(url, '/api/monitor/events');
    for (const value of [maxEvents, maxBytes, maxAttempts, timeoutMs]) {
      if (!Number.isSafeInteger(value) || value < 1) throw new Error('Invalid delivery limit');
    }
    Object.assign(this, { credential, fetch, sleep, maxEvents, maxBytes, maxAttempts, timeoutMs });
  }

  async send(events, signal) {
    if (!events.length) return null;
    if (events.some((event) => event.source !== 'agnes')) throw new DeliveryError('INVALID_SOURCE');
    const unique = new Map();
    for (const event of events) {
      const identity = JSON.stringify(eventIdentity(event));
      const content = JSON.stringify(canonical(event));
      if (unique.has(identity) && unique.get(identity).content !== content) throw new DeliveryError('CONFLICT');
      unique.set(identity, { content, event });
    }
    events = [...unique.values()].map(({ event }) => event);
    const body = JSON.stringify({ events });
    if (events.length > this.maxEvents || Buffer.byteLength(body) > this.maxBytes) {
      return this.split(events, signal);
    }
    for (let attempt = 0; attempt < this.maxAttempts; attempt++) {
      signal?.throwIfAborted();
      const token = await this.credential();
      let response;
      try {
        response = await this.fetch(this.url, {
          method: 'POST', redirect: 'error',
          headers: { 'content-type': 'application/json', authorization: `Bearer ${token}` },
          body, signal: AbortSignal.any([AbortSignal.timeout(this.timeoutMs), ...(signal ? [signal] : [])]),
        });
      } catch (error) {
        signal?.throwIfAborted();
        if (!(error instanceof TypeError) && error.name !== 'TimeoutError') throw error;
      }
      if (response?.status === 409) {
        await response.body?.cancel();
        throw new DeliveryError('CONFLICT');
      }
      if (response?.status === 413) {
        await response.body?.cancel();
        return this.split(events, signal);
      }
      if (response?.ok) {
        let receipt;
        try { receipt = await response.json(); }
        catch { throw new DeliveryError('INVALID_RECEIPT'); }
        return validateReceipt(receipt, events);
      }
      if (response && response.status !== 503) {
        await response.body?.cancel();
        throw new DeliveryError(`HTTP_${response.status}`);
      }
      await response?.body?.cancel();
      if (attempt + 1 < this.maxAttempts) await this.sleep(Math.min(250 * 2 ** attempt, 5000), signal);
    }
    throw new DeliveryError('RETRIES_EXHAUSTED');
  }

  async split(events, signal) {
    if (events.length === 1) throw new DeliveryError('TOO_LARGE');
    const cut = Math.min(this.maxEvents, Math.ceil(events.length / 2));
    await this.send(events.slice(0, cut), signal);
    return this.send(events.slice(cut), signal);
  }
}
