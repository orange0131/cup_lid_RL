import { readFile } from 'node:fs/promises';
import { dirname, isAbsolute, resolve } from 'node:path';
import { readCredential, validateUrl } from './delivery.mjs';

function text(value, name) {
  if (typeof value !== 'string' || !value.trim() || value.length > 4096) throw new Error(`Invalid ${name}`);
  return value;
}

function keys(value, allowed, name) {
  if (!value || typeof value !== 'object' || Array.isArray(value)
      || Object.keys(value).some((key) => !allowed.includes(key))) throw new Error(`Invalid ${name} fields`);
}

export function validateConfig(input, baseDirectory) {
  keys(input, ['source_instance_id', 'sessions', 'upstream_directory', 'checkpoint_directory', 'agnes', 'monitor'], 'config');
  const instanceId = text(input.source_instance_id, 'source_instance_id');
  if (instanceId.length > 512 || !Array.isArray(input.sessions) || input.sessions.length < 1
      || input.sessions.length > 100 || new Set(input.sessions).size !== input.sessions.length) {
    throw new Error('Provide a stable instance ID and unique explicit sessions');
  }
  const sessions = input.sessions.map((value) => {
    if (text(value, 'session').length > 512) throw new Error('Session ID is too long');
    return value;
  });
  const path = (value, name) => resolve(baseDirectory, text(value, name));
  keys(input.monitor, ['url', 'bearer_file'], 'monitor');
  const monitorUrl = validateUrl(input.monitor.url, '/api/monitor/events');
  const bearerFile = path(input.monitor.bearer_file, 'monitor.bearer_file');
  keys(input.agnes, ['transport', 'auth'], 'agnes');
  const transport = input.agnes.transport;
  if (transport?.kind === 'unix') {
    keys(transport, ['kind', 'path'], 'transport');
    if (!isAbsolute(text(transport.path, 'socket path'))) throw new Error('Agnes socket path must be absolute');
  } else if (transport?.kind === 'ws') {
    keys(transport, ['kind', 'url'], 'transport');
    const url = new URL(text(transport.url, 'Agnes URL'));
    if (url.username || url.password || url.search || url.hash
        || (url.protocol !== 'wss:' && !(url.protocol === 'ws:'
          && ['localhost', '127.0.0.1', '[::1]'].includes(url.hostname)))) {
      throw new Error('Agnes transport requires WSS or loopback WS without embedded credentials');
    }
  } else throw new Error('Agnes observation supports existing unix/ws endpoints only');
  const authConfig = input.agnes.auth;
  let auth;
  if (authConfig?.kind === 'local' && transport.kind === 'unix') {
    keys(authConfig, ['kind'], 'auth');
    auth = async () => ({ kind: 'local' });
  } else if (['jwt', 'source-auth', 'portal-identity'].includes(authConfig?.kind)) {
    keys(authConfig, ['kind', 'token_file'], 'auth');
    const tokenFile = path(authConfig.token_file, 'agnes.auth.token_file');
    auth = async () => {
      if (authConfig.kind === 'jwt') return { kind: 'jwt', token: () => readCredential(tokenFile) };
      const token = await readCredential(tokenFile);
      return authConfig.kind === 'source-auth' ? { kind: 'source-auth', secret: token }
        : { kind: 'portal-identity', token };
    };
  } else throw new Error('Configure explicit Agnes local authentication or a credential file');
  return {
    instanceId, sessions, transport: structuredClone(transport), auth,
    upstreamDirectory: path(input.upstream_directory, 'upstream_directory'),
    checkpointDirectory: path(input.checkpoint_directory, 'checkpoint_directory'),
    monitorUrl, credential: () => readCredential(bearerFile),
  };
}

export async function loadConfig(file) {
  return validateConfig(JSON.parse(await readFile(file, 'utf8')), dirname(resolve(file)));
}
