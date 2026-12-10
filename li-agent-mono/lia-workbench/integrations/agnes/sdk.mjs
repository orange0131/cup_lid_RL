import { execFile } from 'node:child_process';
import { createRequire } from 'node:module';
import { resolve, join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { promisify } from 'node:util';

export const UPSTREAM_REVISION = '98bc11572ba162bcdf6ce2b29612a44508faf951';
export const UPSTREAM_REPOSITORY = 'https://github.com/AgnesAI-Labs/agnes-harness';
const execute = promisify(execFile);

export async function loadSdk(upstreamDirectory) {
  const [major, minor] = process.versions.node.split('.').map(Number);
  if (major < 24 || (major === 24 && minor < 10)) throw new Error('Agnes SDK requires Node >=24.10');
  const root = resolve(upstreamDirectory);
  const { stdout } = await execute('git', ['-C', root, 'rev-parse', 'HEAD']);
  if (stdout.trim() !== UPSTREAM_REVISION) throw new Error('Agnes upstream revision does not match adapter pin');
  const { stdout: dirty } = await execute('git', ['-C', root, 'status', '--porcelain', '--untracked-files=no']);
  if (dirty.trim()) throw new Error('Agnes upstream tracked files differ from pinned revision');
  const workspace = createRequire(pathToFileURL(join(root, 'package.json')));
  const { register } = await import(pathToFileURL(workspace.resolve('tsx/esm/api')));
  register();
  const sdkPackage = createRequire(pathToFileURL(join(root, 'packages/sdk/package.json')));
  const sdk = await import(pathToFileURL(sdkPackage.resolve('@agnes/sdk')));
  for (const name of ['createClient', 'memoryJournal', 'Session']) {
    if (typeof sdk[name] !== 'function') throw new Error(`Missing official SDK export: ${name}`);
  }
  return sdk;
}

export async function openSdkSession(sdk, { sessionId, transport, auth, bufferLimit = 1024,
  onStatus = () => {}, clientOptions = {} }, cursor, signal) {
  const client = sdk.createClient({
    ...clientOptions, transport, auth, bufferLimit, journal: sdk.memoryJournal(),
  });
  let failure;
  const close = async () => {
    signal?.removeEventListener('abort', abort);
    await client.close();
  };
  const abort = () => { void close(); };
  signal?.addEventListener('abort', abort, { once: true });
  const fail = (code) => {
    failure = new Error(`Agnes observation stopped: ${code}`);
    onStatus({ sessionId, status: 'stale', code });
    void close();
  };
  client.on('reconnecting', () => onStatus({ sessionId, status: 'reconnecting' }));
  client.on('reconnected', () => onStatus({ sessionId, status: 'connected' }));
  client.on('gap', () => fail('SOURCE_GAP'));
  client.on('notice', (notice) => {
    if (['session-refused', 'stream-recovery-failed', 'invalid-event'].includes(notice?.kind)) fail(notice.kind);
  });
  try {
    signal?.throwIfAborted();
    const session = await client.session.attach(sessionId, {
      ...(cursor ? { cursor } : {}), filter: { types: [], preview: false, acpUpdates: false },
    });
    const events = session.events({ preview: false });
    onStatus({ sessionId, status: 'connected' });
    return {
      events: (async function* () {
        for await (const event of events) {
          if (failure) throw failure;
          yield event;
        }
        if (failure) throw failure;
      })(),
      close,
    };
  } catch (error) {
    await close();
    throw error;
  }
}
