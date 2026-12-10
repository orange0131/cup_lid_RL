import { loadConfig } from './config.mjs';
import { MonitorSender } from './delivery.mjs';
import { CheckpointStore, observeSession } from './observer.mjs';
import { loadSdk, openSdkSession } from './sdk.mjs';

async function main() {
  if (process.argv.length !== 3 || process.argv[2] === '--help') {
    console.log('Usage: node lia-workbench/integrations/agnes/cli.mjs <config.json>');
    if (process.argv[2] !== '--help') process.exitCode = 2;
    return;
  }
  const config = await loadConfig(process.argv[2]);
  await config.credential();
  const sdk = await loadSdk(config.upstreamDirectory);
  const sender = new MonitorSender({ url: config.monitorUrl, credential: config.credential });
  const checkpoint = new CheckpointStore(config.checkpointDirectory, config);
  const stop = new AbortController();
  const shutdown = () => stop.abort();
  process.once('SIGINT', shutdown);
  process.once('SIGTERM', shutdown);
  const status = (value) => console.error(JSON.stringify({ source: 'agnes', ...value }));
  try {
    await Promise.all(config.sessions.map(async (sessionId) => {
      try {
        await observeSession({
          instanceId: config.instanceId, sessionId, sender, checkpoint, signal: stop.signal,
          open: async (cursor, signal) => openSdkSession(sdk, {
            sessionId, transport: config.transport, auth: await config.auth(), onStatus: status,
          }, cursor, signal),
          onReceipt: ({ cursor, persisted }) => status({ sessionId, status: 'accepted', cursor, persisted }),
        });
        if (!stop.signal.aborted) throw new Error('Agnes event subscription ended');
      } catch (error) {
        if (!stop.signal.aborted) { stop.abort(); throw error; }
      }
    }));
  } finally {
    stop.abort();
    process.removeListener('SIGINT', shutdown);
    process.removeListener('SIGTERM', shutdown);
  }
}

main().catch((error) => {
  console.error(JSON.stringify({ source: 'agnes', status: 'failed', code: error.code ?? error.name }));
  process.exitCode = 1;
});
