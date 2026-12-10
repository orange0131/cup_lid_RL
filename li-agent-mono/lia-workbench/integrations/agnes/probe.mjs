import { loadSdk, UPSTREAM_REVISION, UPSTREAM_REPOSITORY } from './sdk.mjs';

const sdk = await loadSdk(process.argv[2] ?? '.lia/agnes-upstream');
const client = sdk.createClient({
  transport: { kind: 'unix', path: '/unconnected-agnes-export-probe.sock' },
  journal: sdk.memoryJournal('lia-package-export-probe'),
});
const methods = ['attach', 'events', 'projectUI', 'projectUIPatch', 'readToolDetail'];
for (const name of methods) {
  if (typeof sdk.Session.prototype[name] !== 'function') throw new Error(`Missing Session.${name}`);
}
await client.close();
console.log(JSON.stringify({
  evidence: 'official-package-export-only', repository: UPSTREAM_REPOSITORY,
  revision: UPSTREAM_REVISION, node: process.version, package: '@agnes/sdk',
  exports: ['createClient', 'memoryJournal', 'Session'], sessionMethods: methods,
  serviceConnected: false, modelCalled: false,
}, null, 2));
