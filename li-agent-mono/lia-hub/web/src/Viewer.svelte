<script lang="ts">
  import { WebViewer } from '@rerun-io/web-viewer';
  import { message } from './api';
  import type { Api, ReportError, Visualization } from './types';
  let { api, runId, artifactUrl, id, stampId, standalone = false, onerror, onsequence = () => {} }: {
    api?: Api; runId?: string | null; artifactUrl?: string; id: string; stampId: string; standalone?: boolean;
    onerror: ReportError; onsequence?: (sequence?: number) => void;
  } = $props();
  const selectedRun = $derived(runId);
  let target: HTMLDivElement;
  let stamp = $state('等待实验');
  let viewer: WebViewer | null = null, ready = false;
  let pendingSeek: number | null = null;

  export function seek(sequence?: number | null) {
    if (sequence == null) return;
    const recording = ready && viewer?.get_active_recording_id();
    if (!recording) { pendingSeek = sequence; return; }
    viewer!.set_active_timeline(recording, 'sequence');
    viewer!.set_playing(recording, false);
    viewer!.set_current_time(recording, 'sequence', sequence);
    pendingSeek = null;
  }

  $effect(() => {
    const run = selectedRun, artifact = artifactUrl, host = target;
    const controller = new AbortController();
    let disposed = false, key = '';
    let timer: ReturnType<typeof setTimeout>, mounted: WebViewer | null = null;
    let starting: Promise<void> | null = null;
    const clear = () => {
      ready = false;
      const previous = mounted;
      const startup = starting;
      mounted = viewer = null;
      starting = null;
      if (previous) {
        void (startup || Promise.resolve()).catch(() => {}).then(() => previous.stop())
          .catch(error => { if (!disposed) onerror('查看器释放失败：' + message(error)); });
      }
      key = '';
      host.replaceChildren();
      for (const name of ['recordingId', 'time', 'timeStart', 'timeEnd', 'timeline']) delete host.dataset[name];
    };
    async function poll() {
      try {
        const state = await api!<Visualization>(`/api/runs/${encodeURIComponent(run!)}/visualization`);
        if (disposed) return;
        stamp = state.state === 'recorded' ? '完整记录 · 按需回放' : state.state === 'streaming'
          ? `实时预览 · 已处理 ${state.processed || 0} · 丢弃 ${state.dropped || 0}` : state.error || '等待回放生成';
        onsequence(state.last_sequence);
        if (!['streaming', 'recorded'].includes(state.state)) { clear(); return; }
        const url = new URL(state.source_url!);
        url.hostname = location.hostname;
        if (key !== url.href) {
          clear();
          key = url.href;
          const instance = new WebViewer();
          mounted = viewer = instance;
          instance.on('recording_open', event => {
            if (disposed || mounted !== instance) return;
            host.dataset.recordingId = event.recording_id;
            if (pendingSeek != null) seek(pendingSeek);
          });
          instance.on('time_update', event => {
            if (!disposed && mounted === instance) host.dataset.time = String(event.time);
          });
          instance.on('timeline_change', event => {
            if (!disposed && mounted === instance) host.dataset.timeline = event.timeline;
          });
          starting = instance.start(url.href, host, {
            width: '100%', height: '100%', memory_limit: state.state === 'recorded' ? '2GiB' : '512MiB',
            hide_welcome_screen: true, check_for_updates_on_startup: false, theme: 'light',
          });
          await starting;
          if (disposed) return;
          ready = true;
          if (pendingSeek != null) seek(pendingSeek);
        }
        const recording = ready && viewer?.get_active_recording_id();
        const range = recording && viewer!.get_time_range(recording, 'sequence');
        if (range) { host.dataset.timeStart = String(range.min); host.dataset.timeEnd = String(range.max); }
      } catch (error) {
        if (!disposed) { clear(); onerror('查看器连接失败：' + message(error)); }
      } finally {
        if (!disposed) timer = setTimeout(poll, 1200);
      }
    }
    async function loadArtifact() {
      stamp = '正在加载记录…';
      try {
        const url = new URL(artifact!, location.href);
        if (url.origin !== location.origin || !['http:', 'https:'].includes(url.protocol) || url.username || url.password) {
          throw new Error('记录必须来自同源地址');
        }
        const response = await fetch(url, { signal: controller.signal, credentials: 'same-origin', redirect: 'error' });
        if (!response.ok) throw new Error(`记录读取失败 (${response.status})`);
        if (!response.body) throw new Error('记录响应为空');
        if (disposed) return;
        const instance = new WebViewer();
        mounted = viewer = instance;
        instance.on('recording_open', event => {
          if (!disposed && mounted === instance) host.dataset.recordingId = event.recording_id;
        });
        instance.on('time_update', event => {
          if (!disposed && mounted === instance) host.dataset.time = String(event.time);
        });
        starting = instance.start(null, host, { width: '100%', height: '100%', memory_limit: '2GiB',
          hide_welcome_screen: true, check_for_updates_on_startup: false, theme: 'light' });
        await starting;
        if (disposed) return;
        ready = true;
        const bytes = new Uint8Array(await response.arrayBuffer());
        if (disposed) return;
        const channel = instance.open_channel('agent-recording');
        try { channel.send_rrd(bytes); } finally { channel.close(); }
        const deadline = Date.now() + 15000;
        const inspect = () => {
          if (disposed) return;
          const recording = instance.get_active_recording_id();
          if (recording) {
            host.dataset.recordingId = recording;
            const timeline = instance.get_active_timeline(recording);
            const range = timeline && instance.get_time_range(recording, timeline);
            if (timeline) host.dataset.timeline = timeline;
            if (range) {
              host.dataset.timeStart = String(range.min);
              host.dataset.timeEnd = String(range.max);
            }
            stamp = '记录已加载 · 按需回放';
          } else if (Date.now() > deadline) {
            clear();
            stamp = '记录无法解码';
            onerror('查看器未能读取 Rerun 记录');
            return;
          }
          timer = setTimeout(inspect, 500);
        };
        inspect();
      } catch (error) {
        if (!disposed) { controller.abort(); clear(); stamp = '记录加载失败'; onerror('查看器连接失败：' + message(error)); }
      }
    }
    if (artifact) void loadArtifact();
    else if (run) poll();
    else if (standalone) {
      const instance = new WebViewer();
      mounted = viewer = instance;
      starting = instance.start(null, host, { width: '100%', height: '100%', memory_limit: '512MiB',
        hide_welcome_screen: false, check_for_updates_on_startup: false, theme: 'light' });
      void starting.catch(error => { if (!disposed) onerror('查看器连接失败：' + message(error)); });
    }
    return () => { disposed = true; controller.abort(); clearTimeout(timer); clear(); pendingSeek = null; };
  });
</script>

{#if !standalone}<div class="panel-title">{artifactUrl ? 'Agent 记录回看' : id === 'live' ? '实时观测' : '实验回放'}<span id={stampId} class="subtle">{stamp}</span></div>{/if}
<div {id} class="viewer" bind:this={target}></div>
