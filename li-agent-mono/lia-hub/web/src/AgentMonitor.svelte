<script lang="ts">
  import { onMount } from 'svelte';
  import { labels, message, monitorUrl, watchMonitor } from './api';
  import type { Json, MonitorEvent, MonitorObservation, MonitorSnapshot } from './types';

  let { onconnection = (_value: string) => {} }: { onconnection?: (value: string) => void } = $props();
  let snapshot = $state<MonitorSnapshot | null>(null);
  let connection = $state('正在连接'), error = $state(''), gap = $state(''), now = $state(Date.now());
  let observations = $state<Record<string, MonitorObservation>>({});
  let observationErrors = $state<Record<string, string>>({});
  let history = $state<{ events: MonitorEvent[]; offset: number; total: number; completeness: string; incomplete_recordings: string[]; unreadable_recordings: string[] } | null>(null);
  let historyError = $state(''), historyLoading = $state(false);
  async function readHistory(offset = 0) {
    historyLoading = true; historyError = '';
    try {
      const response = await fetch(`/api/monitor/history?offset=${offset}&limit=100`, { signal: AbortSignal.timeout(15000), cache: 'no-store' });
      if (!response.ok) throw new Error(`历史读取失败 (${response.status})`);
      history = await response.json();
    } catch (failure) { historyError = message(failure); }
    finally { historyLoading = false; }
  }
  const json = (value: unknown) => JSON.stringify(value, null, 2);
  const stamp = (seconds?: number) => seconds ? new Date(seconds * 1000).toLocaleString('zh-CN', { hour12: false }) : '未知';
  const object = (value: Json | undefined): Record<string, Json> => value && typeof value === 'object' && !Array.isArray(value) ? value : {};
  const result = (event: MonitorEvent) => object(event.data.result);
  const source = (event: MonitorEvent) => [event.source, event.source_instance_id, event.source_session_id].filter(Boolean).join(' / ');
  const stateLabel = (value: Json | undefined) => typeof value === 'string' ? labels[value] || value : '未知';
  function resources(value: Record<string, Json | undefined>) {
    const entries: { label: string; url: string; internal?: boolean }[] = [];
    for (const [key, label] of [['observation_url', '查看观测'], ['recording_url', '查看记录']]) {
      const url = monitorUrl(value[key]);
      if (url) entries.push({ label, url });
    }
    if (Array.isArray(value.artifacts)) for (const artifact of value.artifacts) {
      const item = object(artifact);
      const url = monitorUrl(item.url || item.path);
      if (url && item.available === true) {
        entries.push({ label: typeof item.name === 'string' ? item.name : '记录产物', url });
        if (typeof item.viewer_url === 'string' && /^#agent-recording\/[A-Za-z0-9_-]+$/.test(item.viewer_url)) {
          entries.push({ label: 'Rerun 回看', url: item.viewer_url, internal: true });
        }
      }
    }
    if (Array.isArray(value.images)) for (const image of value.images) {
      const item = object(image);
      const url = monitorUrl(item.url);
      if (url) entries.push({ label: `相机 ${item.camera || '图像'}`, url });
    }
    return entries;
  }
  onMount(() => {
    const controller = new AbortController();
    let lastObservationRead = 0;
    async function readObservations(value: MonitorSnapshot) {
      if (Date.now() - lastObservationRead < 5000) return;
      lastObservationRead = Date.now();
      await Promise.all(value.sessions.map(async session => {
        const url = monitorUrl(session.observation_url);
        if (!url || new URL(url).origin !== location.origin || !new URL(url).pathname.startsWith('/api/monitor/')) return;
        try {
          const response = await fetch(url, { signal: AbortSignal.any([controller.signal, AbortSignal.timeout(5000)]), cache: 'no-store' });
          if (!response.ok) throw new Error(`观测缓存不可用 (${response.status})`);
          const observation: MonitorObservation = await response.json();
          if (controller.signal.aborted) return;
          observations[session.session_id] = observation;
          delete observationErrors[session.session_id];
        } catch (failure) { if (!controller.signal.aborted) observationErrors[session.session_id] = message(failure); }
      }));
    }
    const stop = watchMonitor((value, status, failure, missing) => {
      snapshot = value; connection = status; error = failure; gap = missing; onconnection(status);
      if (value) void readObservations(value);
    });
    const timer = setInterval(() => now = Date.now(), 1000);
    return () => { stop(); controller.abort(); clearInterval(timer); };
  });
</script>

<section id="agents" class="view">
  <div class="page-heading"><div><div class="eyebrow">AGENT & CONTROL MONITOR</div><h1>Agent / 控制会话</h1><p>查看来源公开的进度、Lia 调用和机器人反馈。</p></div><span class="badge" id="monitor-connection">{connection}</span></div>
  <p class="hint">只读监控 · 不续期控制会话 · 不发起动作或实验</p>
  {#if error}<div class="notice warning" role="alert" id="monitor-error">{error}</div>{/if}
  {#if gap}<div class="notice warning" role="status" id="monitor-gap">{gap}</div>{/if}
  {#if snapshot}
    <div class="monitor-meta">快照 / 事件游标 {snapshot.cursor} · 窗口起点 {snapshot.earliest_cursor} · epoch <code>{snapshot.epoch}</code></div>
    <section class="panel monitor-section" aria-label="外部 agent 进度">
      <div class="panel-title">外部 agent 进度<span class="subtle">独立来源</span></div>
      {#if snapshot.external_progress === 'not_connected' || !snapshot.sources.length}
        <p id="external-progress-unknown">未接入 agent 进度。Lia 调用可见；外部任务状态与进度未知。</p>
      {/if}
      <div class="source-grid">
        {#each snapshot.sources as item (JSON.stringify([item.source, item.source_instance_id, item.source_session_id]))}
          <article class="source-card" data-source={item.source}>
            <h2>{item.source}</h2><p class="identity">{item.source_instance_id} / {item.source_session_id}</p>
            <p><span class="badge">{stateLabel(item.status)}</span> {#if item.stale || now / 1000 - item.last_received_at > 30}<span class="warning-text">陈旧 / 来源可能断流</span>{/if}</p>
            <p class="hint">最后接收 {stamp(item.last_received_at)} · {item.ordering_unknown ? '来源顺序未知' : `来源序号 ${item.source_sequence ?? '未知'}`}</p>
            {#if item.progress}<h3>公开进度</h3><pre>{json(item.progress)}</pre>{:else}<p class="hint">进度未知；来源未提供可量化总量。</p>{/if}
            {#if item.result}<details><summary>来源任务结果</summary><pre>{json(item.result)}</pre></details>{/if}
          </article>
        {/each}
      </div>
    </section>
    <section class="panel monitor-section" aria-label="Lia 控制会话">
      <div class="panel-title">Lia 控制会话<span class="subtle">机器人状态与停止确认</span></div>
      {#if !snapshot.sessions.length}<p class="hint">当前身份没有可见的控制会话。</p>{/if}
      <div class="source-grid">
        {#each snapshot.sessions as session (session.session_id)}
          <article class="source-card" data-session={session.session_id}>
            <h2>{session.robot_id}</h2><p class="identity">{session.session_id}</p>
            <dl class="facts"><dt>控制阶段</dt><dd class="session-phase">{stateLabel(session.phase)}</dd><dt>准备完成</dt><dd>{session.prepared === true ? '是' : session.prepared === false ? '否' : '未知'}</dd><dt>设备停止</dt><dd class="stop-confirmed">{session.stop_confirmed === true ? '已确认' : '未确认'}</dd><dt>剩余租期（快照）</dt><dd>{typeof session.lease_remaining_s === 'number' ? `${session.lease_remaining_s.toFixed(1)} s` : '未知'}</dd><dt>Record ID</dt><dd>{session.recording_id || '未提供'}</dd></dl>
            <div class="resource-links">{#each resources(session) as link}<a href={link.url} target={link.internal ? undefined : "_blank"} rel="noopener noreferrer">{link.label} {link.internal ? "→" : "↗"}</a>{/each}</div>
            {#if observationErrors[session.session_id]}<p class="warning-text" role="status">{observationErrors[session.session_id]}；保留的预览可能陈旧。</p>{/if}
            {#if observations[session.session_id]}
              {@const observation = observations[session.session_id]}
              <h3>最近观测缓存</h3>
              <p class="hint">状态来源时间 {observation.source_time ?? '未知'} · 时钟 {observation.clock_id || '未知'} · {observation.synchronized === true ? '来源声明同步' : '未声明同步采样'}</p>
              <div class="camera-grid">
                {#each observation.images || [] as camera (camera.camera)}
                  {@const imageUrl = monitorUrl(camera.url)}
                  <figure>
                    {#if imageUrl}<img src={imageUrl + (imageUrl.includes('?') ? '&' : '?') + 'sample=' + encodeURIComponent(String(camera.source_time ?? observation.source_time ?? 'unknown'))} alt={camera.camera + ' 最近观测'} onerror={() => observationErrors[session.session_id] = '相机预览加载失败'} />{/if}
                    <figcaption>{camera.camera} · 来源时间 {camera.source_time ?? '未知'} · {camera.clock_id || '时钟未知'}</figcaption>
                  </figure>
                {/each}
              </div>
              <details><summary>观测位置与来源信息</summary><pre>{json(observation)}</pre></details>
            {/if}
            <details><summary>操作、反馈与会话原始状态</summary><pre>{json(session)}</pre></details>
          </article>
        {/each}
      </div>
    </section>
    <section class="panel monitor-section" aria-label="记录状态">
      <div class="panel-title">Record<span class="subtle">记录完整性独立于任务结果</span></div>
      <div class="record-summary"><span>状态：{stateLabel(snapshot.recording.state)}</span><span>完整落盘：{snapshot.recording.durable_complete === true ? '已确认' : '未确认'}</span><span class="identity">{snapshot.recording.recording_id || '未提供 Record ID'}</span></div>
      <div class="resource-links">{#each resources(snapshot.recording) as link}<a href={link.url} target={link.internal ? undefined : "_blank"} rel="noopener noreferrer">{link.label} {link.internal ? "→" : "↗"}</a>{/each}</div>
      <details><summary>记录详情</summary><pre>{json(snapshot.recording)}</pre></details>
    </section>
    <section class="panel monitor-section" aria-label="工具调用时间线">
      <div class="panel-title">工具调用时间线<span class="subtle">{snapshot.calls.length} 条关联调用</span></div>
      <p class="hint">同一调用保留各来源事实。工具返回、agent 完成和记录关闭均不代表设备已停止。</p>
      {#if !snapshot.calls.length}<p>尚无可见调用。</p>{/if}
      {#each [...snapshot.calls].reverse() as call (call.key)}
        <details class="call" data-call={call.key}>
          <summary><span><strong>{String(call.events.find(event => event.data.name)?.data.name || '工具调用')}</strong><span class="identity">{call.call_id || call.key}</span></span><span>{[...new Set(call.events.map(event => event.source))].join(' + ')} · {call.events.length} 个事件</span></summary>
          {#if call.operation_id}<p>Operation ID <code>{call.operation_id}</code></p>{/if}
          {#each call.events as event (event.cursor)}
            <article class="event" data-event={event.cursor}>
              <div class="event-title"><strong>{event.type}</strong><span>{source(event)}</span><time>{stamp(event.received_at)}</time></div>
              <p class="hint">接收游标 {event.cursor} · 来源时间 {event.timestamp || '未知'}</p>
              {#if event.data.arguments !== undefined}<details><summary>参数</summary><pre>{json(event.data.arguments)}</pre></details>{/if}
              {#if event.data.duration_s !== undefined}<p>耗时 {String(event.data.duration_s)} s</p>{/if}
              {#if event.data.result !== undefined}<details><summary>结果</summary><pre>{json(event.data.result)}</pre></details>{/if}
              {#if event.data.error !== undefined || result(event).error !== undefined}<details open><summary>错误</summary><pre>{json(event.data.error ?? result(event).error)}</pre></details>{/if}
              <div class="resource-links">{#each [...resources(event.data), ...resources(result(event))] as link}<a href={link.url} target={link.internal ? undefined : "_blank"} rel="noopener noreferrer">{link.label} {link.internal ? "→" : "↗"}</a>{/each}</div>
              {#if event.correlation.recording_id || event.recording_id}<p class="identity">Record ID {event.correlation.recording_id || event.recording_id}</p>{/if}
              <details><summary>事件与关联信息</summary><pre>{json(event)}</pre></details>
            </article>
          {/each}
        </details>
      {/each}
    </section>
    <section class="panel monitor-section" aria-label="观测与来源事件">
      <div class="panel-title">观测与来源事件<span class="subtle">最近 {snapshot.events.length} 个事件</span></div>
      <p class="hint">观测由实际调用取得；页面不会主动采样。服务未提供资源链接时，可在事件详情查看已有反馈与 Record ID。</p>
      {#each [...snapshot.events].reverse() as event (event.cursor)}
        <details class="raw-event"><summary>#{event.cursor} · {source(event)} · {event.type}</summary><pre>{json(event)}</pre><div class="resource-links">{#each [...resources(event.data), ...resources(result(event))] as link}<a href={link.url} target={link.internal ? undefined : "_blank"} rel="noopener noreferrer">{link.label} {link.internal ? "→" : "↗"}</a>{/each}</div></details>
      {/each}
    </section>
    <section class="panel monitor-section" aria-label="持久事件历史">
      <div class="panel-title">持久事件历史<span class="subtle">按记录文件及生产者顺序；不是全局执行顺序</span></div>
      <p class="hint">仅包含可读且已关闭的 RRD。实时窗口以外的事件可在此分页读取；尚未落盘、未完整关闭或损坏的记录可能缺失。</p>
      <button id="monitor-history-load" disabled={historyLoading} onclick={() => readHistory()}>读取历史</button>
      {#if historyError}<p role="alert">{historyError}</p>{/if}
      {#if history}
        <p id="monitor-history-range">{history.offset + 1}–{history.offset + history.events.length} / {history.total}</p>
        {#if history.incomplete_recordings?.length || history.unreadable_recordings?.length}<p class="warning-text">记录存在未完成或不可读产物：{[...(history.incomplete_recordings || []), ...(history.unreadable_recordings || [])].join(', ')}</p>{/if}
        {#each history.events as event, index (history.offset + index)}
          <details class="raw-event"><summary>#{history.offset + index + 1} · {source(event)} · {event.type}</summary><pre>{json(event)}</pre></details>
        {/each}
        <button disabled={historyLoading || history.offset === 0} onclick={() => readHistory(Math.max(0, history!.offset - 100))}>上一页</button>
        <button disabled={historyLoading || history.offset + history.events.length >= history.total} onclick={() => readHistory(history!.offset + 100)}>下一页</button>
      {/if}
    </section>
  {:else if !error}<p role="status">正在读取监控快照…</p>{/if}
</section>

<style>
  .monitor-section { padding: 22px; margin-top: 20px; }
  .monitor-meta, .identity { color: #737b8a; font-size: 12px; overflow-wrap: anywhere; }
  .monitor-meta { margin-top: 18px; }
  .source-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(300px, 100%), 1fr)); gap: 16px; }
  .source-card { padding: 16px; border: 1px solid #e6e8ec; border-radius: 10px; min-width: 0; }
  h2 { font-size: 17px; margin: 0 0 8px; } h3 { font-size: 13px; }
  p { line-height: 1.6; }
  pre { overflow: auto; max-height: 380px; padding: 12px; background: #f6f7f9; border-radius: 6px; font-size: 12px; white-space: pre-wrap; overflow-wrap: anywhere; }
  summary { cursor: pointer; padding: 10px 0; font-size: 13px; }
  .call { border-top: 1px solid #e6e8ec; padding: 6px 0; }
  .call > summary { display: flex; justify-content: space-between; gap: 16px; }
  .call > summary .identity { display: block; margin-top: 6px; }
  .event { border-left: 2px solid #c6d8cb; padding: 10px 16px; margin: 12px 0; }
  .event-title, .record-summary { display: flex; flex-wrap: wrap; gap: 12px; font-size: 13px; }
  .event-title time { color: #737b8a; margin-left: auto; }
  .resource-links { display: flex; flex-wrap: wrap; gap: 16px; margin: 12px 0; font-size: 13px; }
  .resource-links a { color: #287c51; }
  .notice { padding: 14px 18px; border-radius: 8px; margin: 12px 0; font-size: 13px; }
  .warning { background: #fff6df; color: #8a5712; }
  .warning-text { color: #996415; font-size: 12px; }
  .raw-event { border-top: 1px solid #eee; }
  .camera-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(240px, 100%), 1fr)); gap: 12px; }
  figure { margin: 0; min-width: 0; }
  figure img { width: 100%; max-height: 280px; object-fit: contain; background: #f6f7f9; border-radius: 6px; }
  figcaption { font-size: 12px; color: #737b8a; overflow-wrap: anywhere; margin: 8px 0; }
</style>
