<script lang="ts">
  import { labels, message } from './api';
  import type { Api, ReportError, ReviewResult, EventsPage } from './types';
  let { api, runId, onseek, onerror }: { api: Api; runId: string; onseek: (sequence?: number) => void; onerror: ReportError } = $props();
  const selectedRun = $derived(runId);
  let result = $state<ReviewResult | null>(null), page = $state<EventsPage>({ items: [], has_more: false });
  let filter = $state(''), appliedFilter = $state(''), offset = $state(0);
  let summary = $derived(result?.summary);
  const reviewLabels: Record<string, string> = { pending: '等待生成', running: '生成中', complete: '已生成', failed: '生成失败' };
  const names: Record<string, string> = { execution: '执行结果', sequence_complete: '动作序列完成', physical_success: '物理任务成功', stop_confirmed: '停止确认', cleanup_complete: '资源清理', storage: '存储完整性' };
  const outcome = (value: string | boolean | null) => value === null ? '未知' : value === true ? '已确认' : value === false ? '未完成' : labels[value] || value;
  const artifactUrl = (path: string) => `/api/runs/${encodeURIComponent(runId)}/artifacts/` + path.split('/').map(encodeURIComponent).join('/');

  $effect(() => {
    const id = selectedRun;
    let disposed = false;
    let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      try {
        const next = await api<ReviewResult>(`/api/runs/${encodeURIComponent(id)}/review`);
        if (!disposed) result = next;
      } catch (error) { if (!disposed) onerror(message(error)); }
      finally { if (!disposed) timer = setTimeout(poll, 1200); }
    }
    poll();
    return () => { disposed = true; clearTimeout(timer); };
  });

  $effect(() => {
    const id = selectedRun, generated = summary?.generated_at_ns;
    const query = new URLSearchParams({ offset: String(offset), limit: '20' });
    if (appliedFilter) query.set('event', appliedFilter);
    let disposed = false;
    if (generated != null) api<EventsPage>(`/api/runs/${encodeURIComponent(id)}/events?${query}`)
      .then(value => { if (!disposed) page = value; })
      .catch(error => { if (!disposed) onerror(message(error)); });
    return () => { disposed = true; };
  });
</script>

<section class="panel" id="review-panel">
  <div class="panel-title">运行复核<span id="review-state" class="subtle">{reviewLabels[result?.status?.state || ''] || '尚未生成'}</span></div>
  <div id="review-outcomes" class="summary-grid">
    {#each Object.entries(summary?.outcomes || {}) as [key, value]}<div class="summary-card"><span>{names[key] || key}</span><strong>{outcome(value)}</strong></div>{/each}
  </div>
  <p id="review-counts" class="hint">{#if summary}{summary.counts.records || 0} 条记录 · {summary.counts.steps || 0} 个动作步 · {summary.stages.length} 个阶段 / 操作 · {summary.counts.errors || 0} 个错误{/if}</p>
  <pre id="review-errors" hidden={!result?.status?.error && !summary?.errors?.length}>{JSON.stringify({ generation_error: result?.status?.error, errors: summary?.errors }, null, 2)}</pre>
  <div id="review-stages" class="review-stages">
    {#each summary?.stages || [] as stage}<button class={'secondary ' + stage.status} onclick={() => onseek(stage.start_sequence ?? stage.end_sequence)}>{stage.stage || stage.operation_id} · {stage.status}</button>{/each}
  </div>
  <div id="review-artifacts" class="actions">
    {#if summary}{#each [{ path: 'summary.json' }, ...summary.artifacts] as artifact}<a class="text-link" href={artifactUrl(artifact.path)} download={artifact.path.split('/').at(-1)}>{artifact.path}</a>{/each}{/if}
  </div>
  <div id="review-events-panel" hidden={!summary}>
    <form class="toolbar" onsubmit={event => { event.preventDefault(); offset = 0; appliedFilter = filter.trim(); }}>
      <input id="review-event-filter" bind:value={filter} placeholder="事件名称，如 planning_failed" aria-label="筛选事件">
      <button id="review-filter" class="secondary">筛选</button>
    </form>
    <div id="review-events">
      {#each page.items as item (item.sequence)}
        <details class="record">
          <summary>#{item.sequence} · {item.data.event || 'record'} · {item.data.stage || item.data.action_meta?.stage || ''}<button class="secondary event-jump" onclick={event => { event.preventDefault(); onseek(item.sequence); }}>定位</button></summary>
          <pre>{JSON.stringify(item, null, 2)}</pre>
        </details>
      {/each}
    </div>
    <div class="pagination"><button id="event-prev" class="secondary" disabled={offset === 0} onclick={() => offset = Math.max(0, offset - 20)}>上一页</button><span id="event-range">{offset}–{offset + page.items.length}</span><button id="event-next" class="secondary" disabled={!page.has_more} onclick={() => offset += 20}>下一页</button></div>
  </div>
</section>
