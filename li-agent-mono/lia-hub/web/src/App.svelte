<script lang="ts">
  import { onMount } from 'svelte';
  import { Collapsible, Select } from 'bits-ui';
  import { createApi, labels, time, message } from './api';
  import RunTable from './RunTable.svelte';
  import Viewer from './Viewer.svelte';
  import Review from './Review.svelte';
  import AgentMonitor from './AgentMonitor.svelte';

  import type { Bootstrap, Execution, Run, RunsPage } from './types';

  const api = createApi();
  const results = [{ value: 'all', label: '全部结果' }, { value: 'running', label: '运行中' }, { value: 'finished', label: '正常结束' }, { value: 'failed', label: '非零退出 / 失败' }, { value: 'closed', label: '结果未声明' }, { value: 'unknown', label: '状态未知' }];
  let boot = $state<Bootstrap | null>(null), current = $state<Execution>({ phase: 'idle' }), config = $state('{}');
  let error = $state(''), connected = $state(false), busy = $state(false), hash = $state(location.hash.slice(1));
  let recent = $state<Run[]>([]), runs = $state<RunsPage>({ items: [], total: 0 }), item = $state<Run | null>(null);
  let search = $state(''), query = $state(''), result = $state('all'), offset = $state(0), refresh = $state(0);
  let lastSequence = $state<number | undefined>(), historyViewer = $state<Viewer>();
  let monitorConnection = $state('正在连接');
  let page = $derived(hash.startsWith('agent-recording/') ? 'agent-recording' : hash === 'agents' ? 'agents' : hash.startsWith('run/') ? 'detail' : (hash === 'rerun' || hash.startsWith('rerun/')) ? 'rerun' : hash === 'history' ? 'history' : 'console');
  let agentRecordingId = $derived(page === 'agent-recording' ? hash.slice(16) : '');
  let monitorPage = $derived(page === 'agents' || page === 'agent-recording');
  let detailId = $derived(page === 'detail' ? hash.slice(4) : null);
  let rerunId = $derived(hash.startsWith('rerun/') ? hash.slice(6) : current.run_id || recent[0]?.id);
  let inactive = $derived(['idle', 'finished', 'failed', 'cancelled', 'lost'].includes(current.phase));
  const showError = (value: string) => { error = value; };

  onMount(() => {
    const navigate = () => { hash = location.hash.slice(1); error = ''; item = null; };
    window.addEventListener('hashchange', navigate);
    return () => window.removeEventListener('hashchange', navigate);
  });

  $effect(() => {
    if (monitorPage) return;
    let disposed = false;
    let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      try {
        if (!boot) {
          const value = await api<Bootstrap>('/api/bootstrap');
          if (disposed) return;
          boot = value;
          config = JSON.stringify(value.config, null, 2);
        }
        const [execution, latest] = await Promise.all([api<Execution>('/api/execution'), api<RunsPage>('/api/runs?limit=5')]);
        if (disposed) return;
        current = execution;
        recent = latest.items;
        connected = true;
        if (execution.error) error = execution.error;
      } catch (failure) { if (!disposed) { connected = false; error = message(failure); } }
      finally { if (!disposed) timer = setTimeout(poll, 1200); }
    }
    poll();
    return () => { disposed = true; clearTimeout(timer); };
  });

  $effect(() => {
    const value = search;
    const timer = setTimeout(() => { query = value; offset = 0; }, 200);
    return () => clearTimeout(timer);
  });

  $effect(() => {
    const route = page, id = detailId, reload = refresh;
    const params = new URLSearchParams({ search: query, state: result === 'all' ? '' : result, offset: String(offset), limit: '20' });
    if (!boot || !['history', 'detail'].includes(route)) return;
    let disposed = false;
    let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      try {
        if (route === 'detail' && id) {
          const value = await api<Run>('/api/runs/' + encodeURIComponent(id));
          if (!disposed) item = value;
        } else {
          const value = await api<RunsPage>('/api/runs?' + params);
          if (!disposed) runs = value;
        }
      } catch (failure) { if (!disposed) error = message(failure); }
      finally { if (!disposed) timer = setTimeout(poll, 1200); }
    }
    poll();
    return () => { disposed = true; clearTimeout(timer); };
  });

  async function action(name: 'setup' | 'start' | 'stop') {
    busy = true;
    error = '';
    try {
      const parsed: unknown = name === 'setup' ? JSON.parse(config) : undefined;
      if (name === 'setup' && (!parsed || typeof parsed !== 'object' || Array.isArray(parsed))) throw new Error('实验参数必须是 JSON 对象');
      await api('/api/execution/' + name, name === 'setup' ? { config: parsed } : {});
      current = await api<Execution>('/api/execution');
    } catch (failure) { error = message(failure); }
    finally { busy = false; }
  }
</script>

<aside class="sidebar">
  <a class="brand" href="#console"><span class="brand-icon">L</span><span>Lia <b>Workbench</b></span></a>
  <div class="workspace-label">本机工作台</div>
  <nav aria-label="工作空间">
    <a href="#console" id="nav-console" class:active={page === 'console'} aria-current={page === 'console' ? 'page' : undefined}><span>▦</span>操作台</a>
    <a href="#history" id="nav-history" class:active={['history', 'detail'].includes(page)} aria-current={['history', 'detail'].includes(page) ? 'page' : undefined}><span>◷</span>运行历史</a>
    <a href="#rerun" id="nav-rerun" class:active={page === 'rerun'} aria-current={page === 'rerun' ? 'page' : undefined}><span>▷</span>Rerun</a>
    <a href="#agents" id="nav-agents" class:active={monitorPage} aria-current={monitorPage ? 'page' : undefined}><span>◎</span>Agent / 控制会话</a>
  </nav>
  <div class="sidebar-bottom"><span class="connection-dot"></span><span id="connection">{page === 'agent-recording' ? '只读记录回看' : monitorPage ? monitorConnection : connected ? '本地服务已连接' : boot ? '连接中断' : '正在连接'}</span><small>{monitorPage ? '独立监控 · 只读观察' : '实验独立运行 · 记录本地保存'}</small></div>
  {#if page === 'rerun' && error}<div class="sidebar-error" role="alert">{error}</div>{/if}
</aside>
<main class:rerun-only={page === 'rerun'}>
  {#if page === 'agents'}
    <header><span id="breadcrumb">工作空间 / Agent / 控制会话</span><span class="local-label">READ ONLY MONITOR</span></header>
    <AgentMonitor onconnection={value => monitorConnection = value} />
  {:else if page === 'agent-recording'}
    <header><span id="breadcrumb">工作空间 / Agent / 记录回看</span><span class="local-label">READ ONLY RECORDING</span></header>
    <section id="agent-recording" class="view">
      <a id="agent-recording-back" href="#agents" class="text-link">← Agent / 控制会话</a>
      <div class="page-heading"><div><h1>Agent 记录回看</h1><p id="agent-recording-id">Record ID · {agentRecordingId}</p></div></div>
      <div id="agent-recording-error" role="alert" hidden={!error}>{error}</div>
      {#key agentRecordingId}
        <section class="panel"><Viewer artifactUrl={'/api/monitor/recordings/' + encodeURIComponent(agentRecordingId) + '/records.rrd'} id="agent-recording-viewer" stampId="agent-recording-stamp" onerror={showError} /></section>
      {/key}
    </section>
  {:else if page === 'rerun'}
    {#key rerunId}<Viewer {api} runId={rerunId} id="rerun-viewer" stampId="rerun-stamp" onerror={showError} standalone />{/key}
  {:else}
    <header><span id="breadcrumb">工作空间 / {({ console: '操作台', history: '运行历史', detail: '运行详情' })[page]}</span><span class="local-label">LOCAL WORKSPACE</span></header>
    <div id="error" role="alert" hidden={!error}>{error}</div>
    {#if page === 'console'}
      <section id="console" class="view">
        <div class="page-heading"><div><div class="eyebrow">EXPERIMENT CONSOLE</div><h1>实验操作台</h1><p>配置实验，查看实时观测与执行状态。</p></div><span id="phase" class={'badge ' + current.phase}>{labels[current.phase] || current.phase}</span></div>
        <div class="console-grid">
          <section class="panel controls">
            <div class="panel-title">本次实验<span class="subtle">CONFIGURATION</span></div>
            <div class="experiment-label">实验定义<strong id="experiment-name">{boot ? boot.experiment || '仅浏览历史' : '未加载实验'}</strong></div>
            <Collapsible.Root open={true}>
              <Collapsible.Trigger id="config-toggle" class="disclosure">实验参数</Collapsible.Trigger>
              <Collapsible.Content><p class="hint">参数在准备时保存，运行中不会改变。</p><textarea id="config" bind:value={config} disabled={!inactive || busy} spellcheck="false" aria-label="实验参数"></textarea></Collapsible.Content>
            </Collapsible.Root>
            <div class="actions"><button id="setup" disabled={!boot?.experiment || !inactive || busy} class="secondary" onclick={() => action('setup')}>准备 Setup</button><button id="start" disabled={current.phase !== 'ready' || busy} class="primary" onclick={() => action('start')}>运行 Run <span>↗</span></button><button id="stop" disabled={!boot || inactive || busy} class="danger" onclick={() => action('stop')}>停止</button></div>
            <p class="hint" id="setup-hint">准备可能执行本体 reset。停止后会结束并保存本次记录。</p>
            <div class="divider"></div><dl class="facts"><dt>当前 Run</dt><dd id="active-run">{current.run_id?.slice(0, 12) || '—'}</dd><dt>资源清理</dt><dd id="cleanup">{current.phase === 'idle' ? '—' : current.cleanup_complete ? '已完成' : '未确认'}</dd><dt>最近记录</dt><dd id="last-record">{lastSequence == null ? '—' : '#' + lastSequence}</dd></dl>
            {#if current.run_id}<a id="active-link" class="text-link" href={'#run/' + current.run_id}>查看本次记录 →</a>{/if}
          </section>
          <section class="panel live-panel"><Viewer {api} runId={current.run_id} id="live" stampId="live-stamp" onerror={showError} onsequence={value => lastSequence = value} /></section>
        </div>
        <section class="panel recent"><div class="panel-title">最近记录<a href="#history" class="text-link">查看全部 →</a></div><div id="recent"><RunTable items={recent} /></div></section>
      </section>
    {:else if page === 'history'}
      <section id="history" class="view">
        <div class="page-heading"><div><div class="eyebrow">RUN HISTORY</div><h1>运行历史</h1><p>搜索本机记录，检查结果并回放实验。</p></div><span id="run-count" class="count">{runs.total} 次运行</span></div>
        <div class="toolbar">
          <input id="search" type="search" bind:value={search} placeholder="搜索名称、项目或 Run ID" aria-label="搜索历史">
          <Select.Root type="single" value={result} onValueChange={value => { result = value; offset = 0; }} items={results}>
            <Select.Trigger id="filter-state" class="secondary" aria-label="运行结果">{results.find(option => option.value === result)?.label} ▾</Select.Trigger>
            <Select.Portal><Select.Content class="select-content" sideOffset={6}><Select.Viewport>{#each results as option}<Select.Item value={option.value} label={option.label} class="select-item">{option.label}</Select.Item>{/each}</Select.Viewport></Select.Content></Select.Portal>
          </Select.Root>
          <button id="refresh" class="secondary" onclick={() => refresh++}>刷新</button>
        </div>
        <section class="panel"><div id="history-table"><RunTable items={runs.items} /></div><div class="pagination"><button id="previous" class="secondary" disabled={offset === 0} onclick={() => offset = Math.max(0, offset - 20)}>上一页</button><span id="page-label">{runs.total ? `${offset + 1}–${offset + runs.items.length} / ${runs.total}` : '0 / 0'}</span><button id="next" class="secondary" disabled={offset + 20 >= runs.total} onclick={() => offset += 20}>下一页</button></div></section>
      </section>
    {:else if page === 'detail'}
      <section id="detail" class="view">
        <a href="#history" class="text-link">← 运行历史</a>
        {#if item}
          <div class="page-heading"><div><div class="eyebrow" id="detail-project">{item.project}</div><h1 id="detail-name">{item.name}</h1><p id="detail-id">{item.id}</p></div><a id="download" class="button secondary" hidden={item.storage !== 'complete'} href={'/api/runs/' + encodeURIComponent(item.id) + '/download'}>下载原始记录 ↓</a></div>
          <div id="detail-facts" class="summary-grid">{#each [['运行结果', labels[item.execution?.phase || item.state] || item.state], ['记录完整性', item.storage === 'complete' ? '完整' : '未完成'], ['创建时间', time(item.created_at_ns)], ['资源清理', item.execution ? item.execution.cleanup_complete ? '已完成' : '未确认' : '由外部脚本管理']] as [name, value]}<div class="summary-card"><span>{name}</span><strong>{value}</strong></div>{/each}</div>
          <a id="detail-rerun" class="text-link" href={'#rerun/' + item.id}>在 Rerun 页打开 →</a>
          {#key detailId}
            <section class="panel"><Viewer {api} runId={detailId} id="history-viewer" stampId="history-stamp" onerror={showError} bind:this={historyViewer} /></section>
            <Review {api} runId={item.id} onseek={sequence => historyViewer?.seek(sequence)} onerror={showError} />
          {/key}
          <Collapsible.Root class="panel config-detail"><Collapsible.Trigger class="disclosure">配置与元数据</Collapsible.Trigger><Collapsible.Content><pre id="detail-config">{JSON.stringify({ config: item.config, metadata: item.metadata, execution: item.execution, error: item.error }, null, 2)}</pre></Collapsible.Content></Collapsible.Root>
        {/if}
      </section>
    {/if}
    <footer>本机记录 · 原始数据保留 <span id="root-path">{boot?.root || ''}</span></footer>
  {/if}
</main>
