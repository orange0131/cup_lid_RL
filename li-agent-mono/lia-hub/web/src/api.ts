import type { Api, Bootstrap, MonitorCall, MonitorEvent, MonitorEvents, MonitorSnapshot } from './types';

export function createApi(): Api {
  let token = '';
  return async <T>(path: string, body?: Record<string, unknown>): Promise<T> => {
    const options = body === undefined ? {} : {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-Workbench-Token': token },
      body: JSON.stringify(body),
    };
    const response = await fetch(path, options);
    const value = await response.json();
    if (!response.ok) throw new Error(value.error || response.statusText);
    if (path === '/api/bootstrap') token = (value as Bootstrap).token;
    return value as T;
  };
}

export const labels: Record<string, string> = { idle: '未开始', preparing: '准备中', ready: '已准备', running: '运行中', stopping: '停止中', finished: '正常结束', failed: '失败', cancelled: '已取消', lost: '已失联', closed: '已关闭', unknown: '未知' };
export function time(ns: number): string {
  return ns ? new Date(ns / 1e6).toLocaleString('zh-CN', { hour12: false }) : '—';
}
export function message(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

const sourceKey = (value: { source: string; source_instance_id?: string; source_session_id?: string }) => JSON.stringify([value.source, value.source_instance_id, value.source_session_id]);
const toolKey = (event: MonitorEvent) => sourceKey(event) + ':' + event.correlation.tool_call_id;

export function mergeMonitor(snapshot: MonitorSnapshot, page: MonitorEvents): MonitorSnapshot {
  const incoming = page.events.filter(event => event.cursor > snapshot.cursor);
  const events = [...new Map([...snapshot.calls.flatMap(call => call.events), ...snapshot.events, ...incoming].map(event => [event.cursor, event])).values()].sort((a, b) => a.cursor - b.cursor).slice(-2048);
  const links = new Map(events.filter(event => event.correlation.tool_call_id && event.correlation.call_id).map(event => [toolKey(event), event.correlation.call_id!]));
  const calls = new Map<string, MonitorCall>();
  for (const event of events) {
    const correlation = event.correlation;
    const callId = correlation.call_id || links.get(toolKey(event)) || null;
    const key = callId || (correlation.tool_call_id ? toolKey(event) : null);
    if (!key) continue;
    const call = calls.get(key) || { key, call_id: callId, events: [] };
    call.events.push(event);
    if (event.source === 'lia' && correlation.operation_id) call.operation_id = correlation.operation_id;
    calls.set(key, call);
  }
  const sources = snapshot.sources.map(source => ({ ...source, field_sequences: { ...source.field_sequences } }));
  for (const event of incoming) {
    if (event.source === 'lia' || !event.source_instance_id || !event.source_session_id) continue;
    let source = sources.find(source => sourceKey(source) === sourceKey(event));
    if (!source) {
      source = { source: event.source, source_instance_id: event.source_instance_id, source_session_id: event.source_session_id, status: 'unknown', source_sequence: null, field_sequences: {}, last_received_at: event.received_at };
      sources.push(source);
    }
    source.last_received_at = event.received_at;
    source.stale = false;
    source.ordering_unknown = event.source_sequence == null;
    if (['task.status', 'task.progress', 'task.result'].includes(event.type)) {
      const field = event.type.split('.')[1];
      const previous = source.field_sequences[field];
      if (event.source_sequence != null && previous != null && event.source_sequence < previous) continue;
      if (event.source_sequence != null) {
        source.source_sequence = Math.max(source.source_sequence ?? 0, event.source_sequence);
        source.field_sequences[field] = event.source_sequence;
      }
      if (event.type === 'task.status' && typeof event.data.status === 'string') source.status = event.data.status;
      if (event.type === 'task.progress') source.progress = event.data;
      if (event.type === 'task.result') source.result = event.data;
    }
  }
  return { ...snapshot, cursor: Math.max(snapshot.cursor, page.cursor), sources, calls: [...calls.values()], events: events.slice(-100), external_progress: sources.length ? 'connected' : 'not_connected' };
}

export function watchMonitor(update: (snapshot: MonitorSnapshot | null, connection: string, error: string, gap: string) => void): () => void {
  let snapshot: MonitorSnapshot | null = null;
  let stream: EventSource | undefined;
  let timer: ReturnType<typeof setTimeout>;
  let disposed = false, generation = 0, gap = '', connection = '正在连接', error = '';
  const controller = new AbortController();
  const publish = () => { if (!disposed) update(snapshot, connection, error, gap); };
  const get = async <T>(path: string): Promise<T> => {
    const response = await fetch(path, { signal: AbortSignal.any([controller.signal, AbortSignal.timeout(10000)]) });
    if (!response.ok) throw new Error(`监控请求失败 (${response.status})`);
    return response.json();
  };
  const query = () => new URLSearchParams({ after: String(snapshot?.cursor || 0), epoch: snapshot?.epoch || '' });
  function apply(page: MonitorEvents): boolean {
    if (page.projection_dropped) gap = `实时投影丢弃了 ${page.projection_dropped} 个通知；当前快照可继续订阅，历史完整性未确认。`;
    if (!snapshot || page.gap || page.epoch !== snapshot.epoch) {
      gap = '事件存在缺口或服务已重启；已请求重建快照，缺失区间无法由实时窗口补齐。';
      publish();
      return false;
    }
    snapshot = mergeMonitor(snapshot, page);
    return true;
  }
  async function connect(recover = false) {
    const version = ++generation;
    stream?.close();
    clearTimeout(timer);
    try {
      if (recover && snapshot) {
        let page: MonitorEvents;
        do {
          page = await get<MonitorEvents>('/api/monitor/events?' + query());
          if (disposed || version !== generation) return;
          if (!apply(page)) break;
        } while (page.more);
      }
      const fresh = await get<MonitorSnapshot>('/api/monitor/snapshot');
      if (disposed || version !== generation) return;
      if (snapshot && (fresh.epoch !== snapshot.epoch || fresh.earliest_cursor > snapshot.cursor + 1)) gap = '事件存在缺口或服务已重启；已重建快照，历史完整性未确认。';
      snapshot = fresh;
      if (fresh.projection_dropped) gap = `实时投影丢弃了 ${fresh.projection_dropped} 个通知；当前快照可继续订阅，历史完整性未确认。`;
      error = '';
      connection = '实时连接中';
      publish();
      stream = new EventSource('/api/monitor/stream?' + query());
      stream.onopen = () => { if (disposed || version !== generation) return; connection = '实时已连接'; publish(); };
      stream.addEventListener('update', event => {
        if (disposed || version !== generation) return;
        try {
          if (!apply(JSON.parse((event as MessageEvent).data))) { retry(new Error('实时事件存在缺口；正在重建快照。')); return; }
          connection = '实时已连接';
          error = '';
          publish();
        } catch (failure) { retry(failure); }
      });
      stream.onerror = () => { if (!disposed && version === generation) retry(new Error('实时连接中断，保留最后状态；正在按游标恢复。')); };
      timer = setTimeout(() => void connect(true), 5000);
    } catch (failure) { if (!disposed && version === generation) retry(failure); }
  }
  function retry(failure: unknown) {
    generation++;
    stream?.close();
    clearTimeout(timer);
    connection = '连接中断 · 状态可能陈旧';
    error = message(failure);
    publish();
    timer = setTimeout(() => void connect(true), 1500);
  }
  void connect();
  return () => { disposed = true; generation++; stream?.close(); clearTimeout(timer); controller.abort(); };
}

export function monitorUrl(value: unknown): string | undefined {
  if (typeof value !== 'string' || !value) return;
  try {
    const url = new URL(value, location.href);
    if (['http:', 'https:'].includes(url.protocol)) return url.href;
  } catch { return; }
}
