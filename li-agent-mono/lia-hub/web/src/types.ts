export type Json = null | boolean | number | string | Json[] | { [key: string]: Json };
export interface Execution {
  phase: string;
  run_id?: string | null;
  cleanup_complete?: boolean;
  error?: string | null;
}
export interface Bootstrap {
  token: string;
  root: string;
  experiment: string | null;
  config: Record<string, Json>;
}
export interface Run {
  id: string;
  name: string;
  project: string;
  state: string;
  storage: string;
  created_at_ns: number;
  execution?: Execution;
  config?: Json;
  metadata?: Json;
  error?: Json;
}
export interface RunsPage { items: Run[]; total: number }
export interface Visualization {
  state: string;
  source_url?: string;
  error?: string;
  processed?: number;
  dropped?: number;
  last_sequence?: number;
}
export interface ReviewSummary {
  generated_at_ns: number;
  outcomes: Record<string, string | boolean | null>;
  counts: Record<string, number>;
  errors: Json[];
  stages: { stage?: string; operation_id?: string; status: string; start_sequence?: number; end_sequence?: number }[];
  artifacts: { path: string }[];
}
export interface ReviewResult {
  status?: { state: string; error?: string };
  summary?: ReviewSummary;
}
export interface EventsPage {
  items: { sequence: number; data: { event?: string; stage?: string; action_meta?: { stage?: string }; [key: string]: unknown } }[];
  has_more: boolean;
}
export type Api = <T>(path: string, body?: Record<string, unknown>) => Promise<T>;
export type ReportError = (message: string) => void;

export interface MonitorEvent {
  cursor: number;
  source: string;
  type: string;
  source_instance_id?: string;
  source_session_id?: string;
  source_event_id?: string;
  source_sequence?: number;
  timestamp?: string | null;
  received_at: number;
  recording_id?: string;
  correlation: Record<string, string | null>;
  data: Record<string, Json>;
}
export interface MonitorSource {
  source: string;
  source_instance_id: string;
  source_session_id: string;
  status: string | null;
  source_sequence: number | null;
  field_sequences?: Record<string, number>;
  last_received_at: number;
  ordering_unknown?: boolean;
  stale?: boolean;
  progress?: Json;
  result?: Json;
}
export interface MonitorCall {
  key: string;
  call_id: string | null;
  operation_id?: string;
  events: MonitorEvent[];
}
export interface MonitorSession {
  session_id: string;
  robot_id: string;
  phase: string;
  prepared?: boolean;
  stop_confirmed?: boolean | null;
  lease_remaining_s?: number;
  [key: string]: Json | undefined;
}
export interface MonitorSnapshot {
  history_url?: string;
  projection_dropped?: number;
  recovery_scope?: string;
  epoch: string;
  cursor: number;
  earliest_cursor: number;
  sources: MonitorSource[];
  calls: MonitorCall[];
  events: MonitorEvent[];
  external_progress: string;
  sessions: MonitorSession[];
  recording: Record<string, Json>;
}
export interface MonitorEvents {
  projection_dropped?: number;
  events: MonitorEvent[];
  cursor: number;
  epoch: string;
  gap: boolean;
  more: boolean;
}
export interface MonitorObservation {
  positions?: Record<string, number>;
  source_time?: number | null;
  clock_id?: string;
  synchronized?: boolean;
  images: { camera: string; url?: string; source_time?: number | null; clock_id?: string }[];
}
