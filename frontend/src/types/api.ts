/**
 * Strict TypeScript contracts aligned with CyberPredict AI FastAPI schemas.
 * Sources:
 *  - backend/api/routes.py
 *  - backend/api/live_routes.py
 *  - backend/api/schemas.py
 *  - backend/live/monitor.py & rules.py & anomaly.py
 *  - backend/mitre/mitre_mapper.py & mitre_kb.json
 *  - backend/explainability/explainer.py
 *  - backend/forecasting/forecaster.py
 */

export type SeverityLevel = 'CRITICAL' | 'HIGH' | 'MEDIUM' | 'LOW';
export type AlertLifecycle = 'ACTIVE' | 'RESOLVED' | 'HISTORICAL';
export type RiskLevel = 'CRITICAL' | 'HIGH' | 'ELEVATED' | 'LOW';
export type AiPredictionLabel = 'NORMAL' | 'ATTACK' | 'UNSUPPORTED';
export type ForecastArch = 'gru' | 'lstm' | 'transformer';
export type ForecastProtocol = 'cross_day' | 'within_block';

export interface HealthResponse {
  status: string;
  project: string;
  offline_ready: boolean;
  device: string;
  python: string;
  torch: string;
  sklearn: string;
  xgboost: string | null;
  shap: string | null;
  memory_total_mb: number | null;
  memory_available_mb: number | null;
  trained_temporal_checkpoints: string[];
  trained_detection_models: string[];
  datasets_ready: {
    cicids2017_windows: boolean;
    cicids2017_flows: boolean;
    ton_iot_static: boolean;
  };
}

export interface DetectionMetrics {
  accuracy?: number;
  precision?: number;
  recall?: number;
  f1?: number;
  roc_auc?: number;
  pr_auc?: number;
}

export interface TemporalSummaryMetrics {
  model: string;
  avg_f1: number;
  avg_pr_auc: number;
  avg_roc_auc?: number;
  avg_brier: number;
  avg_ece?: number;
  avg_intensity_mae: number;
}

export interface LiveForecastPreview {
  timestamp: string;
  session_name: string;
  current_stage: string;
  peak_future_probability: number;
  any_attack_nextK_probability: number;
  overall_risk_level: RiskLevel;
  progression_chain: string[];
  model_arch: string;
}

export interface OverviewResponse {
  total_flows_analyzed: number;
  total_attack_flows: number;
  total_benign_flows: number;
  attack_rate: number;
  total_windows_1min: number;
  attack_windows: number;
  ton_iot_clean_rows: number;
  global_labels: Record<string, number>;
  stage_window_counts: Record<string, number>;
  stage_flow_counts: Record<string, number>;
  best_detection: { model: string; metrics: DetectionMetrics } | null;
  best_temporal_forecast: TemporalSummaryMetrics | null;
  baseline_xgb_forecast: Record<string, any> | null;
  live_forecast_preview: LiveForecastPreview | null;
  temporal_caveats: string[];
}

export interface DatasetSession {
  session_id: number;
  file: string;
  valid_rows: number;
  attack_rows: number;
  min_timestamp: string;
  max_timestamp: string;
}

export interface DatasetEntry {
  id: 'cicids2017' | 'ton_iot' | string;
  name: string;
  role: string;
  is_temporal_suitable: boolean;
  resolution?: string;
  valid_rows?: number;
  window_count?: number;
  attack_flows?: number;
  attack_rate?: number;
  sessions?: DatasetSession[];
  labels?: Record<string, number>;
  nan_counts?: Record<string, number>;
  inf_counts?: Record<string, number>;
  caveats?: string[];
  rare_class_limitations?: Record<string, any>;
  ordering_warning?: string;
  raw_rows?: number;
  clean_rows?: number;
  duplicates_removed?: number;
  attack_types?: Record<string, number>;
  numeric_features?: string[];
  categorical_features?: string[];
  excluded_columns?: string[];
}

export interface DatasetsResponse {
  datasets: DatasetEntry[];
  uploads: { name: string; size_bytes: number }[];
}

export interface UploadDatasetResponse {
  status: string;
  summary: {
    filename: string;
    size_bytes: number;
    type: string;
    columns?: string[];
    preview_rows?: number;
    has_timestamp_candidate?: boolean;
    missing_in_preview?: Record<string, number>;
  };
}

export interface PreprocessStatusResponse {
  status: string;
  runtime_seconds: number;
  peak_rss_mb: number;
  cicids_valid_rows: number;
  cicids_windows: number;
  ton_iot_clean_rows: number;
  message: string;
}

export interface TrafficPoint {
  window_index: number;
  timestamp: string;
  session_id: number;
  session_name: string;
  day_index: number;
  flow_count: number;
  benign_count: number;
  attack_count: number;
  attack_ratio: number;
  is_attack_window: number;
  active_stage: string;
  dominant_label: string;
  flow_bytes_s_mean: number;
  flow_pkts_s_mean: number;
  dst_port_entropy: number;
  unique_dst_ports: number;
  syn_rate: number;
  rst_rate: number;
  y_any_attack_nextK: number | null;
}

export interface TrafficTimelineResponse {
  total_points: number;
  available_sessions: string[];
  points: TrafficPoint[];
}

export interface DetectionSample {
  sample_index: number;
  timestamp: string;
  session_id: number;
  dst_port: number;
  protocol: number;
  flow_duration: number;
  flow_bytes_s: number;
  flow_pkts_s: number;
  true_label: string;
  true_stage: string;
  attack_probability: number;
  predicted_binary: 'ATTACK' | 'BENIGN';
  predicted_stage: string;
  stage_confidence: number;
  is_correct: boolean;
}

export interface DetectionSamplesResponse {
  model_binary: string;
  model_stage: string;
  total_available: number;
  samples: DetectionSample[];
}

export interface MitreTechniqueCandidate {
  attack_category: string;
  technique_id: string;
  technique_name: string;
  tactic: string;
  confidence_score: number;
  confidence_level: 'HIGH' | 'MEDIUM' | 'LOW';
  required_indicators: string[];
  observed_indicators: string[];
  limitations: string;
}

export interface MitreStageMappingResponse {
  stage: string;
  assigned: boolean;
  reason?: string;
  confidence_score?: number;
  techniques: MitreTechniqueCandidate[];
}

export interface DetectFlowResponse {
  dataset: string;
  kind?: string;
  model_binary?: string;
  model_stage?: string;
  model?: string;
  timestamp?: string | null;
  true_label?: string | null;
  true_stage?: string | null;
  attack_probability: number;
  predicted_label: 'ATTACK' | 'BENIGN';
  predicted_stage?: string;
  stage_probabilities?: Record<string, number>;
  mitre_mapping?: MitreStageMappingResponse;
  warning?: string;
}

export interface ForecastHistoryPoint {
  timestamp: string;
  flow_count: number;
  attack_ratio: number;
  is_attack_window: number;
  active_stage: string;
  dominant_label: string;
}

export interface ForecastStep {
  step: string;
  horizon_min: number;
  timestamp: string | null;
  attack_probability: number;
  uncalibrated_probability: number;
  risk_level: RiskLevel;
  forecast_intensity: number;
  predicted_stage: string;
  stage_probabilities: Record<string, number>;
  actual_attack: number | null;
  actual_ratio: number | null;
  actual_stage: string | null;
}

export interface TemporalAttentionPoint {
  offset_min: number;
  timestamp: string;
  weight: number;
}

export interface FeatureSaliencyPoint {
  feature: string;
  contribution: number;
}

export interface ForecastResponse {
  model_arch: string;
  protocol: ForecastProtocol;
  temperature: number;
  confidence_basis: string;
  history_length_required: number;
  history_available_minutes: number;
  sufficient_history: boolean;
  is_padded: boolean;
  forecast_horizon_minutes: number;
  window_index: number;
  timestamp: string;
  session_name: string;
  current_state: {
    flow_count: number;
    attack_count: number;
    attack_ratio: number;
    is_attack_window: number;
    dominant_label: string;
    active_stage: string;
    dst_port_entropy: number;
    unique_dst_ports: number;
    syn_rate: number;
    rst_rate: number;
  };
  summary: {
    peak_future_probability: number;
    any_attack_nextK_probability: number;
    overall_risk_level: RiskLevel;
    progression_chain: string[];
  };
  history: ForecastHistoryPoint[];
  forecast_steps: ForecastStep[];
  temporal_attention: TemporalAttentionPoint[];
  feature_saliency: FeatureSaliencyPoint[];
  mitre_forecast_mapping?: MitreStageMappingResponse;
  caveat: string;
}

export interface DemoEvent {
  window_index: number;
  title: string;
  description: string;
  timestamp: string;
  session_name: string;
  active_stage: string;
  dominant_label: string;
  attack_ratio: number;
  flow_count: number;
}

export interface ModelMetricsResponse {
  detection_baselines: Record<string, any> | null;
  forecast_baselines: Record<string, any> | null;
  temporal_models: Record<string, any> | null;
  calibration: Record<string, any> | null;
  stage_order: string[];
}

export interface ShapGlobalFeature {
  feature: string;
  mean_abs_shap: number;
  relative_importance: number;
}

export interface ShapLocalContribution {
  feature: string;
  shap_value: number;
  feature_value: number | null;
  direction: 'increases_risk' | 'decreases_risk';
}

export interface ShapLocalExample {
  example_id: number;
  timestamp: string;
  true_label: string;
  stage: string;
  predicted_attack_prob: number;
  base_value: number;
  top_contributions: ShapLocalContribution[];
}

export interface ExplainabilityResponse {
  phase: number;
  detection_model: string;
  detection_shap_method: string;
  n_detection_samples_explained: number;
  global_detection_shap: ShapGlobalFeature[];
  local_flow_examples: ShapLocalExample[];
  forecast_shap_method: string;
  global_forecast_shap_t1: ShapGlobalFeature[];
}

export interface ExplainFlowResponse {
  model_name: string;
  predicted_attack_prob: number;
  predicted_label: 'ATTACK' | 'BENIGN';
  base_value: number;
  top_contributions: ShapLocalContribution[];
  true_label?: string;
  timestamp?: string;
}

export interface MitreKbMapping {
  attack_category: string;
  stage: string;
  dataset: 'CIC-IDS2017' | 'ToN-IoT' | string;
  technique_id: string;
  technique_name: string;
  tactic: string;
  required_indicators: string[];
  limitations: string;
}

export interface MitreAllResponse {
  version: string;
  total_mappings: number;
  mappings: MitreKbMapping[];
}

export interface LiveMitreMapping {
  alert_id: string;
  source_type: string;
  detection_category: string;
  traffic_direction: string;
  source_ip: string;
  destination_ip: string;
  technique_id: string;
  technique_name: string;
  tactic: string;
  explanation: string;
  evidence: string[];
  confidence_level: 'HIGH' | 'MEDIUM' | 'LOW';
  limitations: string;
}

export interface LiveMitreResponse {
  total_mappings: number;
  mappings: LiveMitreMapping[];
  note: string;
}

export interface TrainInfoResponse {
  status: string;
  message: string;
  commands?: Record<string, string>;
}

export interface NetworkInterface {
  name: string;
  kind: string;
  state: string;
  is_up: boolean;
  ipv4?: string[];
  ipv6?: string[];
  mac?: string;
}

export interface LiveInterfacesResponse {
  interfaces: NetworkInterface[];
  capture_backend: {
    available?: boolean;
    tool?: string;
    path?: string;
    message?: string;
    [key: string]: any;
  };
}

export interface RuleConfig {
  port_scan_min_ports: number;
  port_scan_window_s: number;
  min_conn_attempts: number;
  repeated_attempt_threshold: number;
  common_port_repeated_threshold: number;
  configured_dns_tcp_threshold: number;
  high_freq_conn_threshold: number;
  high_freq_single_dst_threshold: number;
  high_freq_common_dst_threshold: number;
  high_freq_min_distinct_ports: number;
  failed_conn_rst_threshold: number;
  syn_timeout_s: number;
  syn_anomaly_min_attempts: number;
  syn_anomaly_unanswered_ratio: number;
  abnormal_bytes_per_sec_threshold: number;
  alert_cooldown_s: number;
}

export interface RuleAlertEvidence {
  rule_name?: string;
  pattern_subtype?: string;
  traffic_direction?: string;
  distinct_dst_ports?: number;
  distinct_dst_ips?: number;
  ports_sample?: number[];
  syn_attempts?: number;
  connection_attempts?: number;
  syn_retransmits?: number;
  successful_connections?: number;
  refused_connections?: number;
  rejected_connections?: number;
  failed_attempts?: number;
  timeout_connections?: number;
  window_seconds?: number;
  window_capped?: boolean;
}

export interface LiveAlert {
  alert_id: string;
  timestamp: string;
  last_seen?: string;
  resolved_at?: string | null;
  detection_method: string;
  status: string;
  severity: SeverityLevel | string;
  detection_category: string;
  pattern_subtype?: string;
  traffic_direction?: string;
  source_ip: string;
  destination_ip: string;
  destination_port?: number | null;
  distinct_dst_ports: number;
  ports_sample?: number[];
  syn_attempts?: number;
  connection_attempts?: number;
  syn_retransmits?: number;
  successful_connections?: number;
  refused_connections?: number;
  timeout_connections?: number;
  suppressed_duplicates?: number;
  detection_reason: string;
  active: boolean;
  lifecycle: AlertLifecycle;
  evidence?: RuleAlertEvidence;
}

export interface RuleDiagnostics {
  syn_retransmits_deduplicated: number;
  reset_after_open_ignored: number;
  midstream_rst_ignored: number;
  suppressed_duplicate_updates: number;
}

export interface LiveAlertsResponse {
  method: string;
  rolling_window_s: number;
  active_alert_count: number;
  resolved_alert_count: number;
  cumulative_alert_count: number;
  rolling_suspicious_flow_count: number;
  cumulative_suspicious_flow_count: number;
  rolling_category_counts: Record<string, number>;
  category_counts: Record<string, number>;
  diagnostics: RuleDiagnostics;
  alerts: LiveAlert[];
}

export interface LiveTimeseriesPoint {
  timestamp: string;
  label: string;
  download_mbps: number;
  upload_mbps: number;
  bytes_per_sec: number;
  incoming_bytes_per_sec: number;
  incoming_packets_per_sec: number;
  unrelated_packets_per_sec: number;
  packets_per_sec: number;
  active_flows: number;
  normal_flows_sec: number;
  attack_flows_sec: number;
  suspicious_flows_sec: number;
}

export interface SupportedFlowFeatures {
  flow_duration_ms: number;
  fwd_packets: number;
  bwd_packets: number;
  fwd_bytes: number;
  bwd_bytes: number;
  flow_bytes_per_s: number;
  flow_packets_per_s: number;
  fwd_pkt_len_mean: number;
  syn_flag_count: number;
  ack_flag_count: number;
  rst_flag_count: number;
  fin_flag_count: number;
  init_win_bytes_fwd: number;
  [key: string]: number;
}

export interface LiveFlowRecord {
  flow_id: string;
  timestamp: string;
  src_ip: string;
  dst_ip: string;
  src_port: number;
  dst_port: number;
  protocol: string;
  tcp_flags?: string;
  packets: number;
  bytes: number;
  ai_prediction: AiPredictionLabel | string;
  confidence?: number | null;
  stage?: string | null;
  ood_flag?: boolean;
  reason?: string | null;
  rule_suspicious?: boolean;
  rule_categories?: string[];
  supported_features?: SupportedFlowFeatures | null;
}

export interface AnomalyStatus {
  model: string;
  implemented: boolean;
  trained: boolean;
  active: boolean;
  status: string;
  expected_input?: string;
  description: string;
}

export interface LabConfig {
  preferred_interface: string;
  active_interface?: string | null;
  target_ip: string | null;
  rolling_window_s: number;
  authorized_lab_ips: string[];
  wifi_visibility_note?: string;
}

export interface LiveStatusSnapshot {
  running: boolean;
  interface: string | null;
  target_ip: string | null;
  rolling_window_s: number;
  uptime_seconds: number;
  last_error: string | null;
  capture_backend: Record<string, any> | null;
  lab_config: LabConfig;
  wifi_visibility_note: string;
  anomaly_detection: AnomalyStatus;
  observed: {
    download_mbps: number;
    upload_mbps: number;
    bytes_per_sec: number;
    incoming_bytes_per_sec: number;
    packets_per_sec: number;
    active_flows: number;
    total_unique_flows_seen: number;
    total_rx_bytes: number;
    total_tx_bytes: number;
    incoming_to_host_bytes: number;
    incoming_to_host_packets: number;
    unrelated_lan_packets: number;
    target_ips: string[];
    total_packets: number;
    protocol_counts: Record<string, number>;
    dns_packets: number;
    connection_states: {
      established: number;
      refused: number;
      syn_pending: number;
      syn_timeout: number;
      other: number;
    };
    top_source_ips: { ip: string; packets: number }[];
    top_destination_ports: { port: number; packets: number }[];
    evicted_flows: number;
  };
  ai_classification: {
    source: string;
    rolling: {
      ai_classified_flows: number;
      ai_normal_flows: number;
      ai_attack_flows: number;
      ai_unavailable_flows: number;
      ai_attack_ratio_pct: number | null;
      ai_normal_ratio_pct: number | null;
      ood_flows: number;
      ood_rate_pct: number | null;
      attack_categories: Record<string, number>;
    };
    cumulative: {
      ai_classified_flows: number;
      ai_normal_flows: number;
      ai_attack_flows: number;
      ai_unavailable_flows: number;
      ai_attack_ratio_pct: number | null;
      ai_normal_ratio_pct: number | null;
      ood_flows: number;
      ood_rate_pct: number | null;
      attack_categories: Record<string, number>;
    };
  };
  rule_detection: {
    method: string;
    config: RuleConfig;
    configured_dns_servers: string[];
    rolling_window_s: number;
    active_alert_count: number;
    resolved_alert_count: number;
    cumulative_alert_count: number;
    rolling_suspicious_flow_count: number;
    cumulative_suspicious_flow_count: number;
    rolling_category_counts: Record<string, number>;
    category_counts: Record<string, number>;
    diagnostics: RuleDiagnostics;
    alerts: LiveAlert[];
    rolling_alerts: LiveAlert[];
  };
  suspicious_metrics: {
    formula_suspicious_rate: string;
    formula_ai_attack_ratio: string;
    rolling: Record<string, any>;
    cumulative: Record<string, any>;
  };
  ood_warning: boolean;
  timeseries: LiveTimeseriesPoint[];
  recent_flows: LiveFlowRecord[];
  model_compatibility: Record<string, any> | null;
  integrity_note: string;
}

export interface LiveLogEntry {
  timestamp: string;
  level: string;
  component: string;
  message: string;
}

export interface LiveForecastReadiness {
  ready_for_live_gru: boolean;
  available_live_minutes: number;
  required_history_minutes: number;
  reason: string;
  [key: string]: any;
}
