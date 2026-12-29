"""Unit & integration tests for Madhu's ML detection, forecasting, evaluation & registry improvements.

Uses small deterministic synthetic fixtures so every test runs cleanly offline
without requiring the multi-gigabyte raw CIC-IDS2017 / ToN-IoT archives.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend.models.registry import (
    EXPERIMENTAL_CONTEXT,
    REGISTRY_SCHEMA_VERSION,
    binary_entropy,
    build_model_metadata,
    classify_confidence_band,
    compute_file_sha256,
    compute_schema_hash,
    inspect_existing_models,
    load_model_metadata,
    multiclass_entropy,
    save_model_metadata,
    summarize_prediction_confidence,
    validate_feature_vector_schema,
)


def test_registry_confidence_and_schema_validation(tmp_path: Path) -> None:
    artifact = tmp_path / "dummy_model.joblib"
    artifact.write_bytes(b"cyberpredict-test-bytes")

    sha = compute_file_sha256(artifact)
    assert len(sha) == 64

    feats = ["Destination Port", "Protocol", "Flow Duration"]
    meta = build_model_metadata(
        model_id="test_det",
        task="binary_intrusion_detection",
        dataset="CIC-IDS2017",
        model_name="HistGradientBoosting",
        artifact_path=artifact,
        feature_columns=feats,
        protocol="static_test",
        optimal_threshold=0.42,
    )
    assert meta["schema_version"] == REGISTRY_SCHEMA_VERSION
    assert meta["artifact_sha256"] == sha
    assert meta["feature_schema_hash"] == compute_schema_hash(feats)
    assert meta["evaluation_context"] == EXPERIMENTAL_CONTEXT

    sidecar = save_model_metadata(artifact, meta)
    assert sidecar.exists()
    loaded = load_model_metadata(artifact)
    assert loaded is not None and loaded["model_id"] == "test_det"

    # Schema validation rejects missing columns
    missing, extra = validate_feature_vector_schema(
        {"Destination Port": 80, "Protocol": 6, "Flow Duration": 100, "extra_col": 1},
        feats,
    )
    assert missing == [] and extra == ["extra_col"]
    with pytest.raises(ValueError, match="Missing"):
        validate_feature_vector_schema({"Destination Port": 80}, feats)

    # Confidence summary & entropy checks
    assert binary_entropy(0.5) == pytest.approx(1.0, abs=1e-4)
    assert binary_entropy(0.9999) < 0.01
    assert multiclass_entropy([0.5, 0.5]) == pytest.approx(1.0, abs=1e-4)
    assert classify_confidence_band(0.96, 0.46, is_ood=False) == "HIGH"
    assert classify_confidence_band(0.96, 0.46, is_ood=True) == "LOW_OOD"

    cs = summarize_prediction_confidence(
        attack_probability=0.92,
        threshold=0.5,
        is_ood=False,
        stage_probabilities={"Benign": 0.05, "DoS_DDoS": 0.95},
    )
    assert cs["predicted_class"] == "ATTACK"
    assert cs["confidence_band"] == "HIGH"
    assert "stage_entropy_normalized" in cs


def test_registry_inspects_existing_repo_models() -> None:
    reg = inspect_existing_models()
    assert reg["registry_schema_version"] == REGISTRY_SCHEMA_VERSION
    assert reg["evaluation_context"] == EXPERIMENTAL_CONTEXT
    assert reg["total_models"] >= 10
    assert len(reg["detection_models"]) >= 4
    assert len(reg["forecasting_models"]) >= 6
    # Ensure ToN-IoT is strictly flagged non-temporal
    ton_models = [m for m in reg["detection_models"] if m["dataset"] == "ToN-IoT"]
    assert ton_models and all(m["is_temporal_suitable"] is False for m in ton_models)


def test_cicids_parser_negative_anomalies_and_duplicates() -> None:
    from backend.preprocessing.cicids_parser import (
        audit_and_sanitize_negative_anomalies,
        compute_content_duplicate_mask,
        identify_constant_columns,
    )

    df = pd.DataFrame(
        {
            "Flow Duration": [100.0, -5.0, 200.0],
            "Flow Bytes/s": [50.0, -1.0, 50.0],
            "Init_Win_bytes_forward": [-1.0, 64240.0, -1.0],
            "Bwd Avg Bulk Rate": [0.0, 0.0, 0.0],
        }
    )
    cleaned, neg_counts = audit_and_sanitize_negative_anomalies(df.copy(), sanitize_to_nan=True)
    assert neg_counts["Flow Duration"] == 1
    assert neg_counts["Flow Bytes/s"] == 1
    assert np.isnan(cleaned.loc[1, "Flow Duration"])
    # Legitimate TCP window sentinel -1 MUST be preserved!
    assert cleaned.loc[0, "Init_Win_bytes_forward"] == -1.0
    assert "Bwd Avg Bulk Rate" in identify_constant_columns(df, list(df.columns))

    dup_df = pd.DataFrame({"a": [1, 2, 1], "b": [10, 20, 10]})
    mask, seen = compute_content_duplicate_mask(dup_df, ["a", "b"])
    assert mask.tolist() == [False, False, True]
    assert len(seen) == 2


def test_ton_iot_preprocessing_synthetic(tmp_path: Path) -> None:
    from backend.preprocessing.ton_iot_pipeline import run_ton_iot_preprocessing

    rows = [
        {
            "src_ip": "10.0.0.1", "src_port": 45000, "dst_ip": "10.0.0.2", "dst_port": 80,
            "proto": "tcp", "service": "http", "duration": "0.5", "src_bytes": "500", "dst_bytes": "1500",
            "conn_state": "SF", "missed_bytes": 0, "src_pkts": 5, "src_ip_bytes": 700, "dst_pkts": 6, "dst_ip_bytes": 1700,
            "dns_query": "-", "dns_qclass": 0, "dns_qtype": 0, "dns_rcode": 0, "dns_AA": "-", "dns_RD": "-", "dns_RA": "-", "dns_rejected": "-",
            "ssl_version": "-", "ssl_cipher": "-", "ssl_resumed": "-", "ssl_established": "-", "ssl_subject": "-", "ssl_issuer": "-",
            "http_trans_depth": "-", "http_method": "GET", "http_uri": "/index", "http_version": "1.1",
            "http_request_body_len": 0, "http_response_body_len": 1200, "http_status_code": 200,
            "http_user_agent": "curl", "http_orig_mime_types": "-", "http_resp_mime_types": "-",
            "weird_name": "-", "weird_addl": "-", "weird_notice": "-",
            "label": 0, "type": "normal",
        },
        {
            "src_ip": "10.0.0.3", "src_port": 51000, "dst_ip": "10.0.0.2", "dst_port": 53,
            "proto": "udp", "service": "dns", "duration": "-", "src_bytes": "40", "dst_bytes": "80",
            "conn_state": "SF", "missed_bytes": 0, "src_pkts": 1, "src_ip_bytes": 68, "dst_pkts": 1, "dst_ip_bytes": 108,
            "dns_query": "example.com", "dns_qclass": 1, "dns_qtype": 1, "dns_rcode": 0, "dns_AA": "F", "dns_RD": "T", "dns_RA": "T", "dns_rejected": "F",
            "ssl_version": "-", "ssl_cipher": "-", "ssl_resumed": "-", "ssl_established": "-", "ssl_subject": "-", "ssl_issuer": "-",
            "http_trans_depth": "-", "http_method": "-", "http_uri": "-", "http_version": "-",
            "http_request_body_len": 0, "http_response_body_len": 0, "http_status_code": 0,
            "http_user_agent": "-", "http_orig_mime_types": "-", "http_resp_mime_types": "-",
            "weird_name": "-", "weird_addl": "-", "weird_notice": "-",
            "label": 1, "type": "scanning",
        },
    ]
    # Duplicate first row to verify deduplication
    rows.append(dict(rows[0]))
    csv_path = tmp_path / "ton_synth.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    meta = run_ton_iot_preprocessing(csv_path=csv_path, output_dir=tmp_path / "out")
    assert meta["is_temporal_suitable"] is False
    assert meta["duplicates_removed"] == 1
    assert meta["clean_rows"] == 2

    clean_df = pd.read_csv(tmp_path / "out" / "ton_iot_clean.csv")
    assert "src_ip" not in clean_df.columns
    assert "dst_ip" not in clean_df.columns
    assert "duration_missing" in clean_df.columns
    # Row 1 has missing duration -> bytes_per_sec stays NaN (not masked as 0.0!)
    assert int(clean_df.loc[1, "duration_missing"]) == 1
    assert np.isnan(clean_df.loc[1, "bytes_per_sec"])
    assert int(clean_df.loc[0, "is_well_known_dst_port"]) == 1


def test_metrics_threshold_and_imbalance_helpers() -> None:
    from backend.models.metrics_utils import (
        build_sample_weights,
        compute_binary_metrics,
        compute_multiclass_metrics,
        find_optimal_threshold,
        make_numeric_pipeline,
    )

    y_true = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.05, 0.10, 0.15, 0.20, 0.30, 0.35, 0.28, 0.40, 0.45, 0.48])

    m_default = compute_binary_metrics(y_true, y_prob, threshold=0.5, include_curves=True)
    assert m_default["f1"] == 0.0
    assert "roc_curve" in m_default and "pr_curve" in m_default
    assert "balanced_accuracy" in m_default and "mcc" in m_default
    assert m_default["counts"]["tp"] == 0

    opt = find_optimal_threshold(y_true, y_prob, metric="f1")
    assert 0.2 < opt["threshold"] < 0.45
    m_tuned = compute_binary_metrics(y_true, y_prob, threshold=opt["threshold"])
    assert m_tuned["f1"] > 0.8

    mc = compute_multiclass_metrics([0, 0, 1, 2], [0, 1, 1, 2], ["A", "B", "C"], include_per_class=True)
    assert "per_class" in mc and set(mc["per_class"].keys()) == {"A", "B", "C"}

    w_bal = build_sample_weights(np.array([0, 0, 0, 0, 1]), strategy="sqrt_balanced")
    assert w_bal is not None and w_bal[-1] > w_bal[0]
    assert build_sample_weights(np.array([0, 1]), strategy="none") is None

    # Pipeline with constant drop + signed log1p
    X = np.array([[0.0, 10.0], [0.0, 1000.0], [0.0, np.nan], [0.0, -100.0]])
    pipe = make_numeric_pipeline(drop_constant=True, signed_log_transform=True)
    Xt = pipe.fit_transform(X)
    assert Xt.shape == (4, 1)
    assert np.isfinite(Xt).all()


def test_lag_features_include_flow_packets_s_bugfix() -> None:
    from backend.models.train_forecast_baselines import build_lag_features

    n = 40
    df = pd.DataFrame(
        {
            "time_block_id": [0] * 20 + [1] * 20,
            "timestamp": [f"2017-07-03T10:{i:02d}:00" for i in range(20)]
            + [f"2017-07-04T10:{i:02d}:00" for i in range(20)],
            "hour_of_day": [10] * n,
            "minute_of_hour": list(range(20)) + list(range(20)),
            "flow_count": np.arange(n, dtype=float) + 1.0,
            "flow_packets_s_mean": np.linspace(1.0, 40.0, n),
        }
    )
    lag_df, feat_cols = build_lag_features(
        df, ["flow_count", "flow_packets_s_mean"], include_clock_features=False
    )
    # Previously skipped because of flow_pkts_s_mean typo!
    assert "flow_packets_s_mean_lag1" in feat_cols
    assert "flow_packets_s_mean_rmean15" in feat_cols
    assert "sin_time" not in feat_cols
    # Causal isolation: first row of block 1 must NOT pull lag1 from block 0!
    assert lag_df.loc[20, "flow_count_lag1"] == lag_df.loc[20, "flow_count"]


def test_sequence_split_zero_leakage_and_clock_ablation() -> None:
    from backend.forecasting.dataset import assert_no_temporal_leakage, build_sequence_split

    rows = []
    for blk in range(5):
        for t in range(50):
            ts = f"2017-07-0{3 + blk}T10:{t:02d}:00"
            atk = 1 if (t % 10 >= 7) else 0
            has_full = 1 if t <= 44 else 0
            row = {
                "time_block_id": blk,
                "timestamp": ts,
                "session_name": f"Day{blk}",
                "day_index": blk,
                "hour_of_day": 10,
                "minute_of_hour": t,
                "is_attack_window": atk,
                "attack_ratio": float(atk) * 0.5,
                "active_attack_stage": "DoS_DDoS" if atk else "Benign",
                "flow_count": 100.0 + t + blk,
                "syn_rate": 0.1 * (t % 5),
                "has_full_horizon": has_full,
            }
            for k in range(1, 6):
                fut_atk = 1 if ((t + k) % 10 >= 7) else 0
                row[f"y_attack_t{k}"] = float(fut_atk) if has_full else np.nan
                row[f"y_ratio_t{k}"] = float(fut_atk) * 0.5 if has_full else np.nan
                row[f"y_stage_t{k}"] = float(3 if fut_atk else 0) if has_full else np.nan
            rows.append(row)

    win_df = pd.DataFrame(rows)
    base_cols = ["flow_count", "syn_rate"]

    split_cd = build_sequence_split(win_df, base_cols, protocol="cross_day", include_clock_features=False)
    assert split_cd.feature_cols == base_cols
    assert_no_temporal_leakage(split_cd)
    assert split_cd.X_train.shape[1:] == (15, 2)

    split_wb = build_sequence_split(win_df, base_cols, protocol="within_block", include_clock_features=True)
    assert "sin_time" in split_wb.feature_cols
    assert_no_temporal_leakage(split_wb)


def test_temporal_models_and_calibration_helpers() -> None:
    import torch

    from backend.forecasting.calibration import (
        adjust_for_prior_shift,
        apply_platt_scaling,
        apply_temperature_scaling,
        fit_per_horizon_temperatures,
        fit_platt_scaling,
        fit_temperature_scaling,
    )
    from backend.forecasting.temporal_models import build_temporal_model

    x = torch.randn(4, 15, 12)
    for arch in ("gru", "gru_v2", "lstm", "transformer"):
        m = build_temporal_model(arch, input_dim=12, horizon=5, num_stages=6, hidden_dim=32)
        m.eval()
        out = m(x)
        assert out["attack_logits"].shape == (4, 5)
        assert out["intensity_pred"].shape == (4, 5)
        assert out["stage_logits"].shape == (4, 5, 6)
        assert out["attn_weights"].shape == (4, 15)
        sums = out["attn_weights"].sum(dim=-1).detach().numpy()
        assert np.allclose(sums, 1.0, atol=1e-4)

    rng = np.random.default_rng(7)
    logits = rng.normal(0.0, 2.0, size=(200, 5))
    targets = (logits + rng.normal(0.0, 0.5, size=(200, 5)) > 0).astype(float)
    t_scalar = fit_temperature_scaling(logits, targets)
    t_vec = fit_per_horizon_temperatures(logits, targets)
    assert 0.2 <= t_scalar <= 8.0
    assert len(t_vec) == 5
    p_vec = apply_temperature_scaling(logits, t_vec)
    assert p_vec.shape == logits.shape and np.all((p_vec >= 0.0) & (p_vec <= 1.0))

    a, b = fit_platt_scaling(logits[:, 0], targets[:, 0])
    p_platt = apply_platt_scaling(logits[:, 0], a, b)
    assert np.all((p_platt >= 0.0) & (p_platt <= 1.0))

    p_adj = adjust_for_prior_shift(np.array([0.2, 0.5, 0.8]), source_prior=0.2, target_prior=0.5)
    assert np.all(p_adj > np.array([0.2, 0.5, 0.8]))


def test_permutation_importance_helper() -> None:
    from sklearn.linear_model import LogisticRegression

    from backend.explainability.explainer import compute_permutation_feature_importance

    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 4))
    y = (X[:, 2] * 3.0 + rng.normal(scale=0.3, size=120) > 0).astype(int)
    clf = LogisticRegression().fit(X, y)
    imp = compute_permutation_feature_importance(
        clf, X, y, ["f0", "f1", "signal_feat", "f3"], top_k=4, n_repeats=3
    )
    assert imp[0]["feature"] == "signal_feat"


def test_cicids_pipeline_synthetic_zip_end_to_end(tmp_path: Path) -> None:
    from backend.preprocessing.cicids_pipeline import run_cicids_preprocessing

    csv_content = (
        "Flow ID,Source IP,Source Port,Destination IP,Destination Port,Protocol,Timestamp,"
        "Flow Duration,Total Fwd Packets,Total Backward Packets,Total Length of Fwd Packets,"
        "Total Length of Bwd Packets,Flow Bytes/s,Flow Packets/s,Packet Length Mean,"
        "Average Packet Size,Flow IAT Mean,Flow IAT Max,Init_Win_bytes_forward,"
        "Init_Win_bytes_backward,Active Mean,Idle Mean,Down/Up Ratio,"
        "SYN Flag Count,FIN Flag Count,RST Flag Count,PSH Flag Count,ACK Flag Count,URG Flag Count,"
        "Fwd Header Length,Fwd Header Length,Label\n"
    )
    for i in range(8):
        lbl = "BENIGN" if i < 6 else "Web Attack \x96 Brute Force"
        dur = -10 if i == 1 else 1000 + i * 10
        csv_content += (
            f"f-{i},10.0.0.1,5000{i},10.0.0.2,80,6,06/07/2017 09:0{i}:00,"
            f"{dur},2,2,100,200,300,4,50,60,10,20,-1,64240,0,0,1,"
            f"1,0,0,1,1,0,40,40,{lbl}\n"
        )
    # Trailing blank row
    csv_content += "," * 31 + "\n"

    zip_path = tmp_path / "synth_cicids.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv", csv_content.encode("latin1"))

    meta = run_cicids_preprocessing(
        zip_path=zip_path,
        output_dir=tmp_path / "out",
        horizon=3,
        sanitize_negative_artifacts=True,
    )
    assert meta["schema_version"] == "2.0.0"
    assert meta["total_empty_rows_dropped"] == 1
    assert meta["total_valid_rows"] == 8
    assert meta["global_negative_artifact_counts"].get("Flow Duration") == 1
    assert "Web Attack - Brute Force" in meta["global_labels"]
    win_df = pd.read_csv(tmp_path / "out" / "cicids2017_windows_1min.csv")
    assert pd.isna(win_df.iloc[-1]["y_attack_t1"])
