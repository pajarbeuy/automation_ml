from __future__ import annotations

# =============================================================================
# ROUTER: MODEL & DATA DRIFT MONITORING API
# =============================================================================
# Endpoints:
# 1. GET    /api/projects/{project_id}/drift           - Hitung & ambil laporan drift
# 2. POST   /api/projects/{project_id}/drift/simulate  - Simulasi trafik produksi (Normal vs Drifted)
# 3. DELETE /api/projects/{project_id}/drift/logs      - Bersihkan log prediksi project
# =============================================================================

import logging
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

# Pastikan packages/ml_engine terdaftar
_ENGINE_PATH = str(Path(__file__).parent.parent.parent.parent / "packages" / "ml_engine")
if _ENGINE_PATH not in sys.path:
    sys.path.insert(0, _ENGINE_PATH)

from config import settings
from database import get_db
from db_models import Artifact, Dataset, Experiment, PredictionLog, Project, User
from monitoring.drift_detector import compute_dataset_drift
from monitoring.text_drift import TextDriftDetector
from routers.utils import read_csv_smart
from schemas import TextDriftReportOut, TextDriftSimulateOut, TextDriftSimulateRequest
from security import get_current_user, require_role, verify_project_access

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Model Drift Monitoring"])


class SimulateTrafficRequest(BaseModel):
    drift_type: str = Field("normal", description="'normal' atau 'drifted'")
    samples: int = Field(30, ge=5, le=200, description="Jumlah baris data yang disimulasikan")


def _get_project_and_baseline(
    project_id: str,
    db: Session,
    current_user: User,
) -> tuple[Project, Dataset, pd.DataFrame, list[dict[str, Any]]]:
    """Mengambil project, dataset baseline, DataFrame baseline, dan skema fitur."""
    project = verify_project_access(project_id, db, current_user)

    dataset = (
        db.query(Dataset)
        .filter(Dataset.project_id == project_id)
        .order_by(Dataset.created_at.desc())
        .first()
    )

    dataset_path = None
    if dataset and dataset.storage_uri and os.path.exists(dataset.storage_uri):
        dataset_path = dataset.storage_uri
    elif dataset:
        rel_filename = os.path.basename(dataset.storage_uri) if dataset.storage_uri else (dataset.filename or "dataset.csv")
        possible_paths = [
            os.path.join(settings.storage_path, "datasets", project_id, rel_filename),
            os.path.join(os.path.dirname(__file__), "..", "storage", "datasets", project_id, rel_filename),
            os.path.join(os.path.dirname(__file__), "..", "..", "apps", "api", "storage", "datasets", project_id, rel_filename),
        ]
        for p in possible_paths:
            if os.path.exists(p):
                dataset_path = os.path.abspath(p)
                break

    if not dataset or not dataset_path:
        raise HTTPException(
            status_code=400,
            detail="File dataset training (baseline) tidak ditemukan untuk project ini.",
        )

    try:
        baseline_df = read_csv_smart(dataset_path)
    except Exception:
        logger.exception("Failed reading baseline dataset for project %s", project_id)
        raise HTTPException(status_code=500, detail="Gagal membaca baseline dataset.")

    # Ambil metadata fitur dari profil dataset
    feature_schemas = []
    is_nlp_task = project.task_type in ("sentiment_analysis", "nlp")
    if dataset.profile_json and "features" in dataset.profile_json:
        target = project.target_column
        for f in dataset.profile_json["features"]:
            name = f.get("name")
            if name == target:
                continue
            raw_dtype = f.get("dtype")
            if raw_dtype == "numeric":
                dtype = "numeric"
            elif raw_dtype == "text" or (is_nlp_task and raw_dtype == "categorical"):
                dtype = "text"
            else:
                dtype = "categorical"
            feature_schemas.append({"name": name, "dtype": dtype})

    return project, dataset, baseline_df, feature_schemas


# ---------------------------------------------------------------------------
# Endpoint 1: Perhitungan & Laporan Data Drift
# ---------------------------------------------------------------------------

@router.get("/projects/{project_id}/drift")
def get_project_drift(
    project_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Menghitung metrik drift antara dataset training baseline dan data produksi dari PredictionLog."""
    project, dataset, baseline_df, feature_schemas = _get_project_and_baseline(project_id, db, current_user)

    # Ambil hingga 1000 log prediksi terbaru
    logs = (
        db.query(PredictionLog)
        .filter(PredictionLog.project_id == project_id)
        .order_by(PredictionLog.created_at.desc())
        .limit(1000)
        .all()
    )

    if len(logs) < 5:
        return {
            "status": "INSUFFICIENT_DATA",
            "total_predictions_logged": len(logs),
            "min_required": 5,
            "monitored_features_count": len(feature_schemas),
            "drifted_features_count": 0,
            "drift_share": 0.0,
            "feature_details": [],
            "message": f"Log inferensi baru terkumpul {len(logs)} sampel (minimal dibutuhkan 5 sampel untuk analisis statistik). Lakukan inferensi pada Live Playground atau klik 'Simulate Traffic'.",
        }

    # Ubah log JSON menjadi DataFrame produksi
    records = [log.features_json for log in logs if isinstance(log.features_json, dict)]
    current_df = pd.DataFrame(records)

    report = compute_dataset_drift(
        baseline_df=baseline_df,
        current_df=current_df,
        feature_schemas=feature_schemas,
    )
    report["project_id"] = project_id
    report["last_prediction_at"] = logs[0].created_at.isoformat() if logs else None
    return report


# ---------------------------------------------------------------------------
# Endpoint 2: Simulasi Trafik Produksi (Normal vs Drifted)
# ---------------------------------------------------------------------------

@router.post("/projects/{project_id}/drift/simulate")
def simulate_traffic(
    project_id: str,
    payload: SimulateTrafficRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role(["admin", "data_scientist"])),
):
    """
    Menghasilkan data inferensi sintetis ke dalam PredictionLog untuk mempermudah demo dan testing visualisasi drift.
    - 'normal': Meniru distribusi training asli dengan sedikit noise random.
    - 'drifted': Menggeser rata-rata numerik dan mengubah proporsi kategori secara ekstrem.
    """
    project, dataset, baseline_df, feature_schemas = _get_project_and_baseline(project_id, db, current_user)

    target = project.target_column
    feature_cols = [f["name"] for f in feature_schemas if f["name"] in baseline_df.columns]

    if not feature_cols:
        raise HTTPException(status_code=400, detail="Tidak ada fitur yang dapat disimulasikan.")

    sample_size = min(payload.samples, len(baseline_df))
    sample_df = baseline_df.sample(n=sample_size, replace=True, random_state=None).copy()

    new_logs = []
    for _, row in sample_df.iterrows():
        feat_dict = {}
        for f in feature_schemas:
            col = f["name"]
            if col not in row:
                continue

            val = row[col]
            if f["dtype"] == "numeric" and pd.notna(val):
                num_val = float(val)
                if payload.drift_type == "drifted":
                    # Geser nilai sebesar +80% sampai +150% untuk memicu KS-test drift
                    multiplier = np.random.uniform(1.8, 2.5)
                    feat_dict[col] = round(num_val * multiplier, 2)
                else:
                    # Noise wajar normal (+/- 5%)
                    jitter = np.random.uniform(0.95, 1.05)
                    feat_dict[col] = round(num_val * jitter, 2)
            else:
                # Kolom kategorikal
                if payload.drift_type == "drifted" and np.random.rand() > 0.4:
                    feat_dict[col] = "OUTLIER_CATEGORY"
                else:
                    feat_dict[col] = str(val) if pd.notna(val) else ""

        # Dummy result
        mock_result = {"prediction": 1 if project.task_type == "classification" else 100.0}

        new_logs.append(
            PredictionLog(
                project_id=project_id,
                experiment_id=None,
                features_json=feat_dict,
                prediction_result=mock_result,
            )
        )

    db.bulk_save_objects(new_logs)
    db.commit()

    return {
        "status": "success",
        "simulated_samples": len(new_logs),
        "drift_type": payload.drift_type,
        "message": f"Berhasil menambahkan {len(new_logs)} sampel data {payload.drift_type.upper()} ke log inferensi.",
    }


# ---------------------------------------------------------------------------
# Endpoint 3: Bersihkan Log Inferensi
# ---------------------------------------------------------------------------

@router.delete("/projects/{project_id}/drift/logs")
def clear_drift_logs(
    project_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role(["admin", "data_scientist"])),
):
    """Menghapus seluruh log inferensi project tertentu untuk mereset dashboard monitoring."""
    verify_project_access(project_id, db, current_user)

    deleted_count = db.query(PredictionLog).filter(PredictionLog.project_id == project_id).delete()
    db.commit()

    return {
        "status": "success",
        "deleted_count": deleted_count,
        "message": f"Berhasil menghapus {deleted_count} log inferensi.",
    }


# ---------------------------------------------------------------------------
# Phase 9.7: Text & Vocabulary Drift Monitoring Endpoints
# ---------------------------------------------------------------------------

_NLP_TASK_TYPES = {
    "sentiment_analysis",
    "nlp",
    "text_classification",
    "multimodal_classification",
    "multimodal_regression",
}

_SYNTHETIC_OOV_TOKENS = [
    "zkqrefunded", "scammyx", "glitchware", "cryptobait", "vaporwarez",
    "ghostedapp", "bugfest", "lagspike", "paywallz", "unsubbed",
    "softlocked", "botfarm", "clickbaiter", "nerfedhard", "overpricedaf",
    "brokenbuild", "spamcore", "shadowbanned", "malformedtx", "corruptedpkg",
]


def _resolve_candidate_pipeline_path(project: Project, db: Session) -> str | None:
    """Best-effort lookup of candidate pipeline.pkl path without failing if absent."""
    candidate_exp = None
    if project.status and project.status.startswith("candidate:"):
        exp_id = project.status.split("candidate:", 1)[1]
        candidate_exp = (
            db.query(Experiment)
            .filter(Experiment.id == exp_id, Experiment.status == "completed")
            .first()
        )

    if not candidate_exp:
        candidate_exp = (
            db.query(Experiment)
            .filter(Experiment.project_id == project.id, Experiment.status == "completed")
            .order_by(Experiment.finished_at.desc())
            .first()
        )

    if not candidate_exp:
        return None

    model_artifact = (
        db.query(Artifact)
        .filter(
            Artifact.experiment_id == candidate_exp.id,
            Artifact.type.in_(["pipeline", "model"]),
        )
        .first()
    )
    if model_artifact and model_artifact.storage_uri and os.path.exists(model_artifact.storage_uri):
        return model_artifact.storage_uri

    fallback_path = os.path.join(settings.storage_path, "artifacts", candidate_exp.id, "pipeline.pkl")
    if os.path.exists(fallback_path):
        return fallback_path

    return None


def _resolve_text_project_context(
    project_id: str,
    db: Session,
    current_user: User,
) -> tuple[Project, Dataset, pd.DataFrame, str, str | None]:
    """Validate project access, NLP/text eligibility, baseline dataset, and optional pipeline path."""
    project, dataset, baseline_df, feature_schemas = _get_project_and_baseline(
        project_id, db, current_user
    )

    is_nlp_project = (project.task_type or "").lower() in _NLP_TASK_TYPES
    text_candidates = [
        f["name"]
        for f in feature_schemas
        if f.get("dtype") == "text" and f.get("name") in baseline_df.columns
    ]

    if not is_nlp_project and not text_candidates:
        raise HTTPException(
            status_code=400,
            detail="Project ini bukan project NLP/sentiment dan tidak memiliki kolom teks untuk monitoring drift teks.",
        )

    text_column: str | None = text_candidates[0] if text_candidates else None

    if text_column is None and dataset.profile_json and isinstance(dataset.profile_json, dict):
        text_profile = dataset.profile_json.get("text_profile")
        if isinstance(text_profile, dict):
            tp_col = text_profile.get("text_column")
            if tp_col and tp_col in baseline_df.columns:
                text_column = tp_col

    if text_column is None and is_nlp_project:
        # Fallback: pick object/string feature column with highest average string length
        target = project.target_column
        best_col = None
        best_len = -1.0
        for col in baseline_df.columns:
            if col == target:
                continue
            if pd.api.types.is_object_dtype(baseline_df[col]) or pd.api.types.is_string_dtype(baseline_df[col]):
                avg_len = float(baseline_df[col].dropna().astype(str).str.len().mean() or 0.0)
                if avg_len > best_len:
                    best_len = avg_len
                    best_col = col
        text_column = best_col

    if not text_column or text_column not in baseline_df.columns:
        raise HTTPException(
            status_code=400,
            detail="Kolom teks tidak ditemukan pada dataset baseline project ini.",
        )

    pipeline_path = _resolve_candidate_pipeline_path(project, db)
    return project, dataset, baseline_df, text_column, pipeline_path


@router.get("/projects/{project_id}/drift/text", response_model=TextDriftReportOut)
def get_project_text_drift(
    project_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Compute NLP-specific vocabulary OOV, token length KS-Test, and sentiment distribution PSI drift."""
    project, _dataset, baseline_df, text_column, pipeline_path = _resolve_text_project_context(
        project_id, db, current_user
    )

    logs = (
        db.query(PredictionLog)
        .filter(PredictionLog.project_id == project_id)
        .order_by(PredictionLog.created_at.desc())
        .limit(1000)
        .all()
    )

    current_texts: list[str] = []
    current_predictions: list[str] = []
    for log in logs:
        if isinstance(log.features_json, dict) and text_column in log.features_json:
            val = log.features_json.get(text_column)
            if val is not None:
                current_texts.append(str(val))
        if isinstance(log.prediction_result, dict) and "prediction" in log.prediction_result:
            pred = log.prediction_result.get("prediction")
            if pred is not None:
                current_predictions.append(str(pred))

    baseline_texts = baseline_df[text_column].dropna().astype(str).tolist()
    baseline_labels: list[str] = []
    if project.target_column and project.target_column in baseline_df.columns:
        baseline_labels = baseline_df[project.target_column].dropna().astype(str).tolist()

    detector = TextDriftDetector(pipeline_path=pipeline_path)
    report = detector.analyze(
        baseline_texts=baseline_texts,
        current_texts=current_texts,
        baseline_labels=baseline_labels,
        current_predictions=current_predictions,
        text_column=text_column,
    )
    report["project_id"] = project_id
    report["last_prediction_at"] = logs[0].created_at.isoformat() if logs else None
    return report


@router.post("/projects/{project_id}/drift/text/simulate", response_model=TextDriftSimulateOut)
def simulate_text_traffic(
    project_id: str,
    payload: TextDriftSimulateRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role(["admin", "data_scientist"])),
):
    """
    Inject synthetic text inference logs for testing NLP drift dashboards.
    Supports: 'normal', 'oov_shift', 'length_shift', 'sentiment_shift'.
    """
    project, _dataset, baseline_df, text_column, _pipeline_path = _resolve_text_project_context(
        project_id, db, current_user
    )

    valid_df = baseline_df.dropna(subset=[text_column]).reset_index(drop=True)
    baseline_texts = valid_df[text_column].astype(str).tolist()
    if not baseline_texts:
        raise HTTPException(
            status_code=400,
            detail="Dataset baseline tidak memiliki teks yang valid untuk disimulasikan.",
        )

    target_col = project.target_column
    has_target = bool(target_col and target_col in valid_df.columns)
    if has_target:
        label_series = valid_df[target_col].dropna().astype(str)
        class_counts = label_series.value_counts()
        baseline_classes = class_counts.index.tolist()
        class_probs = (class_counts / class_counts.sum()).to_numpy()
    else:
        baseline_classes = ["positive", "negative"]
        class_probs = np.array([0.5, 0.5])

    rng = np.random.default_rng(42)
    n_samples = payload.samples
    if len(baseline_texts) >= n_samples:
        sampled_indices = rng.choice(len(baseline_texts), size=n_samples, replace=False)
    else:
        full_cycles = (n_samples // len(baseline_texts)) + 1
        tiled = np.tile(np.arange(len(baseline_texts)), full_cycles)[:n_samples]
        rng.shuffle(tiled)
        sampled_indices = tiled

    # Identify minority class (or alternate class) for sentiment_shift
    if len(baseline_classes) >= 2:
        # Least frequent class creates maximal PSI shift when pushed to ~95%
        skewed_class = baseline_classes[-1]
        other_class = baseline_classes[0]
    else:
        skewed_class = "shifted_sentiment"
        other_class = baseline_classes[0] if baseline_classes else "positive"

    new_logs: list[PredictionLog] = []
    for i, idx in enumerate(sampled_indices):
        base_text = baseline_texts[int(idx)]

        if has_target:
            row_val = valid_df.iloc[int(idx)][target_col]
            base_label = str(row_val) if pd.notna(row_val) else baseline_classes[0]
        else:
            base_label = str(rng.choice(baseline_classes, p=class_probs))

        if payload.drift_type == "normal":
            sim_text = base_text
            sim_label = base_label
        elif payload.drift_type == "oov_shift":
            words = base_text.split()
            keep_count = max(1, len(words) // 2)
            oov_count = max(4, len(words) - keep_count + 2)
            oov_pick = [
                _SYNTHETIC_OOV_TOKENS[(i + j) % len(_SYNTHETIC_OOV_TOKENS)]
                for j in range(oov_count)
            ]
            sim_text = " ".join(words[:keep_count] + oov_pick)
            sim_label = base_label
        elif payload.drift_type == "length_shift":
            # Concatenate 5 baseline documents so vocabulary stays in-domain while length shifts drastically
            extra_indices = rng.integers(0, len(baseline_texts), size=4)
            parts = [base_text] + [baseline_texts[int(ei)] for ei in extra_indices]
            sim_text = " ".join(parts)
            sim_label = base_label
        else:  # sentiment_shift
            sim_text = base_text
            sim_label = skewed_class if (i % 20 != 0) else other_class

        new_logs.append(
            PredictionLog(
                project_id=project_id,
                experiment_id=None,
                features_json={text_column: sim_text},
                prediction_result={"prediction": sim_label, "confidence": 0.92},
            )
        )

    db.bulk_save_objects(new_logs)
    db.commit()

    return {
        "status": "success",
        "simulated_samples": len(new_logs),
        "drift_type": payload.drift_type,
        "message": f"Simulated {len(new_logs)} text inference logs ({payload.drift_type.upper()}).",
    }
