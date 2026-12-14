from __future__ import annotations

import hashlib
import io
import logging
import os
import re
import sys
import uuid
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from config import settings
from database import get_db
from db_models import Dataset, Project, User
from security import get_current_user, require_role, verify_dataset_access, verify_project_access
from routers.utils import read_csv_smart


# ML engine path resolution
_PKG = str(Path(__file__).parent.parent.parent.parent / "packages" / "ml_engine")

if _PKG not in sys.path:
    sys.path.insert(0, _PKG)

from profiling.profiler import profile_dataset
from eda.charts import build_eda
from schemas import DatasetOut, DatasetProfileOut, DatasetEDAOut

logger = logging.getLogger(__name__)
router = APIRouter(tags=["datasets"])


def _file_hash(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()[:16]


def _sanitize_filename(raw_name: str | None) -> str:
    """Strip directory components and unsafe characters from uploaded filenames."""
    base = Path((raw_name or "dataset.csv").replace("\\", "/")).name
    base = re.sub(r"[^A-Za-z0-9._-]", "_", base).lstrip(".")
    return base or "dataset.csv"


@router.post(
    "/projects/{project_id}/datasets",
    response_model=DatasetOut,
    status_code=status.HTTP_201_CREATED,
)
async def upload_dataset(
    project_id: str,
    target_column: str = Form(...),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role(["admin", "data_scientist"])),
):
    project = verify_project_access(project_id, db, current_user)

    content = await file.read()
    if not content or len(content.strip()) == 0:
        raise HTTPException(status_code=400, detail="File CSV kosong. Silakan upload file CSV yang valid.")

    content_hash = _file_hash(content)

    # Parse CSV dengan toleransi delimiter sebelum menulis ke disk
    try:
        df = read_csv_smart(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Gagal mem-parsing file CSV: {exc}")

    if df.empty or len(df) == 0:
        raise HTTPException(status_code=400, detail="File CSV tidak memiliki baris data (hanya header atau kosong).")

    if len(df) < 5:
        raise HTTPException(
            status_code=400,
            detail=f"Dataset memiliki terlalu sedikit baris data ({len(df)} baris). Minimal diperlukan 5 baris data untuk melatih model dan cross-validation.",
        )

    if target_column not in df.columns:
        raise HTTPException(
            status_code=400,
            detail=f"Target column '{target_column}' not found. Available: {list(df.columns)}",
        )

    clean_target = df[target_column].dropna()
    if len(clean_target) == 0:
        raise HTTPException(
            status_code=400,
            detail=f"Kolom target '{target_column}' tidak memiliki data (seluruh nilainya kosong atau NaN).",
        )

    # Validasi kelas target untuk tugas klasifikasi & NLP/sentimen
    n_classes = clean_target.nunique()
    if project.task_type in ("classification", "sentiment_analysis", "nlp") and n_classes <= 1:
        raise HTTPException(
            status_code=400,
            detail=f"Kolom target '{target_column}' hanya memiliki {n_classes} kelas unik. Model klasifikasi membutuhkan minimal 2 kelas berbeda.",
        )

    # Persist raw CSV (immutable — never modified or overwritten)
    dataset_dir = (Path(settings.storage_path) / "datasets" / project_id).resolve()
    dataset_dir.mkdir(parents=True, exist_ok=True)
    safe_filename = _sanitize_filename(file.filename)
    stored_filename = f"{uuid.uuid4().hex[:12]}_{safe_filename}"
    dest = (dataset_dir / stored_filename).resolve()
    if not dest.is_relative_to(dataset_dir):
        raise HTTPException(status_code=400, detail="Nama file tidak valid.")
    with open(dest, "wb") as f:
        f.write(content)
    filename = safe_filename

    try:
        profile = profile_dataset(df, target_column, task_type=project.task_type)
        profile_dict = profile.to_dict()

        # Run text profiling if text columns exist or project is sentiment analysis
        text_cols = [f.name for f in profile.features if f.dtype == "text"]
        if not text_cols and project.task_type in ("sentiment_analysis", "nlp"):
            str_cols = [c for c in df.columns if c != target_column and df[c].dtype == object]
            if str_cols:
                text_cols = [str_cols[0]]

        if text_cols:
            try:
                from profiling.text_profiler import profile_text
                profile_dict["text_profile"] = profile_text(df, text_cols[0], target_column)
            except Exception:
                pass

        eda_dict = build_eda(df, profile)
    except Exception:
        logger.exception("Dataset profiling failed for project %s", project_id)
        raise HTTPException(
            status_code=500,
            detail="Profiling dataset gagal diproses. Pastikan format file CSV valid.",
        )

    # Update project target
    project.target_column = target_column
    project.status = "profiled"

    dataset = Dataset(
        project_id=project_id,
        filename=filename,
        storage_uri=str(dest),
        content_hash=content_hash,
        rows=len(df),
        columns=len(df.columns),
        schema_json={"columns": list(df.columns), "dtypes": {c: str(df[c].dtype) for c in df.columns}},
        profile_json=profile_dict,
        eda_json=eda_dict,
    )
    db.add(dataset)
    db.commit()
    db.refresh(dataset)
    return dataset


@router.get("/datasets/{dataset_id}/profile", response_model=DatasetProfileOut)
def get_profile(
    dataset_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    return verify_dataset_access(dataset_id, db, current_user)


@router.get("/datasets/{dataset_id}/eda", response_model=DatasetEDAOut)
def get_eda(
    dataset_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    return verify_dataset_access(dataset_id, db, current_user)


@router.get("/projects/{project_id}/datasets", response_model=list[DatasetOut])
def list_datasets(
    project_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    verify_project_access(project_id, db, current_user)
    return db.query(Dataset).filter(Dataset.project_id == project_id).all()
