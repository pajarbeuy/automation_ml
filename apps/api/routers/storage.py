from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from config import settings
from database import get_db
from db_models.orm import Artifact, Dataset, Experiment, User
from schemas.schemas import StorageConfigOut
from security import get_current_user, verify_project_access
from storage.factory import get_storage_adapter

router = APIRouter(prefix="/storage", tags=["Cloud Object Storage"])


@router.get("/config", response_model=StorageConfigOut)
def get_storage_configuration(
    current_user: User = Depends(get_current_user),
):
    """Retrieve active storage backend configuration and cloud status."""
    adapter = get_storage_adapter(
        backend=settings.storage_backend,
        base_path=settings.storage_path,
        bucket=settings.s3_bucket,
        endpoint_url=settings.s3_endpoint_url,
        region=settings.s3_region,
        access_key=settings.s3_access_key,
        secret_key=settings.s3_secret_key,
        prefix=settings.s3_prefix,
    )
    is_cloud = settings.storage_backend in ("s3", "minio", "cloud")
    base_uri = f"s3://{settings.s3_bucket}" if is_cloud else f"file:///{settings.storage_path}"

    return {
        "backend": settings.storage_backend,
        "is_cloud": is_cloud,
        "base_uri": base_uri,
    }


@router.get("/url")
def get_presigned_url(
    uri: str,
    expires_in: int = 3600,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Generate a direct or presigned URL for downloading a dataset or model artifact."""
    if not uri or "\x00" in uri:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid storage URI")

    normalized_uri = uri.replace("\\", "/")
    parts = [p for p in normalized_uri.split("/") if p]
    if ".." in parts:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Path traversal is not allowed")

    is_cloud = settings.storage_backend in ("s3", "minio", "cloud")
    if not is_cloud:
        base_dir = Path(settings.storage_path).resolve()
        candidate = Path(uri)
        resolved = candidate.resolve() if candidate.is_absolute() else (base_dir / candidate).resolve()
        if not resolved.is_relative_to(base_dir):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="URI must stay within the configured storage directory",
            )

    if current_user.role != "admin":
        project_id: str | None = None
        dataset = db.query(Dataset).filter(Dataset.storage_uri == uri).first()
        if dataset:
            project_id = dataset.project_id
        else:
            artifact = db.query(Artifact).filter(Artifact.storage_uri == uri).first()
            if artifact:
                exp = db.query(Experiment).filter(Experiment.id == artifact.experiment_id).first()
                if exp:
                    project_id = exp.project_id
            elif len(parts) >= 3 and parts[0] == "datasets":
                project_id = parts[1]
            elif len(parts) >= 3 and parts[0] == "artifacts":
                exp = db.query(Experiment).filter(Experiment.id == parts[1]).first()
                if exp:
                    project_id = exp.project_id

        if not project_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access denied: URI does not belong to an authorized project",
            )
        verify_project_access(project_id, db, current_user)

    adapter = get_storage_adapter(
        backend=settings.storage_backend,
        base_path=settings.storage_path,
        bucket=settings.s3_bucket,
        endpoint_url=settings.s3_endpoint_url,
        region=settings.s3_region,
        access_key=settings.s3_access_key,
        secret_key=settings.s3_secret_key,
        prefix=settings.s3_prefix,
    )
    url = adapter.get_url(uri, expires_in=expires_in)
    return {"uri": uri, "url": url, "expires_in": expires_in}
