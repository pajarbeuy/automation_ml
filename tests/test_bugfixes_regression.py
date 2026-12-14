"""Regression test suite for QA BUG-001..BUG-023 backend fixes."""
from __future__ import annotations

import io
import os
import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

api_path = Path(__file__).parent.parent / "apps" / "api"
sys.path.insert(0, str(api_path))
sys.path.insert(0, str(Path(__file__).parent.parent / "packages" / "ml_engine"))

from database import Base, get_db
from db_models.orm import Dataset, Experiment, Project, Tenant, User
from main import app
from monitoring.drift_detector import detect_text_drift
from security import create_access_token, get_or_create_default_user, hash_password


test_engine = create_engine(
    "sqlite:///:memory:",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)


@pytest.fixture
def db_session():
    Base.metadata.create_all(bind=test_engine)
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()
        Base.metadata.drop_all(bind=test_engine)


@pytest.fixture
def raw_client(db_session):
    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


@pytest.fixture
def admin_client(raw_client, db_session):
    admin = get_or_create_default_user(db_session)
    token = create_access_token(
        {"sub": admin.id, "email": admin.email, "role": admin.role, "tenant_id": admin.tenant_id}
    )
    raw_client.headers.update({"Authorization": f"Bearer {token}"})
    return raw_client


def _make_tenant_user(db, slug: str, username: str, role: str = "data_scientist") -> tuple[Tenant, User, str]:
    tenant = Tenant(name=f"Org {slug}", slug=slug)
    db.add(tenant)
    db.commit()
    db.refresh(tenant)
    user = User(
        email=f"{username}@{slug}.local",
        username=username,
        hashed_password=hash_password("secret123"),
        tenant_id=tenant.id,
        role=role,
        is_active=True,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    token = create_access_token(
        {"sub": user.id, "email": user.email, "role": user.role, "tenant_id": tenant.id}
    )
    return tenant, user, token


# ---------------------------------------------------------------------------
# BUG-001: Auth Bypass
# ---------------------------------------------------------------------------

def test_bug001_unauthenticated_and_invalid_credentials_rejected(raw_client):
    assert raw_client.get("/api/auth/me").status_code == 401
    assert raw_client.get("/api/auth/tenants").status_code == 401
    assert raw_client.get("/api/projects").status_code == 401

    assert raw_client.get(
        "/api/auth/me", headers={"X-API-Key": "aml_totally_invalid_key"}
    ).status_code == 401

    assert raw_client.get(
        "/api/auth/me", headers={"Authorization": "Bearer not.a.valid.jwt"}
    ).status_code == 401


# ---------------------------------------------------------------------------
# BUG-002: Privilege Escalation on Public Register
# ---------------------------------------------------------------------------

def test_bug002_public_register_blocks_admin_role(raw_client):
    resp = raw_client.post(
        "/api/auth/register",
        json={
            "email": "attacker@test.local",
            "username": "attacker",
            "password": "password123",
            "role": "admin",
        },
    )
    assert resp.status_code == 403

    ok_resp = raw_client.post(
        "/api/auth/register",
        json={
            "email": "analyst@test.local",
            "username": "analyst",
            "password": "password123",
            "role": "data_scientist",
        },
    )
    assert ok_resp.status_code == 201
    assert ok_resp.json()["role"] == "data_scientist"


# ---------------------------------------------------------------------------
# BUG-003 & BUG-012: Multi-Tenant Isolation Across Routers & Storage URL
# ---------------------------------------------------------------------------

def test_bug003_and_bug012_cross_tenant_isolation(raw_client, db_session):
    _, _, token_a = _make_tenant_user(db_session, "tenant-a", "alice")
    _, _, token_b = _make_tenant_user(db_session, "tenant-b", "bob")

    headers_a = {"Authorization": f"Bearer {token_a}"}
    headers_b = {"Authorization": f"Bearer {token_b}"}

    # Tenant A creates a project and uploads a dataset
    proj_resp = raw_client.post(
        "/api/projects",
        json={"name": "Tenant A Project", "task_type": "classification"},
        headers=headers_a,
    )
    assert proj_resp.status_code == 201
    proj_id = proj_resp.json()["id"]

    csv_body = "x1,x2,y\n1,2,0\n3,4,1\n5,6,0\n7,8,1\n9,10,0\n11,12,1\n"
    up_resp = raw_client.post(
        f"/api/projects/{proj_id}/datasets",
        files={"file": ("data.csv", csv_body, "text/csv")},
        data={"target_column": "y"},
        headers=headers_a,
    )
    assert up_resp.status_code == 201
    dataset_id = up_resp.json()["id"]
    ds_row = db_session.query(Dataset).filter(Dataset.id == dataset_id).first()
    assert ds_row is not None
    storage_uri = ds_row.storage_uri

    # Tenant B must be forbidden on all Tenant A resources
    assert raw_client.get(f"/api/projects/{proj_id}/datasets", headers=headers_b).status_code == 403
    assert raw_client.get(f"/api/datasets/{dataset_id}/profile", headers=headers_b).status_code == 403
    assert raw_client.get(f"/api/datasets/{dataset_id}/recommendations", headers=headers_b).status_code == 403
    assert raw_client.get(f"/api/projects/{proj_id}/experiments", headers=headers_b).status_code == 403
    assert raw_client.post(f"/api/projects/{proj_id}/pipeline/validate", headers=headers_b).status_code == 403
    assert raw_client.post(f"/api/projects/{proj_id}/predict", json={"features": {"x1": 1}}, headers=headers_b).status_code == 403
    assert raw_client.get(f"/api/projects/{proj_id}/drift", headers=headers_b).status_code == 403
    assert raw_client.delete(f"/api/projects/{proj_id}/drift/logs", headers=headers_b).status_code == 403
    assert raw_client.get(f"/api/projects/{proj_id}/assistant/next-step", headers=headers_b).status_code == 403

    # Storage URL: path traversal rejected with 400, cross-tenant URI rejected with 403
    assert raw_client.get("/api/storage/url?uri=../../etc/passwd", headers=headers_a).status_code == 400
    assert raw_client.get(f"/api/storage/url?uri={storage_uri}", headers=headers_b).status_code == 403
    assert raw_client.get(f"/api/storage/url?uri={storage_uri}", headers=headers_a).status_code == 200

    # Orphan project with tenant_id=None must NOT be visible to non-admin Tenant B
    orphan = Project(name="Orphan Project", task_type="classification", tenant_id=None)
    db_session.add(orphan)
    db_session.commit()
    list_b = raw_client.get("/api/projects", headers=headers_b).json()
    assert all(p["id"] != orphan.id for p in list_b)
    assert raw_client.get(f"/api/projects/{orphan.id}", headers=headers_b).status_code == 403


# ---------------------------------------------------------------------------
# BUG-004: Path Traversal & Immutable Dataset Storage
# ---------------------------------------------------------------------------

def test_bug004_upload_sanitizes_path_and_is_immutable(admin_client, db_session):
    proj_id = admin_client.post("/api/projects", json={"name": "Upload Safety"}).json()["id"]
    csv_v1 = "a,b,y\n1,2,0\n3,4,1\n5,6,0\n7,8,1\n9,10,0\n"
    csv_v2 = "a,b,y\n10,20,1\n30,40,0\n50,60,1\n70,80,0\n90,100,1\n"

    r1 = admin_client.post(
        f"/api/projects/{proj_id}/datasets",
        files={"file": ("../../pwned.csv", csv_v1, "text/csv")},
        data={"target_column": "y"},
    )
    assert r1.status_code == 201
    ds1 = db_session.query(Dataset).filter(Dataset.id == r1.json()["id"]).first()
    uri1 = Path(ds1.storage_uri).resolve()
    assert r1.json()["filename"] == "pwned.csv"
    assert proj_id in uri1.parts

    # Uploading same filename again must not overwrite the first raw file
    r2 = admin_client.post(
        f"/api/projects/{proj_id}/datasets",
        files={"file": ("pwned.csv", csv_v2, "text/csv")},
        data={"target_column": "y"},
    )
    assert r2.status_code == 201
    ds2 = db_session.query(Dataset).filter(Dataset.id == r2.json()["id"]).first()
    uri2 = Path(ds2.storage_uri).resolve()
    assert uri1 != uri2
    assert uri1.read_text(encoding="utf-8") == csv_v1
    assert uri2.read_text(encoding="utf-8") == csv_v2


# ---------------------------------------------------------------------------
# BUG-005: Meta-Learning Ranker Endpoint
# ---------------------------------------------------------------------------

def test_bug005_meta_learning_rank_succeeds(admin_client):
    proj_id = admin_client.post("/api/projects", json={"name": "Meta Rank Test"}).json()["id"]
    csv_data = (
        "age,income,city,churn\n"
        "25,50000,NYC,0\n30,60000,LA,1\n35,70000,NYC,0\n40,80000,LA,1\n"
        "45,90000,NYC,0\n50,100000,LA,1\n28,55000,NYC,0\n33,65000,LA,1\n"
    )
    up = admin_client.post(
        f"/api/projects/{proj_id}/datasets",
        files={"file": ("meta.csv", csv_data, "text/csv")},
        data={"target_column": "churn"},
    )
    assert up.status_code == 201

    rank_resp = admin_client.get(f"/api/meta-learning/projects/{proj_id}/rank")
    assert rank_resp.status_code == 200
    body = rank_resp.json()
    assert "meta_features" in body
    assert len(body["ranked_candidates"]) >= 1


# ---------------------------------------------------------------------------
# BUG-006: Semicolon-Delimited CSV Across Pipeline
# ---------------------------------------------------------------------------

def test_bug006_semicolon_csv_end_to_end(admin_client):
    proj_id = admin_client.post("/api/projects", json={"name": "Semicolon CSV Test"}).json()["id"]
    semi_csv = (
        "age;income;city;churn\n"
        "25;50000;NYC;0\n30;60000;LA;1\n35;70000;NYC;0\n40;80000;LA;1\n"
        "45;90000;NYC;0\n50;100000;LA;1\n28;55000;NYC;0\n33;65000;LA;1\n"
        "38;75000;NYC;0\n43;85000;LA;1\n48;95000;NYC;0\n53;105000;LA;1\n"
    )
    up = admin_client.post(
        f"/api/projects/{proj_id}/datasets",
        files={"file": ("semi.csv", semi_csv, "text/csv")},
        data={"target_column": "churn"},
    )
    assert up.status_code == 201
    assert up.json()["columns"] == 4

    preview = admin_client.get(f"/api/projects/{proj_id}/scaling-preview")
    assert preview.status_code == 200
    assert len(preview.json()) > 0

    eval_resp = admin_client.post(f"/api/projects/{proj_id}/treatment-candidates/evaluate")
    assert eval_resp.status_code == 200
    assert eval_resp.json()["validation_status"] in ("SUPERIOR", "INCONCLUSIVE", "SUBOPTIMAL", "INVALID_EVALUATION")


# ---------------------------------------------------------------------------
# BUG-007: experiment_name Preserved After Completion
# ---------------------------------------------------------------------------

def test_bug007_experiment_name_preserved_after_run(admin_client):
    proj_id = admin_client.post("/api/projects", json={"name": "Exp Name Persist"}).json()["id"]
    csv_data = (
        "f1,f2,label\n"
        "1,2,0\n2,3,0\n3,4,0\n4,5,0\n5,6,0\n"
        "10,20,1\n11,21,1\n12,22,1\n13,23,1\n14,24,1\n"
    )
    admin_client.post(
        f"/api/projects/{proj_id}/datasets",
        files={"file": ("exp.csv", csv_data, "text/csv")},
        data={"target_column": "label"},
    )
    resp = admin_client.post(
        f"/api/projects/{proj_id}/experiments",
        json={
            "model_names": ["logistic_regression"],
            "experiment_name": "MyCustomRunName",
            "cv_folds": 2,
        },
    )
    assert resp.status_code == 201
    exp_id = resp.json()[0]["id"]

    # Background task finishes synchronously inside TestClient
    detail = admin_client.get(f"/api/experiments/{exp_id}")
    assert detail.status_code == 200
    data = detail.json()
    assert data["experiment_name"] == "MyCustomRunName"
    assert data["config_json"].get("experiment_name") == "MyCustomRunName"


# ---------------------------------------------------------------------------
# BUG-009 & BUG-010: Sentiment Analysis Text Detection & Pipeline Validation
# ---------------------------------------------------------------------------

def test_bug009_and_bug010_sentiment_text_detection_and_validation(admin_client):
    proj_id = admin_client.post(
        "/api/projects",
        json={"name": "Sentiment NLP", "task_type": "sentiment_analysis"},
    ).json()["id"]

    reviews_csv = (
        "review_text,sentiment\n"
        "\"Great product and fast shipping love it\",positive\n"
        "\"Awesome quality very happy with this purchase\",positive\n"
        "\"Excellent item works perfectly every single day\",positive\n"
        "\"Super helpful customer support and great price\",positive\n"
        "\"Horrible experience broke after one single day\",negative\n"
        "\"Terrible quality total waste of my money\",negative\n"
        "\"Worst service ever never buying here again\",negative\n"
        "\"Very disappointed product arrived completely damaged\",negative\n"
    )
    up = admin_client.post(
        f"/api/projects/{proj_id}/datasets",
        files={"file": ("reviews.csv", reviews_csv, "text/csv")},
        data={"target_column": "sentiment"},
    )
    assert up.status_code == 201
    dataset_id = up.json()["id"]

    profile = admin_client.get(f"/api/datasets/{dataset_id}/profile").json()["profile_json"]
    review_feat = next(f for f in profile["features"] if f["name"] == "review_text")
    assert review_feat["dtype"] == "text"

    val = admin_client.post(f"/api/projects/{proj_id}/pipeline/validate").json()
    assert val["valid"] is True
    assert not any("pipeline mungkin kosong" in w.lower() for w in val["warnings"])


# ---------------------------------------------------------------------------
# BUG-011: Tuning Endpoint Pydantic Validation
# ---------------------------------------------------------------------------

def test_bug011_tune_validation_returns_422(admin_client):
    proj_id = admin_client.post("/api/projects", json={"name": "Tune Val"}).json()["id"]

    r1 = admin_client.post(
        f"/api/projects/{proj_id}/experiments/tune",
        json={"model_name": "random_forest", "n_trials": "invalid_int"},
    )
    assert r1.status_code == 422

    r2 = admin_client.post(
        f"/api/projects/{proj_id}/experiments/tune",
        json={"model_name": "random_forest", "n_trials": 0},
    )
    assert r2.status_code == 422

    r3 = admin_client.post(
        f"/api/projects/{proj_id}/experiments/tune",
        json={"model_name": "random_forest", "cv_folds": 1},
    )
    assert r3.status_code == 422


# ---------------------------------------------------------------------------
# BUG-015 & BUG-016: Decision Endpoint & Assistant PipelineConfig Check
# ---------------------------------------------------------------------------

def test_bug015_and_bug016_decisions_and_assistant_pipeline_check(admin_client):
    proj_id = admin_client.post("/api/projects", json={"name": "Assistant Check"}).json()["id"]
    csv_data = "a,b,y\n1,2,0\n3,4,1\n5,6,0\n7,8,1\n9,10,0\n"
    admin_client.post(
        f"/api/projects/{proj_id}/datasets",
        files={"file": ("d.csv", csv_data, "text/csv")},
        data={"target_column": "y"},
    )

    # BUG-015: missing project_id on /recommendations/decision -> 400 (never 'unknown')
    bad_dec = admin_client.post(
        "/api/recommendations/decision",
        json={
            "recommendation_id": "rec-1",
            "category": "scaling",
            "column_name": "a",
            "selected_action": "standard_scaling",
        },
    )
    assert bad_dec.status_code == 400

    # Valid project_id -> 201
    ok_dec = admin_client.post(
        "/api/recommendations/decision",
        json={
            "project_id": proj_id,
            "recommendation_id": "rec-1",
            "category": "scaling",
            "column_name": "a",
            "selected_action": "standard_scaling",
        },
    )
    assert ok_dec.status_code == 201

    # BUG-016: With decision saved but NO PipelineConfig yet, next-step must point to pipeline
    step_before = admin_client.get(
        f"/api/projects/{proj_id}/assistant/next-step?current_page=treatment"
    ).json()
    assert step_before.get("next_url") == "/pipeline"

    # After generating PipelineConfig, next-step advances to experiments
    gen = admin_client.post(f"/api/projects/{proj_id}/pipeline")
    assert gen.status_code == 201
    step_after = admin_client.get(
        f"/api/projects/{proj_id}/assistant/next-step?current_page=pipeline"
    ).json()
    assert step_after.get("next_url") == "/experiments"


# ---------------------------------------------------------------------------
# BUG-020: Text Drift Detection (OOV Rate & Token Length Shift)
# ---------------------------------------------------------------------------

def test_bug020_text_drift_oov_and_length():
    baseline = pd.Series([
        "great product love it",
        "awesome quality fast delivery",
        "very happy with purchase",
        "good value for money",
        "excellent service recommended",
    ])
    similar = pd.Series([
        "great product very happy",
        "awesome quality good value",
        "excellent service love it",
        "fast delivery recommended",
        "great purchase good money",
    ])
    drifted = pd.Series([
        "quantum blockchain hypervisor kubernetes microservice architecture deployment pipeline",
        "cryptographic elliptic curve zero knowledge succinct noninteractive argument",
        "astrophysics gravitational redshift supernova nucleosynthesis spectroscopy",
        "mitochondrial oxidative phosphorylation adenosine triphosphate synthase",
        "paleontological stratigraphy cretaceous paleogene iridium anomaly",
    ])

    res_stable = detect_text_drift(baseline, similar, feature_name="review_text")
    assert res_stable["dtype"] == "text"
    assert res_stable["oov_rate"] == 0.0
    assert res_stable["drift_detected"] is False

    res_drift = detect_text_drift(baseline, drifted, feature_name="review_text")
    assert res_drift["dtype"] == "text"
    assert res_drift["oov_rate"] >= 0.9
    assert res_drift["drift_detected"] is True
    assert res_drift["status"] == "DRIFT"


# ---------------------------------------------------------------------------
# BUG-022: Health Version Consistency
# ---------------------------------------------------------------------------

def test_bug022_health_version_matches_app(raw_client):
    resp = raw_client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["version"] == app.version == "0.2.0"


# ---------------------------------------------------------------------------
# Code Review Blockers BE-1, BE-2, BE-3, BE-5 Regression Tests
# ---------------------------------------------------------------------------

def test_be1_public_register_blocks_arbitrary_tenant_id(raw_client, db_session):
    other_tenant = Tenant(name="Victim Corp", slug="victim-corp")
    db_session.add(other_tenant)
    db_session.commit()
    db_session.refresh(other_tenant)

    resp = raw_client.post(
        "/api/auth/register",
        json={
            "email": "intruder@evil.local",
            "username": "intruder",
            "password": "password123",
            "role": "data_scientist",
            "tenant_id": other_tenant.id,
        },
    )
    assert resp.status_code == 403
    assert "Cannot self-assign tenant" in resp.json()["detail"]


def test_be2_default_admin_password_not_overwritten_and_no_lazy_recreate(raw_client, db_session):
    from security import verify_password

    admin = get_or_create_default_user(db_session)
    rotated_pw = "RotatedSuperSecret2026!"
    admin.hashed_password = hash_password(rotated_pw)
    db_session.commit()

    # Calling get_or_create_default_user again must NOT overwrite rotated password back to admin123
    again = get_or_create_default_user(db_session)
    assert verify_password(rotated_pw, again.hashed_password) is True
    assert verify_password("admin123", again.hashed_password) is False

    # Deleting default admin must NOT allow /api/auth/login to lazily re-create it
    db_session.delete(again)
    db_session.commit()
    login_resp = raw_client.post(
        "/api/auth/login",
        json={"email": "admin@automl.local", "password": "admin123"},
    )
    assert login_resp.status_code == 401
    assert db_session.query(User).filter(User.email == "admin@automl.local").first() is None


def test_be3_projectless_job_cross_tenant_blocked(raw_client, db_session):
    _, _, token_a = _make_tenant_user(db_session, "job-tenant-a", "jobalice")
    _, _, token_b = _make_tenant_user(db_session, "job-tenant-b", "jobbob")

    headers_a = {"Authorization": f"Bearer {token_a}"}
    headers_b = {"Authorization": f"Bearer {token_b}"}

    enq = raw_client.post(
        "/api/jobs/enqueue",
        json={"task_name": "maintenance_ping", "payload": {"k": "v"}, "project_id": None},
        headers=headers_a,
    )
    assert enq.status_code == 202
    job_id = enq.json()["id"]

    # Owner tenant can read
    assert raw_client.get(f"/api/jobs/{job_id}", headers=headers_a).status_code == 200
    # Cross-tenant MUST receive 403 on both GET and POST cancel
    assert raw_client.get(f"/api/jobs/{job_id}", headers=headers_b).status_code == 403
    assert raw_client.post(f"/api/jobs/{job_id}/cancel", headers=headers_b).status_code == 403


def test_be5_viewer_role_blocked_on_mutating_endpoints(raw_client, db_session):
    tenant, _, ds_token = _make_tenant_user(db_session, "rbac-org", "ds_user", role="data_scientist")
    viewer = User(
        email="viewer@rbac-org.local",
        username="viewer_user",
        hashed_password=hash_password("secret123"),
        tenant_id=tenant.id,
        role="viewer",
        is_active=True,
    )
    db_session.add(viewer)
    db_session.commit()
    db_session.refresh(viewer)
    viewer_token = create_access_token(
        {"sub": viewer.id, "email": viewer.email, "role": viewer.role, "tenant_id": tenant.id}
    )

    ds_headers = {"Authorization": f"Bearer {ds_token}"}
    viewer_headers = {"Authorization": f"Bearer {viewer_token}"}

    # Data scientist creates a project
    proj_resp = raw_client.post(
        "/api/projects",
        json={"name": "RBAC Project", "task_type": "classification"},
        headers=ds_headers,
    )
    assert proj_resp.status_code == 201
    proj_id = proj_resp.json()["id"]

    # Viewer can still read GET endpoints
    assert raw_client.get("/api/projects", headers=viewer_headers).status_code == 200
    assert raw_client.get(f"/api/projects/{proj_id}", headers=viewer_headers).status_code == 200

    # Viewer MUST receive 403 on mutating endpoints
    assert raw_client.post(
        "/api/projects",
        json={"name": "Viewer Forbidden", "task_type": "classification"},
        headers=viewer_headers,
    ).status_code == 403
    assert raw_client.delete(
        f"/api/projects/{proj_id}/drift/logs",
        headers=viewer_headers,
    ).status_code == 403
    assert raw_client.post(
        "/api/jobs/enqueue",
        json={"task_name": "train_model", "payload": {}},
        headers=viewer_headers,
    ).status_code == 403
