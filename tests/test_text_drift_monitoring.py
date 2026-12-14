"""Tests for Phase 9.7 — Text & Vocabulary Drift Monitoring."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

api_path = Path(__file__).parent.parent / "apps" / "api"
engine_path = Path(__file__).parent.parent / "packages" / "ml_engine"
if str(api_path) not in sys.path:
    sys.path.insert(0, str(api_path))
if str(engine_path) not in sys.path:
    sys.path.insert(0, str(engine_path))

from database import Base, get_db
from db_models.orm import Artifact, Dataset, Experiment, PredictionLog, Project, Tenant, User
from main import app
from monitoring.text_drift import TextDriftDetector
from security import create_access_token, hash_password


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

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
def client(db_session):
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


def _make_tenant_user(db, slug: str, username: str) -> tuple[Tenant, User, str]:
    tenant = Tenant(name=f"Org {slug}", slug=slug)
    db.add(tenant)
    db.commit()
    db.refresh(tenant)

    user = User(
        email=f"{username}@{slug}.local",
        username=username,
        hashed_password=hash_password("secret123"),
        tenant_id=tenant.id,
        role="data_scientist",
        is_active=True,
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    token = create_access_token(
        {"sub": user.id, "email": user.email, "role": user.role, "tenant_id": tenant.id}
    )
    return tenant, user, token


def _create_nlp_project_with_dataset(
    db,
    tenant: Tenant,
    user: User,
    tmp_path: Path,
    with_pipeline: bool = False,
) -> tuple[Project, Dataset]:
    rows = [
        ("great product fast shipping love this item", "positive"),
        ("excellent quality very happy with purchase", "positive"),
        ("amazing service arrived early works great", "positive"),
        ("wonderful experience highly recommend this product", "positive"),
        ("solid build good value works perfectly", "positive"),
        ("super fast delivery nice packaging great quality", "positive"),
        ("terrible quality broken on arrival very disappointed", "negative"),
        ("awful customer service slow shipping never again", "negative"),
        ("poor build stopped working after one day", "negative"),
        ("bad experience cheap material waste of money", "negative"),
    ] * 4  # 40 rows: 60% positive, 40% negative

    df = pd.DataFrame(rows, columns=["review_text", "sentiment"])
    csv_path = tmp_path / "nlp_baseline.csv"
    df.to_csv(csv_path, index=False)

    project = Project(
        name="Sentiment Monitor Project",
        task_type="sentiment_analysis",
        target_column="sentiment",
        tenant_id=tenant.id,
        owner_id=user.id,
        status="trained",
    )
    db.add(project)
    db.commit()
    db.refresh(project)

    dataset = Dataset(
        project_id=project.id,
        filename="nlp_baseline.csv",
        storage_uri=str(csv_path),
        rows=len(df),
        columns=2,
        profile_json={
            "features": [
                {"name": "review_text", "dtype": "text"},
                {"name": "sentiment", "dtype": "categorical"},
            ]
        },
    )
    db.add(dataset)
    db.commit()
    db.refresh(dataset)

    if with_pipeline:
        pipe = Pipeline([
            ("preprocessor", ColumnTransformer([
                ("text_review_text", TfidfVectorizer(), "review_text"),
            ])),
            ("model", LogisticRegression(max_iter=200)),
        ])
        pipe.fit(df[["review_text"]], df["sentiment"])
        pkl_path = tmp_path / "pipeline.pkl"
        with open(pkl_path, "wb") as f:
            pickle.dump(pipe, f)

        exp = Experiment(
            project_id=project.id,
            dataset_id=dataset.id,
            config_json={"text_columns": ["review_text"]},
            model_name="logistic_regression",
            status="completed",
        )
        db.add(exp)
        db.commit()
        db.refresh(exp)

        art = Artifact(
            experiment_id=exp.id,
            type="pipeline",
            storage_uri=str(pkl_path),
        )
        db.add(art)
        project.status = f"candidate:{exp.id}"
        db.commit()

    return project, dataset


# ---------------------------------------------------------------------------
# Unit Tests: TextDriftDetector
# ---------------------------------------------------------------------------

def test_text_drift_detector_pipeline_vocab_vs_csv_fallback(tmp_path):
    baseline_texts = [
        "good product fast delivery",
        "bad quality slow shipping",
        "excellent service great value",
    ] * 10
    baseline_labels = ["positive", "negative", "positive"] * 10

    # 1. Pipeline vocabulary resolution
    pipe = Pipeline([
        ("vec", TfidfVectorizer()),
        ("clf", LogisticRegression()),
    ])
    pipe.fit(baseline_texts, baseline_labels)
    pkl_path = tmp_path / "vec_pipeline.pkl"
    with open(pkl_path, "wb") as f:
        pickle.dump(pipe, f)

    detector_pipe = TextDriftDetector(pipeline_path=pkl_path)
    report_pipe = detector_pipe.analyze(
        baseline_texts=baseline_texts,
        current_texts=baseline_texts[:10],
        baseline_labels=baseline_labels,
        current_predictions=baseline_labels[:10],
        text_column="review_text",
    )
    assert report_pipe["vocab_source"] == "pipeline_vectorizer"
    assert report_pipe["baseline_vocab_size"] == len(pipe.named_steps["vec"].vocabulary_)
    assert report_pipe["status"] == "HEALTHY"
    assert report_pipe["oov_rate"] == 0.0

    # 2. Fallback to baseline CSV when pipeline is missing
    detector_csv = TextDriftDetector(pipeline_path=tmp_path / "does_not_exist.pkl")
    report_csv = detector_csv.analyze(
        baseline_texts=baseline_texts,
        current_texts=baseline_texts[:10],
        baseline_labels=baseline_labels,
        current_predictions=baseline_labels[:10],
        text_column="review_text",
    )
    assert report_csv["vocab_source"] == "baseline_csv"
    assert report_csv["baseline_vocab_size"] > 0
    assert report_csv["status"] == "HEALTHY"


def test_text_drift_detector_insufficient_data():
    detector = TextDriftDetector()
    report = detector.analyze(
        baseline_texts=["great product fast delivery"] * 20,
        current_texts=["great product", "fast delivery"],
        baseline_labels=["positive"] * 20,
        current_predictions=["positive", "positive"],
        text_column="review_text",
    )
    assert report["status"] == "INSUFFICIENT_DATA"
    assert report["total_predictions_logged"] == 2
    assert report["min_required"] == 5
    assert report["oov_rate"] == 0.0
    assert report["top_oov_tokens"] == []


def test_text_drift_detector_oov_and_top_20_tokens():
    baseline_texts = ["good product fast shipping great quality"] * 20
    baseline_labels = ["positive", "negative"] * 10

    # Create 25 distinct unseen tokens with varying frequencies
    unseen_tokens = [f"unseentok{i:02d}" for i in range(25)]
    current_texts = []
    for i in range(20):
        # Mix 1 known token with several unseen tokens
        extras = [unseen_tokens[(i + j) % 25] for j in range(5)]
        # Make unseentok00 appear most frequently
        current_texts.append("good " + "unseentok00 " + " ".join(extras))

    detector = TextDriftDetector()
    report = detector.analyze(
        baseline_texts=baseline_texts,
        current_texts=current_texts,
        baseline_labels=baseline_labels,
        current_predictions=["positive", "negative"] * 10,
        text_column="review_text",
    )
    assert report["status"] == "DRIFT_DETECTED"
    assert report["oov_rate"] >= 0.30
    assert len(report["top_oov_tokens"]) == 20
    assert report["top_oov_tokens"][0]["token"] == "unseentok00"
    assert report["top_oov_tokens"][0]["count"] >= 20


def test_text_drift_detector_warning_moderate_oov():
    baseline_texts = ["good product fast shipping great quality nice item"] * 20
    baseline_labels = ["positive", "negative"] * 10
    # 2 out of 10 tokens are OOV => oov_rate = 0.20 (WARNING)
    current_texts = ["good product fast shipping great quality nice item novelalpha novelbeta"] * 15

    detector = TextDriftDetector()
    report = detector.analyze(
        baseline_texts=baseline_texts,
        current_texts=current_texts,
        baseline_labels=baseline_labels,
        current_predictions=["positive", "negative"] * 7 + ["positive"],
        text_column="review_text",
    )
    assert 0.15 <= report["oov_rate"] < 0.30
    assert report["status"] in ("WARNING", "DRIFT_DETECTED")
    # Without length drift (same length baseline vs current), status must be WARNING
    baseline_same_len = ["good product fast shipping great quality nice item good product"] * 20
    report_warn = detector.analyze(
        baseline_texts=baseline_same_len,
        current_texts=current_texts,
        baseline_labels=baseline_labels,
        current_predictions=["positive", "negative"] * 7 + ["positive"],
        text_column="review_text",
    )
    assert report_warn["token_length_drift"]["drifted"] is False
    assert report_warn["status"] == "WARNING"


def test_text_drift_detector_token_length_ks_drift():
    baseline_texts = ["good product fast shipping"] * 30  # 4 tokens
    current_texts = ["good product fast shipping " * 6] * 30  # 24 tokens, 0% OOV
    labels = ["positive", "negative"] * 15

    detector = TextDriftDetector()
    report = detector.analyze(
        baseline_texts=baseline_texts,
        current_texts=current_texts,
        baseline_labels=labels,
        current_predictions=labels,
        text_column="review_text",
    )
    assert report["oov_rate"] == 0.0
    assert report["token_length_drift"]["drifted"] is True
    assert report["token_length_drift"]["p_value"] < 0.05
    assert report["token_length_drift"]["current_mean_tokens"] > report["token_length_drift"]["baseline_mean_tokens"]
    assert report["status"] == "WARNING"


def test_text_drift_detector_sentiment_psi_drift():
    baseline_texts = ["good product fast shipping"] * 40
    baseline_labels = ["positive"] * 32 + ["negative"] * 8  # 80/20
    current_predictions = ["positive"] * 4 + ["negative"] * 36  # 10/90

    detector = TextDriftDetector()
    report = detector.analyze(
        baseline_texts=baseline_texts,
        current_texts=baseline_texts,
        baseline_labels=baseline_labels,
        current_predictions=current_predictions,
        text_column="review_text",
    )
    assert report["sentiment_distribution_psi"]["psi_score"] >= 0.25
    assert report["sentiment_distribution_psi"]["drifted"] is True
    assert report["status"] == "DRIFT_DETECTED"


def test_text_drift_detector_column_transformer_count_vectorizer():
    df = pd.DataFrame({
        "review_text": ["fast shipping great item", "slow delivery bad item"] * 10,
        "sentiment": ["positive", "negative"] * 10,
    })
    pipe = Pipeline([
        ("prep", ColumnTransformer([("txt", CountVectorizer(), "review_text")])),
        ("clf", LogisticRegression()),
    ])
    pipe.fit(df[["review_text"]], df["sentiment"])

    detector = TextDriftDetector(pipeline=pipe)
    report = detector.analyze(
        baseline_texts=df["review_text"].tolist(),
        current_texts=df["review_text"].tolist()[:10],
        baseline_labels=df["sentiment"].tolist(),
        current_predictions=df["sentiment"].tolist()[:10],
        text_column="review_text",
    )
    assert report["vocab_source"] == "pipeline_vectorizer"
    assert report["status"] == "HEALTHY"


# ---------------------------------------------------------------------------
# API Tests: Auth, Tenant Isolation, Validation, Simulation Modes
# ---------------------------------------------------------------------------

def test_text_drift_auth_and_tenant_isolation(client, db_session, tmp_path):
    t1, u1, tok1 = _make_tenant_user(db_session, "alpha", "alice")
    _t2, _u2, tok2 = _make_tenant_user(db_session, "beta", "bob")
    project, _ = _create_nlp_project_with_dataset(db_session, t1, u1, tmp_path)

    # 401 Unauthenticated
    assert client.get(f"/api/projects/{project.id}/drift/text").status_code == 401
    assert client.post(
        f"/api/projects/{project.id}/drift/text/simulate",
        json={"drift_type": "normal", "samples": 10},
    ).status_code == 401

    # 403 Cross-tenant
    headers_t2 = {"Authorization": f"Bearer {tok2}"}
    assert client.get(f"/api/projects/{project.id}/drift/text", headers=headers_t2).status_code == 403
    assert client.post(
        f"/api/projects/{project.id}/drift/text/simulate",
        json={"drift_type": "normal", "samples": 10},
        headers=headers_t2,
    ).status_code == 403

    # 404 Missing project
    headers_t1 = {"Authorization": f"Bearer {tok1}"}
    assert client.get("/api/projects/nonexistent-id/drift/text", headers=headers_t1).status_code == 404


def test_text_drift_rejects_non_text_project(client, db_session, tmp_path):
    t1, u1, tok1 = _make_tenant_user(db_session, "taborg", "tabuser")
    headers = {"Authorization": f"Bearer {tok1}"}

    df = pd.DataFrame({"age": [25, 30, 40, 50], "income": [5000, 6000, 7000, 8000], "churn": [0, 1, 0, 1]})
    csv_path = tmp_path / "tabular.csv"
    df.to_csv(csv_path, index=False)

    project = Project(
        name="Tabular Churn",
        task_type="classification",
        target_column="churn",
        tenant_id=t1.id,
        owner_id=u1.id,
    )
    db_session.add(project)
    db_session.commit()
    db_session.refresh(project)

    ds = Dataset(
        project_id=project.id,
        filename="tabular.csv",
        storage_uri=str(csv_path),
        rows=4,
        columns=3,
        profile_json={
            "features": [
                {"name": "age", "dtype": "numeric"},
                {"name": "income", "dtype": "numeric"},
                {"name": "churn", "dtype": "categorical"},
            ]
        },
    )
    db_session.add(ds)
    db_session.commit()

    resp_get = client.get(f"/api/projects/{project.id}/drift/text", headers=headers)
    assert resp_get.status_code == 400

    resp_sim = client.post(
        f"/api/projects/{project.id}/drift/text/simulate",
        json={"drift_type": "normal", "samples": 10},
        headers=headers,
    )
    assert resp_sim.status_code == 400


def test_text_drift_simulate_validation_errors(client, db_session, tmp_path):
    t1, u1, tok1 = _make_tenant_user(db_session, "valorg", "valuser")
    headers = {"Authorization": f"Bearer {tok1}"}
    project, _ = _create_nlp_project_with_dataset(db_session, t1, u1, tmp_path)

    # Invalid drift_type
    r1 = client.post(
        f"/api/projects/{project.id}/drift/text/simulate",
        json={"drift_type": "unknown_shift", "samples": 20},
        headers=headers,
    )
    assert r1.status_code == 422

    # Samples below minimum (ge=5)
    r2 = client.post(
        f"/api/projects/{project.id}/drift/text/simulate",
        json={"drift_type": "normal", "samples": 2},
        headers=headers,
    )
    assert r2.status_code == 422

    # Samples above maximum (le=200)
    r3 = client.post(
        f"/api/projects/{project.id}/drift/text/simulate",
        json={"drift_type": "normal", "samples": 250},
        headers=headers,
    )
    assert r3.status_code == 422


def test_text_drift_api_all_simulation_modes_and_pipeline_vocab(client, db_session, tmp_path):
    t1, u1, tok1 = _make_tenant_user(db_session, "nlporg", "nlpuser")
    headers = {"Authorization": f"Bearer {tok1}"}
    project, _ = _create_nlp_project_with_dataset(db_session, t1, u1, tmp_path, with_pipeline=True)

    # 0. Before any logs -> INSUFFICIENT_DATA
    r0 = client.get(f"/api/projects/{project.id}/drift/text", headers=headers)
    assert r0.status_code == 200
    d0 = r0.json()
    assert d0["project_id"] == project.id
    assert d0["status"] == "INSUFFICIENT_DATA"
    assert d0["total_predictions_logged"] == 0
    assert d0["min_required"] == 5
    assert d0["text_column"] == "review_text"
    assert d0["vocab_source"] == "pipeline_vectorizer"
    assert d0["baseline_vocab_size"] > 0
    assert d0["last_prediction_at"] is None

    # 1. Simulate normal -> HEALTHY
    s_norm = client.post(
        f"/api/projects/{project.id}/drift/text/simulate",
        json={"drift_type": "normal", "samples": 30},
        headers=headers,
    )
    assert s_norm.status_code == 200
    assert s_norm.json()["status"] == "success"
    assert s_norm.json()["simulated_samples"] == 30
    assert s_norm.json()["drift_type"] == "normal"

    r_norm = client.get(f"/api/projects/{project.id}/drift/text", headers=headers)
    assert r_norm.status_code == 200
    d_norm = r_norm.json()
    assert d_norm["status"] == "HEALTHY"
    assert d_norm["oov_rate"] < 0.15
    assert d_norm["token_length_drift"]["drifted"] is False
    assert d_norm["sentiment_distribution_psi"]["drifted"] is False
    assert d_norm["last_prediction_at"] is not None

    # Clear logs before next mode
    assert client.delete(f"/api/projects/{project.id}/drift/logs", headers=headers).status_code == 200

    # 2. Simulate oov_shift -> DRIFT_DETECTED
    s_oov = client.post(
        f"/api/projects/{project.id}/drift/text/simulate",
        json={"drift_type": "oov_shift", "samples": 30},
        headers=headers,
    )
    assert s_oov.status_code == 200
    assert s_oov.json()["drift_type"] == "oov_shift"

    r_oov = client.get(f"/api/projects/{project.id}/drift/text", headers=headers)
    assert r_oov.status_code == 200
    d_oov = r_oov.json()
    assert d_oov["status"] == "DRIFT_DETECTED"
    assert d_oov["oov_rate"] >= 0.30
    assert len(d_oov["top_oov_tokens"]) > 0
    assert len(d_oov["top_oov_tokens"]) <= 20

    assert client.delete(f"/api/projects/{project.id}/drift/logs", headers=headers).status_code == 200

    # 3. Simulate length_shift -> WARNING (drifted token length, 0% OOV)
    s_len = client.post(
        f"/api/projects/{project.id}/drift/text/simulate",
        json={"drift_type": "length_shift", "samples": 30},
        headers=headers,
    )
    assert s_len.status_code == 200
    assert s_len.json()["drift_type"] == "length_shift"

    r_len = client.get(f"/api/projects/{project.id}/drift/text", headers=headers)
    assert r_len.status_code == 200
    d_len = r_len.json()
    assert d_len["token_length_drift"]["drifted"] is True
    assert d_len["token_length_drift"]["p_value"] < 0.05
    assert d_len["token_length_drift"]["current_mean_tokens"] > d_len["token_length_drift"]["baseline_mean_tokens"]
    assert d_len["status"] == "WARNING"

    assert client.delete(f"/api/projects/{project.id}/drift/logs", headers=headers).status_code == 200

    # 4. Simulate sentiment_shift -> DRIFT_DETECTED (PSI >= 0.25)
    s_sent = client.post(
        f"/api/projects/{project.id}/drift/text/simulate",
        json={"drift_type": "sentiment_shift", "samples": 30},
        headers=headers,
    )
    assert s_sent.status_code == 200
    assert s_sent.json()["drift_type"] == "sentiment_shift"

    r_sent = client.get(f"/api/projects/{project.id}/drift/text", headers=headers)
    assert r_sent.status_code == 200
    d_sent = r_sent.json()
    assert d_sent["sentiment_distribution_psi"]["drifted"] is True
    assert d_sent["sentiment_distribution_psi"]["psi_score"] >= 0.25
    assert d_sent["status"] == "DRIFT_DETECTED"


def test_be4_cand_nlp_recommended_stopwords_and_bigrams_not_flagged_as_oov():
    """BE-4: Fitted Phase 9.3 cand_nlp_recommended (stopwords + (1,2) n-grams) must not flag stopwords as OOV."""
    from preprocessing.pipeline_builder import build_pipeline
    from profiling.profiler import profile_dataset

    baseline_rows = [
        ("the product is great and the delivery was very fast for this order", "positive"),
        ("this item is awesome and it works well with my setup", "positive"),
        ("i am happy with the quality of this purchase and the service", "positive"),
        ("the build is solid and it arrived on time in a nice box", "positive"),
        ("the product is terrible and it broke after one day of use", "negative"),
        ("this item is awful and the shipping was very slow for my order", "negative"),
        ("i am disappointed with the poor quality of this cheap purchase", "negative"),
        ("the service is bad and it was a total waste of my money", "negative"),
    ] * 4
    df = pd.DataFrame(baseline_rows, columns=["review_text", "sentiment"])
    profile = profile_dataset(df, "sentiment", task_type="sentiment_analysis")

    decisions = [
        {"column_name": "review_text", "category": "text_cleaning", "selected_action": "full_text_clean"},
        {"column_name": "review_text", "category": "text_vectorization", "selected_action": "sublinear_tfidf"},
        {"column_name": "review_text", "category": "text_ngrams", "selected_action": "unigram_bigram"},
        {"column_name": "review_text", "category": "text_stopwords", "selected_action": "negation_preserving_stopwords"},
    ]
    pipe, _ = build_pipeline(decisions, profile.features, LogisticRegression(max_iter=300))
    pipe.fit(df[["review_text"]], df["sentiment"])

    # Verify fitted vectorizer actually has bigrams and stopwords
    fitted_vec = pipe.named_steps["preprocessor"].named_transformers_["text_review_text"].named_steps["vectorizer"]
    assert any(" " in tok for tok in fitted_vec.vocabulary_.keys())
    assert len(fitted_vec.get_stop_words() or []) > 0

    # Normal in-domain production texts rich in ordinary stopwords ("the", "is", "and", "of", "this", "was")
    detector = TextDriftDetector(pipeline=pipe)
    report = detector.analyze(
        baseline_texts=df["review_text"].tolist(),
        current_texts=df["review_text"].tolist()[:16],
        baseline_labels=df["sentiment"].tolist(),
        current_predictions=df["sentiment"].tolist()[:16],
        text_column="review_text",
    )

    assert report["vocab_source"] == "pipeline_vectorizer"
    assert report["status"] == "HEALTHY"
    assert report["oov_rate"] == 0.0
    oov_tokens = {item["token"] for item in report["top_oov_tokens"]}
    assert not (oov_tokens & {"the", "is", "and", "of", "this", "was", "with", "for"})
    # Unigram-only vocab size should be strictly smaller than full unigram+bigram vocabulary
    assert report["baseline_vocab_size"] < len(fitted_vec.vocabulary_)
