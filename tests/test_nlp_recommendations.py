"""Unit & API integration tests for Phase 9.3 — NLP Preprocessing Recommendations & Candidate Strategy."""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.base import clone
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

_API_PATH = Path(__file__).parent.parent / "apps" / "api"
_ML_ENGINE_PATH = Path(__file__).parent.parent / "packages" / "ml_engine"
if str(_API_PATH) not in sys.path:
    sys.path.insert(0, str(_API_PATH))
if str(_ML_ENGINE_PATH) not in sys.path:
    sys.path.insert(0, str(_ML_ENGINE_PATH))

from profiling.profiler import profile_dataset
from preprocessing.pipeline_builder import build_pipeline
from preprocessing.text_transformers import TextCleanerTransformer
from recommendations.engine import generate_recommendations
from recommendations.candidate_evaluator import (
    evaluate_treatment_candidates,
    generate_treatment_candidates,
)


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def balanced_sentiment_df() -> pd.DataFrame:
    pos_templates = [
        "I absolutely love this product, the quality is amazing and delivery was super fast!",
        "Great purchase! Works exactly as described and the build quality is top notch.",
        "Fantastic experience, customer support was helpful and not rude at all.",
        "Very happy with this item, would definitely recommend to friends and family.",
        "Best value for money, exceeded my expectations in every single way.",
        "Really impressed by the design and durability, totally worth the price!",
    ]
    neg_templates = [
        "Terrible product, it broke after two days and customer service did not help at all!",
        "Worst purchase ever. The item arrived damaged and is completely useless.",
        "Not good at all, very cheap materials and slow shipping, avoid this seller.",
        "Horrible quality, stopped working immediately and refund process was awful.",
        "Very disappointed, does not match the description and feels poorly made.",
        "Awful experience, waste of money and I will never buy from here again.",
    ]
    rows = []
    for i in range(18):
        rows.append({
            "review_text": f"{pos_templates[i % len(pos_templates)]} order #{i}",
            "sentiment": "positive",
        })
        rows.append({
            "review_text": f"{neg_templates[i % len(neg_templates)]} order #{i}",
            "sentiment": "negative",
        })
    return pd.DataFrame(rows)


@pytest.fixture
def imbalanced_sentiment_df() -> pd.DataFrame:
    rows = []
    for i in range(36):
        rows.append({
            "review_text": f"Great reliable product works nicely every single day review {i}",
            "sentiment": "positive",
        })
    for i in range(9):
        rows.append({
            "review_text": f"Horrible broken product not working at all very bad experience {i}",
            "sentiment": "negative",
        })
    return pd.DataFrame(rows)


# =============================================================================
# 1. UNIT TESTS: EVIDENCE-BASED NLP RECOMMENDATIONS (ALL 4 CATEGORIES + BRANCHES)
# =============================================================================

def test_nlp_recommendations_all_categories_and_no_numeric_recs(balanced_sentiment_df):
    profile = profile_dataset(balanced_sentiment_df, "sentiment", task_type="sentiment_analysis")
    recs = generate_recommendations(balanced_sentiment_df, profile, task_type="sentiment_analysis")

    categories = {r.category for r in recs}
    assert {"text_cleaning", "text_vectorization", "text_ngrams", "text_stopwords"}.issubset(categories)

    # No numeric scaling, outlier, or false leakage recs on text column
    forbidden = [
        r for r in recs
        if r.column == "review_text" and r.category in ("scaling", "outlier", "encoding", "data_leakage")
    ]
    assert forbidden == []


def test_text_cleaning_threshold_branches():
    noisy_df = pd.DataFrame({
        "review_text": [
            "CHECK THIS OUT!! https://spam.example.com <br> AMAZING DEAL!!!",
            "BUY NOW AT www.shop.test <p>SUPER CHEAP</p>!!!",
            "GREAT PRODUCT!! 100% RECOMMENDED!!",
            "TERRIBLE SERVICE!! http://bad.example.com",
            "NOT GOOD AT ALL!! <b>BROKEN</b>",
            "AWESOME ITEM!!",
        ],
        "sentiment": ["positive", "positive", "positive", "negative", "negative", "negative"],
    })
    noisy_profile = profile_dataset(noisy_df, "sentiment", task_type="sentiment_analysis")
    noisy_recs = generate_recommendations(noisy_df, noisy_profile, task_type="sentiment_analysis")
    cleaning_noisy = next(r for r in noisy_recs if r.category == "text_cleaning")
    assert cleaning_noisy.recommended_action == "full_text_clean"
    assert "basic_lowercase" in cleaning_noisy.alternatives
    assert "leave_unchanged" in cleaning_noisy.alternatives

    clean_df = pd.DataFrame({
        "review_text": [
            "this product works very well for daily use",
            "really pleased with the steady performance overall",
            "good build quality and reliable delivery speed",
            "the item stopped working after one week",
            "poor battery life and disappointing display brightness",
            "not satisfied with the packaging or material",
        ],
        "sentiment": ["positive", "positive", "positive", "negative", "negative", "negative"],
    })
    clean_profile = profile_dataset(clean_df, "sentiment", task_type="sentiment_analysis")
    clean_recs = generate_recommendations(clean_df, clean_profile, task_type="sentiment_analysis")
    cleaning_clean = next(r for r in clean_recs if r.category == "text_cleaning")
    assert cleaning_clean.recommended_action == "basic_lowercase"
    assert "full_text_clean" in cleaning_clean.alternatives
    assert "leave_unchanged" in cleaning_clean.alternatives


def test_text_vectorization_ngrams_and_stopwords_threshold_branches(balanced_sentiment_df):
    profile = profile_dataset(balanced_sentiment_df, "sentiment", task_type="sentiment_analysis")

    # Branch A: Short + high lexical richness -> char_ngram_tfidf, unigram_only, keep_all_stopwords
    tp_short_slang = {
        "text_column": "review_text",
        "vocab_size": 300,
        "lexical_richness": 0.78,
        "stopword_ratio": 0.15,
        "uppercase_ratio": 0.05,
        "punctuation_ratio": 0.02,
        "token_stats": {"mean": 8.0},
        "has_urls": False,
        "has_html": False,
    }
    recs_a = generate_recommendations(
        balanced_sentiment_df, profile, task_type="sentiment_analysis", text_profile=tp_short_slang
    )
    by_cat_a = {r.category: r for r in recs_a}
    assert by_cat_a["text_vectorization"].recommended_action == "char_ngram_tfidf"
    assert by_cat_a["text_ngrams"].recommended_action == "unigram_only"
    assert by_cat_a["text_stopwords"].recommended_action == "keep_all_stopwords"

    # Branch B: Large vocab + long docs + high stopwords -> sublinear_tfidf, unigram_bigram, negation_preserving_stopwords
    tp_large_corpus = {
        "text_column": "review_text",
        "vocab_size": 2500,
        "lexical_richness": 0.35,
        "stopword_ratio": 0.42,
        "uppercase_ratio": 0.22,
        "punctuation_ratio": 0.12,
        "token_stats": {"mean": 28.0},
        "has_urls": True,
        "has_html": False,
    }
    recs_b = generate_recommendations(
        balanced_sentiment_df, profile, task_type="sentiment_analysis", text_profile=tp_large_corpus
    )
    by_cat_b = {r.category: r for r in recs_b}
    assert by_cat_b["text_cleaning"].recommended_action == "full_text_clean"
    assert by_cat_b["text_vectorization"].recommended_action == "sublinear_tfidf"
    assert by_cat_b["text_ngrams"].recommended_action == "unigram_bigram"
    assert by_cat_b["text_stopwords"].recommended_action == "negation_preserving_stopwords"

    # Branch C: Moderate vocab & length (neither short-slang nor >1000 vocab) -> standard_tfidf
    tp_moderate = {
        "text_column": "review_text",
        "vocab_size": 650,
        "lexical_richness": 0.40,
        "stopword_ratio": 0.28,
        "uppercase_ratio": 0.04,
        "punctuation_ratio": 0.03,
        "token_stats": {"mean": 18.0},
        "has_urls": False,
        "has_html": False,
    }
    recs_c = generate_recommendations(
        balanced_sentiment_df, profile, task_type="sentiment_analysis", text_profile=tp_moderate
    )
    by_cat_c = {r.category: r for r in recs_c}
    assert by_cat_c["text_vectorization"].recommended_action == "standard_tfidf"
    assert by_cat_c["text_ngrams"].recommended_action == "unigram_bigram"
    assert by_cat_c["text_stopwords"].recommended_action == "keep_all_stopwords"


# =============================================================================
# 2. UNIT TESTS: PIPELINE BUILDER NLP TRANSLATION & ZERO LEAKAGE
# =============================================================================

def test_pipeline_builder_translates_nlp_decisions(balanced_sentiment_df):
    profile = profile_dataset(balanced_sentiment_df, "sentiment", task_type="sentiment_analysis")

    # Baseline CountVectorizer + basic_lowercase + unigram_only + keep_all_stopwords
    decisions_base = [
        {"column_name": "review_text", "category": "text_cleaning", "selected_action": "basic_lowercase"},
        {"column_name": "review_text", "category": "text_vectorization", "selected_action": "count_vectorizer"},
        {"column_name": "review_text", "category": "text_ngrams", "selected_action": "unigram_only"},
        {"column_name": "review_text", "category": "text_stopwords", "selected_action": "keep_all_stopwords"},
    ]
    pipe_base, cfg_base = build_pipeline(decisions_base, profile.features, LogisticRegression(max_iter=500))
    text_pipe = pipe_base.named_steps["preprocessor"].transformers[0][1]
    cleaner: TextCleanerTransformer = text_pipe.named_steps["cleaner"]
    vec = text_pipe.named_steps["vectorizer"]

    assert cleaner.lowercase is True
    assert cleaner.strip_urls is False
    assert isinstance(vec, CountVectorizer)
    assert vec.ngram_range == (1, 1)
    assert vec.stop_words is None
    assert cfg_base["text_config"]["review_text"]["vectorizer"] == "count_vectorizer"

    # Alternative char_ngram_tfidf
    decisions_alt = [
        {"column_name": "review_text", "category": "text_cleaning", "selected_action": "full_text_clean"},
        {"column_name": "review_text", "category": "text_vectorization", "selected_action": "char_ngram_tfidf"},
        {"column_name": "review_text", "category": "text_ngrams", "selected_action": "char_3_5"},
        {"column_name": "review_text", "category": "text_stopwords", "selected_action": "keep_all_stopwords"},
    ]
    pipe_alt, cfg_alt = build_pipeline(decisions_alt, profile.features, LogisticRegression(max_iter=500))
    text_pipe_alt = pipe_alt.named_steps["preprocessor"].transformers[0][1]
    vec_alt = text_pipe_alt.named_steps["vectorizer"]
    assert isinstance(vec_alt, TfidfVectorizer)
    assert vec_alt.analyzer == "char_wb"
    assert vec_alt.ngram_range == (3, 5)
    assert vec_alt.sublinear_tf is True
    assert cfg_alt["text_config"]["review_text"]["analyzer"] == "char_wb"


def test_pipeline_builder_nlp_zero_leakage(balanced_sentiment_df):
    df = balanced_sentiment_df.copy()
    # Inject a unique marker token only in the last row so we can verify zero leakage
    df.loc[len(df) - 1, "review_text"] = "terrible broken xylophoneleakagetoken999 item"
    profile = profile_dataset(df, "sentiment", task_type="sentiment_analysis")

    decisions = [
        {"column_name": "review_text", "category": "text_cleaning", "selected_action": "full_text_clean"},
        {"column_name": "review_text", "category": "text_vectorization", "selected_action": "sublinear_tfidf"},
        {"column_name": "review_text", "category": "text_ngrams", "selected_action": "unigram_bigram"},
        {"column_name": "review_text", "category": "text_stopwords", "selected_action": "negation_preserving_stopwords"},
    ]
    pipe, _ = build_pipeline(decisions, profile.features, LogisticRegression(max_iter=500))
    X = df[["review_text"]]
    y = df["sentiment"]

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    for train_idx, val_idx in skf.split(X, y):
        fold_pipe = clone(pipe)
        fold_pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
        fitted_vec = fold_pipe.named_steps["preprocessor"].named_transformers_["text_review_text"].named_steps["vectorizer"]

        if (len(df) - 1) in val_idx:
            assert "xylophoneleakagetoken999" not in fitted_vec.vocabulary_
        preds = fold_pipe.predict(X.iloc[val_idx])
        assert len(preds) == len(val_idx)


# =============================================================================
# 3. UNIT TESTS: NLP CANDIDATE GENERATOR & 3-FOLD PAIRED CV EVALUATOR
# =============================================================================

def test_generate_and_evaluate_nlp_candidates_balanced(balanced_sentiment_df):
    profile = profile_dataset(balanced_sentiment_df, "sentiment", task_type="sentiment_analysis")
    recs = generate_recommendations(balanced_sentiment_df, profile, task_type="sentiment_analysis")
    candidates = generate_treatment_candidates(profile, recs, task_type="sentiment_analysis")

    assert len(candidates) == 3
    ids = [c.candidate_id for c in candidates]
    assert ids == ["cand_nlp_recommended", "cand_nlp_baseline", "cand_nlp_alternative"]

    report = evaluate_treatment_candidates(
        df=balanced_sentiment_df,
        profile=profile,
        candidates=candidates,
        target_col="sentiment",
        task_type="sentiment_analysis",
        n_splits=3,
        seed=42,
    )
    assert report.task_type == "sentiment_analysis"
    assert report.benchmark_model == "logistic_regression"
    assert report.primary_metric == "f1_macro"
    assert report.validation_status in ("SUPERIOR", "INCONCLUSIVE", "SUBOPTIMAL")
    assert len(report.candidates) == 3
    assert [c.rank for c in report.candidates] == [1, 2, 3]
    assert len(report.baseline_fold_scores) == 3
    assert len(report.recommended_fold_scores) == 3
    assert len(report.fold_differences) == 3
    assert report.evaluation_metadata["cv_strategy"] == "StratifiedKFold"
    assert report.evaluation_metadata["scoring_metric"] == "f1_macro"


def test_evaluate_nlp_candidates_imbalanced_uses_complement_nb(imbalanced_sentiment_df):
    profile = profile_dataset(imbalanced_sentiment_df, "sentiment", task_type="sentiment_analysis")
    recs = generate_recommendations(imbalanced_sentiment_df, profile, task_type="sentiment_analysis")
    candidates = generate_treatment_candidates(profile, recs, task_type="sentiment_analysis")

    report = evaluate_treatment_candidates(
        df=imbalanced_sentiment_df,
        profile=profile,
        candidates=candidates,
        target_col="sentiment",
        task_type="sentiment_analysis",
        n_splits=3,
        seed=42,
    )
    assert report.benchmark_model == "complement_nb"
    assert report.primary_metric == "f1_macro"
    assert len(report.candidates) == 3
    assert all(0.0 <= c.primary_score <= 1.0 for c in report.candidates)


# =============================================================================
# 4. API INTEGRATION TESTS (FULL PHASE 9.3 WORKFLOW)
# =============================================================================

_test_engine = create_engine(
    "sqlite:///:memory:",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
_TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=_test_engine)


@pytest.fixture
def api_client():
    from database import Base, get_db
    from main import app
    from security import create_access_token, get_or_create_default_user

    Base.metadata.create_all(bind=_test_engine)

    def override_get_db():
        db = _TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    db = _TestingSessionLocal()
    admin_user = get_or_create_default_user(db)
    token = create_access_token(
        {
            "sub": admin_user.id,
            "email": admin_user.email,
            "role": admin_user.role,
            "tenant_id": admin_user.tenant_id,
        }
    )
    db.close()

    with TestClient(app, headers={"Authorization": f"Bearer {token}"}) as client:
        yield client

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=_test_engine)


def test_nlp_recommendations_and_candidates_api_flow(api_client, balanced_sentiment_df):
    # 1. Create sentiment_analysis project
    proj_res = api_client.post(
        "/api/projects",
        json={
            "name": "Phase 9.3 Sentiment E2E",
            "description": "NLP recommendation and candidate evaluation test",
            "task_type": "sentiment_analysis",
        },
    )
    assert proj_res.status_code == 201, proj_res.text
    project_id = proj_res.json()["id"]

    # 2. Upload sentiment CSV dataset
    csv_bytes = balanced_sentiment_df.to_csv(index=False).encode("utf-8")
    up_res = api_client.post(
        f"/api/projects/{project_id}/datasets",
        data={"target_column": "sentiment"},
        files={"file": ("reviews.csv", io.BytesIO(csv_bytes), "text/csv")},
    )
    assert up_res.status_code == 201, up_res.text
    dataset_id = up_res.json()["id"]

    # 3. GET /api/datasets/{id}/recommendations
    rec_res = api_client.get(f"/api/datasets/{dataset_id}/recommendations")
    assert rec_res.status_code == 200, rec_res.text
    recs = rec_res.json()
    rec_cats = {r["category"] for r in recs}
    assert {"text_cleaning", "text_vectorization", "text_ngrams", "text_stopwords"}.issubset(rec_cats)
    assert not any(
        r["column"] == "review_text" and r["category"] in ("scaling", "outlier")
        for r in recs
    )

    # 4. GET /api/projects/{id}/treatment-candidates
    cand_res = api_client.get(f"/api/projects/{project_id}/treatment-candidates")
    assert cand_res.status_code == 200, cand_res.text
    cands = cand_res.json()
    assert [c["candidate_id"] for c in cands] == [
        "cand_nlp_recommended",
        "cand_nlp_baseline",
        "cand_nlp_alternative",
    ]

    # 5. POST /api/projects/{id}/treatment-candidates/evaluate
    eval_res = api_client.post(f"/api/projects/{project_id}/treatment-candidates/evaluate")
    assert eval_res.status_code == 200, eval_res.text
    report = eval_res.json()
    assert report["task_type"] == "sentiment_analysis"
    assert report["primary_metric"] == "f1_macro"
    assert report["benchmark_model"] in ("logistic_regression", "complement_nb")
    assert len(report["candidates"]) == 3
    assert report["validation_status"] in ("SUPERIOR", "INCONCLUSIVE", "SUBOPTIMAL")

    # 6. POST /api/projects/{id}/treatment-candidates/apply
    apply_res = api_client.post(
        f"/api/projects/{project_id}/treatment-candidates/apply",
        json={"candidate_id": "cand_nlp_recommended"},
    )
    assert apply_res.status_code == 200, apply_res.text
    applied = apply_res.json()
    assert applied["status"] == "success"
    assert applied["candidate_id"] == "cand_nlp_recommended"
    assert applied["applied_count"] >= 4

    # 7. POST /api/projects/{id}/pipeline
    pipe_res = api_client.post(f"/api/projects/{project_id}/pipeline")
    assert pipe_res.status_code == 201, pipe_res.text
    pipe_data = pipe_res.json()
    text_cfg = pipe_data["config_json"]["text_config"]["review_text"]
    assert text_cfg["cleaning"] == "full_text_clean"
    assert text_cfg["vectorizer"] == "sublinear_tfidf"
    assert text_cfg["ngrams"] == "unigram_bigram"
    assert text_cfg["stopwords"] == "negation_preserving_stopwords"


# =============================================================================
# 5. BE-6 REGRESSION TESTS: SINGLE-CLASS / MIN_CLASS_COUNT=1 / CONFIDENCE LEVEL
# =============================================================================

def test_be6_single_class_and_min_class_count_one_sentiment_handled_gracefully(api_client):
    # 1. Single-class sentiment CSV upload returns 400 (never 500)
    proj_res = api_client.post(
        "/api/projects",
        json={"name": "Single Class Sentiment", "task_type": "sentiment_analysis"},
    )
    assert proj_res.status_code == 201
    project_id = proj_res.json()["id"]

    single_class_df = pd.DataFrame({
        "review_text": [
            "great product works well",
            "awesome quality fast delivery",
            "excellent item love it",
            "super nice and reliable",
            "fantastic value for money",
            "very happy with purchase",
        ],
        "sentiment": ["positive"] * 6,
    })
    up_single = api_client.post(
        f"/api/projects/{project_id}/datasets",
        data={"target_column": "sentiment"},
        files={"file": ("single.csv", io.BytesIO(single_class_df.to_csv(index=False).encode("utf-8")), "text/csv")},
    )
    assert up_single.status_code == 400

    # 2. min_class_count == 1 in evaluate_treatment_candidates returns INVALID_EVALUATION (never crashes)
    tiny_minority_df = pd.DataFrame({
        "review_text": [
            "great product works very well",
            "awesome quality fast delivery",
            "excellent item love it so much",
            "super nice and reliable service",
            "fantastic value for the money",
            "terrible broken item awful quality",
        ],
        "sentiment": ["positive", "positive", "positive", "positive", "positive", "negative"],
    })
    profile = profile_dataset(tiny_minority_df, "sentiment", task_type="sentiment_analysis")
    recs = generate_recommendations(tiny_minority_df, profile, task_type="sentiment_analysis")
    cands = generate_treatment_candidates(profile, recs, task_type="sentiment_analysis")

    report = evaluate_treatment_candidates(
        df=tiny_minority_df,
        profile=profile,
        candidates=cands,
        target_col="sentiment",
        task_type="sentiment_analysis",
        n_splits=3,
        seed=42,
    )
    assert report.validation_status == "INVALID_EVALUATION"
    assert report.evaluation_metadata.get("reason") == "insufficient_class_samples"

    # 3. Invalid confidence_level=1.5 on /treatment-candidates/evaluate returns 422
    up_tiny = api_client.post(
        f"/api/projects/{project_id}/datasets",
        data={"target_column": "sentiment"},
        files={"file": ("tiny.csv", io.BytesIO(tiny_minority_df.to_csv(index=False).encode("utf-8")), "text/csv")},
    )
    assert up_tiny.status_code == 201
    bad_ci = api_client.post(
        f"/api/projects/{project_id}/treatment-candidates/evaluate?confidence_level=1.5"
    )
    assert bad_ci.status_code == 422
