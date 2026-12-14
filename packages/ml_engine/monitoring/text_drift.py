from __future__ import annotations

import collections
import os
import pickle
import re
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

try:
    from profiling.text_profiler import TOKEN_PATTERN
except ImportError:
    TOKEN_PATTERN = re.compile(r"\b[a-zA-Z0-9_'\-]+\b")


def _tokenize(text: str) -> list[str]:
    if not text:
        return []
    return TOKEN_PATTERN.findall(str(text).lower())


def _extract_vectorizer_info(
    obj: Any, _visited: set[int] | None = None
) -> tuple[set[str], set[str]] | None:
    """
    Recursively locate a fitted word-level TfidfVectorizer/CountVectorizer and return
    (unigram_vocabulary, stop_words).
    Bigrams/n-grams containing spaces are excluded from unigram_vocabulary so unigram
    OOV matching is not distorted, and fitted stop_words are extracted so stopwords
    stripped by the vectorizer are never falsely counted as OOV.
    """
    if obj is None:
        return None
    if _visited is None:
        _visited = set()
    obj_id = id(obj)
    if obj_id in _visited:
        return None
    _visited.add(obj_id)

    # Check if this object is a fitted word-level text vectorizer
    vocab = getattr(obj, "vocabulary_", None)
    if isinstance(vocab, dict) and len(vocab) > 0:
        analyzer = getattr(obj, "analyzer", "word")
        # Character n-gram vectorizers cannot be directly matched against word tokens
        if analyzer == "word":
            unigram_vocab = {str(tok).lower() for tok in vocab.keys() if " " not in str(tok)}
            if unigram_vocab:
                raw_stop = (
                    obj.get_stop_words()
                    if hasattr(obj, "get_stop_words")
                    else getattr(obj, "stop_words", None)
                )
                stop_words = {str(w).lower() for w in (raw_stop or [])}
                return unigram_vocab, stop_words

    # Traverse sklearn Pipeline
    named_steps = getattr(obj, "named_steps", None)
    if isinstance(named_steps, dict):
        for step in named_steps.values():
            found = _extract_vectorizer_info(step, _visited)
            if found:
                return found

    steps = getattr(obj, "steps", None)
    if isinstance(steps, (list, tuple)):
        for item in steps:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                found = _extract_vectorizer_info(item[1], _visited)
                if found:
                    return found

    # Traverse sklearn ColumnTransformer
    for attr in ("transformers_", "transformers"):
        transformers = getattr(obj, attr, None)
        if isinstance(transformers, (list, tuple)):
            for item in transformers:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    trans = item[1]
                    if trans not in ("drop", "passthrough", None):
                        found = _extract_vectorizer_info(trans, _visited)
                        if found:
                            return found

    # Traverse sklearn FeatureUnion
    transformer_list = getattr(obj, "transformer_list", None)
    if isinstance(transformer_list, (list, tuple)):
        for item in transformer_list:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                found = _extract_vectorizer_info(item[1], _visited)
                if found:
                    return found

    # Traverse meta-estimators
    for attr in ("estimator", "base_estimator", "best_estimator_"):
        inner = getattr(obj, attr, None)
        if inner is not None and inner is not obj:
            found = _extract_vectorizer_info(inner, _visited)
            if found:
                return found

    return None


def _extract_vectorizer_vocabulary(obj: Any, _visited: set[int] | None = None) -> set[str] | None:
    """Backward-compatible wrapper returning only the unigram vocabulary set."""
    info = _extract_vectorizer_info(obj, _visited)
    return info[0] if info else None


class TextDriftDetector:
    """
    NLP-specific drift detector measuring:
    1. Out-Of-Vocabulary (OOV) rate + top-20 unseen tokens.
    2. Document token length distribution drift (two-sample KS-Test).
    3. Predicted sentiment class shift (Population Stability Index - PSI).
    """

    def __init__(
        self,
        pipeline_path: str | Path | None = None,
        pipeline: Any | None = None,
        min_required: int = 5,
        oov_warning_threshold: float = 0.15,
        oov_drift_threshold: float = 0.30,
        length_p_threshold: float = 0.05,
        psi_warning_threshold: float = 0.10,
        psi_drift_threshold: float = 0.25,
        top_oov_limit: int = 20,
    ) -> None:
        self.pipeline_path = str(pipeline_path) if pipeline_path is not None else None
        self.pipeline = pipeline
        self.min_required = min_required
        self.oov_warning_threshold = oov_warning_threshold
        self.oov_drift_threshold = oov_drift_threshold
        self.length_p_threshold = length_p_threshold
        self.psi_warning_threshold = psi_warning_threshold
        self.psi_drift_threshold = psi_drift_threshold
        self.top_oov_limit = top_oov_limit

    def _resolve_baseline_vocabulary_and_stopwords(
        self,
        baseline_texts: list[str],
    ) -> tuple[set[str], str, set[str]]:
        """
        Resolve baseline unigram vocabulary and vectorizer stop_words:
        1. Primary: fitted word-level TfidfVectorizer/CountVectorizer inside pipeline.pkl.
        2. Fallback: unigram token set extracted from baseline dataset texts.
        """
        pipe_obj = self.pipeline
        if pipe_obj is None and self.pipeline_path and os.path.exists(self.pipeline_path):
            try:
                with open(self.pipeline_path, "rb") as f:
                    pipe_obj = pickle.load(f)
            except Exception:
                pipe_obj = None

        if pipe_obj is not None:
            info = _extract_vectorizer_info(pipe_obj)
            if info:
                vocab, stop_words = info
                return vocab, "pipeline_vectorizer", stop_words

        csv_vocab: set[str] = set()
        for text in baseline_texts:
            csv_vocab.update(_tokenize(text))
        return csv_vocab, "baseline_csv", set()

    def resolve_baseline_vocabulary(
        self,
        baseline_texts: list[str],
    ) -> tuple[set[str], str]:
        """
        Resolve baseline vocabulary:
        1. Primary: fitted word-level TfidfVectorizer/CountVectorizer inside pipeline.pkl.
        2. Fallback: unigram token set extracted from baseline dataset texts.
        """
        vocab, source, _ = self._resolve_baseline_vocabulary_and_stopwords(baseline_texts)
        return vocab, source

    def _compute_oov(
        self,
        current_tokens_per_doc: list[list[str]],
        baseline_vocab: set[str],
        stop_words: set[str] | None = None,
    ) -> tuple[float, list[dict[str, Any]]]:
        total_tokens = 0
        oov_counter: collections.Counter[str] = collections.Counter()
        effective_stop = stop_words or set()

        for tokens in current_tokens_per_doc:
            filtered = [tok for tok in tokens if tok not in effective_stop] if effective_stop else tokens
            total_tokens += len(filtered)
            for tok in filtered:
                if tok not in baseline_vocab:
                    oov_counter[tok] += 1

        if total_tokens == 0:
            return 0.0, []

        oov_count = sum(oov_counter.values())
        oov_rate = round(float(oov_count / total_tokens), 4)

        sorted_oov = sorted(oov_counter.items(), key=lambda kv: (-kv[1], kv[0]))
        top_oov_tokens = [
            {"token": tok, "count": int(cnt)}
            for tok, cnt in sorted_oov[: self.top_oov_limit]
        ]
        return oov_rate, top_oov_tokens

    def _compute_token_length_drift(
        self,
        baseline_lengths: np.ndarray,
        current_lengths: np.ndarray,
    ) -> dict[str, Any]:
        b_mean = round(float(np.mean(baseline_lengths)), 2) if len(baseline_lengths) > 0 else 0.0
        c_mean = round(float(np.mean(current_lengths)), 2) if len(current_lengths) > 0 else 0.0

        if len(baseline_lengths) < 2 or len(current_lengths) < 2:
            return {
                "ks_statistic": 0.0,
                "p_value": 1.0,
                "baseline_mean_tokens": b_mean,
                "current_mean_tokens": c_mean,
                "drifted": False,
            }

        ks_res = stats.ks_2samp(baseline_lengths, current_lengths)
        ks_stat = float(ks_res.statistic)
        p_val = float(ks_res.pvalue)

        return {
            "ks_statistic": round(ks_stat, 4),
            "p_value": round(p_val, 4),
            "baseline_mean_tokens": b_mean,
            "current_mean_tokens": c_mean,
            "drifted": bool(p_val < self.length_p_threshold),
        }

    def _compute_sentiment_psi(
        self,
        baseline_labels: list[str],
        current_predictions: list[str],
    ) -> dict[str, Any]:
        clean_base = [str(x).strip() for x in baseline_labels if x is not None and str(x).strip() != ""]
        clean_curr = [str(x).strip() for x in current_predictions if x is not None and str(x).strip() != ""]

        if not clean_base or not clean_curr:
            base_props: dict[str, float] = {}
            if clean_base:
                b_counts = collections.Counter(clean_base)
                b_total = len(clean_base)
                base_props = {k: round(v / b_total, 4) for k, v in sorted(b_counts.items())}
            return {
                "psi_score": 0.0,
                "baseline_proportions": base_props,
                "current_proportions": {},
                "drifted": False,
            }

        b_counts = collections.Counter(clean_base)
        c_counts = collections.Counter(clean_curr)
        b_total = len(clean_base)
        c_total = len(clean_curr)

        all_classes = sorted(set(b_counts.keys()) | set(c_counts.keys()))
        eps = 1e-4

        psi_score = 0.0
        baseline_proportions: dict[str, float] = {}
        current_proportions: dict[str, float] = {}

        for cls in all_classes:
            b_prop = b_counts.get(cls, 0) / b_total
            c_prop = c_counts.get(cls, 0) / c_total
            baseline_proportions[cls] = round(float(b_prop), 4)
            current_proportions[cls] = round(float(c_prop), 4)

            e = max(b_prop, eps)
            a = max(c_prop, eps)
            psi_score += (a - e) * float(np.log(a / e))

        psi_rounded = round(float(psi_score), 4)
        return {
            "psi_score": psi_rounded,
            "baseline_proportions": baseline_proportions,
            "current_proportions": current_proportions,
            "drifted": bool(psi_rounded >= self.psi_drift_threshold),
        }

    def analyze(
        self,
        baseline_texts: list[str],
        current_texts: list[str],
        baseline_labels: list[str] | None = None,
        current_predictions: list[str] | None = None,
        text_column: str = "text",
    ) -> dict[str, Any]:
        """Compute full NLP text & vocabulary drift report."""
        clean_base_texts = [str(t) for t in baseline_texts if t is not None]
        clean_curr_texts = [str(t) for t in current_texts if t is not None]

        baseline_vocab, vocab_source, stop_words = self._resolve_baseline_vocabulary_and_stopwords(
            clean_base_texts
        )
        baseline_tokens_per_doc = [_tokenize(t) for t in clean_base_texts]
        baseline_lengths = np.array([len(toks) for toks in baseline_tokens_per_doc], dtype=float)

        total_logged = len(clean_curr_texts)
        base_labels_list = list(baseline_labels) if baseline_labels is not None else []
        curr_preds_list = list(current_predictions) if current_predictions is not None else []

        if total_logged < self.min_required:
            b_mean = round(float(np.mean(baseline_lengths)), 2) if len(baseline_lengths) > 0 else 0.0
            base_props: dict[str, float] = {}
            clean_base_lbls = [str(x).strip() for x in base_labels_list if x is not None and str(x).strip() != ""]
            if clean_base_lbls:
                b_counts = collections.Counter(clean_base_lbls)
                b_total = len(clean_base_lbls)
                base_props = {k: round(v / b_total, 4) for k, v in sorted(b_counts.items())}

            return {
                "status": "INSUFFICIENT_DATA",
                "total_predictions_logged": total_logged,
                "min_required": self.min_required,
                "text_column": text_column,
                "vocab_source": vocab_source,
                "baseline_vocab_size": len(baseline_vocab),
                "oov_rate": 0.0,
                "oov_threshold": self.oov_warning_threshold,
                "top_oov_tokens": [],
                "token_length_drift": {
                    "ks_statistic": 0.0,
                    "p_value": 1.0,
                    "baseline_mean_tokens": b_mean,
                    "current_mean_tokens": 0.0,
                    "drifted": False,
                },
                "sentiment_distribution_psi": {
                    "psi_score": 0.0,
                    "baseline_proportions": base_props,
                    "current_proportions": {},
                    "drifted": False,
                },
            }

        current_tokens_per_doc = [_tokenize(t) for t in clean_curr_texts]
        current_lengths = np.array([len(toks) for toks in current_tokens_per_doc], dtype=float)

        oov_rate, top_oov_tokens = self._compute_oov(
            current_tokens_per_doc, baseline_vocab, stop_words=stop_words
        )
        token_length_drift = self._compute_token_length_drift(baseline_lengths, current_lengths)
        sentiment_psi = self._compute_sentiment_psi(base_labels_list, curr_preds_list)

        psi_score = sentiment_psi["psi_score"]
        length_drifted = token_length_drift["drifted"]

        if (
            oov_rate >= self.oov_drift_threshold
            or psi_score >= self.psi_drift_threshold
            or (length_drifted and oov_rate >= self.oov_warning_threshold)
        ):
            status = "DRIFT_DETECTED"
        elif (
            oov_rate >= self.oov_warning_threshold
            or psi_score >= self.psi_warning_threshold
            or length_drifted
        ):
            status = "WARNING"
        else:
            status = "HEALTHY"

        return {
            "status": status,
            "total_predictions_logged": total_logged,
            "min_required": self.min_required,
            "text_column": text_column,
            "vocab_source": vocab_source,
            "baseline_vocab_size": len(baseline_vocab),
            "oov_rate": oov_rate,
            "oov_threshold": self.oov_warning_threshold,
            "top_oov_tokens": top_oov_tokens,
            "token_length_drift": token_length_drift,
            "sentiment_distribution_psi": sentiment_psi,
        }
