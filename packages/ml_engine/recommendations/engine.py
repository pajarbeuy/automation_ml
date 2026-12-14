from __future__ import annotations

"""
=============================================================================
ENGINE REKOMENDASI PREPROCESSING DETERMINISTIK (recommendations/engine.py)
=============================================================================
Fungsi Modul Ini:
Mengambil bukti statistik hasil profiling + konteks dataset → menghasilkan daftar
rekomendasi tindakan pra-pemrosesan data yang terurut berdasarkan skor keyakinan.

Prinsip Utama (ADR-003):
- Deterministik & Berbasis Bukti (Bukan tebakan LLM / acak).
- Tidak pernah mengubah dataset asli (Read-only / Immutable input).
- Setiap rekomendasi membawa: bukti (evidence), alasan (rationale), skor (score 0-100),
  dan opsi tindakan alternatif yang bisa dipilih user.
=============================================================================
"""

import re
import uuid
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from scipy import stats

from profiling.profiler import DatasetProfile
from profiling.text_profiler import profile_text
from detection.missing_detector import detect_missing
from detection.outlier_detector import detect_outliers
from detection.imbalance_detector import detect_imbalance
from detection.leakage_detector import detect_leakage

_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
_HTML_PATTERN = re.compile(r"<[^>]+>")


# =============================================================================
# 1. STRUKTUR DATA REKOMENDASI (DATACLASS)
# =============================================================================

@dataclass
class Recommendation:
    """
    Menyimpan satu objek rekomendasi tindakan pra-pemrosesan data.
    """
    id: str                   # UUID unik rekomendasi
    category: str             # Kategori: missing_value / outlier / encoding / scaling / class_imbalance
    column: str | None        # Nama kolom yang bersangkutan (None jika level dataset)
    recommended_action: str   # Tindakan utama yang direkomendasikan (misal: median_imputation)
    confidence: float         # Tingkat keyakinan (0.0 s/d 1.0)
    score: float              # Skor rekomendasi (0 s/d 100, bukan probabilitas)
    evidence: list[str]       # Daftar bukti statistik penyebab rekomendasi ini dibuat
    rationale: str            # Penjelasan alasan ilmiah pemilihan tindakan
    alternatives: list[str]   # Daftar opsi tindakan alternatif yang bisa di-override user
    status: str = "proposed"  # Status: proposed / accepted / overridden / rejected

    def to_dict(self) -> dict[str, Any]:
        """Mengubah objek Recommendation menjadi dictionary JSON-serializable."""
        return {
            "id": self.id,
            "category": self.category,
            "column": self.column,
            "recommended_action": self.recommended_action,
            "confidence": round(self.confidence, 3),
            "score": round(self.score, 1),
            "evidence": self.evidence,
            "rationale": self.rationale,
            "alternatives": self.alternatives,
            "status": self.status,
        }


# =============================================================================
# 2. AMBANG BATAS & REKOMENDASI MISSING VALUE
# =============================================================================

# Ambang batas statistik yang dapat dikonfigurasi
HIGH_MISSING_THRESHOLD = 0.40  # Jika > 40% kosong → pertimbangkan drop kolom
HIGH_SKEW_THRESHOLD = 1.0      # Jika |skewness| >= 1.0 → gunakan median alih-alih mean
HIGH_OUTLIER_THRESHOLD = 0.05  # Jika > 5% outlier → gunakan median / robust scaler


def _recommend_missing_numeric(
    column: str,
    missing_rate: float,
    skewness: float | None,
    outlier_rate: float | None,
    sample_size: int,
) -> Recommendation:
    """Menentukan rekomendasi penanganan nilai kosong untuk kolom NUMERIK."""
    evidence = [
        f"missing_rate={round(missing_rate * 100, 1)}%",
        f"dtype=numeric",
    ]
    if skewness is not None:
        evidence.append(f"skewness={round(skewness, 2)}")
    if outlier_rate is not None:
        evidence.append(f"outlier_rate_iqr={round(outlier_rate * 100, 1)}%")
    evidence.append(f"sample_size={sample_size}")

    # Kasus 1: Nilai kosong terlalu banyak (>= 40%) -> Drop Column
    if missing_rate >= HIGH_MISSING_THRESHOLD:
        action = "drop_column"
        confidence = 0.65
        score = 55.0
        rationale = (
            f"{round(missing_rate * 100, 1)}% dari total baris bernilai kosong. "
            "Mengimputasi kolom yang terlalu banyak kosong berisiko menambah noise besar. "
            "Disarankan menghapus kolom kecuali memiliki urgensi domain yang sangat tinggi."
        )
        alternatives = ["median_imputation", "mean_imputation", "knn_imputation"]

    # Kasus 2: Kemiringan distribusi tinggi atau ada outlier -> Median Imputation
    elif (skewness is not None and abs(skewness) >= HIGH_SKEW_THRESHOLD) or (
        outlier_rate is not None and outlier_rate >= HIGH_OUTLIER_THRESHOLD
    ):
        action = "median_imputation"
        confidence = 0.82
        score = 78.0
        rationale = (
            "Distribusi data miring atau memiliki nilai ekstrem (outlier). "
            "Imputasi Median lebih tahan terhadap bias outlier dibandingkan imputasi Mean."
        )
        alternatives = ["mean_imputation", "knn_imputation", "drop_rows"]

    # Kasus 3: Normal / Standar -> Median Imputation (Safe default)
    else:
        action = "median_imputation"
        confidence = 0.70
        score = 65.0
        rationale = (
            "Tingkat nilai kosong moderat dan distribusi data relatif simetris. "
            "Imputasi Median adalah opsi aman bawaan."
        )
        alternatives = ["mean_imputation", "knn_imputation", "drop_rows"]

    return Recommendation(
        id=str(uuid.uuid4()),
        category="missing_value",
        column=column,
        recommended_action=action,
        confidence=confidence,
        score=score,
        evidence=evidence,
        rationale=rationale,
        alternatives=alternatives,
    )


def _recommend_missing_categorical(
    column: str,
    missing_rate: float,
    unique_count: int,
    sample_size: int,
) -> Recommendation:
    """Menentukan rekomendasi penanganan nilai kosong untuk kolom KATEGORIKAL (Teks)."""
    evidence = [
        f"missing_rate={round(missing_rate * 100, 1)}%",
        f"dtype=categorical",
        f"unique_count={unique_count}",
        f"sample_size={sample_size}",
    ]

    if missing_rate >= HIGH_MISSING_THRESHOLD:
        action = "drop_column"
        confidence = 0.60
        score = 52.0
        rationale = (
            f"{round(missing_rate * 100, 1)}% nilai kosong pada kolom kategorikal. "
            "Disarankan menghapus kolom untuk menghindari manipulasi variabel kategorikal buatan."
        )
        alternatives = ["most_frequent_imputation", "constant_imputation"]

    else:
        action = "most_frequent_imputation"
        confidence = 0.75
        score = 70.0
        rationale = (
            "Imputasi dengan Modus (kategori terbanyak) menjaga distribusi kategori asli "
            "tanpa membuat kategori buatan baru."
        )
        alternatives = ["constant_imputation", "drop_rows", "drop_column"]

    return Recommendation(
        id=str(uuid.uuid4()),
        category="missing_value",
        column=column,
        recommended_action=action,
        confidence=confidence,
        score=score,
        evidence=evidence,
        rationale=rationale,
        alternatives=alternatives,
    )


# =============================================================================
# 3. REKOMENDASI OUTLIER
# =============================================================================

def _recommend_outlier(
    column: str,
    outlier_rate_iqr: float,
    outlier_rate_zscore: float,
    skewness: float | None,
) -> Recommendation:
    """Menentukan rekomendasi penanganan Outlier pada kolom numerik."""
    evidence = [
        f"outlier_rate_iqr={round(outlier_rate_iqr * 100, 1)}%",
        f"outlier_rate_robust_z={round(outlier_rate_zscore * 100, 1)}%",
    ]
    if skewness is not None:
        evidence.append(f"skewness={round(skewness, 2)}")

    both_agree = outlier_rate_zscore > 0.01

    if outlier_rate_iqr < 0.02:
        action = "leave_unchanged"
        confidence = 0.80
        score = 72.0
        rationale = (
            "Jumlah outlier sangat sedikit (<2%). Nilai ini mungkin fenomena asli data "
            "sehingga aman biarkan tetap seperti semula (leave unchanged)."
        )
        alternatives = ["winsorization", "iqr_filtering"]
    elif skewness is not None and abs(skewness) > 1.5:
        action = "robust_scaling"
        confidence = 0.72 if both_agree else 0.60
        score = 68.0 if both_agree else 56.0
        rationale = (
            "Fitur sangat miring dan memiliki outlier. RobustScaler menggunakan Median & IQR "
            "sehingga skala data tidak terpengaruh nilai ekstrem."
        )
        alternatives = ["winsorization", "iqr_filtering", "leave_unchanged"]
    else:
        action = "winsorization"
        confidence = 0.68 if both_agree else 0.55
        score = 63.0 if both_agree else 50.0
        rationale = (
            "Winsorization membatasi nilai ekstrem pada batas IQR fence "
            "tanpa perlu menghapus baris data dari dataset."
        )
        alternatives = ["leave_unchanged", "iqr_filtering", "robust_scaling"]

    return Recommendation(
        id=str(uuid.uuid4()),
        category="outlier",
        column=column,
        recommended_action=action,
        confidence=confidence,
        score=score,
        evidence=evidence,
        rationale=rationale,
        alternatives=alternatives,
    )


# =============================================================================
# 4. REKOMENDASI ENCODING (UBAH TEKS MENJADI ANGKA)
# =============================================================================

def _recommend_encoding(
    column: str,
    unique_count: int,
    sample_size: int,
) -> Recommendation:
    """Menentukan tipe encoding terbaik (One-Hot, Ordinal, atau Frequency)."""
    evidence = [
        f"unique_count={unique_count}",
        f"sample_size={sample_size}",
    ]

    HIGH_CARD = 50

    # Kardinalitas Tinggi (> 50 nilai unik) -> Frequency Encoding
    if unique_count > HIGH_CARD:
        action = "frequency_encoding"
        confidence = 0.60
        score = 55.0
        rationale = (
            f"Kardinalitas tinggi ({unique_count} kategori unik). One-Hot encoding akan membuat "
            f"terlalu banyak kolom baru (curse of dimensionality). Frequency encoding lebih aman."
        )
        evidence.append("warning=high_cardinality")
        alternatives = ["ordinal_encoding", "drop_column"]

    # Biner (2 nilai unik) -> Ordinal Encoding (0/1)
    elif unique_count <= 2:
        action = "ordinal_encoding"
        confidence = 0.88
        score = 85.0
        rationale = (
            "Fitur kategorikal biner (2 nilai unik). Ordinal encoding (0/1) sangat ringkas dan optimal."
        )
        alternatives = ["one_hot_encoding"]

    # Kardinalitas Rendah/Sedang -> One-Hot Encoding
    else:
        action = "one_hot_encoding"
        confidence = 0.82
        score = 78.0
        rationale = (
            f"Kardinalitas sedang ({unique_count} kategori). One-Hot encoding adalah standar "
            "untuk mencegah model memprediksikan tingkatan implisit antar kategori."
        )
        alternatives = ["ordinal_encoding", "frequency_encoding"]

    return Recommendation(
        id=str(uuid.uuid4()),
        category="encoding",
        column=column,
        recommended_action=action,
        confidence=confidence,
        score=score,
        evidence=evidence,
        rationale=rationale,
        alternatives=alternatives,
    )


# =============================================================================
# 5. REKOMENDASI SCALING (PENYESUAIAN SKALA ANGKA)
# =============================================================================

def _recommend_scaling(
    column: str,
    skewness: float | None,
    outlier_rate: float | None,
    feature_range: float | None,
) -> Recommendation:
    """Menentukan tipe Scaler terbaik (StandardScaler, RobustScaler, MinMaxScaler)."""
    evidence = []
    if skewness is not None:
        evidence.append(f"skewness={round(skewness, 2)}")
    if outlier_rate is not None:
        evidence.append(f"outlier_rate_iqr={round(outlier_rate * 100, 1)}%")
    if feature_range is not None:
        evidence.append(f"range={round(feature_range, 2)}")

    if outlier_rate and outlier_rate > HIGH_OUTLIER_THRESHOLD:
        action = "robust_scaling"
        confidence = 0.80
        score = 76.0
        rationale = (
            "Fitur memiliki outlier signifikan. RobustScaler menggunakan Median & IQR "
            "sehingga skala tidak rusak oleh nilai ekstrem."
        )
        alternatives = ["standard_scaling", "no_scaling"]

    elif skewness is not None and abs(skewness) < 0.5:
        action = "standard_scaling"
        confidence = 0.78
        score = 74.0
        rationale = (
            "Distribusi data relatif simetris tanpa outlier. "
            "StandardScaler (mean=0, variance=1) adalah opsi terbaik."
        )
        alternatives = ["min_max_scaling", "robust_scaling", "no_scaling"]

    else:
        action = "standard_scaling"
        confidence = 0.70
        score = 66.0
        rationale = (
            "StandardScaler adalah opsi standar yang baik untuk algoritma berbahan dasar jarak/gradien."
        )
        alternatives = ["robust_scaling", "min_max_scaling", "no_scaling"]

    return Recommendation(
        id=str(uuid.uuid4()),
        category="scaling",
        column=column,
        recommended_action=action,
        confidence=confidence,
        score=score,
        evidence=evidence,
        rationale=rationale,
        alternatives=alternatives,
    )


# =============================================================================
# 6. REKOMENDASI LEAKAGE (KEBOCORAN DATA)
# =============================================================================

def _recommend_leakage(
    leakage_type: str,
    column: str,
    severity: str,
    correlation_value: float | None,
    correlation_method: str | None,
    unique_ratio: float | None,
    evidence: list[str],
    recommendation_text: str,
) -> Recommendation:
    """
    Membuat Recommendation dari hasil LeakageReport.

    Score diberikan berdasarkan severity:
    - critical: 95 (tertinggi, harus ditangani sebelum training)
    - high:     88
    - medium:   75
    """
    severity_score = {"critical": 95.0, "high": 88.0, "medium": 75.0}
    severity_conf  = {"critical": 0.97, "high": 0.90, "medium": 0.80}

    score = severity_score.get(severity, 75.0)
    confidence = severity_conf.get(severity, 0.80)

    if leakage_type == "identifier":
        recommended_action = "drop_column"
        rationale = (
            f"Kolom '{column}' terdeteksi sebagai identifier (rasio unik = "
            f"{round((unique_ratio or 0) * 100, 1)}%). "
            "Identifier tidak membawa informasi prediktif dan menyebabkan "
            "overfitting sempurna (model menghafal ID, bukan belajar pola)."
        )
        alternatives = ["verify_manually"]
    else:  # target_proxy
        recommended_action = "drop_column"
        corr_str = f"{correlation_method}={round(correlation_value or 0, 4)}"
        rationale = (
            f"Kolom '{column}' memiliki korelasi sangat tinggi dengan target ({corr_str}). "
            "Kemungkinan besar merupakan proxy bocoran dari target yang dikumpulkan "
            "setelah label diketahui — menyebabkan model tidak bisa generalisasi ke data baru."
        )
        alternatives = ["verify_manually", "keep_if_valid_feature"]

    return Recommendation(
        id=str(uuid.uuid4()),
        category="data_leakage",
        column=column,
        recommended_action=recommended_action,
        confidence=confidence,
        score=score,
        evidence=evidence,
        rationale=rationale,
        alternatives=alternatives,
    )


# =============================================================================
# 7. REKOMENDASI CLASS IMBALANCE (KETIDAKSEIMBANGAN KELAS TARGET)
# =============================================================================

def _recommend_imbalance(
    minority_class: str,
    minority_prop: float,
    imbalance_ratio: float,
) -> Recommendation:
    """Rekomendasi penanganan ketidakseimbangan kelas pada kolom target."""
    evidence = [
        f"minority_class={minority_class}",
        f"minority_proportion={round(minority_prop * 100, 1)}%",
        f"imbalance_ratio={round(imbalance_ratio, 1)}:1",
    ]
    return Recommendation(
        id=str(uuid.uuid4()),
        category="class_imbalance",
        column=None,
        recommended_action="use_class_weight",
        confidence=0.75,
        score=70.0,
        evidence=evidence,
        rationale=(
            f"Dataset mengalami ketidakseimbangan kelas (rasio {round(imbalance_ratio, 1)}:1). "
            "Mengaktifkan class_weight='balanced' pada classifier adalah solusi pertama yang efisien."
        ),
        alternatives=["stratified_cv_only", "oversample_smote", "undersample"],
    )


def _recommend_target_skewness(
    target_col: str,
    skewness: float,
    min_val: float,
    max_val: float,
) -> Recommendation:
    """Rekomendasi penanganan kemiringan distribusi (skewness) pada target regresi."""
    is_non_negative = min_val >= 0
    recommended_action = "log1p_transform" if is_non_negative else "yeo_johnson_transform"
    alternatives = ["yeo_johnson_transform", "keep_original"] if is_non_negative else ["keep_original"]

    evidence = [
        f"target_skewness={round(skewness, 2)}",
        f"target_min={round(min_val, 2)}",
        f"target_max={round(max_val, 2)}",
    ]

    rationale = (
        f"Target regresi '{target_col}' mengalami kemiringan distribusi yang signifikan (skewness = {round(skewness, 2)}). "
        f"Menerapkan transformasi '{recommended_action}' dapat menstabilkan variansi residual dan mempermudah konvergensi model regresi."
    )

    return Recommendation(
        id=str(uuid.uuid4()),
        category="target_transformation",
        column=target_col,
        recommended_action=recommended_action,
        confidence=0.85,
        score=75.0,
        evidence=evidence,
        rationale=rationale,
        alternatives=alternatives,
    )


def _recommend_target_outliers(
    target_col: str,
    outlier_rate: float,
    outlier_count: int,
) -> Recommendation:
    """Rekomendasi mitigasi outlier ekstrim pada target regresi."""
    evidence = [
        f"target_outlier_rate={round(outlier_rate * 100, 1)}%",
        f"outlier_count={outlier_count}",
    ]
    rationale = (
        f"Ditemukan {round(outlier_rate * 100, 1)}% data ekstrim (outlier) pada target '{target_col}'. "
        "Disarankan memprioritaskan model regresi yang tangguh (robust) terhadap outlier seperti Random Forest, Gradient Boosting, atau Ridge."
    )
    return Recommendation(
        id=str(uuid.uuid4()),
        category="target_outliers",
        column=target_col,
        recommended_action="use_robust_models",
        confidence=0.75,
        score=65.0,
        evidence=evidence,
        rationale=rationale,
        alternatives=["clip_target_iqr", "keep_original"],
    )


# =============================================================================
# 7B. REKOMENDASI NLP / SENTIMENT ANALYSIS (PHASE 9.3)
# =============================================================================

def _detect_urls_and_html(series: pd.Series) -> tuple[bool, bool]:
    """Detect whether any text entries contain URLs or HTML tags."""
    sample = series.dropna().astype(str).head(2000)
    has_urls = any(_URL_PATTERN.search(text) is not None for text in sample)
    has_html = any(_HTML_PATTERN.search(text) is not None for text in sample)
    return has_urls, has_html


def _recommend_text_cleaning(
    column: str,
    uppercase_ratio: float,
    punctuation_ratio: float,
    has_urls: bool,
    has_html: bool,
) -> Recommendation:
    """Evidence-based recommendation for text cleaning strategy."""
    evidence = [
        f"uppercase_ratio={round(uppercase_ratio, 4)}",
        f"punctuation_ratio={round(punctuation_ratio, 4)}",
        f"urls_detected={has_urls}",
        f"html_detected={has_html}",
    ]

    if uppercase_ratio > 0.15 or punctuation_ratio > 0.10 or has_urls or has_html:
        action = "full_text_clean"
        confidence = 0.88
        score = 84.0
        rationale = (
            f"Kolom teks '{column}' mengandung noise permukaan signifikan "
            f"(uppercase={round(uppercase_ratio * 100, 1)}%, punctuation={round(punctuation_ratio * 100, 1)}%, "
            f"URL={has_urls}, HTML={has_html}). Pembersihan penuh (lowercase + hapus URL/HTML/karakter khusus) "
            "mengurangi fragmentasi kosakata."
        )
        alternatives = ["basic_lowercase", "leave_unchanged"]
    else:
        action = "basic_lowercase"
        confidence = 0.78
        score = 74.0
        rationale = (
            f"Kolom teks '{column}' relatif bersih dari URL, HTML, dan tanda baca berlebih. "
            "Normalisasi huruf kecil sederhana (basic_lowercase) sudah memadai untuk menyatukan token."
        )
        alternatives = ["full_text_clean", "leave_unchanged"]

    return Recommendation(
        id=str(uuid.uuid4()),
        category="text_cleaning",
        column=column,
        recommended_action=action,
        confidence=confidence,
        score=score,
        evidence=evidence,
        rationale=rationale,
        alternatives=alternatives,
    )


def _recommend_text_vectorization(
    column: str,
    vocab_size: int,
    avg_token_count: float,
    lexical_richness: float,
) -> Recommendation:
    """Evidence-based recommendation for text vectorization strategy."""
    evidence = [
        f"vocab_size={vocab_size}",
        f"avg_token_count={round(avg_token_count, 2)}",
        f"lexical_richness={round(lexical_richness, 4)}",
    ]

    if avg_token_count < 15.0 and lexical_richness > 0.65:
        action = "char_ngram_tfidf"
        confidence = 0.84
        score = 81.0
        rationale = (
            f"Dokumen pada '{column}' cenderung pendek (rata-rata {round(avg_token_count, 1)} token) "
            f"dengan keragaman leksikal tinggi (lexical_richness={round(lexical_richness, 2)}). "
            "Character n-gram TF-IDF (char_wb 3-5) lebih tangguh terhadap typo, slang, dan kosakata jarang."
        )
        alternatives = ["sublinear_tfidf", "standard_tfidf", "count_vectorizer"]
    elif vocab_size > 1000 and avg_token_count >= 15.0:
        action = "sublinear_tfidf"
        confidence = 0.86
        score = 83.0
        rationale = (
            f"Korpus '{column}' memiliki kosakata luas ({vocab_size} token unik) dan dokumen cukup panjang "
            f"(rata-rata {round(avg_token_count, 1)} token). Sublinear TF-IDF (1 + log(tf)) meredam dominasi kata berulang."
        )
        alternatives = ["standard_tfidf", "count_vectorizer", "char_ngram_tfidf"]
    else:
        action = "standard_tfidf"
        confidence = 0.77
        score = 75.0
        rationale = (
            f"Korpus '{column}' berukuran kosakata moderat ({vocab_size} token unik, rata-rata {round(avg_token_count, 1)} token). "
            "Standard TF-IDF memberikan pembobotan diskriminatif yang stabil tanpa distorsi skala berlebih."
        )
        alternatives = ["sublinear_tfidf", "count_vectorizer", "char_ngram_tfidf"]

    return Recommendation(
        id=str(uuid.uuid4()),
        category="text_vectorization",
        column=column,
        recommended_action=action,
        confidence=confidence,
        score=score,
        evidence=evidence,
        rationale=rationale,
        alternatives=alternatives,
    )


def _recommend_text_ngrams(
    column: str,
    vocab_size: int,
    avg_token_count: float,
) -> Recommendation:
    """Evidence-based recommendation for n-gram range."""
    evidence = [
        f"vocab_size={vocab_size}",
        f"avg_token_count={round(avg_token_count, 2)}",
    ]

    if vocab_size >= 500 and avg_token_count >= 10.0:
        action = "unigram_bigram"
        confidence = 0.83
        score = 79.0
        rationale = (
            f"Ukuran kosakata ({vocab_size}) dan panjang dokumen (rata-rata {round(avg_token_count, 1)} token) "
            "mendukung ekstraksi unigram + bigram (1, 2) untuk menangkap frasa negasi dan konteks sentimen seperti 'not good'."
        )
        alternatives = ["unigram_only", "char_3_5"]
    else:
        action = "unigram_only"
        confidence = 0.76
        score = 73.0
        rationale = (
            f"Kosakata ({vocab_size}) atau panjang dokumen ({round(avg_token_count, 1)} token) relatif ringkas. "
            "Unigram (1, 1) mencegah sparsity berlebihan pada matriks fitur."
        )
        alternatives = ["unigram_bigram", "char_3_5"]

    return Recommendation(
        id=str(uuid.uuid4()),
        category="text_ngrams",
        column=column,
        recommended_action=action,
        confidence=confidence,
        score=score,
        evidence=evidence,
        rationale=rationale,
        alternatives=alternatives,
    )


def _recommend_text_stopwords(
    column: str,
    stopword_ratio: float,
) -> Recommendation:
    """Evidence-based recommendation for stopword filtering."""
    evidence = [
        f"stopword_ratio={round(stopword_ratio, 4)}",
    ]

    if stopword_ratio > 0.30:
        action = "negation_preserving_stopwords"
        confidence = 0.85
        score = 80.0
        rationale = (
            f"Proporsi stopword pada '{column}' tinggi ({round(stopword_ratio * 100, 1)}% > 30%). "
            "Penyaringan stopword yang mempertahankan kata negasi ('not', 'no', 'never', 'tidak', 'bukan') "
            "menghapus noise tanpa merusak polaritas sentimen."
        )
        alternatives = ["keep_all_stopwords"]
    else:
        action = "keep_all_stopwords"
        confidence = 0.74
        score = 71.0
        rationale = (
            f"Proporsi stopword pada '{column}' rendah ({round(stopword_ratio * 100, 1)}% <= 30%). "
            "Mempertahankan seluruh token menjaga konteks kalimat pendek dan frasa ekspresif."
        )
        alternatives = ["negation_preserving_stopwords"]

    return Recommendation(
        id=str(uuid.uuid4()),
        category="text_stopwords",
        column=column,
        recommended_action=action,
        confidence=confidence,
        score=score,
        evidence=evidence,
        rationale=rationale,
        alternatives=alternatives,
    )


# =============================================================================
# 8. FUNGSI UTAMA GENERASI REKOMENDASI
# =============================================================================

def generate_recommendations(
    df: pd.DataFrame,
    profile: DatasetProfile,
    task_type: str = "classification",
    text_profile: dict[str, Any] | None = None,
) -> list[Recommendation]:
    """
    Fungsi Utama: Menghasilkan seluruh daftar rekomendasi preprocessing untuk dataset
    secara task-aware (membedakan klasifikasi, regresi, dan analisis sentimen / NLP).

    Args:
        df: Dataframe dataset asli (read-only).
        profile: Objek DatasetProfile hasil profiling.
        task_type: Jenis task ("classification", "regression", atau "sentiment_analysis").
        text_profile: Profil leksikal opsional hasil profile_text().

    Returns:
        Daftar objek Recommendation yang diurutkan dari skor tertinggi ke terendah.
    """
    recommendations: list[Recommendation] = []
    feature_map = {f.name: f for f in profile.features}
    feature_dtypes = {f.name: f.dtype for f in profile.features}

    resolved_text_profile = text_profile if text_profile is not None else getattr(profile, "text_profile", None)

    # Identifikasi kolom teks untuk NLP / sentiment analysis
    text_columns: list[str] = [f.name for f in profile.features if f.dtype == "text" and not f.constant]
    if isinstance(resolved_text_profile, dict):
        tp_col = resolved_text_profile.get("text_column")
        if tp_col and tp_col in df.columns and tp_col not in text_columns:
            text_columns.append(tp_col)
    if not text_columns and task_type in ("sentiment_analysis", "nlp"):
        for col in df.columns:
            if col != profile.target and (
                df[col].dtype == object or isinstance(df[col].dtype, pd.StringDtype)
            ):
                text_columns.append(col)
                break
    text_col_set = set(text_columns)

    # 0. Deteksi Kebocoran Data (Data Leakage) — Prioritas Tertinggi
    # Kecualikan kolom teks bebas agar ulasan unik tidak salah dideteksi sebagai ID
    if profile.target:
        non_text_feature_dtypes = {
            name: dt for name, dt in feature_dtypes.items()
            if dt != "text" and name not in text_col_set
        }
        leakage_reports = detect_leakage(
            df=df,
            target_column=profile.target,
            feature_dtypes=non_text_feature_dtypes,
        )
        for lr in leakage_reports:
            rec = _recommend_leakage(
                leakage_type=lr.leakage_type,
                column=lr.column,
                severity=lr.severity,
                correlation_value=lr.correlation_value,
                correlation_method=lr.correlation_method,
                unique_ratio=lr.unique_ratio,
                evidence=lr.evidence,
                recommendation_text=lr.recommendation,
            )
            recommendations.append(rec)

    # 1. Analisis Nilai Kosong (Missing Values)
    missing_reports = detect_missing(df, profile.features)
    for report in missing_reports:
        if report.column in text_col_set:
            continue
        f = feature_map[report.column]
        if report.dtype == "numeric":
            rec = _recommend_missing_numeric(
                column=report.column,
                missing_rate=report.missing_rate,
                skewness=report.skewness,
                outlier_rate=report.outlier_rate,
                sample_size=profile.rows,
            )
        elif report.dtype in ("categorical", "boolean"):
            rec = _recommend_missing_categorical(
                column=report.column,
                missing_rate=report.missing_rate,
                unique_count=f.unique_count,
                sample_size=profile.rows,
            )
        else:
            continue
        recommendations.append(rec)

    # 2. Analisis Outlier (Hanya kolom numerik — dilarang untuk kolom teks)
    outlier_reports = detect_outliers(df, profile.features)
    for report in outlier_reports:
        if report.column in text_col_set or feature_dtypes.get(report.column) == "text":
            continue
        rec = _recommend_outlier(
            column=report.column,
            outlier_rate_iqr=report.outlier_rate_iqr,
            outlier_rate_zscore=report.outlier_rate_zscore,
            skewness=report.skewness,
        )
        recommendations.append(rec)

    # 3. Analisis Encoding Kategori
    for f in profile.features:
        if f.name in text_col_set:
            continue
        if f.dtype in ("categorical", "boolean") and not f.constant:
            rec = _recommend_encoding(
                column=f.name,
                unique_count=f.unique_count,
                sample_size=profile.rows,
            )
            recommendations.append(rec)

    # 4. Analisis Scaling Angka (Hanya kolom numerik — dilarang untuk kolom teks)
    for f in profile.features:
        if f.name in text_col_set:
            continue
        if f.dtype == "numeric" and not f.constant:
            feature_range = (f.max - f.min) if (f.max is not None and f.min is not None) else None
            rec = _recommend_scaling(
                column=f.name,
                skewness=f.skewness,
                outlier_rate=f.outlier_rate_iqr,
                feature_range=feature_range,
            )
            recommendations.append(rec)

    # 4b. Analisis Preprocessing Teks (NLP / Sentiment Analysis)
    has_nlp_signal = (
        task_type in ("sentiment_analysis", "nlp")
        or resolved_text_profile is not None
        or bool(text_columns)
    )
    if has_nlp_signal and text_columns:
        for col in text_columns:
            if (
                isinstance(resolved_text_profile, dict)
                and (
                    resolved_text_profile.get("text_column") == col
                    or (len(text_columns) == 1 and "text_column" not in resolved_text_profile)
                )
            ):
                tp = resolved_text_profile
            elif col in df.columns:
                tp = profile_text(df, col, profile.target or None)
            else:
                continue

            uppercase_ratio = float(tp.get("uppercase_ratio", 0.0))
            punctuation_ratio = float(tp.get("punctuation_ratio", 0.0))
            vocab_size = int(tp.get("vocab_size", 0))
            lexical_richness = float(tp.get("lexical_richness", 0.0))
            stopword_ratio = float(tp.get("stopword_ratio", 0.0))
            token_stats = tp.get("token_stats") or {}
            avg_token_count = float(
                token_stats.get("mean", tp.get("avg_token_count", 0.0))
            )

            if "has_urls" in tp or "has_html" in tp:
                has_urls = bool(tp.get("has_urls", False))
                has_html = bool(tp.get("has_html", False))
            elif col in df.columns:
                has_urls, has_html = _detect_urls_and_html(df[col])
            else:
                has_urls, has_html = False, False

            recommendations.append(
                _recommend_text_cleaning(
                    column=col,
                    uppercase_ratio=uppercase_ratio,
                    punctuation_ratio=punctuation_ratio,
                    has_urls=has_urls,
                    has_html=has_html,
                )
            )
            recommendations.append(
                _recommend_text_vectorization(
                    column=col,
                    vocab_size=vocab_size,
                    avg_token_count=avg_token_count,
                    lexical_richness=lexical_richness,
                )
            )
            recommendations.append(
                _recommend_text_ngrams(
                    column=col,
                    vocab_size=vocab_size,
                    avg_token_count=avg_token_count,
                )
            )
            recommendations.append(
                _recommend_text_stopwords(
                    column=col,
                    stopword_ratio=stopword_ratio,
                )
            )

    # 5. Analisis Target Spesifik Task (Task-Aware Processing)
    if task_type == "regression":
        if profile.target and profile.target in df.columns:
            target_series = pd.to_numeric(df[profile.target], errors="coerce").dropna()
            if len(target_series) >= 5:
                # 5.1 Analisis Kemiringan Distribusi (Skewness) Target
                try:
                    skew_val = float(stats.skew(target_series))
                    if abs(skew_val) >= 1.2:
                        rec = _recommend_target_skewness(
                            target_col=profile.target,
                            skewness=skew_val,
                            min_val=float(target_series.min()),
                            max_val=float(target_series.max()),
                        )
                        recommendations.append(rec)
                except Exception:
                    pass

                # 5.2 Analisis Outlier Ekstrim pada Target
                try:
                    q25 = float(target_series.quantile(0.25))
                    q75 = float(target_series.quantile(0.75))
                    iqr = q75 - q25
                    if iqr > 0:
                        outliers = ((target_series < q25 - 1.5 * iqr) | (target_series > q75 + 1.5 * iqr)).sum()
                        outlier_rate = float(outliers / len(target_series))
                        if outlier_rate >= 0.03:
                            rec = _recommend_target_outliers(
                                target_col=profile.target,
                                outlier_rate=outlier_rate,
                                outlier_count=int(outliers),
                            )
                            recommendations.append(rec)
                except Exception:
                    pass
    else:
        # Task Classification: Analisis Ketidakseimbangan Kelas Target
        imbalance_report = detect_imbalance(profile.class_distribution)
        if imbalance_report and imbalance_report.is_imbalanced:
            rec = _recommend_imbalance(
                minority_class=imbalance_report.minority_class,
                minority_prop=imbalance_report.minority_proportion,
                imbalance_ratio=imbalance_report.imbalance_ratio,
            )
            recommendations.append(rec)

    # Urutkan berdasarkan skor terbesar ke terkecil
    recommendations.sort(key=lambda r: r.score, reverse=True)
    return recommendations

