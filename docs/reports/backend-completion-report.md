# Laporan Penyelesaian Backend & ML Engine — ML-Autonomus
# Tanggal 14 Desember 2026 

**Peran:** Backend Engineer Agent  
**Ruang Lingkup:** Perbaikan Bug v1.2, Phase 9.3 (NLP Preprocessing Recommendations & Candidate Strategy), Phase 9.7 (Text & Vocabulary Drift Monitoring), serta Perbaikan Code Review Blocker (`BE-1` s.d. `BE-6`) dan Medium Items.

---

## 1. Ringkasan Eksekutif

Seluruh blocker hasil *Backend & ML Engine Code Review* (`BE-1` s.d. `BE-6`) beserta item medium prioritas telah diimplementasikan dengan tetap menjaga kompatibilitas mundur (*backward compatibility*) untuk alur kerja tabular (*classification* & *regression*) maupun NLP/sentimen (*Phase 9.3* & *Phase 9.7*):

1. **Perbaikan Bug v1.2 (Baseline):**
   - Menutup celah autentikasi, *privilege escalation*, isolasi multi-tenant lintas router & storage URL, *path traversal* saat unggah dataset, dukungan delimiter CSV (`;`, `\t`), persistensi `experiment_name`, deteksi kolom teks sentimen, validasi Pydantic tuning, dan konsistensi versi `/health`.
2. **Phase 9.3 (NLP Preprocessing & Candidate Strategy):**
   - Rekomendasi preprocessing NLP berbasis bukti (*evidence-based*) untuk 4 kategori (`text_cleaning`, `text_vectorization`, `text_ngrams`, `text_stopwords`).
   - 3 strategi kandidat NLP (`cand_nlp_recommended`, `cand_nlp_baseline`, `cand_nlp_alternative`) dengan evaluasi 3-Fold Stratified CV bebas kebocoran data (*zero-leakage*) dan *paired-fold Student's t CI*.
3. **Phase 9.7 (Text & Vocabulary Drift Monitoring):**
   - Detektor drift teks (`TextDriftDetector`) untuk metrik OOV rate + Top-20 unseen tokens, pergeseran panjang dokumen (*two-sample KS-Test*), dan pergeseran distribusi sentimen (*Population Stability Index / PSI*).
   - Endpoint `GET /api/projects/{project_id}/drift/text` dan `POST /api/projects/{project_id}/drift/text/simulate` dengan 4 mode simulasi (`normal`, `oov_shift`, `length_shift`, `sentiment_shift`).
4. **Perbaikan Code Review Blockers (`BE-1` s.d. `BE-6`) & Medium Items:**
   - **BE-1 (High — Public Register `tenant_id` Takeover):** Menolak registrasi publik yang mencoba menetapkan `tenant_id` selain organisasi *default* dengan `403 Forbidden`.
   - **BE-2 (High — Default Admin Password Auto-Reset & Lazy Re-Creation):** Menghapus auto-reset password `admin123` di `get_or_create_default_user` serta menghapus pembuatan ulang malas (*lazy re-creation*) admin pada endpoint `/api/auth/login`.
   - **BE-3 (High — Project-less Job Cross-Tenant Bypass):** Menegakkan validasi isolasi tenant (`job.tenant_id == current_user.tenant_id`) secara eksplisit pada `GET /api/jobs/{job_id}` dan `POST /api/jobs/{job_id}/cancel` bahkan ketika `job.project_id` bernilai `None`.
   - **BE-4 (High — `TextDriftDetector` Stopword & N-Gram OOV False Positives):** Memfilter kosakata vectorizer terlatih agar hanya mengambil token unigram (`" " not in tok`), mengekstrak daftar `stop_words` dari vectorizer, serta menyaring *stopwords* dari perhitungan OOV sehingga kata umum yang dihapus oleh `cand_nlp_recommended` tidak pernah ditandai sebagai OOV palsu.
   - **BE-5 (High — RBAC `viewer` Read-Only pada Endpoint Mutasi):** Menerapkan `Depends(require_role(["admin", "data_scientist"]))` pada seluruh endpoint mutasi (`POST`, `PATCH`, `DELETE`) workspace sementara endpoint baca (`GET`) dan inferensi (`POST /predict`, `POST /predict/batch-csv`) tetap dapat diakses oleh pengguna terautentikasi termasuk `viewer`.
   - **BE-6 (High — Crash Dataset NLP Kecil / Single-Class / Sparse Vocab):** Memperluas validasi kelas tunggal (`n_classes <= 1`) dan target kontinu untuk mencakup `("classification", "sentiment_analysis", "nlp")`, mengembalikan `INVALID_EVALUATION` jika `len(vc) < 2` atau `min_class_count < 2` sebelum memanggil `StratifiedKFold`, serta menangani `ValueError` kosakata kosong saat *fold fitting* secara aman (retry `min_df=1` atau menandai fold tidak valid tanpa HTTP 500).
   - **Perbaikan Medium:** Menambahkan `expose_headers=["Content-Disposition"]` pada `CORSMiddleware`, validasi rentang `confidence_level` (`Query(0.90, gt=0.0, lt=1.0)`), sanitasi nama file header `Content-Disposition`, dan penghapusan kebocoran detail pengecualian mentah (`{exc}`) pada respons HTTP 500.

---

## 2. Daftar File yang Diubah / Dibuat

| File | Ringkasan Perubahan |
| :--- | :--- |
| `apps/api/security.py` | Menghapus blok `elif not verify_password("admin123", ...)` di `get_or_create_default_user` (`BE-2`). |
| `apps/api/main.py` | Menambahkan `expose_headers=["Content-Disposition"]` pada `CORSMiddleware` (Medium). |
| `apps/api/routers/auth.py` | Memblokir self-assign `tenant_id` non-default dengan `403` pada `/register` (`BE-1`); menghapus *lazy re-creation* default admin di `/login` (`BE-2`). |
| `apps/api/routers/jobs.py` | Menambahkan validasi isolasi tenant eksplisit pada `GET /{job_id}` & `POST /{job_id}/cancel` (`BE-3`); menambahkan RBAC `require_role(["admin", "data_scientist"])` pada `/enqueue` & `/{job_id}/cancel` (`BE-5`). |
| `apps/api/routers/projects.py` | Menambahkan RBAC `require_role(["admin", "data_scientist"])` pada `POST`, `PATCH`, dan `DELETE /projects` (`BE-5`). |
| `apps/api/routers/datasets.py` | Menambahkan RBAC pada `POST /datasets` (`BE-5`), memperluas validasi `n_classes <= 1` untuk `sentiment_analysis` & `nlp` (`BE-6`), dan menyamarkan raw `{exc}` pada HTTP 500 dengan logging server-side (Medium). |
| `apps/api/routers/recommendations.py` | Menambahkan RBAC pada seluruh endpoint mutasi keputusan & kandidat (`BE-5`), serta validasi `confidence_level: float = Query(0.90, gt=0.0, lt=1.0)` (Medium). |
| `apps/api/routers/pipelines.py` | Menambahkan RBAC `require_role(["admin", "data_scientist"])` pada `POST /pipeline` dan `POST /pipeline/validate` (`BE-5`). |
| `apps/api/routers/experiments.py` | Menambahkan RBAC pada `POST /experiments`, `POST /select-candidate`, dan `POST /experiments/tune` (`BE-5`); memperluas validasi target kontinu untuk `sentiment_analysis` & `nlp` (`BE-6`); menambahkan sanitasi nama file `Content-Disposition` (Medium). |
| `apps/api/routers/serving.py` | Menambahkan sanitasi nama file `Content-Disposition` untuk ekspor batch CSV dan menyamarkan raw `{exc}` pada HTTP 500 dengan logging server-side (Medium). |
| `apps/api/routers/monitoring.py` | Menambahkan RBAC pada `POST /drift/simulate`, `POST /drift/text/simulate`, dan `DELETE /drift/logs` (`BE-5`); menyamarkan raw `{exc}` pada HTTP 500 (Medium). |
| `packages/ml_engine/monitoring/text_drift.py` | Mengekstrak kosakata unigram murni (`" " not in tok`) dan `stop_words` dari vectorizer terlatih serta menyaring *stopwords* dari perhitungan OOV (`BE-4`). |
| `packages/ml_engine/recommendations/candidate_evaluator.py` | Menambahkan guard `len(vc) < 2` / `min_class_count < 2` -> `INVALID_EVALUATION` dan penanganan `ValueError` kosakata kosong saat *fold fitting* dengan fallback relaksasi `min_df=1` (`BE-6`). |
| `tests/test_bugfixes_regression.py` | Menambahkan uji regresi `BE-1`, `BE-2`, `BE-3`, dan `BE-5`. |
| `tests/test_nlp_recommendations.py` | Menambahkan uji regresi `BE-6` (single-class upload `400`, `min_class_count == 1` -> `INVALID_EVALUATION`, `confidence_level=1.5` -> `422`). |
| `tests/test_text_drift_monitoring.py` | Menambahkan uji regresi `BE-4` (pipeline `cand_nlp_recommended` dengan stopwords & `(1,2)` n-gram menghasilkan `HEALTHY` dan OOV `0.0`). |
| `docs/reports/backend-completion-report.md` | Dokumen laporan transparansi ini (baru). |

---

## 3. Endpoint & Kontrak API yang Ditangani

- **Autentikasi & Multi-Tenancy:**
  - `POST /api/auth/register`: Hanya menerima peran publik `{"data_scientist", "viewer"}`; menolak `tenant_id` yang bukan *default tenant* dengan `403 Forbidden`.
  - `POST /api/auth/login`: Memverifikasi kredensial terhadap database tanpa *lazy re-creation* akun admin.
- **RBAC Workspace (`admin` & `data_scientist` untuk mutasi; `viewer` read-only):**
  - Mutasi terlindungi (`403` bagi `viewer`):
    - `POST /api/projects`, `PATCH /api/projects/{project_id}`, `DELETE /api/projects/{project_id}`
    - `POST /api/projects/{project_id}/datasets`
    - `POST /api/recommendations/decision`, `DELETE /api/decisions/{decision_id}`, `POST /api/projects/{project_id}/decisions`
    - `POST /api/projects/{project_id}/treatment-candidates/evaluate`, `POST /api/projects/{project_id}/treatment-candidates/apply`
    - `POST /api/projects/{project_id}/pipeline`, `POST /api/projects/{project_id}/pipeline/validate`
    - `POST /api/projects/{project_id}/experiments`, `POST /api/experiments/{experiment_id}/select-candidate`, `POST /api/projects/{project_id}/experiments/tune`
    - `POST /api/projects/{project_id}/drift/simulate`, `POST /api/projects/{project_id}/drift/text/simulate`, `DELETE /api/projects/{project_id}/drift/logs`
    - `POST /api/jobs/enqueue`, `POST /api/jobs/{job_id}/cancel`
  - Endpoint baca (`GET`) dan inferensi (`POST /api/projects/{project_id}/predict`, `POST /api/projects/{project_id}/predict/batch-csv`) tetap dapat diakses oleh seluruh peran terautentikasi dalam tenant yang sama.
- **Validasi Query & Header:**
  - `POST /api/projects/{project_id}/treatment-candidates/evaluate?confidence_level=...`: Wajib berada pada rentang `(0.0, 1.0)`; nilai di luar rentang (mis. `1.5`) mengembalikan `422 Unprocessable Entity`.
  - CORS mengekspos header `Content-Disposition` agar frontend dapat membaca nama file unduhan (laporan HTML, skrip `.py`, batch CSV) secara aman.

---

## 4. Keputusan Teknis & Keamanan

1. **Multi-Tenancy Defense-in-Depth:**
   - Registrasi publik selalu diarahkan ke *default tenant* untuk mencegah penyerang bergabung ke workspace tenant lain dengan menebak/mengetahui `tenant_id`.
   - Job tanpa `project_id` tetap diverifikasi kepemilikan `job.tenant_id` terhadap `current_user.tenant_id` sebelum dikembalikan atau dibatalkan.
2. **Keamanan Kredensial Default:**
   - Seeding admin default tetap dipertahankan saat *startup* (`lifespan` di `main.py`) untuk kemudahan pengembangan lokal, namun password yang telah dirotasi tidak akan pernah di-reset otomatis kembali ke `admin123`, dan penghapusan akun admin bersifat permanen.
3. **Zero Data Leakage & Evaluasi Robust:**
   - Seluruh fitting vectorizer dan transformer pada `candidate_evaluator.py` tetap dilakukan secara ketat di dalam *training fold* CV.
   - Saat *fold* NLP berukuran sangat kecil menyebabkan *empty vocabulary* akibat `min_df`, evaluator melakukan *retry* aman dengan `min_df=1` di dalam fold tersebut atau mencatat fold tidak valid sehingga laporan menghasilkan `INVALID_EVALUATION` alih-alih HTTP 500.
4. **Akurasi Monitoring Drift Teks:**
   - `TextDriftDetector` menyelaraskan tokenisasi OOV dengan konfigurasi vectorizer terlatih (unigram + `stop_words`) tanpa mengubah perhitungan panjang dokumen KS-Test (tetap berbasis token penuh *baseline* vs *current*).
5. **Higiene Error & Header:**
   - Pesan HTTP 500 tidak lagi membocorkan *stack trace* / `{exc}` internal ke klien, melainkan dicatat lewat `logging.exception(...)`.
   - Nama file pada `Content-Disposition` disanitasi untuk mencegah *header injection* (kutip ganda, karakter baris baru, dan pemisah direktori).

---

## 5. Bukti Pengujian & Catatan Verifikasi

- **Kasus Uji Baru yang Ditambahkan:**
  - `tests/test_bugfixes_regression.py`:
    - `test_be1_public_register_blocks_arbitrary_tenant_id`
    - `test_be2_default_admin_password_not_overwritten_and_no_lazy_recreate`
    - `test_be3_projectless_job_cross_tenant_blocked`
    - `test_be5_viewer_role_blocked_on_mutating_endpoints`
  - `tests/test_nlp_recommendations.py`:
    - `test_be6_single_class_and_min_class_count_one_sentiment_handled_gracefully`
  - `tests/test_text_drift_monitoring.py`:
    - `test_be4_cand_nlp_recommended_stopwords_and_bigrams_not_flagged_as_oov`
- **Status Eksekusi Pytest di Lingkungan Sandbox:**
  - Eksekusi perintah `pytest tests/test_bugfixes_regression.py tests/test_nlp_recommendations.py tests/test_text_drift_monitoring.py tests/test_multi_tenancy_security.py -q` di dalam sandbox terblokir oleh batasan izin sistem Windows (`UnauthorizedAccessException: Access is denied` pada binary `C:\Users\User\miniconda3\Scripts\pytest.exe`).
  - Sesuai arahan alur kerja agar tidak menghambat proses menunggu persetujuan *unsandboxed execution*, seluruh perubahan kode dan test telah direview secara cermat terhadap kontrak API & struktur kode, dan **verifikasi akhir eksekusi `pytest` penuh akan dijalankan langsung oleh PM di luar sandbox**.
