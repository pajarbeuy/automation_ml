# QA Test Report & Bug Log

**Tanggal Pengujian:** 2026-12-14  
**Terakhir Diperbarui:** 2026-12-14 (Backend Bugfix Pass — Backend Engineer)  
**Role:** QA Engineer & Backend Engineer  
**Acuan:** `docs/PRD.md`, `docs/API_SPEC.md`  
**Status Kode Aplikasi:** Perbaikan sisi Backend selesai dan terverifikasi (`pytest tests/`); item sisi Frontend tetap `Open` untuk tim Frontend Engineer (sesuai batasan role Backend Engineer).

---

## 1. Ringkasan Eksekusi Pengujian

| Test Layer | Status | Detail |
|---|---|---|
| **Backend Unit & Integration (`pytest tests/ -q`)** | **PASS (197/197)** | 197 passed, 0 failed, 2 external warnings (turun dari 22 warnings; termasuk 12 regression tests baru di `tests/test_bugfixes_regression.py`) |
| **Frontend Lint (`oxlint`)** | **PASS (0 errors)** | 6 warnings (`set-state-in-effect`, `exhaustive-deps`, `only-export-components`) |
| **Frontend TypeCheck & Build (`tsc -b && vite build`)** | **PASS** | Bundle berhasil dibangun (`dist/assets/index-*.js` 878.76 kB) |
| **Live API End-to-End & Security Probe (`http://127.0.0.1:8000`)** | **FAIL (Temuan Kritis)** | Ditemukan bug Critical/High pada Auth, Multi-tenancy, Meta-Learning, CSV Delimiter, Experiment Name, dan NLP Pipeline |
| **Live Browser UI Testing (Chrome DevTools)** | **BLOCKED (Environment)** | Chrome remote debugging (`DevToolsActivePort`) tidak aktif di host; audit frontend dilakukan melalui static code review seluruh halaman (`apps/web/src/`) |

---

## 2. Daftar Bug yang Ditemukan

### Ringkasan Severity & Status Perbaikan (2026-12-14)
- **Critical:** 4 (3 Resolved, 1 Backend Fixed / Frontend Open)
- **High:** 9 (4 Resolved, 3 Backend Fixed / Frontend Open, 2 Open Frontend Only)
- **Medium:** 7 (4 Resolved, 3 Open Frontend Only)
- **Low:** 3 (1 Resolved, 1 Backend Fixed / Frontend Open, 1 Open Frontend Only)
- **Total:** 23 temuan (**12 Resolved**, **5 Partially Resolved [Backend Fixed / Frontend Open]**, **6 Open [Frontend Only]**)

| Bug ID | Severity | Status | Catatan Perbaikan |
|---|---|---|---|
| `BUG-001` | Critical | ✅ **Resolved** | `apps/api/security.py`: hapus fallback `default_admin`; wajib JWT Bearer / X-API-Key valid (`401 Unauthorized`). |
| `BUG-002` | Critical | 🟡 **Backend Fixed / Frontend Open** | Backend (`apps/api/routers/auth.py`) menolak role selain `data_scientist`/`viewer` dengan `403`. Frontend `LoginPage.tsx` masih perlu hapus opsi `admin`. |
| `BUG-003` | Critical | ✅ **Resolved** | `security.py` (`verify_project/dataset/experiment/decision_access`) diterapkan di seluruh router inti & tutup celah `tenant_id IS NULL`. |
| `BUG-004` | Critical | ✅ **Resolved** | `apps/api/routers/datasets.py`: sanitasi basename, validasi sebelum tulis, UUID prefix immutable, guard `is_relative_to`. |
| `BUG-005` | High | ✅ **Resolved** | `apps/api/routers/meta_learning.py`: rekonstruksi `DatasetProfile`, panggil `generate_recommendations`, lalu `generate_treatment_candidates`. |
| `BUG-006` | High | 🟡 **Backend Fixed / Frontend Open** | Backend pakai `read_csv_smart` & fallback delimiter `;`/`\t` di seluruh router + `runner.py`. Frontend `UploadPage.tsx` preview CSV masih Open. |
| `BUG-007` | High | ✅ **Resolved** | `apps/api/routers/experiments.py`: `_run_and_persist` mempertahankan `experiment_name`, `is_tuned`, `model_params` saat merge `config_json`. |
| `BUG-008` | High | ⬜ **Open (Frontend)** | `apps/web/src/pages/ExperimentsPage.tsx` — di luar scope Backend Engineer. |
| `BUG-009` | High | 🟡 **Backend Fixed / Frontend Open** | Backend `apps/api/routers/serving.py` kini mengembalikan `dtype: "text"` dan `categories: []` untuk kolom teks/NLP. UI `ResultPage.tsx` masih Open. |
| `BUG-010` | High | ✅ **Resolved** | `packages/ml_engine/profiling/profiler.py` mendeteksi `dtype == "text"` untuk kolom ulasan/NLP; `pipelines.py` mengecek `text_columns`. |
| `BUG-011` | High | 🟡 **Backend Fixed / Frontend Open** | Backend `apps/api/routers/experiments.py` menggunakan schema Pydantic `HyperparameterTuneCreate` (`422` pada input invalid). Frontend `ExperimentsPage.tsx` masih Open. |
| `BUG-012` | High | ✅ **Resolved** | `apps/api/routers/storage.py`: blokir path traversal (`400`) dan verifikasi kepemilikan tenant atas URI (`403`). |
| `BUG-013` | High | ⬜ **Open (Frontend)** | `apps/web/src/api/client.ts` & `ResultPage.tsx` — perlu authenticated Blob download dengan Bearer token. |
| `BUG-014` | Medium | ✅ **Resolved** | `apps/api/routers/serving.py`: query `Artifact.type.in_(["pipeline", "model"])`. |
| `BUG-015` | Medium | ✅ **Resolved** | `apps/api/routers/recommendations.py`: wajibkan `project_id` valid + `verify_project_access`, hapus hardcoded `"unknown"`. |
| `BUG-016` | Medium | ✅ **Resolved** | `apps/api/routers/assistant.py`: `has_pipeline` dicek langsung ke tabel `PipelineConfig`. |
| `BUG-017` | Medium | ⬜ **Open (Frontend)** | `apps/web/src/pages/ResultPage.tsx` — di luar scope Backend Engineer. |
| `BUG-018` | Medium | ⬜ **Open (Frontend)** | `apps/web/src/pages/UploadPage.tsx` — di luar scope Backend Engineer. |
| `BUG-019` | Medium | ⬜ **Open (Frontend)** | `apps/web/src/pages/DashboardPage.tsx`, `ExperimentsPage.tsx`, `ResultPage.tsx` — di luar scope Backend Engineer. |
| `BUG-020` | Medium | ✅ **Resolved** | `packages/ml_engine/monitoring/drift_detector.py` (`detect_text_drift`) & `apps/api/routers/monitoring.py`: dukungan OOV rate & token length shift untuk fitur teks. |
| `BUG-021` | Low | ⬜ **Open (Frontend)** | `apps/web/src/pages/UploadPage.tsx` — di luar scope Backend Engineer. |
| `BUG-022` | Low | ✅ **Resolved** | `apps/api/main.py` (`/health` sinkron ke `app.version` `0.2.0`, handler 500 tidak membocorkan `str(exc)`) & `docs/API_SPEC.md` disinkronkan. |
| `BUG-023` | Low | 🟡 **Backend Fixed / Frontend Open** | Backend deprecation warnings (`SettingsConfigDict`, `datetime.now(timezone.utc)`, guard skewness/kurtosis konstan) bersih. Lint warnings React masih Open. |

---

### [BUG-001] Authentication Bypass Total — Request Tanpa Kredensial atau API Key Invalid Otomatis Menjadi Admin
- **Severity:** Critical
- **Area:** Backend Security (`apps/api/security.py#L155-L191`)
- **Langkah Reproduksi:**
  1. Jalankan backend API (`uvicorn main:app --port 8000`).
  2. Kirim request tanpa header autentikasi: `GET /api/auth/me` dan `GET /api/auth/tenants`.
  3. Kirim request dengan API key palsu: `GET /api/auth/me` dengan header `X-API-Key: aml_totally_invalid_key`.
- **Expected Result:** Server menolak request dengan HTTP `401 Unauthorized`.
- **Actual Result:** Semua request mengembalikan HTTP `200 OK` dengan identitas `default_admin` (`role: "admin"`), bahkan untuk endpoint khusus admin (`GET /api/auth/tenants`) dan saat header `X-API-Key` jelas-jelas invalid. Tidak ada guard mode debug/dev.

---

### [BUG-002] Privilege Escalation pada Public Registration (`/api/auth/register`) & UI Login
- **Severity:** Critical
- **Area:** Backend (`apps/api/routers/auth.py#L34-L67`, `apps/api/schemas/schemas.py#L303-L309`) & Frontend (`apps/web/src/pages/LoginPage.tsx#L164-L177`)
- **Langkah Reproduksi:**
  1. Buka tab **Daftar Akun Baru** di halaman `/login` atau kirim `POST /api/auth/register` dengan body `{"email": "attacker@test.local", "username": "attacker", "password": "password123", "role": "admin"}`.
- **Expected Result:** Registrasi publik tidak boleh mengizinkan pengguna memilih `role: "admin"` (seharusnya dibatasi ke role standar/viewer dan admin hanya bisa dibuat oleh admin).
- **Actual Result:** Backend menerima `role: "admin"` secara langsung dan mengembalikan HTTP `201 Created` dengan `"role": "admin"`. UI `LoginPage.tsx` juga secara eksplisit menyediakan opsi `<option value="admin">Administrator (Tenant & System Control)</option>` pada form registrasi publik.

---

### [BUG-003] Hilangnya Multi-Tenant Isolation & Auth Check di Sebagian Besar Router Inti
- **Severity:** Critical
- **Area:** Backend (`apps/api/routers/datasets.py`, `recommendations.py`, `pipelines.py`, `experiments.py`, `serving.py`, `monitoring.py`, `assistant.py`, `projects.py#L40`, `security.py#L232`)
- **Langkah Reproduksi:**
  1. Buat dua tenant berbeda (Tenant A dan Tenant B) dengan user non-admin masing-masing.
  2. Login sebagai user Tenant B dan panggil endpoint milik project Tenant A, seperti:
     - `GET /api/projects/{project_id_A}/datasets`
     - `GET /api/datasets/{dataset_id_A}/profile`
     - `GET /api/projects/{project_id_A}/experiments`
     - `POST /api/projects/{project_id_A}/predict`
     - `GET /api/projects/{project_id_A}/drift`
     - `DELETE /api/projects/{project_id_A}/drift/logs`
- **Expected Result:** Semua endpoint project/dataset/experiment/serving/drift memeriksa autentikasi (`get_current_user`) dan kepemilikan tenant (`verify_project_access`), serta mengembalikan `403 Forbidden` untuk akses lintas tenant.
- **Actual Result:** Seluruh 7 router di atas tidak memiliki `Depends(get_current_user)` maupun `verify_project_access`. Selain itu, `projects.py:40` dan `security.py:232` mengizinkan semua user non-admin mengakses project dengan `tenant_id IS NULL`.

---

### [BUG-004] Path Traversal & Arbitrary File Write pada Upload Dataset + Overwrite Raw Dataset
- **Severity:** Critical
- **Area:** Backend (`apps/api/routers/datasets.py#L58-L61`)
- **Langkah Reproduksi:**
  1. Kirim `POST /api/projects/{project_id}/datasets` dengan nama file mengandung traversal seperti `../../pwned.csv`.
  2. Atau upload dua file berbeda dengan nama file sama (`data.csv`) ke project yang sama.
- **Expected Result:** Nama file disanitasi (hanya basename / UUID prefix) agar tidak bisa keluar dari direktori dataset, dan dataset mentah bersifat *immutable* (PRD FR-002: tidak menimpa dataset lama).
- **Actual Result:** `dest = dataset_dir / filename` memakai `file.filename` mentah tanpa sanitasi (`Path(filename).name`) dan menimpa file lama jika nama file sama.

---

### [BUG-005] Crash 500 `TypeError` pada Endpoint Meta-Learning Ranker (`GET /api/meta-learning/projects/{project_id}/rank`)
- **Severity:** High
- **Area:** Backend (`apps/api/routers/meta_learning.py#L42-L46`)
- **Langkah Reproduksi:**
  1. Buat project dan upload dataset hingga status `profiled`.
  2. Panggil `GET /api/meta-learning/projects/{project_id}/rank`.
- **Expected Result:** HTTP `200 OK` mengembalikan daftar `ranked_candidates` beserta `meta_features`.
- **Actual Result:** HTTP `500 Internal Server Error`:
  `{"detail": "Internal server error: generate_treatment_candidates() got an unexpected keyword argument 'target_col'"}`.  
  `meta_learning.py` memanggil `generate_treatment_candidates(profile=dataset.profile_json, task_type=..., target_col=...)`, padahal signature fungsi tersebut adalah `(profile: DatasetProfile, recommendations: list[Recommendation], task_type: str)`.

---

### [BUG-006] CSV Berpemisah Titik Koma (`;`) / Tab (`\t`) Gagal Total di Seluruh Tahap Setelah Upload
- **Severity:** High
- **Area:** Backend (`apps/api/routers/recommendations.py#L57,197,223,255`, `pipelines.py#L219`, `experiments.py#L111,691`, `monitoring.py#L76`, `packages/ml_engine/experiments/runner.py`) & Frontend (`apps/web/src/pages/UploadPage.tsx#L67-L75`)
- **Langkah Reproduksi:**
  1. Upload file CSV dengan delimiter `;` (misal: `age;income;city;churn`).
  2. Upload berhasil (`201 Created`, 4 kolom terdeteksi karena `datasets.py:66` memiliki fallback delimiter).
  3. Panggil `GET /api/projects/{id}/scaling-preview`, `POST /api/projects/{id}/treatment-candidates/evaluate`, dan `POST /api/projects/{id}/experiments`.
  4. Di frontend `UploadPage.tsx`, pilih file CSV berpemisah `;` atau CSV dengan koma di dalam tanda kutip (`"Great product, love it!",positive`).
- **Expected Result:** Delimiter yang terdeteksi bekerja konsisten dari preview frontend hingga profiling, scaling preview, evaluasi kandidat, training eksperimen, dan drift monitoring.
- **Actual Result:**
  - `GET /scaling-preview` mengembalikan `{}` (kosong).
  - `POST /treatment-candidates/evaluate` gagal `500 Internal Server Error`: `"Target column 'churn' not found in DataFrame."`.
  - `POST /experiments` gagal di background dengan `BACKGROUND_ERROR: "['churn'] not found in axis"`.
  - Di `UploadPage.tsx`, `parseCSVPreview` memakai `l.split(',')` mentah sehingga seluruh header CSV `;` digabung jadi 1 kolom dan field bertanda kutip yang mengandung koma terpecah berantakan.

---

### [BUG-007] `experiment_name` Kustom Hilang / Terhapus Setelah Training Selesai
- **Severity:** High
- **Area:** Backend (`apps/api/routers/experiments.py#L156,L253`, `packages/ml_engine/experiments/runner.py#L239`) & Frontend (`apps/web/src/pages/ExperimentsPage.tsx#L237,L258`)
- **Langkah Reproduksi:**
  1. Jalankan eksperimen via `POST /api/projects/{id}/experiments` dengan `experiment_name: "MyCustomRunName"`.
  2. Saat status `pending`, `config_json.experiment_name` berisi `"MyCustomRunName"`.
  3. Tunggu hingga eksperimen selesai (`status: "completed"`) lalu panggil `GET /api/experiments/{exp_id}`.
- **Expected Result:** `experiment_name` tetap tersimpan (`"MyCustomRunName"`) agar tampil di tabel, grafik perbandingan, dan pencarian di `ExperimentsPage.tsx`.
- **Actual Result:** `exp.experiment_name` bernilai `null` dan `exp.config_json.experiment_name` bernilai `null` karena `_run_and_persist` menimpa `exp.config_json = record.config_json` tanpa mempertahankan `experiment_name`.

---

### [BUG-008] Sorting Model Terbaik Salah untuk Metrik Error Regresi (`MAE`, `MSE`, `RMSE`)
- **Severity:** High
- **Area:** Frontend (`apps/web/src/pages/ExperimentsPage.tsx#L248`)
- **Langkah Reproduksi:**
  1. Buka project **Regression** yang memiliki beberapa eksperimen selesai.
  2. Ubah dropdown Primary Metric menjadi `MAE`, `MSE`, atau `RMSE`.
- **Expected Result:** Model dengan error **terkecil** (ascending) berada di peringkat #1 (`best`).
- **Actual Result:** Baris 248 melakukan `.sort((a, b) => isRegression ? b.mean - a.mean : b.mean - a.mean)` (descending di kedua cabang), sehingga model dengan error **terbesar (terburuk)** justru disorot sebagai model terbaik.

---

### [BUG-009] Live Prediction UI untuk Sentiment Analysis Rusak (Dropdown Review Training, Bukan Input Teks Bebas) & Word Attribution Tidak Ditampilkan
- **Severity:** High
- **Area:** Backend (`apps/api/routers/serving.py#L130`) & Frontend (`apps/web/src/pages/ResultPage.tsx#L596-L624`)
- **Langkah Reproduksi:**
  1. Buat project `sentiment_analysis`, latih model, dan pilih kandidat.
  2. Buka halaman **Final Result** → tab **Single Prediction**.
- **Expected Result:** Sesuai PRD Section 14.2, kolom teks dirender sebagai input teks bebas (`textarea`/`text`) agar user bisa mengetik ulasan baru, dan **Word Attribution** (top-15 kata positif & negatif dari `GET /api/projects/{id}/word-attribution`) ditampilkan.
- **Actual Result:** `serving.py:130` memaksa semua tipe non-numeric menjadi `"categorical"` dengan daftar `categories` berisi hingga 50 kalimat dari data training. `ResultPage.tsx:596` merendernya sebagai `<select>` dropdown sehingga user tidak bisa mengetik teks baru. Selain itu, fitur Word Attribution tidak dipanggil/ditampilkan di UI sama sekali.

---

### [BUG-010] Text Column pada Sentiment Analysis Sering Terdeteksi sebagai `categorical` (OneHotEncoder) Alih-alih NLP `TfidfVectorizer`
- **Severity:** High
- **Area:** ML Engine / Backend (`apps/api/routers/pipelines.py#L179`, `packages/ml_engine/profiling/profiler.py`)
- **Langkah Reproduksi:**
  1. Buat project `task_type: "sentiment_analysis"`.
  2. Upload CSV ulasan standar (`review_text,sentiment` dengan kalimat 4–7 kata per baris).
  3. Panggil `POST /api/projects/{id}/pipeline/validate`.
- **Expected Result:** Kolom `review_text` dikenali sebagai `text` dan pipeline membangun `TextCleaner` + `TfidfVectorizer`.
- **Actual Result:** Profiler mengklasifikasikan `review_text` sebagai `categorical`, sehingga `validate_pipeline` menghasilkan `cat_review_text: imputer -> encoder (1 col(s))` (OneHotEncoder) bukan pipeline NLP. Selain itu, jika `text_columns` berhasil terdeteksi tanpa kolom numerik/kategorikal lain, `pipelines.py:179` tetap memberi peringatan palsu `"Tidak ada kolom fitur yang terpilih — pipeline mungkin kosong"`.

---

### [BUG-011] Endpoint `POST /api/projects/{id}/experiments/tune` Tanpa Validasi Pydantic — Input Invalid Menyebabkan Error 500
- **Severity:** High
- **Area:** Backend (`apps/api/routers/experiments.py#L648-L669`) & Frontend (`apps/web/src/pages/ExperimentsPage.tsx#L137-L143`)
- **Langkah Reproduksi:**
  1. Kirim `POST /api/projects/{id}/experiments/tune` dengan `{"model_name": "random_forest", "n_trials": "invalid_int"}` atau `n_trials: 0` atau `cv_folds: 1`.
- **Expected Result:** HTTP `422 Unprocessable Entity` dengan pesan validasi yang jelas (menggunakan schema `HyperparameterTuneCreate` yang sudah ada di `schemas.py` tapi tidak dipakai).
- **Actual Result:** HTTP `500 Internal Server Error` (raw Python exception bocor melalui `global_exception_handler`). Di frontend, `handleRunTuning` juga tidak mengirim `enable_feature_engineering` meskipun toggle FE aktif.

---

### [BUG-012] Arbitrary File/URI Presigned URL Access pada `GET /api/storage/url`
- **Severity:** High
- **Area:** Backend (`apps/api/routers/storage.py#L38-L56`)
- **Langkah Reproduksi:**
  1. Panggil `GET /api/storage/url?uri=<arbitrary_path_or_other_tenant_uri>`.
- **Expected Result:** Server memvalidasi bahwa URI milik tenant/project user yang sedang login dan berada di dalam direktori storage yang sah.
- **Actual Result:** Endpoint langsung meneruskan parameter `uri` apa pun ke `adapter.get_url(uri)` tanpa pemeriksaan otorisasi atau path traversal.

---

### [BUG-013] Download Artifact, Python Code, dan HTML Report Tidak Mengirim JWT Bearer Token
- **Severity:** High
- **Area:** Frontend (`apps/web/src/api/client.ts#L241-L248`, `apps/web/src/pages/ResultPage.tsx#L334-L342`)
- **Langkah Reproduksi:**
  1. Login sebagai user non-admin di frontend.
  2. Di halaman **Final Result**, klik download `pipeline.pkl`, `config.json`, Python script, atau HTML Report.
- **Expected Result:** Download menggunakan authenticated request (`fetch`/`axios` dengan `Authorization: Bearer <token>` lalu Blob download) sehingga mematuhi multi-tenant auth.
- **Actual Result:** `handleDownload` menggunakan `<a href={url}>` langsung tanpa header `Authorization`, sehingga request selalu jatuh ke fallback unauthenticated (`default_admin`) atau akan gagal `401` begitu BUG-001 diperbaiki.

---

### [BUG-014] Artifact Type Mismatch di Serving (`"model"` vs `"pipeline"`)
- **Severity:** Medium
- **Area:** Backend (`apps/api/routers/serving.py#L80` vs `packages/ml_engine/experiments/runner.py#L224`)
- **Langkah Reproduksi:**
  1. Latih eksperimen (`runner.py:224` menyimpan artifact dengan `type="pipeline"`).
  2. Panggil `POST /api/projects/{id}/predict`.
- **Expected Result:** `serving.py` menemukan path model dari tabel `Artifact`.
- **Actual Result:** `serving.py:80` mencari `Artifact.type == "model"` yang selalu `None`, sehingga hanya berjalan karena kebetulan ada fallback path lokal. Jika storage dipindah ke cloud/S3 atau custom path, serving akan gagal `404`.

---

### [BUG-015] Endpoint `POST /api/recommendations/decision` Rusak (Hardcoded `project_id="unknown"`)
- **Severity:** Medium
- **Area:** Backend (`apps/api/routers/recommendations.py#L63-L83,L107-L112`)
- **Langkah Reproduksi:**
  1. Kirim `POST /api/recommendations/decision` dengan payload `DecisionIn` yang valid.
- **Expected Result:** Mengaitkan keputusan dengan project yang benar atau menghapus endpoint stub yang tidak valid.
- **Actual Result:** Mengembalikan `201 Created` tetapi menyimpan record orphan `WorkflowDecision` di database dengan `project_id = "unknown"`.

---

### [BUG-016] `GET /api/projects/{id}/assistant/next-step` Tidak Memeriksa Tabel `PipelineConfig`
- **Severity:** Medium
- **Area:** Backend (`apps/api/routers/assistant.py#L120`)
- **Langkah Reproduksi:**
  1. Buat project, upload dataset, dan simpan 1 keputusan di Treatment tanpa membuka/generate Pipeline.
  2. Panggil `GET /api/projects/{id}/assistant/next-step?current_page=treatment`.
- **Expected Result:** `has_pipeline` dicek dari tabel `PipelineConfig` di database.
- **Actual Result:** `has_pipeline=len(decisions) > 0` — AI Assistant mengira pipeline sudah dibuat padahal belum, atau sebaliknya mengira belum dibuat jika pipeline digenerate dengan 0 keputusan.

---

### [BUG-017] Input Numerik Kosong pada Single Prediction Diam-diam Diubah Menjadi `0`
- **Severity:** Medium
- **Area:** Frontend (`apps/web/src/pages/ResultPage.tsx#L286-L288`)
- **Langkah Reproduksi:**
  1. Di halaman **Final Result** → tab **Single Prediction**, kosongkan salah satu kolom fitur numerik (misal `Age` atau `Income`) lalu klik **Run Live Prediction**.
- **Expected Result:** Nilai kosong dikirim sebagai `null` agar ditangani oleh imputer (mean/median) dalam sklearn Pipeline.
- **Actual Result:** Kode `val === '' || isNaN(Number(val)) ? 0 : Number(val)` diam-diam mengganti nilai kosong menjadi `0`, menyebabkan hasil prediksi bias.

---

### [BUG-018] False Warning "Continuous Numeric Target" pada Klasifikasi Biner (`0`/`1`) di UploadPage
- **Severity:** Medium
- **Area:** Frontend (`apps/web/src/pages/UploadPage.tsx#L47-L50,L366-L374`)
- **Langkah Reproduksi:**
  1. Buat project **Classification** (atau **Sentiment Analysis**).
  2. Pilih file CSV dengan kolom target biner numerik (`0` dan `1`).
- **Expected Result:** Tidak muncul peringatan kesalahan tipe tugas karena `0`/`1` adalah target klasifikasi biner yang valid.
- **Actual Result:** `looksLikeContinuous` bernilai `true` untuk semua nilai yang bisa dikonversi ke `Number`, sehingga selalu menampilkan peringatan kuning *"Continuous numeric target detected. This project is set to Classification..."*.

---

### [BUG-019] Raw Status String (`candidate:<uuid>`) Tampil di Dashboard & Label Task Sentiment Tidak Konsisten
- **Severity:** Medium
- **Area:** Frontend (`apps/web/src/pages/DashboardPage.tsx#L8-L16,L189-L216`, `ExperimentsPage.tsx#L278`, `ResultPage.tsx#L420`)
- **Langkah Reproduksi:**
  1. Pilih model kandidat pada sebuah project, lalu kembali ke Dashboard.
  2. Buat project bertipe `sentiment_analysis`, lalu buka Dashboard, Experiments, dan Final Result.
- **Expected Result:** Badge status menampilkan label ramah pengguna (misal `Candidate Selected`), dan judul/ikon project Sentiment menampilkan `Sentiment Analysis`.
- **Actual Result:** Badge menampilkan teks mentah `candidate:5a2f...` dengan style `badge-muted`; judul halaman `ExperimentsPage` dan `ResultPage` menampilkan `(Classification)` untuk project Sentiment Analysis; `DashboardPage` tidak menangani error pada `handleCreate` / `handleDelete`.

---

### [BUG-020] Drift Monitoring Tidak Mendukung OOV Rate & Token Length Drift untuk Sentiment Analysis (PRD 14.2)
- **Severity:** Medium
- **Area:** Backend (`apps/api/routers/monitoring.py#L88`)
- **Langkah Reproduksi:**
  1. Buat project `sentiment_analysis`, lakukan prediksi teks, lalu panggil `GET /api/projects/{id}/drift`.
- **Expected Result:** Sesuai PRD Section 14.2 (#6), sistem mendeteksi Out-of-Vocabulary (OOV) rate drift dan token length shift untuk fitur teks.
- **Actual Result:** `monitoring.py:88` memaksa semua kolom non-numeric menjadi `"categorical"` dan menghitung PSI berbasis exact string match pada seluruh kalimat ulasan.

---

### [BUG-021] UploadPage Membaca Seluruh File CSV ke Memori Browser untuk Preview 5 Baris & Case-Sensitive `.csv`
- **Severity:** Low
- **Area:** Frontend (`apps/web/src/pages/UploadPage.tsx#L78,L102`)
- **Langkah Reproduksi:**
  1. Pilih file bernama `DATA.CSV` (huruf besar) → ditolak.
  2. Pilih file CSV berukuran besar (>50MB) → `reader.readAsText(f)` membaca seluruh file ke memori hanya untuk preview 6 baris pertama (seharusnya `f.slice(0, 65536)`).
- **Expected Result:** Ekstensi dicek secara case-insensitive (`.toLowerCase().endsWith('.csv')`) dan preview hanya membaca potongan awal file.
- **Actual Result:** File `.CSV` ditolak dan file besar membebani memori browser.

---

### [BUG-022] Ketidakkonsistenan Versi API, Kontrak `docs/API_SPEC.md`, dan Leakage Detail Exception pada 500
- **Severity:** Low
- **Area:** Backend (`apps/api/main.py#L85,L115,L122`, `docs/API_SPEC.md`)
- **Langkah Reproduksi:**
  1. Bandingkan `FastAPI(version="0.2.0")` dengan response `GET /health` (`{"status": "ok", "version": "0.1.0"}`).
  2. Bandingkan route di `docs/API_SPEC.md` (`/export/python`, `/export/report`, `/artifacts/{artifact_id}`, `/assistant/guidance`) dengan route aktual (`/code`, `/projects/{id}/report`, `/download/{artifact_type}`, `/projects/{id}/assistant/next-step`).
  3. Trigger error 500 → `global_exception_handler` mengembalikan `str(exc)` mentah ke client.
- **Expected Result:** Versi konsisten, dokumentasi `API_SPEC.md` sinkron dengan implementasi, dan pesan error 500 tidak membocorkan detail internal stack/exception.
- **Actual Result:** Terdapat mismatch versi, mismatch dokumentasi kontrak API, dan kebocoran detail exception.

---

### [BUG-023] Warning Lint React (`set-state-in-effect` & `exhaustive-deps`) dan Deprecation Warning Backend (`datetime.utcnow()`, Pydantic v1 `class Config`)
- **Severity:** Low
- **Area:** Frontend (`DriftMonitoringPage.tsx`, `ResultPage.tsx`, `ExperimentsPage.tsx`, `AuthContext.tsx`) & Backend (`apps/api/config.py:7`, `experiments.py:166`, `runner.py:120`)
- **Langkah Reproduksi:**
  1. Jalankan `npm run lint` di `apps/web` → 6 warnings.
  2. Jalankan `pytest tests/` → 22 warnings (termasuk `datetime.utcnow()` deprecated di Python 3.14 dan `RuntimeWarning` moment calculation pada kolom konstan di `profiler.py:196-197`).
- **Expected Result:** Clean build tanpa deprecation/React hook warnings.
- **Actual Result:** Terdapat 6 lint warnings di frontend dan 22 warnings di backend test suite.

---

## 3. Catatan Hand-off

Prioritas perbaikan yang disarankan untuk tim **Backend Engineer** dan **Frontend Engineer**:
1. **P0 (Blocker Security):** Perbaiki `BUG-001` (Auth bypass), `BUG-002` (Admin privilege escalation di `/auth/register` & `LoginPage.tsx`), `BUG-003` (Tenant isolation di semua router), `BUG-004` (Path traversal & immutable dataset), dan `BUG-012` (Storage URL auth).
2. **P1 (Functional Crash & Data Integrity):** Perbaiki `BUG-005` (Meta-Learning rank 500 crash), `BUG-006` (Delimiter CSV `;`/`\t` di seluruh pipeline & frontend preview), `BUG-007` (`experiment_name` hilang setelah selesai), `BUG-008` (Sorting MAE/MSE/RMSE terbalik), `BUG-009` & `BUG-010` (Sentiment Analysis NLP pipeline & Live Serving UI), `BUG-011` (Validasi endpoint `/tune`), dan `BUG-013` (Authenticated downloads).
3. **P2 (Polish & Konsistensi):** Selesaikan `BUG-014` hingga `BUG-023`, lalu aktifkan Chrome remote debugging (`chrome://inspect/#remote-debugging`) agar QA dapat menjalankan verifikasi visual E2E di browser setelah perbaikan selesai.
