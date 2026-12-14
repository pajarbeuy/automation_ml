# Laporan Penyelesaian Frontend Engineer — ML-Autonomus v1.2

**Role:** Frontend Engineer  
**Tanggal:** 2026-12-14  
**Cakupan:** Perbaikan Bug Frontend v1.2 (`BUG-002`..`BUG-023`), Integrasi UI **Phase 9.3 (NLP Recommendations & Candidate Strategy)**, Integrasi UI **Phase 9.7 (Text & Vocabulary Drift Monitoring)**, dan Perbaikan Code Review (`FE-1`..`FE-6`, Firefox Blob Download Fix, TS & Dead-Code Cleanup).  
**Status Akhir:** **SELESAI — `oxlint` 0 errors / 0 warnings, `tsc -b && vite build` PASS (Exit 0)**.

---

## 1. Ringkasan Pekerjaan

### A. Perbaikan Bug Frontend v1.2 (`docs/BUGS.md`)
| Bug ID | Severity | Area | Ringkasan Perbaikan |
|---|---|---|---|
| `BUG-002` | Critical | `LoginPage.tsx` | Menghapus opsi `<option value="admin">` dari form registrasi publik; membatasi pilihan role hanya `data_scientist` dan `viewer`. |
| `BUG-006` | High | `UploadPage.tsx` | Mengganti `split(',')` dengan parser CSV RFC-4180 beserta deteksi otomatis delimiter (`,`, `;`, `\t`) serta dukungan tanda kutip (`"..."`) dan escaped quotes (`""`). |
| `BUG-008` | High | `ExperimentsPage.tsx` | Memperbaiki sorting model terbaik agar metrik error regresi (`mae`, `mse`, `rmse`) diurutkan ascending (nilai terkecil peringkat #1), sedangkan metrik higher-is-better tetap descending. |
| `BUG-009` | High | `ResultPage.tsx`, `client.ts`, `types/index.ts` | Merender fitur `dtype === 'text'` sebagai `<textarea>` bebas, menampilkan local word attribution (`contributing_words` / `word_highlights`), serta menambahkan kartu **Global Word Attribution** (Top Positive & Negative Words) dari `GET /api/projects/{id}/word-attribution`. |
| `BUG-011` | High | `ExperimentsPage.tsx`, `client.ts` | Mengirimkan flag `enable_feature_engineering` sesuai state toggle Feature Engineering pada request `POST /api/projects/{id}/experiments/tune`. |
| `BUG-013` | High | `ResultPage.tsx`, `client.ts` | Mengganti `<a href={url}>` unauthenticated dengan unduhan Blob terautentikasi (`Authorization: Bearer <token>`) untuk `pipeline.pkl`, `config.json`, `metrics.json`, Python script (`.py`), dan HTML report (`.html`), termasuk ekstraksi nama berkas dari `Content-Disposition` dan pesan error yang terlihat oleh pengguna. |
| `BUG-017` | Medium | `ResultPage.tsx` | Mengirimkan `null` (bukan `0`) ketika input fitur numerik dikosongkan pada Single Prediction agar ditangani imputer pipeline sklearn. |
| `BUG-018` | Medium | `UploadPage.tsx` | Menyempurnakan heuristik `looksLikeContinuous` (berbasis hingga 100 baris sampel) agar target klasifikasi biner (`0`/`1`) atau integer berkardinalitas rendah (`<= 20` nilai unik) tidak memicu peringatan palsu. |
| `BUG-019` | Medium | `DashboardPage.tsx`, `ExperimentsPage.tsx`, `ResultPage.tsx` | Memformat status `candidate:<uuid>` menjadi badge `Candidate Selected` (`badge-success`), menampilkan label & ikon `Sentiment Analysis` secara konsisten di Dashboard/Experiments/Result, serta menambahkan penanganan error yang terlihat pada `listProjects`, `handleCreate`, dan `handleDelete`. |
| `BUG-021` | Low | `UploadPage.tsx` | Pengecekan ekstensi `.csv` dibuat case-insensitive (`.toLowerCase().endsWith('.csv')`) dan pembacaan pratinjau lokal dibatasi pada potongan 64KB pertama (`f.slice(0, 65536)`). |
| `BUG-023` | Low | `AuthContext.tsx`, `useAuth.ts`, `DriftMonitoringPage.tsx`, `ExperimentsPage.tsx`, `ResultPage.tsx` | Menyelesaikan seluruh 6 warning `oxlint` (`only-export-components`, `set-state-in-effect`, `exhaustive-deps`) tanpa mengubah perilaku runtime. |

### B. Phase 9.3 — NLP Recommendations & Candidate Strategy (`TreatmentPage.tsx`)
- Menambahkan label kategori, warna badge, dan label aksi yang ramah pengguna untuk 4 kategori rekomendasi NLP baru:
  - `text_cleaning` (`full_text_clean`, `basic_lowercase`, `leave_unchanged`)
  - `text_vectorization` (`sublinear_tfidf`, `standard_tfidf`, `count_vectorizer`, `char_ngram_tfidf`)
  - `text_ngrams` (`unigram_bigram`, `unigram_only`, `char_3_5`)
  - `text_stopwords` (`negation_preserving_stopwords`, `keep_all_stopwords`)
- Memastikan 3 kandidat strategi NLP (`cand_nlp_recommended`, `cand_nlp_baseline`, `cand_nlp_alternative`) terdeteksi dinamis saat aktif, menampilkan metrik `F1 Macro`, estimator `Logistic Regression` / `Complement Naive Bayes`, badge **Lift** dan **Paired Student-t CI**, serta mendukung 1-Click Apply dan *Accept All Recommendations* tanpa error 404.

### C. Phase 9.7 — Text & Vocabulary Drift Monitoring (`DriftMonitoringPage.tsx`, `client.ts`, `types/index.ts`)
- Menambahkan tipe TypeScript (`TextDriftReportResponse`, `TextDriftSimulateResponse`, `OovTokenItem`, `TokenLengthDrift`, `SentimentDistributionPsi`) dan client API (`getTextDrift`, `simulateTextDrift`).
- Memeriksa `project.task_type` pada `DriftMonitoringPage.tsx`:
  - Untuk `sentiment_analysis` / `nlp`: merender dashboard **Text & Vocabulary Drift Monitor** lengkap dengan status banner (`INSUFFICIENT_DATA`, `HEALTHY`, `WARNING`, `DRIFT_DETECTED`), info `vocab_source` & `baseline_vocab_size`, kartu **OOV Rate & Top Unseen Tokens**, kartu **Token Length Drift (KS-Test)**, grafik Recharts **Sentiment Class Distribution Shift (PSI)**, serta **Text Traffic Simulator** untuk 4 mode (`normal`, `oov_shift`, `length_shift`, `sentiment_shift`) dan tombol **Reset Logs**.
  - Untuk `classification` / `regression`: mempertahankan dashboard tabular drift monitoring 100% utuh.

### D. Perbaikan Code Review (`FE-1`..`FE-6`, Firefox Download Fix, TS Cleanup)
- **FE-1 (`ExperimentsPage.tsx`):** Memfilter eksperimen dengan metrik `null` sebelum sorting `chartData` agar nilai kosong tidak menang saat sorting ascending (`MAE`/`MSE`/`RMSE`), serta menyelaraskan domain grafik `['auto', 'auto']` dan format desimal untuk `r2_mean` agar nilai $R^2$ negatif tidak terpotong.
- **FE-2 (`client.ts`, `AuthContext.tsx`):** Menambahkan penanganan HTTP `401 Unauthorized` global di Axios response interceptor (kecuali `/api/auth/login`) yang membersihkan `localStorage` dan memicu event `auth:unauthorized`, lalu didengarkan `AuthContext.tsx` agar `ProtectedRoute` otomatis mengarahkan pengguna ke `/login`.
- **FE-3 (`client.ts`, `ResultPage.tsx`):** Menambahkan helper `decodeBlobError` yang dipakai bersama oleh `downloadAuthenticatedFile` dan `predictBatchCsv` agar pesan JSON `detail` dari error `responseType: 'blob'` ditampilkan secara jelas.
- **FE-4 (`ResultPage.tsx`):** Memperbarui snippet cURL dan Python di tab API Integration agar menyertakan header `Authorization: Bearer <YOUR_JWT_TOKEN>`, memakai `VITE_API_BASE_URL || window.location.origin`, dan menggunakan helper `buildParsedFeatures()` bersama `handleSinglePredict`.
- **FE-5 (`ExperimentsPage.tsx`):** Memindahkan komputasi `hasRunning` keluar dari polling `useEffect`, bergantung pada `[hasRunning, projectId]`, dan menambahkan guard `active` pada cleanup agar `setInterval` tidak dibuat ulang di setiap tick.
- **FE-6 (`TreatmentPage.tsx`, `ExperimentsPage.tsx`):** Menambahkan penanganan `catch (err)` beserta banner alert error yang terlihat pada initial load `useEffect`, `handleDecide`, dan `handleSelectCandidate`.
- **Firefox Download Fix (`ResultPage.tsx`):** Menunda `URL.revokeObjectURL(url)` dengan `setTimeout(..., 1000)` setelah `a.click()` agar unduhan di Firefox tidak terputus.
- **TS & Dead-Code Cleanup (`types/index.ts`, `client.ts`):** Menyelaraskan tipe `TreatmentCandidate.decisions`, menambahkan `'text'` pada `FeatureDriftDetail.dtype`, dan menghapus helper URL unduhan unauthenticated yang sudah tidak dipakai (`getArtifactDownloadUrl`, `getPythonCodeDownloadUrl`, `getReportDownloadUrl`).

---

## 2. Daftar File yang Dibuat / Diubah

| File | Status | Ringkasan Perubahan |
|---|---|---|
| `apps/web/src/types/index.ts` | Diubah | Tipe NLP serving (`dtype: 'text'`, `WordAttributionResponse`), tipe Phase 9.7 (`TextDriftReportResponse`, dll.), serta perbaikan tipe `TreatmentCandidate.decisions` & `FeatureDriftDetail.dtype`. |
| `apps/web/src/api/client.ts` | Diubah | Global 401 handler, `decodeBlobError`, authenticated Blob downloads (`downloadArtifact`, `downloadPythonCode`, `downloadProjectReport`), `getWordAttribution`, `getTextDrift`, `simulateTextDrift`, `enable_feature_engineering` pada `tuneHyperparameters`, dan hapus dead-code URL helpers. |
| `apps/web/src/context/useAuth.ts` | Baru | Ekstraksi `AuthContext` dan hook `useAuth` untuk kepatuhan React Fast Refresh (`only-export-components`). |
| `apps/web/src/context/AuthContext.tsx` | Diubah | Menggunakan `AuthContext` dari `useAuth.ts` dan menambahkan listener `auth:unauthorized`. |
| `apps/web/src/components/ProtectedRoute.tsx` | Diubah | Memperbarui import `useAuth` ke `../context/useAuth`. |
| `apps/web/src/components/Sidebar.tsx` | Diubah | Memperbarui import `useAuth` ke `../context/useAuth`. |
| `apps/web/src/pages/LoginPage.tsx` | Diubah | Menghapus role `admin` dari registrasi publik dan memperbarui import `useAuth`. |
| `apps/web/src/pages/DashboardPage.tsx` | Diubah | Badge `Candidate Selected`, label & ikon `Sentiment Analysis`, penanganan error `listProjects`/`handleCreate`/`handleDelete`, dan import `useAuth`. |
| `apps/web/src/pages/UploadPage.tsx` | Diubah | Parser CSV RFC-4180 + deteksi delimiter, heuristik target biner/integer `<= 20`, ekstensi `.csv` case-insensitive, dan slice baca pratinjau 64KB. |
| `apps/web/src/pages/TreatmentPage.tsx` | Diubah | Kategori & label aksi NLP Phase 9.3, resolusi ID kandidat NLP dinamis, badge Lift + CI, serta error handling pada load & `handleDecide`. |
| `apps/web/src/pages/ExperimentsPage.tsx` | Diubah | Sorting metrik error ascending + filter metrik null, domain grafik `r2_mean`, flag FE pada tuning, label `Sentiment Analysis`, optimasi polling `hasRunning`, error banner, dan perbaikan lint hook. |
| `apps/web/src/pages/ResultPage.tsx` | Diubah | Authenticated Blob downloads + Firefox revoke delay, textarea fitur teks + Global Word Attribution + local highlights, `null` untuk numerik kosong, snippet API dengan Bearer token + `buildParsedFeatures`, label `Sentiment Analysis`, dan perbaikan lint hook. |
| `apps/web/src/pages/DriftMonitoringPage.tsx` | Diubah | Dashboard Phase 9.7 Text & Vocabulary Drift Monitor untuk proyek NLP/Sentiment (OOV, Token Length KS-Test, Sentiment PSI, 4-mode simulator) sambil mempertahankan dashboard tabular utuh + perbaikan lint hook. |
| `docs/reports/frontend-completion-report.md` | Baru | Laporan transparansi penyelesaian Frontend Engineer. |

---

## 3. Daftar Endpoint API yang Terintegrasi

- **Auth & Projects:** `POST /api/auth/login`, `POST /api/auth/register`, `GET /api/auth/me`, `GET /api/projects`, `POST /api/projects`, `GET /api/projects/{project_id}`, `DELETE /api/projects/{project_id}`
- **Datasets & Treatment (Phase 9.3):** `POST /api/projects/{project_id}/datasets`, `GET /api/projects/{project_id}/datasets`, `GET /api/datasets/{dataset_id}/recommendations`, `POST /api/projects/{project_id}/decisions`, `GET /api/projects/{project_id}/decisions`, `GET /api/projects/{project_id}/treatment-candidates`, `POST /api/projects/{project_id}/treatment-candidates/evaluate`, `POST /api/projects/{project_id}/treatment-candidates/apply`
- **Experiments & Tuning:** `GET /api/models`, `POST /api/projects/{project_id}/experiments`, `GET /api/projects/{project_id}/experiments`, `GET /api/experiments/{experiment_id}`, `POST /api/projects/{project_id}/experiments/tune`, `POST /api/experiments/{experiment_id}/select-candidate`
- **Serving, Word Attribution & Authenticated Exports:** `GET /api/projects/{project_id}/models/candidate/schema`, `POST /api/projects/{project_id}/predict`, `POST /api/projects/{project_id}/predict/batch-csv`, `GET /api/projects/{project_id}/word-attribution`, `GET /api/experiments/{experiment_id}/download/{artifact_type}`, `GET /api/experiments/{experiment_id}/code`, `GET /api/projects/{project_id}/report`
- **Drift Monitoring (Tabular & Phase 9.7 Text Drift):** `GET /api/projects/{project_id}/drift`, `POST /api/projects/{project_id}/drift/simulate`, `GET /api/projects/{project_id}/drift/text`, `POST /api/projects/{project_id}/drift/text/simulate`, `DELETE /api/projects/{project_id}/drift/logs`

---

## 4. Bukti Verifikasi Build & Lint

Dijalankan di `d:\ml-autonomus\apps\web`:

### `npm run lint` (`oxlint`) — Exit Code `0`
```text
> web@0.0.0 lint
> oxlint

Found 0 warnings and 0 errors.
Finished in 92ms on 21 files with 116 rules using 8 threads.
```

### `npm run build` (`tsc -b && vite build`) — Exit Code `0`
```text
> web@0.0.0 build
> tsc -b && vite build

vite v8.2.2 building client environment for production...
transforming...
✓ 2479 modules transformed.
rendering chunks...
computing gzip size...
dist/index.html                   0.45 kB │ gzip:   0.29 kB
dist/assets/index-BWxUg0kQ.css   33.70 kB │ gzip:   7.89 kB
dist/assets/index-CXhikWkN.js   907.09 kB │ gzip: 255.00 kB

✓ built in 4.41s
```

---

## 5. Catatan UX, Aksesibilitas & Residual Risks

- **Konsistensi Visual:** Seluruh komponen baru (Global Word Attribution, NLP Treatment Badges, Text & Vocabulary Drift Dashboard) mempertahankan sistem desain *Soft Light Clay Neumorphism* serta ikon `lucide-react` yang sudah ada.
- **State Loading, Empty, & Error:** Setiap panggilan data penting kini memiliki indikator loading, empty state yang informatif, serta alert error yang terlihat oleh pengguna (termasuk saat respons error berbentuk `Blob` JSON atau sesi kedaluwarsa `401`).
- **Residual Risks:**
  1. Ukuran bundle JS utama (`907.09 kB` minified / `255.00 kB` gzip) memunculkan catatan *chunk size* dari Vite (didominasi Recharts). Code-splitting berbasis `React.lazy` per halaman dapat dipertimbangkan pada iterasi optimasi performa berikutnya.
  2. Verifikasi visual end-to-end langsung di browser menggunakan server API live diserahkan ke tahap QA Engineer setelah seluruh cabang digabungkan.
