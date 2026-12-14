# Laporan Code Review — ML-Autonomus (v1.2 + Phase 9.3 & 9.7)

> **Tanggal:** 2026-12-14  
> **Role:** Code Reviewer (Backend & ML Engine + Frontend)  
> **Acuan:** `docs/ARCHITECTURE.md`, `docs/API_CONTRACT.md`, `docs/BUGS.md`, `.agents/rules/code-reviewer.md`  
> **Status Akhir Setelah Perbaikan:** **APPROVED (Dengan Catatan Non-Blocker)**

---

## 1. Ruang Lingkup Review
- **Backend & ML Engine:** `apps/api/security.py`, `main.py`, `schemas/schemas.py`, seluruh router (`auth`, `projects`, `datasets`, `recommendations`, `pipelines`, `experiments`, `serving`, `monitoring`, `storage`, `jobs`, `meta_learning`, `assistant`), serta `packages/ml_engine/` (`recommendations/engine.py`, `candidate_evaluator.py`, `preprocessing/pipeline_builder.py`, `monitoring/text_drift.py`, `serving/inference.py`).
- **Frontend (`apps/web/`):** `src/types/index.ts`, `src/api/client.ts`, `src/context/AuthContext.tsx`, `src/context/useAuth.ts`, `LoginPage.tsx`, `DashboardPage.tsx`, `UploadPage.tsx`, `TreatmentPage.tsx`, `ExperimentsPage.tsx`, `ResultPage.tsx`, `DriftMonitoringPage.tsx`.

---

## 2. Daftar Temuan & Status Penyelesaian

### A. Backend & ML Engine (6 High Blockers + Medium)

| ID | Severity | Lokasi | Ringkasan Temuan | Status |
|---|---|---|---|---|
| **BE-1** | High | `apps/api/routers/auth.py` | Public `POST /api/auth/register` mengizinkan `tenant_id` bebas (*tenant takeover*). | **Fixed & Verified** (`403` untuk non-default `tenant_id`) |
| **BE-2** | High | `apps/api/security.py`, `routers/auth.py` | Auto-reset password `admin123` saat startup & lazy re-creation akun admin saat login. | **Fixed & Verified** |
| **BE-3** | High | `apps/api/routers/jobs.py` | Job tanpa `project_id` melewati cek isolasi tenant di `GET /jobs/{id}` & `POST /jobs/{id}/cancel`. | **Fixed & Verified** (`403` lintas tenant) |
| **BE-4** | High | `packages/ml_engine/monitoring/text_drift.py` | Ketidakcocokan stopword & bigram antara vectorizer Phase 9.3 dan `TextDriftDetector` Phase 9.7 memicu false-positive OOV. | **Fixed & Verified** (ekstrak `get_stop_words()` + unigram vocab) |
| **BE-5** | High | Seluruh router mutasi workspace | Role `viewer` belum diblokir pada endpoint `POST`/`PATCH`/`DELETE`. | **Fixed & Verified** (`require_role(["admin", "data_scientist"])`) |
| **BE-6** | High | `datasets.py`, `experiments.py`, `candidate_evaluator.py` | Dataset sentiment 1 kelas / `min_class_count == 1` / empty vocab di CV fold menyebabkan crash HTTP 500. | **Fixed & Verified** (`400` / `INVALID_EVALUATION` / fallback `min_df=1`) |
| **BE-M1** | Medium | `apps/api/main.py` | CORS belum menyertakan `expose_headers=["Content-Disposition"]`. | **Fixed** |
| **BE-M2** | Medium | `apps/api/routers/recommendations.py` | Query `confidence_level` tanpa validasi batas `(0.0, 1.0)`. | **Fixed & Verified** (`422`) |
| **BE-M3** | Medium | `datasets.py`, `serving.py`, `monitoring.py`, `experiments.py` | Raw `{exc}` bocor di HTTP 500 & filename `Content-Disposition` belum disanitasi. | **Fixed** |

### B. Frontend (`apps/web/`, 0 Blocker, 6 Medium + Firefox Fix)

| ID | Severity | Lokasi | Ringkasan Temuan | Status |
|---|---|---|---|---|
| **FE-1** | Medium | `ExperimentsPage.tsx` | Missing metric diubah jadi `?? 0` sehingga menang pada sorting ascending `MAE`/`MSE`/`RMSE`; domain `r2_mean` memotong nilai negatif. | **Fixed & Verified** |
| **FE-2** | Medium | `client.ts`, `AuthContext.tsx` | Tidak ada handler global `401 Unauthorized` saat JWT kedaluwarsa di tengah sesi. | **Fixed & Verified** |
| **FE-3** | Medium | `client.ts`, `ResultPage.tsx` | `predictBatchCsv` (`responseType: 'blob'`) tidak men-decode error JSON dari `Blob`. | **Fixed & Verified** |
| **FE-4** | Medium | `ResultPage.tsx` | Snippet cURL & Python tidak menyertakan header `Authorization: Bearer` dan mengirim string mentah. | **Fixed & Verified** |
| **FE-5** | Medium | `ExperimentsPage.tsx` | Polling `useEffect` merecreate `setInterval` tiap tick dan tanpa unmount guard. | **Fixed & Verified** |
| **FE-6** | Medium | `TreatmentPage.tsx`, `ExperimentsPage.tsx` | Load awal, `handleDecide`, dan `handleSelectCandidate` tanpa `catch` block (error tampil sebagai empty state). | **Fixed & Verified** |
| **FE-FF** | Low | `ResultPage.tsx` | `URL.revokeObjectURL` sinkron tepat setelah `a.click()` berisiko membatalkan download di Firefox. | **Fixed** (`setTimeout(..., 1000)`) |
| **FE-TS** | Low | `types/index.ts`, `client.ts` | Penyelarasan tipe `TreatmentCandidate.decisions`, `FeatureDriftDetail.dtype`, dan penghapusan helper URL unauthenticated yang tidak dipakai. | **Fixed** |

---

## 3. Catatan Non-Blocker Tersisa (Untuk Iterasi Berikutnya)
1. **Deserialisasi `pickle.load`:** Pertimbangkan verifikasi `Artifact.checksum` dan path confinement terpusat (atau migrasi ke `skops.io`) pada rilis Phase 10.
2. **Batas Ukuran Upload CSV:** Tambahkan konfigurasi batas ukuran maksimal file upload di `datasets.py` dan `serving.py`.
3. **Aksesibilitas Modal & Keyboard:** Tambahkan `role="dialog"`, `aria-modal="true"`, dan tombol `Escape` pada portal modal di frontend.
4. **Unit Test Frontend:** Tambahkan test otomatis (`vitest` / Playwright) untuk utilitas parser CSV dan sorting metrik di `apps/web/`.
