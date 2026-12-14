# Laporan Verifikasi QA — ML-Autonomus (v1.2 + Phase 9.3 & 9.7)

> **Tanggal:** 2026-12-14  
> **Role:** QA Engineer / Quality Gate Verification  
> **Acuan:** `docs/BUGS.md`, `docs/ROADMAP_V3.md`, `docs/API_CONTRACT.md`  
> **Rekomendasi Quality Gate:** **PASS (Automated Suite)** — *Live Browser E2E (Playwright Firefox) opsional sebagai final visual sign-off*

---

## 1. Ringkasan Eksekusi Pengujian Akhir

| Layer Pengujian | Perintah | Status | Bukti Hasil |
|---|---|---|---|
| **Backend Unit, Integration & Regression** | `pytest tests/ -q` | **PASS (222/222)** | `222 passed, 2 warnings in 84.78s (0:01:24)` — 0 failed |
| **Frontend Static Lint** | `npm run lint` (`oxlint`) | **PASS (0/0)** | `Found 0 warnings and 0 errors. Finished in 170ms on 21 files` |
| **Frontend TypeCheck & Production Build** | `npm run build` (`tsc -b && vite build`) | **PASS** | `✓ 2479 modules transformed`, bundle `dist/assets/index-CXhikWkN.js` (907.09 kB), `✓ built in 2.58s` |
| **Live Browser E2E (Firefox)** | *(Belum terpasang)* | **NOT RUN** | Playwright Firefox belum dipasang di environment lokal; siap dijalankan jika disetujui |

---

## 2. Perkembangan Cakupan Pengujian Otomatis
- **Baseline Awal (`docs/BUGS.md`):** 185 tests passed, 22 warnings, 6 frontend lint warnings, 23 open bugs.
- **Pasca Perbaikan Backend v1.2:** 197 tests passed (+12 regression tests di `tests/test_bugfixes_regression.py`), 2 warnings.
- **Pasca Phase 9.3 & Phase 9.7:** 216 tests passed (+19 tests baru di `tests/test_nlp_recommendations.py` & `tests/test_text_drift_monitoring.py`).
- **Pasca Perbaikan Code Review (`BE-1`..`BE-6` & `FE-1`..`FE-6`):** **222 tests passed** (+6 regression tests baru untuk keamanan & edge cases), **0 frontend lint warnings/errors**, build hijau.

---

## 3. Matriks Verifikasi Regresi Kunci
- **Security & Multi-Tenancy:**
  - `BUG-001` (401 tanpa kredensial / token invalid) → **PASS**
  - `BUG-002` & `BE-1` (Blokir `role: "admin"` & `tenant_id` lintas tenant di public `/register`) → **PASS**
  - `BE-2` (Password admin yang diubah tidak di-overwrite kembali ke `admin123`) → **PASS**
  - `BUG-003`, `BUG-012`, `BE-3` (Isolasi lintas tenant di seluruh router, storage URL, dan project-less jobs) → **PASS**
  - `BE-5` (Role `viewer` mendapat `403` pada endpoint mutasi) → **PASS**
  - `BUG-004` (Sanitasi path traversal & raw dataset immutable) → **PASS**
- **Phase 9.3 & 9.7 (NLP):**
  - 4 kategori rekomendasi NLP & 3 kandidat (`cand_nlp_recommended`, `cand_nlp_baseline`, `cand_nlp_alternative`) + 3-Fold Paired Stratified CV zero-leakage → **PASS**
  - `BE-6` (Dataset sentiment 1 kelas / `min_class_count == 1` & `confidence_level` invalid `422`) → **PASS**
  - `BE-4` (Interaksi pipeline `cand_nlp_recommended` ber-stopword & bigram terhadap `TextDriftDetector` tidak menghasilkan false-positive OOV) → **PASS**
  - 4 mode simulator teks (`normal`, `oov_shift`, `length_shift`, `sentiment_shift`) → **PASS**
- **Frontend (`apps/web/`):**
  - Authenticated Blob downloads + deferred `revokeObjectURL` (kompatibel Firefox), global `401` logout handler, `predictBatchCsv` Blob error decoding, ascending error metric sort tanpa bias `?? 0`, Sentiment textarea + Global/Local Word Attribution, dan Phase 9.3 & 9.7 UI → **PASS (TypeCheck, Lint, Build)**.

---

## 4. Residual Risks
1. **Browser E2E belum dijalankan secara live** di Firefox (seluruh alur UI baru diverifikasi lewat static analysis, `tsc`, `oxlint`, dan integrasi kontrak dengan API yang sudah teruji 222 test).
2. **2 warning eksternal backend** tersisa dari dependensi pihak ketiga (`starlette.testclient` `httpx2` deprecation & sklearn feature names warning pada 1 test regresi).
