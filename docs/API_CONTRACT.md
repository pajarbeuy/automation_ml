# API Contract — ML-Autonomus (v1.2.0)

> **Single source of truth for REST API endpoints, request/response JSON schemas, authentication headers, HTTP status codes, and error handling.**
> Designed so Backend (`apps/api`) and Frontend (`apps/web`) engineers can develop and test in parallel without ambiguity.

---

## 1. Conventions & Global Standards

- **Base URL (Local Dev)**: `http://localhost:8000`
- **API Prefix**: All domain endpoints are mounted under `/api` (except `/health`).
- **Content-Type**: `application/json` (except file uploads using `multipart/form-data` and downloads returning `text/csv`, `text/html`, `text/x-python`, or `application/octet-stream`).
- **Timestamps**: ISO-8601 UTC strings (e.g. `2026-11-15T07:30:00Z`).
- **Identifiers**: UUID v4 strings (`36` chars).

### 1.1 Authentication & RBAC Headers
Protected endpoints accept either of two authentication headers:

| Method | Header | Example |
|---|---|---|
| **JWT Bearer Token** | `Authorization` | `Authorization: Bearer eyJhbGciOiJIUzI1NiIs...` |
| **Programmatic API Key** | `X-API-Key` | `X-API-Key: aml_x9K2...` |

- **RBAC Roles**: `admin` (full access across tenants), `data_scientist` (standard workspace write/train access), `viewer` (read-only where enforced).
- **Development Fallback**: If neither header is provided, `get_current_user` falls back to the seeded default workspace admin (`admin@automl.local`) for local development backward compatibility.

### 1.2 Standard Error Responses & Status Codes

| Status Code | Meaning | JSON Body |
|---|---|---|
| `200 OK` | Request succeeded | Resource / payload JSON |
| `201 Created` | Resource created | Created resource JSON |
| `202 Accepted` | Async job enqueued | `JobOut` JSON |
| `204 No Content` | Resource deleted | *(empty body)* |
| `400 Bad Request` | Business rule / CSV / precondition error | `{"detail": "Human-readable message"}` |
| `401 Unauthorized` | Invalid/expired JWT, bad password, expired API key | `{"detail": "Token has expired"}` |
| `403 Forbidden` | Insufficient RBAC role, deactivated account, or cross-tenant access | `{"detail": "Access denied: Project belongs to another tenant"}` |
| `404 Not Found` | Resource or artifact file not found | `{"detail": "Project not found"}` |
| `422 Unprocessable Entity` | Pydantic schema validation error or invalid inference input | `{"detail": "..." }` or FastAPI validation array `{"detail": [{"loc": [...], "msg": "...", "type": "..."}]}` |
| `500 Internal Server Error` | Unhandled server error | `{"detail": "Internal server error: ..."}` |

---

## 2. Health Check

### `GET /health`
Check service liveness.
- **Auth**: Public
- **Response `200 OK`**:
```json
{
  "status": "ok",
  "version": "0.1.0"
}
```

---

## 3. Authentication, Tenants & API Keys (`/api/auth`)

### `POST /api/auth/register`
Register a new user in a tenant workspace (defaults to `Default Organization` if `tenant_id` is omitted).
- **Auth**: Public
- **Request Body**:
```json
{
  "email": "analyst@company.com",
  "username": "analyst01",
  "password": "strongPassword123",
  "tenant_id": null,
  "role": "data_scientist"
}
```
- **Response `201 Created`** (`UserOut`):
```json
{
  "id": "uuid",
  "email": "analyst@company.com",
  "username": "analyst01",
  "role": "data_scientist",
  "tenant_id": "tenant-uuid",
  "is_active": true,
  "created_at": "2026-11-15T07:30:00"
}
```
- **Errors**: `400` (email/username already exists), `404` (tenant not found).

### `POST /api/auth/login`
Authenticate with email & password to receive a JWT access token.
- **Auth**: Public
- **Request Body**:
```json
{
  "email": "admin@automl.local",
  "password": "admin123"
}
```
- **Response `200 OK`** (`TokenOut`):
```json
{
  "access_token": "eyJhbGciOiJIUzI1NiIs...",
  "token_type": "bearer",
  "user": {
    "id": "uuid",
    "email": "admin@automl.local",
    "username": "default_admin",
    "role": "admin",
    "tenant_id": "tenant-uuid",
    "is_active": true,
    "created_at": "2026-11-15T07:30:00"
  }
}
```
- **Errors**: `401` (incorrect credentials), `403` (account deactivated).

### `GET /api/auth/me`
Return current authenticated user profile.
- **Auth**: Bearer / `X-API-Key`
- **Response `200 OK`**: `UserOut`

### `POST /api/auth/api-keys`
Generate a programmatic API key. `raw_key` is returned **only once**.
- **Auth**: Bearer / `X-API-Key`
- **Request Body**:
```json
{
  "name": "ci-pipeline-key",
  "expires_in_days": 90
}
```
- **Response `201 Created`** (`ApiKeyOut`):
```json
{
  "id": "uuid",
  "name": "ci-pipeline-key",
  "prefix": "aml_x9K2aB",
  "created_at": "2026-11-15T07:30:00",
  "expires_at": "2027-02-13T07:30:00",
  "raw_key": "aml_x9K2aB..."
}
```

### `GET /api/auth/tenants`
List all tenant organizations.
- **Auth**: Role `admin`
- **Response `200 OK`**: `TenantOut[]`
- **Errors**: `403` (non-admin).

### `POST /api/auth/tenants`
Create a new tenant organization.
- **Auth**: Role `admin`
- **Request Body**:
```json
{
  "name": "Acme Data Lab",
  "slug": "acme-data-lab"
}
```
- **Response `201 Created`** (`TenantOut`):
```json
{
  "id": "uuid",
  "name": "Acme Data Lab",
  "slug": "acme-data-lab",
  "is_active": true,
  "created_at": "2026-11-15T07:30:00"
}
```
- **Errors**: `400` (slug already exists), `403` (non-admin).

---

## 4. Projects (`/api/projects`)

### `POST /api/projects`
Create a project scoped to the authenticated user's tenant.
- **Auth**: Bearer / `X-API-Key`
- **Request Body**:
```json
{
  "name": "Customer Churn Prediction",
  "description": "Binary classification for telecom churn",
  "task_type": "classification"
}
```
  - `task_type`: `"classification"` | `"regression"` | `"sentiment_analysis"`
- **Response `201 Created`** (`ProjectOut`):
```json
{
  "id": "uuid",
  "name": "Customer Churn Prediction",
  "description": "Binary classification for telecom churn",
  "task_type": "classification",
  "target_column": null,
  "status": "created",
  "created_at": "2026-11-15T07:30:00",
  "updated_at": "2026-11-15T07:30:00"
}
```

### `GET /api/projects`
List projects visible to the current user (filtered by `tenant_id` for non-admins, sorted newest first).
- **Auth**: Bearer / `X-API-Key`
- **Response `200 OK`**: `ProjectOut[]`

### `GET /api/projects/{project_id}`
Get project details (enforces tenant isolation).
- **Auth**: Bearer / `X-API-Key`
- **Response `200 OK`**: `ProjectOut`
- **Errors**: `403`, `404`.

### `PATCH /api/projects/{project_id}`
Partially update project metadata (`name`, `description`, `target_column`, `status`).
- **Auth**: Bearer / `X-API-Key`
- **Request Body**:
```json
{
  "name": "Updated Name",
  "target_column": "churn"
}
```
- **Response `200 OK`**: `ProjectOut`
- **Errors**: `403`, `404`.

### `DELETE /api/projects/{project_id}`
Delete project and cascade all datasets, decisions, experiments, logs, and jobs.
- **Auth**: Bearer / `X-API-Key`
- **Response `204 No Content`**
- **Errors**: `403`, `404`.

---

## 5. Datasets, Profiling & EDA

### `POST /api/projects/{project_id}/datasets`
Upload an immutable CSV file, run pre-flight validation (delimiter auto-detection, min 5 rows, non-empty target, ≥2 classes for classification), run tabular + optional NLP text profiling, and build EDA data.
- **Content-Type**: `multipart/form-data`
- **Form Fields**:
  - `file`: CSV file (`UploadFile`, required)
  - `target_column`: string (required)
- **Response `201 Created`** (`DatasetOut`):
```json
{
  "id": "dataset-uuid",
  "project_id": "project-uuid",
  "filename": "reviews.csv",
  "content_hash": "a1b2c3d4e5f60708",
  "rows": 1200,
  "columns": 8,
  "created_at": "2026-11-15T07:31:00"
}
```
- **Errors**: `400` (empty CSV, <5 rows, missing/empty target, <2 classes for classification, parse error), `404` (project not found), `500` (profiling error).

### `GET /api/projects/{project_id}/datasets`
List all datasets uploaded to a project.
- **Response `200 OK`**: `DatasetOut[]`

### `GET /api/datasets/{dataset_id}/profile`
Retrieve stored dataset profile JSON (includes `features`, `target`, `duplicate_rows`, and `text_profile` when text columns / `sentiment_analysis` are present).
- **Response `200 OK`** (`DatasetProfileOut`):
```json
{
  "id": "dataset-uuid",
  "filename": "reviews.csv",
  "rows": 1200,
  "columns": 8,
  "profile_json": {
    "n_rows": 1200,
    "n_columns": 8,
    "features": [],
    "text_profile": {}
  }
}
```
- **Errors**: `404`.

### `GET /api/datasets/{dataset_id}/eda`
Retrieve EDA visualization payload (histograms, boxplots, correlation matrix, class/target distribution, top unigrams/bigrams).
- **Response `200 OK`** (`DatasetEDAOut`):
```json
{
  "id": "dataset-uuid",
  "filename": "reviews.csv",
  "eda_json": { }
}
```
- **Errors**: `404`.

---

## 6. Recommendations, Decisions & Treatment Candidates

### `GET /api/datasets/{dataset_id}/recommendations`
Generate task-aware preprocessing & data-leakage recommendations grounded in profile evidence.
- **Response `200 OK`** (`RecommendationOut[]`):
```json
[
  {
    "id": "rec-uuid",
    "category": "data_leakage",
    "column": "customer_id",
    "recommended_action": "drop_column",
    "confidence": 0.99,
    "score": 98.0,
    "evidence": ["Unique ratio 100.0% matches identifier pattern"],
    "rationale": "Identifier columns cause memorization and data leakage.",
    "alternatives": ["keep_column"],
    "status": "proposed"
  }
]
```
- **Errors**: `400` (not yet profiled), `404` (dataset not found).

### `POST /api/projects/{project_id}/decisions`
*(Primary Frontend Endpoint)* Upsert a human preprocessing decision (`accepted`, `rejected`, or `overridden`) for a `(category, column_name)` pair.
- **Request Body** (`DecisionIn`):
```json
{
  "recommendation_id": "rec-uuid",
  "category": "missing_value",
  "column_name": "income",
  "selected_action": "median_imputation",
  "rationale": "Skewed distribution with outliers",
  "status": "accepted"
}
```
- **Response `201 Created`** (`WorkflowDecisionOut`):
```json
{
  "id": "decision-uuid",
  "recommendation_id": "rec-uuid",
  "category": "missing_value",
  "column_name": "income",
  "selected_action": "median_imputation",
  "status": "accepted",
  "rationale": "Skewed distribution with outliers",
  "created_at": "2026-11-15T07:35:00"
}
```

### `POST /api/recommendations/decision`
Legacy decision submission endpoint (accepts `DecisionIn`, returns `201 Created` `WorkflowDecisionOut`).

### `GET /api/projects/{project_id}/decisions`
List all `WorkflowDecision` records for a project.
- **Response `200 OK`**: `WorkflowDecisionOut[]`

### `DELETE /api/decisions/{decision_id}`
Delete a specific decision.
- **Response `204 No Content`**
- **Errors**: `404`.

### `GET /api/projects/{project_id}/treatment-candidates`
Generate holistic treatment candidate strategies (`Recommended`, `Baseline`, `Alternative`).
- **Response `200 OK`** (`TreatmentCandidateOut[]`):
```json
[
  {
    "candidate_id": "cand_recommended",
    "name": "Recommended Strategy",
    "strategy_type": "recommended",
    "description": "Applies all evidence-backed treatments.",
    "decisions": [],
    "summary_tags": ["Median Imputation", "Robust Scaling", "Drop Leakage"]
  }
]
```

### `POST /api/projects/{project_id}/treatment-candidates/evaluate`
Run 3-Fold Paired Cross-Validation with Student's $t$ confidence interval across candidates to compute empirical lift.
- **Query Params**: `confidence_level` (`float`, default `0.90`)
- **Response `200 OK`** (`TreatmentValidationReportOut`):
```json
{
  "task_type": "classification",
  "benchmark_model": "logistic_regression",
  "primary_metric": "f1",
  "validation_status": "SUPERIOR",
  "headline": "Recommended treatment outperforms baseline",
  "explanation": "...",
  "lift": 0.042,
  "lift_percentage": 5.1,
  "mean_difference": 0.042,
  "relative_difference": 0.051,
  "best_candidate_id": "cand_recommended",
  "confidence_level": 0.9,
  "ci_lower": 0.015,
  "ci_upper": 0.069,
  "baseline_fold_scores": [0.81, 0.82, 0.80],
  "recommended_fold_scores": [0.85, 0.86, 0.85],
  "fold_differences": [0.04, 0.04, 0.05],
  "sign_agreement": "3/3",
  "evaluation_metadata": {},
  "candidates": []
}
```
  - `validation_status`: `"SUPERIOR"` | `"INCONCLUSIVE"` | `"SUBOPTIMAL"` | `"INVALID_EVALUATION"`
- **Errors**: `400` (target column or profile missing), `404`.

### `POST /api/projects/{project_id}/treatment-candidates/apply`
Atomically apply all decisions belonging to a selected candidate strategy (One-Click Batch Apply).
- **Request Body**:
```json
{
  "candidate_id": "cand_recommended"
}
```
- **Response `200 OK`** (`ApplyCandidateOut`):
```json
{
  "status": "success",
  "candidate_id": "cand_recommended",
  "applied_count": 7,
  "decisions": []
}
```
- **Errors**: `404` (project, dataset, or candidate_id not found).

---

## 7. Pipelines & Scaling Preview

### `POST /api/projects/{project_id}/pipeline`
Compile all `accepted` / `overridden` decisions into a leakage-safe scikit-learn `PipelineConfig` and persist with a 16-char SHA-256 `pipeline_hash`.
- **Response `201 Created`** (`PipelineConfigOut`):
```json
{
  "id": "pipeline-uuid",
  "project_id": "project-uuid",
  "config_json": {
    "numeric_columns": ["age", "income"],
    "categorical_columns": ["city"],
    "dropped_columns": ["customer_id"]
  },
  "pipeline_hash": "9f8e7d6c5b4a3210",
  "updated_at": "2026-11-15T07:40:00"
}
```
- **Errors**: `400` (no profiled dataset), `404` (project not found).

### `GET /api/projects/{project_id}/pipeline`
Fetch active `PipelineConfigOut` for a project.
- **Response `200 OK`**: `PipelineConfigOut`
- **Errors**: `404`.

### `POST /api/projects/{project_id}/pipeline/validate`
Dry-run build the scikit-learn pipeline without training and return human-readable step descriptions, warnings, and errors.
- **Response `200 OK`** (`PipelineValidationOut`):
```json
{
  "valid": true,
  "steps": ["ColumnTransformer(num, cat)", "DummyClassifier"],
  "warnings": ["Kolom yang dibuang: ['customer_id']"],
  "errors": []
}
```

### `GET /api/projects/{project_id}/scaling-preview`
Return before-vs-after histogram bins and summary statistics for numerical columns under current active scaling decisions.
- **Response `200 OK`**: JSON dictionary keyed by numeric column name.
- **Errors**: `404` (dataset or CSV file not found).

---

## 8. Models, Experiments, Tuning & Export

### `GET /api/models`
List supported estimator identifiers for a given task type.
- **Query Params**: `task_type` (`"classification"` | `"regression"` | `"sentiment_analysis"`, default `"classification"`)
- **Response `200 OK`**: `string[]` (e.g. `["logistic_regression", "random_forest", "xgboost", ...]`)

### `POST /api/projects/{project_id}/experiments`
Create `pending` experiment records and trigger asynchronous CV training via FastAPI `BackgroundTasks` (plus optional MLflow logging).
- **Request Body** (`ExperimentCreate`):
```json
{
  "model_names": ["logistic_regression", "random_forest"],
  "experiment_name": "baseline_v1",
  "random_seed": 42,
  "cv_folds": 5,
  "primary_metric": "f1",
  "test_size": 0.2,
  "enable_feature_engineering": false,
  "is_tuned": false,
  "model_params": null
}
```
  - If `model_names` is empty `[]`, defaults to the baseline model suite for the project's `task_type`.
- **Response `201 Created`**: `ExperimentOut[]`
- **Errors**: `400` (no target/profile), `404` (project not found), `422` (target type mismatch, e.g. continuous target on classification).

### `GET /api/projects/{project_id}/experiments`
List all experiments for a project (sorted newest first, including `metrics` and `artifacts`).
- **Response `200 OK`**: `ExperimentOut[]`

### `GET /api/experiments/{experiment_id}`
Get full details of a single experiment.
- **Response `200 OK`**: `ExperimentOut`
- **Errors**: `404`.

### `GET /api/experiments/{experiment_id}/metrics`
List all CV summary and per-fold metrics (`MetricOut[]`).
- **Response `200 OK`**: `MetricOut[]`

### `GET /api/experiments/{experiment_id}/artifacts`
List all persisted artifacts (`ArtifactOut[]`: `model`, `pipeline`, `metrics`, `config`).
- **Response `200 OK`**: `ArtifactOut[]`

### `GET /api/experiments/{experiment_id}/confusion-matrix`
Return classification confusion matrix from stored `metrics.json`.
- **Response `200 OK`**: `{"confusion_matrix": [[50, 4], [3, 43]]}`
- **Errors**: `404`.

### `GET /api/experiments/{experiment_id}/residuals`
Return regression Actual vs Predicted residual points from stored `metrics.json`.
- **Response `200 OK`**: `{"residual_data": [{"actual": 120.0, "predicted": 115.4, "residual": 4.6}]}`
- **Errors**: `404`.

### `GET /api/experiments/{experiment_id}/download/{artifact_type}`
Download raw artifact file (`model`, `pipeline`, `config`, `metrics`).
- **Response `200 OK`**: Binary stream (`application/octet-stream`)
- **Errors**: `404`.

### `GET /api/experiments/{experiment_id}/code`
Generate and download a standalone reproducible Python training script (`.py`).
- **Response `200 OK`**: `text/x-python` with `Content-Disposition: attachment`
- **Errors**: `400` (experiment not `completed`), `404`.

### `POST /api/experiments/{experiment_id}/select-candidate`
Mark a completed experiment as the project's active serving candidate (`projects.status = "candidate:{experiment_id}"`).
- **Response `200 OK`**:
```json
{
  "experiment_id": "exp-uuid",
  "project_id": "project-uuid",
  "message": "Model kandidat berhasil dipilih"
}
```
- **Errors**: `400` (experiment not `completed`), `404`.

### `GET /api/projects/{project_id}/report`
Generate and download a standalone HTML executive report for the entire project.
- **Response `200 OK`**: `text/html` with `Content-Disposition: attachment`
- **Errors**: `400` (dataset missing), `404`.

### `POST /api/projects/{project_id}/experiments/tune`
Execute synchronous `RandomizedSearchCV` hyperparameter optimization on the specified model.
- **Request Body**:
```json
{
  "model_name": "random_forest",
  "n_trials": 10,
  "random_seed": 42,
  "cv_folds": 5,
  "primary_metric": "f1_weighted",
  "enable_feature_engineering": false
}
```
- **Response `200 OK`** (`HyperparameterTuneResultOut`):
```json
{
  "model_name": "random_forest",
  "best_params": {"model__n_estimators": 200, "model__max_depth": 12},
  "best_score": 0.8942,
  "primary_metric": "f1_weighted",
  "trials": [],
  "total_time_seconds": 8.42
}
```
- **Errors**: `400`, `404`.

---

## 9. Model Serving, Live Inference & Word Attribution

### `GET /api/projects/{project_id}/models/candidate/schema`
Return active input feature schema (excluding target and dropped columns) for dynamic UI inference forms.
- **Response `200 OK`**:
```json
{
  "project_id": "project-uuid",
  "candidate_experiment_id": "exp-uuid",
  "model_name": "random_forest",
  "task_type": "classification",
  "target_column": "churn",
  "features": [
    {
      "name": "monthly_charges",
      "dtype": "numeric",
      "example_value": 64.75,
      "min": 18.25,
      "max": 118.75,
      "mean": 64.75,
      "categories": []
    }
  ]
}
```
- **Errors**: `400` (no trained model / profile), `404`.

### `POST /api/projects/{project_id}/predict`
Run live single-row or batch JSON prediction using the candidate pipeline and log inputs/outputs asynchronously to `prediction_logs`.
- **Request Body** (supply either `features` OR `instances`):
```json
{
  "features": { "monthly_charges": 72.5, "contract": "Month-to-month" }
}
```
  *(or batch)*:
```json
{
  "instances": [
    { "review_text": "Fast shipping and amazing quality!" }
  ]
}
```
- **Response `200 OK` (Single — `features`)**:
  - *Classification / NLP*:
    ```json
    {
      "result": {
        "prediction": "positive",
        "confidence": 0.92,
        "probabilities": {"negative": 0.08, "positive": 0.92},
        "word_highlights": [{"word": "amazing", "weight": 1.42}]
      },
      "model_name": "logistic_regression",
      "task_type": "sentiment_analysis",
      "target_column": "sentiment"
    }
    ```
  - *Regression*:
    ```json
    {
      "result": {
        "prediction": 245000.0,
        "confidence": 0.84,
        "margin_of_error": 18250.5,
        "interval_lower": 226749.5,
        "interval_upper": 263250.5
      },
      "model_name": "xgboost",
      "task_type": "regression",
      "target_column": "price"
    }
    ```
- **Response `200 OK` (Batch — `instances`)**: Returns `{"results": [...], "count": N, "model_name": ..., "task_type": ..., "target_column": ...}`.
- **Errors**: `400` (no candidate model), `404` (project or `pipeline.pkl` missing), `422` (empty payload, missing required features, or invalid feature types), `500`.

### `POST /api/projects/{project_id}/predict/batch-csv`
Upload a CSV without target column, run batch inference, asynchronously log up to 500 sampled rows, and download an enriched CSV with `prediction`, `confidence`, and (for regression) `margin_of_error`, `interval_lower`, `interval_upper`.
- **Content-Type**: `multipart/form-data` (`file`: CSV)
- **Response `200 OK`**: `text/csv` attachment (`predictions_<filename>.csv`)
- **Errors**: `400` (empty/unparseable CSV), `404`, `422`, `500`.

### `GET /api/projects/{project_id}/word-attribution`
Extract global top positive and negative contributing tokens from a trained NLP sentiment candidate model.
- **Response `200 OK`**:
```json
{
  "project_id": "project-uuid",
  "experiment_id": "exp-uuid",
  "model_name": "logistic_regression",
  "positive_words": [{"word": "excellent", "weight": 2.14}],
  "negative_words": [{"word": "broken", "weight": -1.98}]
}
```
- **Errors**: `400`, `404`, `500`.

---

## 10. Model & Data Drift Monitoring

### `GET /api/projects/{project_id}/drift`
Compute feature drift between training baseline and up to 1,000 recent `PredictionLog` entries using KS-Test / Wasserstein Distance (numeric) and PSI (categorical).
- **Response `200 OK`**:
```json
{
  "project_id": "project-uuid",
  "status": "HEALTHY",
  "total_predictions_logged": 45,
  "monitored_features_count": 6,
  "drifted_features_count": 0,
  "drift_share": 0.0,
  "last_prediction_at": "2026-11-15T08:00:00",
  "feature_details": []
}
```
  - `status`: `"INSUFFICIENT_DATA"` (<5 logs) | `"HEALTHY"` | `"WARNING"` | `"DRIFT_DETECTED"`
- **Errors**: `400` (baseline dataset missing), `404`.

### `POST /api/projects/{project_id}/drift/simulate`
Inject synthetic production traffic into `prediction_logs` for testing/demo.
- **Request Body**:
```json
{
  "drift_type": "drifted",
  "samples": 30
}
```
  - `drift_type`: `"normal"` | `"drifted"`
  - `samples`: integer `5..200` (default `30`)
- **Response `200 OK`**:
```json
{
  "status": "success",
  "simulated_samples": 30,
  "drift_type": "drifted",
  "message": "Berhasil menambahkan 30 sampel data DRIFTED ke log inferensi."
}
```

### `DELETE /api/projects/{project_id}/drift/logs`
Clear all `PredictionLog` rows for a project.
- **Response `200 OK`**:
```json
{
  "status": "success",
  "deleted_count": 45,
  "message": "Berhasil menghapus 45 log inferensi."
}
```

---

## 11. AI Assistant & Workflow Guidance

### `POST /api/assistant/explain-recommendation`
Return deterministic rule-based natural language explanation for a preprocessing recommendation.
- **Request Body**:
```json
{
  "category": "scaling",
  "column_name": "income",
  "selected_action": "robust_scaling",
  "score": 88,
  "evidence": {"skewness": 2.4, "outlier_rate": 0.12},
  "rationale": "High outlier rate detected",
  "alternative_actions": ["standard_scaling", "minmax_scaling"]
}
```
- **Response `200 OK`**: Structured explanation JSON (`summary`, `why`, `tradeoffs`, `alternatives`).

### `GET /api/projects/{project_id}/assistant/summary`
Return structured narrative summary comparing completed experiments and the selected candidate model.
- **Response `200 OK`**: Structured summary JSON.
- **Errors**: `404`.

### `GET /api/projects/{project_id}/assistant/next-step`
Return context-aware workflow guidance for the user's current page.
- **Query Params**: `current_page` (`string`, default `"upload"`)
- **Response `200 OK`**: Guidance JSON (`next_step`, `action_url`, `message`).
- **Errors**: `404`.

---

## 12. Distributed Asynchronous Jobs (`/api/jobs`)

### `POST /api/jobs/enqueue`
Enqueue a long-running ML task for asynchronous execution by `JobWorker`.
- **Auth**: Bearer / `X-API-Key` (verifies project tenant access if `project_id` is supplied)
- **Request Body** (`JobEnqueueIn`):
```json
{
  "task_name": "experiment_runner",
  "project_id": "project-uuid",
  "payload": {"model_names": ["xgboost"], "cv_folds": 5},
  "priority": 10
}
```
- **Response `202 Accepted`** (`JobOut`):
```json
{
  "id": "job-uuid",
  "project_id": "project-uuid",
  "tenant_id": "tenant-uuid",
  "task_name": "experiment_runner",
  "status": "pending",
  "priority": 10,
  "progress": 0.0,
  "payload_json": {"model_names": ["xgboost"], "cv_folds": 5},
  "result_json": null,
  "error_message": null,
  "worker_id": null,
  "created_at": "2026-11-15T08:10:00",
  "started_at": null,
  "completed_at": null
}
```

### `GET /api/jobs/{job_id}`
Poll job execution status, progress (`0.0–100.0`), error message, and `result_json`.
- **Auth**: Bearer / `X-API-Key`
- **Response `200 OK`**: `JobOut`
- **Errors**: `403`, `404`.

### `POST /api/jobs/{job_id}/cancel`
Request graceful cancellation of a `pending` or `running` job.
- **Auth**: Bearer / `X-API-Key`
- **Response `200 OK`**: `JobOut` (`status: "cancelled"`)
- **Errors**: `403`, `404`.

### `GET /api/jobs/project/{project_id}`
List all jobs associated with a project.
- **Auth**: Bearer / `X-API-Key`
- **Response `200 OK`**: `JobOut[]`
- **Errors**: `403`, `404`.

---

## 13. Cloud Object Storage (`/api/storage`)

### `GET /api/storage/config`
Inspect active storage backend configuration (`local` vs `s3` / `minio`).
- **Auth**: Bearer / `X-API-Key`
- **Response `200 OK`** (`StorageConfigOut`):
```json
{
  "backend": "local",
  "is_cloud": false,
  "base_uri": "file:///./storage"
}
```

### `GET /api/storage/url`
Generate a direct or SigV4 presigned URL for downloading an object URI.
- **Auth**: Bearer / `X-API-Key`
- **Query Params**:
  - `uri` (`string`, required)
  - `expires_in` (`int`, default `3600`, seconds)
- **Response `200 OK`**:
```json
{
  "uri": "s3://automl-storage/artifacts/exp-uuid/pipeline.pkl",
  "url": "https://...",
  "expires_in": 3600
}
```

---

## 14. Meta-Learning Recommendation Ranker (`/api/meta-learning`)

### `GET /api/meta-learning/projects/{project_id}/rank`
Extract 13 dataset meta-features and rank candidate treatment strategies using the surrogate meta-learning model blended with heuristic scores.
- **Auth**: Bearer / `X-API-Key`
- **Response `200 OK`** (`MetaRankReportOut`):
```json
{
  "project_id": "project-uuid",
  "task_type": "classification",
  "meta_features": {"log_n_rows": 7.09, "missing_ratio": 0.04},
  "model_status": "cold_start_fallback",
  "historical_runs_count": 3,
  "ranked_candidates": [
    {
      "candidate_id": "cand_recommended",
      "name": "Recommended Strategy",
      "strategy_type": "recommended",
      "predicted_lift": 0.031,
      "predicted_score": 0.87,
      "meta_confidence": 0.45,
      "heuristic_score": 90.0,
      "blended_rank_score": 90.0,
      "rationale": "..."
    }
  ]
}
```
- **Errors**: `400` (no profiled dataset), `403`, `404`.

### `POST /api/meta-learning/train`
Train or refresh the surrogate meta-learning ranker from all stored `MetaRunRecord` entries.
- **Auth**: Role `admin` or `data_scientist`
- **Request Body**:
```json
{
  "force_retrain": false
}
```
- **Response `200 OK`** (`MetaTrainOut`):
```json
{
  "status": "trained",
  "total_samples": 42,
  "features_used": ["log_n_rows", "log_n_cols", "..."],
  "test_r2_score": 0.68,
  "message": "Meta-learning ranker trained successfully."
}
```
- **Errors**: `403`.

### `GET /api/meta-learning/status`
Inspect surrogate model training state and historical sample count.
- **Response `200 OK`**:
```json
{
  "is_trained": false,
  "total_historical_runs": 3,
  "features": [],
  "status": "cold_start_fallback"
}
```

---

## 15. Planned Contract Extensions (Roadmap V3 — Phase 9.3, 9.7 & Phase 10)

> Complete contracts for upcoming milestones so Backend and Frontend teams can develop and write contract tests in parallel.

---

### 15.1 `[PLANNED — Phase 9.3]` NLP Recommendation & Candidate Strategy

Extends existing recommendation and treatment-candidate endpoints when `task_type == "sentiment_analysis"` (or text columns exist):

- **`GET /api/datasets/{dataset_id}/recommendations`**:
  - Emits additional `RecommendationOut` items with categories:
    - `text_cleaning`: `"full_text_clean"` | `"basic_lowercase"` | `"leave_unchanged"`
    - `text_vectorization`: `"sublinear_tfidf"` | `"standard_tfidf"` | `"count_vectorizer"` | `"char_ngram_tfidf"`
    - `text_ngrams`: `"unigram_bigram"` | `"unigram_only"` | `"char_3_5"`
    - `text_stopwords`: `"negation_preserving_stopwords"` | `"keep_all_stopwords"`
- **`GET /api/projects/{project_id}/treatment-candidates`**:
  - Returns 3 NLP candidate variants (`TreatmentCandidateOut[]`):
    - `cand_nlp_recommended`: `TextCleanerTransformer(full)` + Sublinear `TfidfVectorizer(ngram_range=(1, 2), min_df=3)` + negation-preserving stopwords.
    - `cand_nlp_baseline`: Lowercasing + `CountVectorizer(ngram_range=(1, 1))`.
    - `cand_nlp_alternative`: Typo-tolerant Sublinear `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))`.
- **`POST /api/projects/{project_id}/treatment-candidates/evaluate`**:
  - Uses existing `TreatmentValidationReportOut` schema with `primary_metric: "f1_macro"`, `benchmark_model: "logistic_regression" | "complement_nb"`, and 3-Fold Stratified Paired CV.

---

### 15.2 `[PLANNED — Phase 9.7]` Text & Vocabulary Drift Monitoring

#### `GET /api/projects/{project_id}/drift/text`
Compute NLP-specific vocabulary, token length, and predicted sentiment drift from `prediction_logs`.
- **Auth**: Bearer / `X-API-Key`
- **Response `200 OK`**:
```json
{
  "project_id": "project-uuid",
  "status": "WARNING",
  "total_predictions_logged": 120,
  "min_required": 5,
  "text_column": "review_text",
  "vocab_source": "pipeline_vectorizer",
  "baseline_vocab_size": 4820,
  "oov_rate": 0.184,
  "oov_threshold": 0.15,
  "top_oov_tokens": [
    {"token": "refunded", "count": 19},
    {"token": "scammy", "count": 14}
  ],
  "token_length_drift": {
    "ks_statistic": 0.21,
    "p_value": 0.012,
    "baseline_mean_tokens": 24.5,
    "current_mean_tokens": 41.2,
    "drifted": true
  },
  "sentiment_distribution_psi": {
    "psi_score": 0.14,
    "baseline_proportions": {"positive": 0.62, "negative": 0.38},
    "current_proportions": {"positive": 0.48, "negative": 0.52},
    "drifted": false
  },
  "last_prediction_at": "2026-11-15T09:00:00Z"
}
```
  - `status`: `"INSUFFICIENT_DATA"` | `"HEALTHY"` | `"WARNING"` | `"DRIFT_DETECTED"`
- **Errors**: `400` (not an NLP/sentiment project or baseline dataset missing), `403`, `404`.

#### `POST /api/projects/{project_id}/drift/text/simulate`
Inject synthetic text inference logs for testing NLP drift dashboards.
- **Auth**: Bearer / `X-API-Key`
- **Request Body**:
```json
{
  "drift_type": "oov_shift",
  "samples": 30
}
```
  - `drift_type`: `"normal"` | `"oov_shift"` | `"length_shift"` | `"sentiment_shift"`
  - `samples`: integer `5..200` (default `30`)
- **Response `200 OK`**:
```json
{
  "status": "success",
  "simulated_samples": 30,
  "drift_type": "oov_shift",
  "message": "Simulated 30 text inference logs (OOV_SHIFT)."
}
```

---

### 15.3 `[PLANNED — Phase 10.1]` Multi-Modal Fusion (Tabular + Text)

Extends existing project, pipeline, and serving contracts:
- **`POST /api/projects`**: Accepts `task_type`: `"multimodal_classification"` | `"multimodal_regression"` (in addition to existing types).
- **`POST /api/projects/{project_id}/pipeline`**: `config_json` includes explicit modality branches:
```json
{
  "numeric_columns": ["price", "customer_tenure"],
  "categorical_columns": ["category"],
  "text_columns": ["review_text"],
  "dropped_columns": ["order_id"],
  "fusion_strategy": "column_transformer_sparse",
  "svd_components": null
}
```
- **`POST /api/projects/{project_id}/predict`**: Accepts mixed numeric, categorical, and raw text keys in the same `features` object without client-side preprocessing.

---

### 15.4 `[PLANNED — Phase 10.2]` Distributed Multi-Node Worker Cluster

#### `GET /api/jobs/workers`
List active distributed worker nodes and broker health.
- **Auth**: Role `admin` or `data_scientist`
- **Response `200 OK`**:
```json
{
  "broker_backend": "redis",
  "queue_depth": 4,
  "dead_letter_count": 0,
  "workers": [
    {
      "worker_id": "celery@worker-node-1",
      "status": "online",
      "active_jobs": 2,
      "concurrency": 4,
      "last_heartbeat_at": "2026-11-15T09:15:00Z"
    }
  ]
}
```

#### `POST /api/jobs/{job_id}/retry`
Re-enqueue a `failed` or `dead_letter` job.
- **Auth**: Role `admin` or `data_scientist`
- **Response `202 Accepted`**: `JobOut` (`status: "pending"`, `retry_count` reset or incremented).
- **Errors**: `400` (job is not in `failed`/`dead_letter` state), `403`, `404`.

---

### 15.5 `[PLANNED — Phase 10.3]` Enterprise Model Governance & Compliance

#### `GET /api/projects/{project_id}/audit-logs`
Query immutable governance audit trail for a project (who approved/overrode decisions, promoted or rolled back models, and when).
- **Auth**: Bearer / `X-API-Key` (tenant isolated)
- **Query Params**:
  - `action` (`string`, optional — e.g. `"decision.overridden"`, `"model.promoted"`, `"model.rolled_back"`)
  - `user_id` (`string`, optional)
  - `limit` (`int`, default `50`, max `200`)
  - `offset` (`int`, default `0`)
- **Response `200 OK`**:
```json
{
  "total": 18,
  "items": [
    {
      "id": "audit-uuid",
      "tenant_id": "tenant-uuid",
      "user_id": "user-uuid",
      "project_id": "project-uuid",
      "action": "decision.overridden",
      "resource_type": "workflow_decision",
      "resource_id": "decision-uuid",
      "before_state": {"selected_action": "mean_imputation"},
      "after_state": {"selected_action": "median_imputation"},
      "created_at": "2026-11-15T09:20:00Z"
    }
  ]
}
```

#### `POST /api/experiments/{experiment_id}/model-card`
Generate or refresh a compliance Model Card (data lineage, preprocessing audit summary, CV metrics, subgroup fairness slices, and limitations).
- **Auth**: Role `admin` or `data_scientist`
- **Request Body**:
```json
{
  "fairness_slice_columns": ["region", "age_group"],
  "limitations_md": "Trained on Q3 2026 retail reviews; not validated for non-Indonesian slang."
}
```
- **Response `201 Created`**:
```json
{
  "id": "card-uuid",
  "project_id": "project-uuid",
  "experiment_id": "exp-uuid",
  "lineage_json": {"dataset_hash": "a1b2c3d4e5f60708", "rows": 1200, "pipeline_hash": "9f8e7d6c5b4a3210"},
  "performance_json": {"f1_macro": 0.891, "roc_auc": 0.942},
  "fairness_slices_json": {},
  "limitations_md": "Trained on Q3 2026 retail reviews...",
  "generated_at": "2026-11-15T09:25:00Z"
}
```

#### `GET /api/experiments/{experiment_id}/model-card/export`
Download the generated Model Card in `html`, `pdf`, or `json` format.
- **Auth**: Bearer / `X-API-Key`
- **Query Params**: `format` (`"html"` | `"pdf"` | `"json"`, default `"html"`)
- **Response `200 OK`**: `text/html`, `application/pdf`, or `application/json` attachment.
- **Errors**: `404` (model card not generated yet).

#### `GET /api/projects/{project_id}/deployments`
List versioned model deployments (`ACTIVE`, `DEGRADED`, `ROLLED_BACK`, `RETIRED`) for a project.
- **Auth**: Bearer / `X-API-Key`
- **Response `200 OK`**:
```json
[
  {
    "id": "deploy-uuid-v2",
    "project_id": "project-uuid",
    "experiment_id": "exp-uuid-2",
    "version": 2,
    "status": "ACTIVE",
    "promoted_by": "user-uuid",
    "rollback_from_id": null,
    "drift_policy_json": {"auto_rollback": true, "max_drift_share": 0.5, "max_oov_rate": 0.3},
    "activated_at": "2026-11-15T09:30:00Z",
    "retired_at": null
  }
]
```

#### `POST /api/projects/{project_id}/deployments/policy`
Configure automated drift-triggered retirement and rollback policy for the active deployment.
- **Auth**: Role `admin` or `data_scientist`
- **Request Body**:
```json
{
  "auto_rollback": true,
  "max_drift_share": 0.50,
  "max_oov_rate": 0.30,
  "min_samples_before_trigger": 50
}
```
- **Response `200 OK`**: Updated deployment object.

#### `POST /api/projects/{project_id}/deployments/rollback`
Manually (or via automated drift monitor) roll back serving traffic to a previous healthy deployment version and record an `audit_logs` entry.
- **Auth**: Role `admin` or `data_scientist`
- **Request Body**:
```json
{
  "target_deployment_id": "deploy-uuid-v1",
  "reason": "Production OOV rate exceeded 35% threshold"
}
```
  - If `target_deployment_id` is omitted (`null`), automatically selects the most recent previously healthy version.
- **Response `200 OK`**:
```json
{
  "status": "rolled_back",
  "previous_deployment_id": "deploy-uuid-v2",
  "active_deployment_id": "deploy-uuid-v1",
  "active_experiment_id": "exp-uuid-1",
  "audit_log_id": "audit-uuid"
}
```
- **Errors**: `400` (no previous healthy deployment available), `403`, `404`.
