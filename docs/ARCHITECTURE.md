# System Architecture — ML-Autonomus (v1.2.0)

> **Technical architecture blueprint for the AutoML Human-in-the-Loop platform covering Tabular Machine Learning (Classification & Regression), Autonomous NLP Sentiment Analysis, Multi-Tenant Security, Distributed Asynchronous Jobs, Cloud Object Storage, and Meta-Learning.**

---

## 1. Architectural Principles

1. **Deterministic Statistical Core**: All data profiling, leakage detection, preprocessing recommendations, candidate evaluation, and drift detection are computed deterministically by statistical/ML engines (`packages/ml_engine`).
2. **Human-in-the-Loop Control**: The platform proposes evidence-backed treatments; users explicitly accept, reject, or override decisions (`WorkflowDecision`) before pipeline generation and training.
3. **Zero Data Leakage**: Every stateful transformation (imputation, scaling, encoding, `Winsorizer`, `FrequencyEncoder`, `AutoFeatureEngineer`, `TextCleanerTransformer`, `TfidfVectorizer`) is encapsulated inside scikit-learn `ColumnTransformer` + `Pipeline` and fitted strictly inside Cross-Validation training folds.
4. **AI as Explanation Layer Only**: The AI assistant (`assistant/explainer.py`, `assistant/text_explainer.py`) translates deterministic evidence, metrics, and model coefficients into human-readable narratives and word attributions—never mutating data or making autonomous statistical decisions.
5. **Multi-Tenant Isolation & Storage Portability**: Projects, users, API keys, and async jobs are scoped to `Tenant` workspaces, while dataset/artifact persistence is abstracted behind a pluggable `StorageAdapter` (Local filesystem or S3/MinIO via SigV4).

---

## 2. High-Level System Architecture

```mermaid
flowchart TD
    subgraph Client["Frontend (apps/web — React 18 + TypeScript + Vite)"]
        UI["Pages: Dashboard, Upload, EDA, Treatment, Pipeline, Experiments, Result, Drift, Login"]
        AuthCtx["AuthContext & ProtectedRoute (JWT / X-API-Key)"]
        ApiClient["Axios API Client + ErrorBoundary"]
    end

    subgraph API["Backend API & Orchestration (apps/api — FastAPI)"]
        Sec["Security & RBAC Guard (JWT / X-API-Key / Tenant Isolation)"]
        Routers["12 REST Routers (/api/*)"]
        BgTasks["FastAPI BackgroundTasks (Experiment Run & Prediction Logging)"]
        Worker["JobWorker Daemon (DB Queue Polling)"]
    end

    subgraph Engine["Pure Python ML Engine (packages/ml_engine)"]
        Prof["Profiling & EDA (Tabular + Text Profiler, Leakage Detector)"]
        Rec["Recommendation, Candidate Evaluator & Meta-Learning Ranker"]
        Pipe["Pipeline Builder (ColumnTransformer + Custom & NLP Transformers)"]
        Exp["Experiment Runner, Model Registry & Hyperparameter Tuner"]
        Serve["Serving & Inference (Uncertainty Quantification + Word Attribution)"]
        Drift["Drift Detector (KS-Test, Wasserstein, PSI)"]
        Assist["AI Explainer & Export (Python Script + HTML Report)"]
        Jobs["Async Job Queue & Task Registry"]
        Store["Storage Adapter (Local / S3-MinIO SigV4)"]
    end

    subgraph Infra["Persistence & External Services"]
        DB[("SQLite (Dev) / PostgreSQL (Prod)")]
        ObjStore[("Local Filesystem / AWS S3 / MinIO")]
        MLflow[("MLflow Tracking & Model Registry (Optional)")]
    end

    UI --> AuthCtx --> ApiClient
    ApiClient -->|"REST JSON / Multipart"| Sec --> Routers
    Routers --> Prof & Rec & Pipe & Exp & Serve & Drift & Assist
    Routers --> BgTasks & Jobs
    BgTasks --> Exp & DB
    Worker --> Jobs --> Exp & Rec
    Routers & Worker --> DB
    Prof & Exp & Serve & Store --> ObjStore
    Exp -.->|"Optional Logging"| MLflow
```

---

## 3. Core Components

### 3.1 Frontend (`apps/web`)
- **Stack**: React 18, TypeScript, Vite, Tailwind CSS v4, Recharts, `lucide-react`.
- **Design System**: Soft Light Clay Neumorphism with viewport-centered React Portal modals (`createPortal`) and responsive mobile/tablet navigation.
- **Auth & Routing**: `AuthContext.tsx` manages JWT tokens and user session state; `ProtectedRoute.tsx` guards workspace routes; `client.ts` injects `Authorization: Bearer <token>` and unwraps FastAPI/Pydantic error responses.
- **Pages**:
  - `LoginPage` — User authentication.
  - `DashboardPage` & `ProjectPage` — Workspace overview and project lifecycle management.
  - `UploadPage` — CSV ingestion with target column & task type selection (`classification`, `regression`, `sentiment_analysis`).
  - `EDAPage` — Tabular distributions, correlation matrix, continuous target histogram, and NLP Text EDA tab (lexical stats, token length histogram, top unigrams/bigrams).
  - `TreatmentPage` — Evidence-backed recommendation cards, leakage danger badges, AI explanation modal, scaling before/after preview, 3-candidate empirical comparison, and Meta-Learning ranking.
  - `PipelinePage` — Visual pipeline step preview, dry-run validation, and SHA256 pipeline hash.
  - `ExperimentsPage` — Multi-model tournament runner, hyperparameter tuning modal, metric comparison table, and AI benchmark summary.
  - `ResultPage` — Candidate selection, artifact export (`.pkl`, `.py`, `.html`), live single/batch CSV inference playground, regression uncertainty cards, and NLP word attribution highlight badges.
  - `DriftMonitoringPage` — Real-time KS-Test/PSI drift health banner, feature drift table, baseline vs production overlay charts, and traffic simulator.

### 3.2 Backend API & Orchestration (`apps/api`)
- **Framework**: FastAPI with Pydantic v2 validation and SQLAlchemy ORM.
- **Lifespan Management (`main.py`)**:
  - Initializes schema via `Base.metadata.create_all()` plus lightweight SQLite column auto-migration (`tenant_id`, `owner_id`).
  - Seeds default workspace (`Default Organization` / `admin@automl.local`) for zero-friction startup.
  - Starts background `JobWorker` daemon thread if `WORKER_CONCURRENCY > 0` and gracefully stops it on shutdown.
- **Global Error Handling**: Unhandled exceptions are captured by `@app.exception_handler(Exception)` returning JSON `{"detail": "..."}` with HTTP `500`.
- **12 Mounted Routers** (all prefixed with `/api`):
  - `auth`, `projects`, `datasets`, `recommendations`, `pipelines`, `experiments`, `serving`, `monitoring`, `assistant`, `jobs`, `storage`, `meta_learning`.

### 3.3 Security, Multi-Tenancy & RBAC (`apps/api/security.py`)
- **Password Hashing**: PBKDF2-HMAC-SHA256 (100,000 iterations, 16-byte random salt, constant-time comparison).
- **Dual Authentication**:
  1. **JWT Bearer Token** (`Authorization: Bearer <jwt>`), signed with `HS256` (`PyJWT`).
  2. **Programmatic API Keys** (`X-API-Key: aml_<token>`), stored as SHA-256 hash with prefix and optional expiration.
  - *Development Fallback*: When no credentials are supplied, `get_current_user` falls back to the seeded default admin user to preserve backward compatibility for local/unauthenticated flows.
- **RBAC Roles**: `admin` (superadmin bypass across tenants), `data_scientist`, `viewer`. Enforced via `require_role([...])`.
- **Tenant Isolation**: `verify_project_access()` validates that a project's `tenant_id` matches the authenticated user's `tenant_id` (returning `403 Forbidden` on cross-tenant access).

### 3.4 Profiling, EDA & Leakage Detection (`packages/ml_engine/profiling`, `eda`, `detection`)
- **Tabular Profiler (`profiler.py`)**: Detects numeric, categorical, boolean, datetime, identifier, constant/near-constant, and free-text (`dtype="text"`) columns; computes missing rate, cardinality, skewness, kurtosis, IQR outliers, and duplicates.
- **Lexical Text Profiler (`text_profiler.py`)**: Activated when text columns exist or `task_type` is `sentiment_analysis`; computes Type-Token Ratio (TTR), vocabulary size, character/token length distributions, stopword ratio, uppercase/punctuation/emoji noise, and top unigrams/bigrams.
- **Leakage Detector (`leakage_detector.py`)**:
  - *Identifiers*: Unique ratio $\ge 95\%$ on integer/string columns (excludes continuous floats).
  - *Numeric Target Proxies*: $\max(|\text{Pearson}|, |\text{Spearman}|) \ge 0.95$ (regression) or Point-Biserial $\ge 0.95$ (binary classification).
  - *Categorical Target Proxies*: Cramér's $V \ge 0.90$.
  - *Severity*: `critical`, `high`, `medium`.

### 3.5 Recommendation, Candidate Validation & Meta-Learning (`packages/ml_engine/recommendations`)
- **Task-Aware Rule Engine (`engine.py`)**: Generates evidence-grounded recommendations across missing values, outliers, encoding, scaling, class imbalance (classification only), target skewness/outliers (regression only), and data leakage.
- **Candidate Strategy Evaluator (`candidate_evaluator.py`)**: Generates holistic treatment variants (`Recommended`, `Baseline`, `Alternative`) and runs fast 3-Fold Paired Cross-Validation with Student's $t$ confidence intervals to compute empirical lift and status (`SUPERIOR`, `INCONCLUSIVE`, `SUBOPTIMAL`, `INVALID_EVALUATION`).
- **Meta-Learning Ranker (`meta_ranker.py`)**:
  - `MetaFeatureExtractor` extracts 13 dataset meta-features (log rows/cols, missingness, skewness, outlier/imbalance ratios, etc.).
  - Trains a surrogate regressor (`RandomForestRegressor` / `Ridge`) on historical `MetaRunRecord` rows to predict expected lift $\hat{\Delta}$ and blend it with heuristic scores (with automatic `cold_start_fallback` when sample size is small).

### 3.6 Preprocessing & Pipeline Builder (`packages/ml_engine/preprocessing`)
- Compiles accepted/overridden `WorkflowDecision` rows into an immutable scikit-learn `Pipeline` with a deterministic 16-char SHA-256 `pipeline_hash`.
- **Custom Tabular Transformers**: `Winsorizer` (IQR capping), `FrequencyEncoder`, `AutoFeatureEngineer` (log1p skew transform + numeric feature interactions).
- **Custom NLP Transformers (`text_transformers.py`)**: `TextCleanerTransformer` (lowercasing, URL/HTML stripping, punctuation/whitespace normalization), negation-preserving stopword tokenizer (`not`, `never`, `tidak`, `bukan`), and leakage-safe `TfidfVectorizer` / `CountVectorizer` (unigram, bigram `(1, 2)`, char n-grams `(3, 5)`).

### 3.7 Experiment, Tuning & Tracking Engine (`experiments`, `evaluation`, `models`, `tracking`)
- **Model Registry (`models/registry.py`)**:
  - *Classification*: LogisticRegression, RandomForest, GradientBoosting, ExtraTrees, KNN, XGBoost, LightGBM.
  - *Regression*: LinearRegression, Ridge, Lasso, RandomForestRegressor, GradientBoostingRegressor, XGBoostRegressor, LightGBMRegressor.
  - *Sentiment Analysis / NLP*: `MultinomialNB`, `ComplementNB`, `LogisticRegression`, `LinearSVC`, `SGDClassifier`.
- **Evaluation (`evaluation/evaluator.py`)**: Stratified K-Fold (Classification & NLP: F1, Accuracy, Precision, Recall, ROC-AUC, PR-AUC, Confusion Matrix) and K-Fold (Regression: $R^2$, MAE, MSE, RMSE, Residual data).
- **Hyperparameter Tuning (`experiments/tuner.py`)**: `RandomizedSearchCV` over pipeline-wrapped estimators; logs tuned models to MLflow with `_tune` suffix.

### 3.8 Serving, Inference & Explainability (`serving`, `assistant`)
- **Live & Batch Inference (`serving/inference.py`)**:
  - Accepts raw JSON (`features` single row or `instances` batch) or CSV upload without manual preprocessing.
  - Automatically tolerates dropped/unselected columns by filling `NaN` prior to pipeline execution.
  - *Classification / NLP*: Returns `prediction`, `confidence`, `probabilities`, and (for NLP) token-level word highlights.
  - *Regression*: Returns `prediction`, `confidence` ($R^2$), `margin_of_error` ($\pm\text{MAE}$), `interval_lower`, and `interval_upper`.
- **Explainability (`assistant/explainer.py`, `assistant/text_explainer.py`)**:
  - Global & local word attribution extraction from linear coefficients / Naive Bayes log-probabilities (top-15 positive & negative tokens).
  - Rule-based recommendation explanations, experiment benchmark summaries, and contextual next-step guidance.

### 3.9 Drift Monitoring Engine (`packages/ml_engine/monitoring`)
- Every call to `/predict` and `/predict/batch-csv` asynchronously persists input features and predictions into `prediction_logs` via FastAPI `BackgroundTasks` (zero latency overhead; batch capped at 500 sampled rows).
- Compares training baseline CSV against recent `PredictionLog` records (minimum 5 logs, up to 1,000 latest):
  - **Numeric features**: Two-sample Kolmogorov-Smirnov (KS) test + Wasserstein distance.
  - **Categorical features**: Population Stability Index (PSI).
- Aggregates health into `INSUFFICIENT_DATA`, `HEALTHY`, `WARNING`, or `DRIFT_DETECTED`.

### 3.10 Distributed Asynchronous Job Queue (`packages/ml_engine/jobs`)
- Database-backed task queue (`jobs` table) supporting priority ordering, progress percentage (`0.0–100.0`), retries (`retry_count` / `max_retries`), and cooperative cancellation (`pending` → `running` → `completed` / `failed` / `cancelled`).
- Flexible `@register_task` decorator registry (`task_registry.py`, `handlers.py`).
- `JobWorker` runs either embedded inside FastAPI lifespan or as a standalone worker process.

### 3.11 Cloud Object Storage Adapter (`packages/ml_engine/storage`)
- Unified `StorageAdapter` interface (`factory.py`):
  - `LocalStorageAdapter`: Local filesystem (`./storage/datasets/`, `./storage/artifacts/`).
  - `S3StorageAdapter`: Compatible with AWS S3, MinIO, Ceph, and Cloudflare R2 using pure-Python AWS Signature V4 (`hmac` + `hashlib`, zero mandatory `boto3` dependency) and presigned download URL generation.

### 3.12 Export Manager (`packages/ml_engine/export`)
- `code_generator.py`: Generates standalone reproducible Python training scripts (`.py`) for tabular and NLP pipelines.
- `report_generator.py`: Generates self-contained HTML executive reports summarizing dataset profile, human decisions, experiment leaderboard, and confusion matrix.

---

## 4. Database Schema & Entity-Relationship Diagram (ERD)

All entities are defined in `apps/api/db_models/orm.py` (SQLite for local dev, PostgreSQL for production).

```mermaid
erDiagram
    TENANTS ||--o{ USERS : "has members"
    TENANTS ||--o{ API_KEYS : "scopes"
    TENANTS ||--o{ PROJECTS : "owns"
    TENANTS ||--o{ JOBS : "scopes"
    USERS ||--o{ API_KEYS : "creates"
    USERS ||--o{ PROJECTS : "owns"

    PROJECTS ||--o{ DATASETS : "contains"
    PROJECTS ||--o{ WORKFLOW_DECISIONS : "records"
    PROJECTS ||--o| PIPELINE_CONFIGS : "has active"
    PROJECTS ||--o{ EXPERIMENTS : "runs"
    PROJECTS ||--o{ PREDICTION_LOGS : "logs"
    PROJECTS ||--o{ JOBS : "queues"
    PROJECTS ||--o{ META_RUN_RECORDS : "feeds"

    DATASETS ||--o{ EXPERIMENTS : "trains on"
    DATASETS ||--o{ META_RUN_RECORDS : "profiled in"

    EXPERIMENTS ||--o{ METRICS : "produces"
    EXPERIMENTS ||--o{ ARTIFACTS : "persists"

    TENANTS {
        string id PK
        string name
        string slug UK
        boolean is_active
        datetime created_at
    }
    USERS {
        string id PK
        string tenant_id FK
        string email UK
        string username UK
        string hashed_password
        string role
        boolean is_active
    }
    API_KEYS {
        string id PK
        string tenant_id FK
        string user_id FK
        string name
        string prefix
        string key_hash
        boolean is_active
        datetime expires_at
    }
    PROJECTS {
        string id PK
        string tenant_id FK
        string owner_id FK
        string name
        string task_type
        string target_column
        string status
    }
    DATASETS {
        string id PK
        string project_id FK
        string filename
        string storage_uri
        string content_hash
        int rows
        int columns
        json schema_json
        json profile_json
        json eda_json
    }
    WORKFLOW_DECISIONS {
        string id PK
        string project_id FK
        string recommendation_id
        string category
        string column_name
        string selected_action
        string previous_action
        string status
        text rationale
    }
    PIPELINE_CONFIGS {
        string id PK
        string project_id FK
        json config_json
        string pipeline_hash
    }
    EXPERIMENTS {
        string id PK
        string project_id FK
        string dataset_id FK
        json config_json
        string pipeline_hash
        string model_name
        int random_seed
        string status
        float training_time_seconds
    }
    METRICS {
        string id PK
        string experiment_id FK
        string name
        float value
        string split
        int fold
    }
    ARTIFACTS {
        string id PK
        string experiment_id FK
        string type
        string storage_uri
        string checksum
    }
    PREDICTION_LOGS {
        string id PK
        string project_id FK
        string experiment_id
        json features_json
        json prediction_result
        datetime created_at
    }
    JOBS {
        string id PK
        string project_id FK
        string tenant_id FK
        string task_name
        string status
        int priority
        float progress
        json payload_json
        json result_json
        int retry_count
    }
    META_RUN_RECORDS {
        string id PK
        string project_id FK
        string dataset_id FK
        string task_type
        json meta_features_json
        string strategy_name
        string primary_metric
        float lift
        string validation_status
    }
```

### Key Schema Conventions
- **Candidate Selection**: Stored lightweight in `projects.status` as `candidate:{experiment_id}`.
- **Immutability**: Raw uploaded CSVs are never overwritten in place; `PipelineConfig` is upserted per project, while each `Experiment` snapshots its own `config_json` and `pipeline_hash` at training time.

---

## 5. Data & Execution Flows

### 5.1 End-to-End Modeling Flow (Tabular & NLP)
```text
1. Authenticate (JWT / X-API-Key) ──▶ Create Project (task_type: classification | regression | sentiment_analysis)
2. Upload CSV ──▶ Pre-flight validation (min 5 rows, delimiter detection, non-empty target)
   ──▶ Persist raw CSV ──▶ Tabular Profile (+ Text Profile if text/NLP) + EDA JSON
3. Generate Recommendations ──▶ Leakage Detection + Rule Engine + 3 Candidate Strategies
   ──▶ Optional: 3-Fold Paired CV Lift Benchmark & Meta-Learning Ranking
4. Human Review ──▶ Accept / Reject / Override individual decisions OR One-Click Apply Candidate
5. Compile & Validate Pipeline ──▶ Build leakage-safe ColumnTransformer + Pipeline ──▶ SHA256 hash
6. Run Experiments (Async BackgroundTask / JobWorker) ──▶ CV Training ──▶ Persist Metrics, pipeline.pkl, MLflow
7. Optional: Hyperparameter Tuning (RandomizedSearchCV) ──▶ Register Tuned Model
8. Select Candidate ──▶ Serve Live / Batch Predictions (+ Word Attribution / Regression Intervals)
   ──▶ Async PredictionLog ──▶ Drift Monitoring (KS-Test / PSI)
```

### 5.2 Asynchronous Job Lifecycle
```text
Client POST /api/jobs/enqueue ──▶ 202 Accepted (status: pending)
   ──▶ JobWorker polls DB by priority & created_at
   ──▶ status: running (updates progress 0..100%)
   ──▶ status: completed (result_json) | failed (retry up to max_retries) | cancelled
```

---

## 6. Repository Structure

```text
ml-autonomus/
├── .github/workflows/ci.yml        # CI: Backend pytest/flake8, Frontend Vite build, Docker validation
├── apps/
│   ├── api/                        # FastAPI backend
│   │   ├── main.py                 # App entrypoint, CORS, lifespan (seed + JobWorker), exception handler
│   │   ├── config.py               # Pydantic BaseSettings (.env configuration)
│   │   ├── database.py             # SQLAlchemy engine & SessionLocal
│   │   ├── security.py             # PBKDF2, JWT, API Keys, RBAC, Tenant isolation
│   │   ├── db_models/orm.py        # 13 SQLAlchemy ORM entities
│   │   ├── schemas/schemas.py      # Pydantic v2 request/response schemas
│   │   └── routers/                # auth, projects, datasets, recommendations, pipelines,
│   │                               # experiments, serving, monitoring, assistant, jobs, storage, meta_learning
│   └── web/                        # React 18 + TypeScript + Vite + Tailwind CSS v4
│       └── src/
│           ├── api/client.ts       # Axios HTTP client & error interceptor
│           ├── context/AuthContext.tsx
│           ├── components/         # Sidebar, ProtectedRoute, ErrorBoundary, AIAssistantWidget, Modals
│           ├── pages/              # Login, Dashboard, Project, Upload, EDA, Treatment,
│           │                       # Pipeline, Experiments, Result, DriftMonitoring
│           └── types/index.ts      # Shared TypeScript interfaces
├── packages/
│   └── ml_engine/                  # Pure Python ML package
│       ├── profiling/              # profiler.py, text_profiler.py
│       ├── eda/                    # charts.py (distributions, correlations, scaling_preview)
│       ├── detection/              # missing, outlier, imbalance, leakage_detector.py
│       ├── recommendations/        # engine.py, candidate_evaluator.py, meta_ranker.py
│       ├── preprocessing/          # pipeline_builder.py, feature_engineering.py, text_transformers.py
│       ├── models/                 # registry.py (sklearn, xgboost, lightgbm, NLP estimators)
│       ├── evaluation/             # evaluator.py (StratifiedKFold & KFold CV)
│       ├── experiments/            # runner.py, tuner.py
│       ├── serving/                # inference.py (live, batch, uncertainty, NLP highlights)
│       ├── monitoring/             # drift_detector.py (KS-Test, Wasserstein, PSI)
│       ├── assistant/              # explainer.py, text_explainer.py (word attribution)
│       ├── jobs/                   # queue.py, worker.py, task_registry.py, handlers.py
│       ├── storage/                # factory.py, local & S3/MinIO SigV4 adapters
│       ├── tracking/               # mlflow_tracker.py
│       └── export/                 # code_generator.py, report_generator.py
├── tests/                          # Pytest suite (168 tests: unit, robustness, security, API contracts)
├── docs/                           # PRD, ARCHITECTURE, API_CONTRACT, DATA_MODEL, ROADMAP_V3, GIT_RULES
├── docker-compose.yml
└── pyproject.toml
```

---

## 7. Configuration & Security Controls

### Environment Variables (`apps/api/config.py`)
| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_URL` | `postgresql+psycopg2://...` | SQLAlchemy DB connection string (SQLite or PostgreSQL) |
| `JWT_SECRET_KEY` | *(override in prod)* | Secret key for HS256 JWT signing |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | `1440` | JWT token TTL (minutes) |
| `STORAGE_BACKEND` | `local` | `local` or `s3` (S3 / MinIO / R2) |
| `STORAGE_PATH` | `./storage` | Local directory for datasets & artifacts |
| `S3_ENDPOINT_URL`, `S3_BUCKET`, `S3_REGION`, `S3_ACCESS_KEY`, `S3_SECRET_KEY`, `S3_PREFIX` | *(empty)* | Cloud object storage credentials & bucket config |
| `WORKER_CONCURRENCY` | `2` | Number of background job workers (`0` disables embedded worker) |
| `WORKER_POLL_INTERVAL_SECONDS` | `1.0` | DB queue polling interval |
| `MLFLOW_TRACKING_URI` | *(empty)* | Optional MLflow tracking server URI |
| `CORS_ORIGINS` | `http://localhost:5173,http://localhost:3000` | Comma-separated allowed frontend origins |

### Security Principles
- Never execute arbitrary uploaded code; parse CSVs defensively with encoding fallback (UTF-8 / Latin-1) and delimiter detection.
- Enforce tenant isolation (`verify_project_access`) and RBAC (`require_role`) on multi-tenant endpoints.
- Store API keys strictly as SHA-256 hashes (plaintext `raw_key` returned only once at creation).
- Never commit `.env`, `*.db`, `storage/`, or `mlruns/` artifacts.

---

## 8. Detailed Architectural Blueprints for Upcoming Phases (9.3, 9.7 & 10)

### 8.1 Phase 9.3 — NLP Preprocessing Recommendation & Candidate Strategy

#### Evidence-Based Decision Rules (`recommendations/engine.py`)
When `profile_json["text_profile"]` is present or `task_type == "sentiment_analysis"`, the deterministic rule engine evaluates lexical diagnostics from `text_profiler.py` and emits `WorkflowDecision` recommendations across 4 NLP categories:

| Category | Profile Signal & Threshold | Recommended Action | Alternatives |
|---|---|---|---|
| `text_cleaning` | `uppercase_ratio > 0.15` or `punctuation_ratio > 0.10` or URLs/HTML detected | `full_text_clean` (lowercase + strip URL/HTML/special chars) | `basic_lowercase`, `leave_unchanged` |
| `text_vectorization` | `vocab_size > 1000` and `avg_token_count >= 15` | `sublinear_tfidf` (`TfidfVectorizer(sublinear_tf=True, min_df=3)`) | `standard_tfidf`, `count_vectorizer` |
| `text_vectorization` | `avg_token_count < 15` and `lexical_richness > 0.65` (short / slang-heavy) | `char_ngram_tfidf` (`TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))`) | `sublinear_tfidf`, `count_vectorizer` |
| `text_ngrams` | `vocab_size >= 500` and `avg_token_count >= 10` | `unigram_bigram` (`ngram_range=(1, 2)`) | `unigram_only`, `char_3_5` |
| `text_stopwords` | `stopword_ratio > 0.30` | `negation_preserving_stopwords` (`get_sentiment_stopwords()`) | `keep_all_stopwords` |

#### Holistic NLP Candidate Generator & Paired CV Screening (`recommendations/candidate_evaluator.py`)
- **`cand_nlp_recommended`**: `TextCleanerTransformer(full)` + `TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=3)` + negation-preserving stopwords.
- **`cand_nlp_baseline`**: `TextCleanerTransformer(lowercase=True, strip_urls=False)` + `CountVectorizer(ngram_range=(1, 1))`.
- **`cand_nlp_alternative`**: `TextCleanerTransformer(full)` + typo-resilient `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)`.
- **Screening Protocol**: 3-Fold `StratifiedKFold` Paired CV using fast sparse linear benchmark (`LogisticRegression(max_iter=500)` or `ComplementNB` when class imbalance > 3:1), primary metric `f1_macro`, Student's $t$ confidence interval ($\alpha = 0.10$), emitting standard `TreatmentValidationReportOut`.

---

### 8.2 Phase 9.7 — Text & Vocabulary Drift Monitoring

```mermaid
flowchart LR
    Prod["POST /predict (Raw Text)"] -->|"Async BackgroundTask"| Log[("prediction_logs")]
    Pipe["Candidate pipeline.pkl (Fitted Vectorizer Vocab)"] --> DriftEng["TextDriftDetector (monitoring/text_drift.py)"]
    Base["Baseline Dataset CSV + text_profile"] --> DriftEng
    Log --> DriftEng
    DriftEng --> Metrics["1. OOV Rate + Top Unseen Tokens\n2. Token Length KS-Test\n3. Predicted Sentiment PSI"]
    Metrics --> Status["HEALTHY | WARNING | DRIFT_DETECTED"]
```

- **Baseline Vocabulary Resolution**:
  1. Primary: Load fitted `TfidfVectorizer` / `CountVectorizer` from candidate `pipeline.pkl` and read `vectorizer.vocabulary_` (exact training vocabulary).
  2. Fallback: Use unigram token set extracted from baseline dataset CSV via `TOKEN_PATTERN`.
- **Three Statistical Drift Signals** (`packages/ml_engine/monitoring/text_drift.py`):
  1. **Out-Of-Vocabulary (OOV) Rate**: Fraction of production tokens absent from baseline vocabulary. Thresholds: `WARNING >= 0.15`, `DRIFT_DETECTED >= 0.30`. Surfaces top-20 unseen tokens.
  2. **Document Token Length Drift**: Two-sample KS-Test (`scipy.stats.ks_2samp`) comparing baseline vs production token counts per document (`p_value < 0.05` triggers drift).
  3. **Sentiment Class Shift**: Population Stability Index (PSI) comparing baseline target class proportions vs production predicted class proportions (`PSI >= 0.10` warning, `PSI >= 0.25` drift).
- **Text Traffic Simulator**: Supports `normal`, `oov_shift` (injects unseen domain slang/tokens), `length_shift` (truncates/expands sentences), and `sentiment_shift` (skews class balance) for deterministic UI & QA verification.

---

### 8.3 Phase 10 — Enterprise Scale & Governance

#### 10.1 Multi-Modal Fusion (Tabular + Text)
- **Unified `ColumnTransformer` (`preprocessing/pipeline_builder.py`)**:
  - Combines up to 3 parallel branches in a single leakage-safe `ColumnTransformer`:
    - `num`: Imputer → Winsorizer (optional) → Scaler → `AutoFeatureEngineer` (optional).
    - `cat`: Imputer → OneHot / Ordinal / Frequency Encoder.
    - `text_{col}`: `TextCleanerTransformer` → `TfidfVectorizer` / `CountVectorizer` (one transformer per active text column).
  - **Sparse-Dense Compatibility**: Uses `sparse_threshold=0.3` for linear/sparse-native estimators (`LogisticRegression`, `LinearSVC`, `SGDClassifier`, `LightGBM`, `XGBoost`) and adds `TruncatedSVD(n_components=min(50, n_features-1))` automatically for dense-only tree/distance estimators (`RandomForest`, `GradientBoosting`, `KNN`).
  - **Task Type**: `task_type="multimodal_classification"` or `"multimodal_regression"` (or auto-activated when both tabular and `dtype="text"` columns are active).

#### 10.2 Distributed Multi-Node Worker Cluster
- **Broker Abstraction (`packages/ml_engine/jobs/broker.py`)**:
  - Introduces `JobBroker` interface with two interchangeable implementations selected via `JOB_BROKER_BACKEND` env var:
    - `database` *(default)*: Existing SQLAlchemy `JobWorker` polling `jobs` table (zero external infra for local/dev).
    - `redis` / `rabbitmq`: Dispatches task envelopes to Redis/RabbitMQ consumed by horizontally scalable Celery worker containers (`celery -A jobs.celery_app worker`).
  - **Observability**: Workers report periodic heartbeats (`worker_id`, `queue`, `active_jobs`, `last_seen_at`) and route repeatedly failing jobs (`retry_count >= max_retries`) to a dead-letter state (`dead_letter`).

#### 10.3 Enterprise Model Governance & Compliance
Introduces 3 new relational entities to enforce auditability, regulatory model documentation, and automated drift-triggered rollback:

```mermaid
erDiagram
    TENANTS ||--o{ AUDIT_LOGS : "records"
    USERS ||--o{ AUDIT_LOGS : "performs"
    PROJECTS ||--o{ AUDIT_LOGS : "scoped to"
    PROJECTS ||--o{ MODEL_DEPLOYMENTS : "serves"
    EXPERIMENTS ||--o{ MODEL_DEPLOYMENTS : "deployed as"
    EXPERIMENTS ||--o| MODEL_CARDS : "documented by"

    AUDIT_LOGS {
        string id PK
        string tenant_id FK
        string user_id FK
        string project_id FK
        string action
        string resource_type
        string resource_id
        json before_state
        json after_state
        string ip_address
        datetime created_at
    }
    MODEL_DEPLOYMENTS {
        string id PK
        string project_id FK
        string experiment_id FK
        int version
        string status
        string promoted_by FK
        string rollback_from_id
        json drift_policy_json
        datetime activated_at
        datetime retired_at
    }
    MODEL_CARDS {
        string id PK
        string project_id FK
        string experiment_id FK
        json lineage_json
        json performance_json
        json fairness_slices_json
        text limitations_md
        string html_storage_uri
        datetime generated_at
    }
```

- **Immutable Audit Trail (`audit_logs`)**: Automatically logs `decision.accepted`, `decision.overridden`, `pipeline.compiled`, `model.promoted`, `model.rolled_back`, `api_key.created`, and `tenant.created` with actor, timestamp, and before/after JSON diff.
- **Model Card Generator (`export/model_card_generator.py`)**: Compiles dataset lineage (`content_hash`, row/col counts), preprocessing decisions, CV metrics, subgroup slice performance, and limitation disclosures into downloadable JSON, HTML, or PDF artifacts.
- **Drift-Triggered Rollback Policy (`model_deployments`)**:
  - Each project maintains versioned deployments (`ACTIVE` → `DEGRADED` → `ROLLED_BACK` / `RETIRED`).
  - When `drift_policy_json.auto_rollback == true` and drift status stays `DRIFT_DETECTED` beyond `max_drift_share` (e.g. `>= 0.50`) or `oov_rate >= 0.30`, the system automatically activates the last known `HEALTHY` deployment version and writes an `audit_logs` entry.
