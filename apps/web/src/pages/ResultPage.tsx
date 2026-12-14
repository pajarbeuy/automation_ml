import { useEffect, useState } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import {
  Trophy, Download, RefreshCw, AlertCircle, CheckCircle2,
  Clock, BarChart2, ArrowLeft, Cpu, Box, FileText, Code, Activity,
  Play, Upload, Copy, Check, Sparkles, Terminal, Send, MessageSquare,
} from 'lucide-react';
import {
  ScatterChart, Scatter, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid, ReferenceLine,
} from 'recharts';
import {
  getProject, getExperiment, getConfusionMatrix, getResiduals,
  downloadArtifact, downloadPythonCode, downloadProjectReport,
  getCandidateSchema, predictSingle, predictBatchCsv, getWordAttribution, getErrorMessage,
} from '../api/client';
import type { Project, Experiment, CandidateSchemaResponse, PredictionResult, WordAttributionResponse } from '../types';

// ─── Helpers ──────────────────────────────────────────────────────────────────

function getCandidateId(project: Project): string | null {
  if (project.status && project.status.startsWith('candidate:')) {
    return project.status.replace('candidate:', '');
  }
  return null;
}

function getMetric(exp: Experiment, name: string): number | null {
  const m = exp.metrics.find(m => m.name === `${name}_mean` && m.split === 'cv');
  return m ? m.value : null;
}

function fmt(v: number | null, pct = true): string {
  if (v === null) return '—';
  return pct ? `${(v * 100).toFixed(2)}%` : v.toFixed(4);
}

function fmtTime(seconds: number | null): string {
  if (seconds === null) return '—';
  if (seconds < 60) return `${seconds.toFixed(1)}s`;
  return `${Math.floor(seconds / 60)}m ${(seconds % 60).toFixed(0)}s`;
}

function triggerBlobDownload(blob: Blob, filename: string) {
  const url = window.URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => window.URL.revokeObjectURL(url), 1000);
}

// ─── Confusion Matrix Heatmap ──────────────────────────────────────────────────

function ConfusionMatrix({ matrix }: { matrix: number[][] }) {
  if (!matrix || matrix.length === 0) {
    return (
      <div className="empty-state" style={{ padding: '2rem' }}>
        <AlertCircle size={24} style={{ marginBottom: '0.5rem', opacity: 0.5 }} />
        <p>Confusion matrix not available</p>
      </div>
    );
  }

  const maxVal = Math.max(...matrix.flat());
  const labels = matrix.map((_, i) => `Class ${i}`);

  return (
    <div style={{ overflowX: 'auto' }}>
      <div style={{
        display: 'grid',
        gridTemplateColumns: `80px repeat(${matrix[0].length}, 1fr)`,
        gap: '2px',
        maxWidth: '480px',
      }}>
        <div style={{ gridColumn: 1, gridRow: 1 }} />
        {labels.map((l, j) => (
          <div key={j} style={{
            textAlign: 'center',
            fontSize: '0.72rem',
            color: 'var(--text-muted)',
            padding: '4px 2px',
            fontWeight: 600,
          }}>
            {j === 0 ? <span style={{ fontSize: '0.65rem', opacity: 0.7 }}>Pred→</span> : null}
            {l}
          </div>
        ))}

        {matrix.map((row, i) => (
          <div key={`row-${i}`} style={{ display: 'contents' }}>
            <div style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'flex-end',
              fontSize: '0.72rem',
              color: 'var(--text-muted)',
              paddingRight: '8px',
              fontWeight: 600,
            }}>
              {i === 0 && <span style={{ fontSize: '0.65rem', opacity: 0.7, marginRight: 4 }}>↓Act.</span>}
              {labels[i]}
            </div>
            {row.map((val, j) => {
              const intensity = maxVal > 0 ? val / maxVal : 0;
              const isDiag = i === j;
              const bg = isDiag
                ? `rgba(99, 102, 241, ${0.2 + intensity * 0.7})`
                : `rgba(239, 68, 68, ${0.05 + intensity * 0.5})`;
              const text = intensity > 0.5 ? '#fff' : 'var(--text-primary)';

              return (
                <div key={`${i}-${j}`} style={{
                  background: bg,
                  color: text,
                  textAlign: 'center',
                  borderRadius: '6px',
                  padding: '12px 4px',
                  fontSize: '1rem',
                  fontWeight: 700,
                  transition: 'all 0.2s',
                  border: isDiag ? '1px solid rgba(99,102,241,0.5)' : 'none',
                }}>
                  {val}
                </div>
              );
            })}
          </div>
        ))}
      </div>
      <div style={{ marginTop: '0.75rem', fontSize: '0.72rem', color: 'var(--text-muted)' }}>
        <span style={{ marginRight: '1rem' }}>
          <span style={{ display: 'inline-block', width: 10, height: 10, borderRadius: 2, background: 'rgba(99,102,241,0.6)', marginRight: 4 }} />
          Correct predictions (diagonal)
        </span>
        <span>
          <span style={{ display: 'inline-block', width: 10, height: 10, borderRadius: 2, background: 'rgba(239,68,68,0.3)', marginRight: 4 }} />
          Misclassifications
        </span>
      </div>
    </div>
  );
}

// ─── Residual Plot (Regression) ────────────────────────────────────────────────

function ResidualPlot({ data }: { data: { y_true: number; y_pred: number; residual: number }[] }) {
  if (!data || data.length === 0) {
    return (
      <div className="empty-state" style={{ padding: '2rem' }}>
        <AlertCircle size={24} style={{ marginBottom: '0.5rem', opacity: 0.5 }} />
        <p>Residual data not available</p>
      </div>
    );
  }

  const minVal = Math.min(...data.map(d => Math.min(d.y_true, d.y_pred)));
  const maxVal = Math.max(...data.map(d => Math.max(d.y_true, d.y_pred)));

  return (
    <div style={{ width: '100%', height: 320 }}>
      <ResponsiveContainer width="100%" height="100%">
        <ScatterChart margin={{ top: 20, right: 20, bottom: 20, left: 20 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
          <XAxis
            type="number"
            dataKey="y_true"
            name="Actual"
            stroke="var(--text-muted)"
            domain={[minVal, maxVal]}
          />
          <YAxis
            type="number"
            dataKey="y_pred"
            name="Predicted"
            stroke="var(--text-muted)"
            domain={[minVal, maxVal]}
          />
          <Tooltip
            cursor={{ strokeDasharray: '3 3' }}
            contentStyle={{ background: 'var(--bg-elevated)', border: '1px solid var(--border)', borderRadius: 8 }}
            formatter={(value: any) => [Number(value).toFixed(3), 'Value']}
          />
          <ReferenceLine segment={[{ x: minVal, y: minVal }, { x: maxVal, y: maxVal }]} stroke="#f38ba8" strokeDasharray="5 5" />
          <Scatter name="Actual vs Predicted" data={data} fill="#89b4fa" opacity={0.7} />
        </ScatterChart>
      </ResponsiveContainer>
      <div style={{ textAlign: 'center', fontSize: '0.75rem', color: 'var(--text-muted)', marginTop: '0.5rem' }}>
        Linear Reference Line (Red Dashed) represents Perfect Prediction (Actual = Predicted)
      </div>
    </div>
  );
}

// ─── Metric Card ───────────────────────────────────────────────────────────────

function MetricCard({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="stat-card" style={{ flex: '1 1 140px', minWidth: 130 }}>
      <div className="stat-label">{label}</div>
      <div className="stat-value" style={{ fontSize: '1.6rem' }}>{value}</div>
      {sub && <div className="stat-label" style={{ fontSize: '0.7rem', marginTop: '0.2rem' }}>{sub}</div>}
    </div>
  );
}

// ─── Main Page ─────────────────────────────────────────────────────────────────

export function ResultPage() {
  const { projectId } = useParams<{ projectId: string }>();
  const navigate = useNavigate();

  const [project, setProject] = useState<Project | null>(null);
  const [experiment, setExperiment] = useState<Experiment | null>(null);
  const [confusionMatrix, setConfusionMatrix] = useState<number[][] | null>(null);
  const [residualData, setResidualData] = useState<{ y_true: number; y_pred: number; residual: number }[] | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [downloading, setDownloading] = useState<string | null>(null);
  const [downloadError, setDownloadError] = useState<string | null>(null);

  // ── Global Word Attribution (Sentiment Analysis) ──
  const [wordAttribution, setWordAttribution] = useState<WordAttributionResponse | null>(null);
  const [wordAttrLoading, setWordAttrLoading] = useState(true);
  const [wordAttrError, setWordAttrError] = useState<string | null>(null);

  // ── Serving & Live Prediction States ──
  const [servingTab, setServingTab] = useState<'single' | 'batch' | 'api'>('single');
  const [candidateSchema, setCandidateSchema] = useState<CandidateSchemaResponse | null>(null);
  const [schemaLoading, setSchemaLoading] = useState(true);
  const [singleInputs, setSingleInputs] = useState<Record<string, any>>({});
  const [predicting, setPredicting] = useState(false);
  const [predictionResult, setPredictionResult] = useState<PredictionResult | null>(null);
  const [predictError, setPredictError] = useState<string | null>(null);

  const [batchFile, setBatchFile] = useState<File | null>(null);
  const [batchPredicting, setBatchPredicting] = useState(false);
  const [batchSuccess, setBatchSuccess] = useState(false);
  const [batchError, setBatchError] = useState<string | null>(null);

  const [copiedSnippet, setCopiedSnippet] = useState<string | null>(null);

  useEffect(() => {
    if (!projectId) return;
    let active = true;
    (async () => {
      try {
        const proj = await getProject(projectId);
        if (!active) return;
        setProject(proj);
        setError(null);

        const candidateId = getCandidateId(proj);
        if (!candidateId) {
          setLoading(false);
          return;
        }

        const [exp, cm, res] = await Promise.all([
          getExperiment(candidateId),
          getConfusionMatrix(candidateId).catch(() => null),
          getResiduals(candidateId).catch(() => null),
        ]);
        if (!active) return;
        setExperiment(exp);
        setConfusionMatrix(cm?.confusion_matrix ?? null);
        setResidualData(res?.residual_data ?? null);
      } catch (e: unknown) {
        if (!active) return;
        setError(getErrorMessage(e));
      } finally {
        if (active) setLoading(false);
      }
    })();
    return () => { active = false; };
  }, [projectId]);

  const experimentId = experiment?.id;
  const isSentimentTask = project?.task_type === 'sentiment_analysis' || project?.task_type === 'nlp';

  useEffect(() => {
    if (!projectId || !experimentId) return;
    let active = true;
    (async () => {
      try {
        const res = await getCandidateSchema(projectId);
        if (!active) return;
        setCandidateSchema(res);
        const initial: Record<string, any> = {};
        res.features.forEach(f => {
          if (f.dtype === 'numeric') {
            initial[f.name] = f.mean !== null && f.mean !== undefined ? f.mean : (f.min ?? 0);
          } else if (f.dtype === 'text') {
            initial[f.name] = f.example_value ?? '';
          } else {
            initial[f.name] = f.categories?.[0] ?? f.example_value ?? '';
          }
        });
        setSingleInputs(initial);
      } catch {
        // Non-fatal schema fetch failure
      } finally {
        if (active) setSchemaLoading(false);
      }
    })();
    return () => { active = false; };
  }, [projectId, experimentId]);

  useEffect(() => {
    if (!projectId || !experimentId || !isSentimentTask) return;
    let active = true;
    (async () => {
      try {
        const data = await getWordAttribution(projectId);
        if (!active) return;
        setWordAttribution(data);
        setWordAttrError(null);
      } catch (err: unknown) {
        if (!active) return;
        setWordAttrError(getErrorMessage(err));
      } finally {
        if (active) setWordAttrLoading(false);
      }
    })();
    return () => { active = false; };
  }, [projectId, experimentId, isSentimentTask]);

  const buildParsedFeatures = (): Record<string, any> => {
    const parsedFeatures: Record<string, any> = {};
    candidateSchema?.features.forEach(f => {
      const val = singleInputs[f.name];
      if (f.dtype === 'numeric') {
        const strVal = val === null || val === undefined ? '' : String(val).trim();
        if (strVal === '') {
          parsedFeatures[f.name] = null;
        } else {
          const numVal = Number(strVal);
          parsedFeatures[f.name] = isNaN(numVal) ? null : numVal;
        }
      } else {
        parsedFeatures[f.name] = val;
      }
    });
    return parsedFeatures;
  };

  const handleSinglePredict = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!projectId) return;
    setPredicting(true);
    setPredictError(null);
    try {
      const parsedFeatures = buildParsedFeatures();
      const res = await predictSingle(projectId, parsedFeatures);
      setPredictionResult(res.result ?? null);
    } catch (err: unknown) {
      setPredictError(getErrorMessage(err));
    } finally {
      setPredicting(false);
    }
  };

  const handleBatchPredict = async () => {
    if (!projectId || !batchFile) return;
    setBatchPredicting(true);
    setBatchError(null);
    setBatchSuccess(false);
    try {
      const blob = await predictBatchCsv(projectId, batchFile);
      triggerBlobDownload(blob, `predicted_${batchFile.name}`);
      setBatchSuccess(true);
    } catch (err: unknown) {
      setBatchError(getErrorMessage(err));
    } finally {
      setBatchPredicting(false);
    }
  };

  const handleCopy = (text: string, label: string) => {
    navigator.clipboard.writeText(text);
    setCopiedSnippet(label);
    setTimeout(() => setCopiedSnippet(null), 2000);
  };

  const handleDownload = async (artifactType: string) => {
    if (!experiment) return;
    setDownloading(artifactType);
    setDownloadError(null);
    try {
      const { blob, filename } = await downloadArtifact(experiment.id, artifactType);
      triggerBlobDownload(blob, filename);
    } catch (err: unknown) {
      setDownloadError(getErrorMessage(err));
    } finally {
      setDownloading(null);
    }
  };

  const handleDownloadPythonCode = async () => {
    if (!experiment) return;
    setDownloading('code');
    setDownloadError(null);
    try {
      const { blob, filename } = await downloadPythonCode(experiment.id);
      triggerBlobDownload(blob, filename);
    } catch (err: unknown) {
      setDownloadError(getErrorMessage(err));
    } finally {
      setDownloading(null);
    }
  };

  const handleDownloadReport = async () => {
    if (!projectId) return;
    setDownloading('report');
    setDownloadError(null);
    try {
      const { blob, filename } = await downloadProjectReport(projectId);
      triggerBlobDownload(blob, filename);
    } catch (err: unknown) {
      setDownloadError(getErrorMessage(err));
    } finally {
      setDownloading(null);
    }
  };

  // ── Loading ──
  if (loading) {
    return (
      <div style={{ padding: '2rem' }} className="animate-fade-in">
        <div style={{ display: 'flex', gap: '0.75rem', alignItems: 'center', color: 'var(--text-muted)' }}>
          <RefreshCw size={16} className="animate-spin" />
          Loading results…
        </div>
      </div>
    );
  }

  // ── No candidate selected ──
  if (!project || !getCandidateId(project)) {
    return (
      <div style={{ padding: '2rem' }} className="animate-fade-in">
        <div className="page-header">
          <Trophy size={22} className="text-gradient" />
          <div>
            <h1 className="page-title">Final Result</h1>
            <p className="page-subtitle">No candidate model selected yet</p>
          </div>
        </div>
        <div className="card" style={{ marginTop: '1.5rem', textAlign: 'center', padding: '3rem' }}>
          <AlertCircle size={40} style={{ marginBottom: '1rem', opacity: 0.4 }} />
          <p style={{ color: 'var(--text-secondary)', marginBottom: '1.5rem' }}>
            Go to the <strong>Experiments</strong> page, run experiments, then click{' '}
            <strong>"Select as Candidate"</strong> on the best model.
          </p>
          <button
            className="btn btn-primary"
            onClick={() => navigate(`/projects/${projectId}/experiments`)}
          >
            <ArrowLeft size={14} /> Go to Experiments
          </button>
        </div>
      </div>
    );
  }

  // ── Error ──
  if (error || !experiment) {
    return (
      <div style={{ padding: '2rem' }} className="animate-fade-in">
        <div className="alert alert-error">
          <AlertCircle size={16} />
          {error ?? 'Experiment data not available'}
        </div>
      </div>
    );
  }

  const isRegression = project.task_type === 'regression';
  const isSentiment = project.task_type === 'sentiment_analysis' || project.task_type === 'nlp';
  const taskLabel = isRegression ? 'Regression' : isSentiment ? 'Sentiment Analysis' : 'Classification';

  const metrics = isRegression ? {
    r2: getMetric(experiment, 'r2'),
    mae: getMetric(experiment, 'mae'),
    mse: getMetric(experiment, 'mse'),
    rmse: getMetric(experiment, 'rmse'),
  } : {
    accuracy: getMetric(experiment, 'accuracy'),
    f1: getMetric(experiment, 'f1'),
    precision: getMetric(experiment, 'precision'),
    recall: getMetric(experiment, 'recall'),
    roc_auc: getMetric(experiment, 'roc_auc'),
    pr_auc: getMetric(experiment, 'pr_auc'),
  };

  const artifactTypes = experiment.artifacts.map(a => a.type);

  return (
    <div style={{ padding: '2rem' }} className="animate-fade-in">
      {/* Header */}
      <div className="page-header">
        <Trophy size={22} style={{ color: '#f59e0b' }} />
        <div>
          <h1 className="page-title">Final Result ({taskLabel})</h1>
          <p className="page-subtitle">Selected candidate model &amp; validation summary</p>
        </div>
      </div>

      {/* Selected model banner */}
      <div className="card animate-slide-up" style={{
        marginTop: '1.5rem',
        background: 'linear-gradient(135deg, rgba(99,102,241,0.12) 0%, rgba(139,92,246,0.08) 100%)',
        border: '1px solid rgba(99,102,241,0.3)',
        padding: '1.5rem',
      }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '1rem', flexWrap: 'wrap' }}>
          <div style={{
            width: 52, height: 52, borderRadius: 12,
            background: 'linear-gradient(135deg, #6366f1, #8b5cf6)',
            display: 'flex', alignItems: 'center', justifyContent: 'center',
          }}>
            <Cpu size={24} color="white" />
          </div>
          <div style={{ flex: 1 }}>
            <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginBottom: 4 }}>
              Selected Candidate Model
            </div>
            <div style={{ fontSize: '1.4rem', fontWeight: 700, color: 'var(--text-primary)' }}>
              {experiment.model_name}
            </div>
            <div style={{ display: 'flex', gap: '1rem', marginTop: '0.35rem', flexWrap: 'wrap' }}>
              <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)', display: 'flex', gap: 4, alignItems: 'center' }}>
                <Clock size={12} /> {(experiment.config_json?.cv_folds as number) ?? 5}-fold CV · Seed {experiment.random_seed}
              </span>
              <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)', display: 'flex', gap: 4, alignItems: 'center' }}>
                <Clock size={12} /> Training time: {fmtTime(experiment.training_time_seconds)}
              </span>
              <span className={`badge badge-${experiment.status === 'completed' ? 'success' : 'error'}`}>
                <CheckCircle2 size={10} /> {experiment.status}
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Metric cards */}
      <div style={{ marginTop: '1.5rem' }}>
        <div className="section-title" style={{ marginBottom: '0.75rem' }}>
          <BarChart2 size={14} /> Validation Metrics (CV Mean)
        </div>
        <div style={{ display: 'flex', gap: '0.75rem', flexWrap: 'wrap' }}>
          {isRegression ? (
            <>
              <MetricCard label="R² Score" value={fmt((metrics as any).r2, false)} />
              <MetricCard label="MAE" value={fmt((metrics as any).mae, false)} />
              <MetricCard label="MSE" value={fmt((metrics as any).mse, false)} />
              <MetricCard label="RMSE" value={fmt((metrics as any).rmse, false)} />
            </>
          ) : (
            <>
              <MetricCard label="Accuracy" value={fmt((metrics as any).accuracy)} />
              <MetricCard label="F1 Score" value={fmt((metrics as any).f1)} />
              <MetricCard label="Precision" value={fmt((metrics as any).precision)} />
              <MetricCard label="Recall" value={fmt((metrics as any).recall)} />
              {(metrics as any).roc_auc !== null && (
                <MetricCard label="ROC-AUC" value={fmt((metrics as any).roc_auc)} />
              )}
              {(metrics as any).pr_auc !== null && (
                <MetricCard label="PR-AUC" value={fmt((metrics as any).pr_auc)} />
              )}
            </>
          )}
        </div>
      </div>

      {/* Pipeline summary */}
      {experiment.config_json && (
        <div className="card animate-slide-up" style={{ marginTop: '1.5rem' }}>
          <div className="section-title" style={{ marginBottom: '1rem' }}>
            <Box size={14} /> Pipeline Configuration
          </div>
          <div style={{
            background: 'var(--surface-3)',
            borderRadius: 8,
            padding: '1rem',
            fontSize: '0.8rem',
            fontFamily: 'monospace',
            color: 'var(--text-secondary)',
            maxHeight: 240,
            overflowY: 'auto',
            whiteSpace: 'pre-wrap',
            wordBreak: 'break-word',
          }}>
            {JSON.stringify(experiment.config_json, null, 2)}
          </div>
        </div>
      )}

      {/* Confusion Matrix or Residual Plot */}
      <div className="card animate-slide-up" style={{ marginTop: '1.5rem' }}>
        <div className="section-title" style={{ marginBottom: '1rem' }}>
          {isRegression ? <Activity size={14} /> : <BarChart2 size={14} />} {isRegression ? 'Actual vs Predicted Scatter Plot & Residuals' : 'Confusion Matrix (Aggregate CV Predictions)'}
        </div>
        {isRegression ? (
          <ResidualPlot data={residualData ?? []} />
        ) : (
          <ConfusionMatrix matrix={confusionMatrix ?? []} />
        )}
      </div>

      {/* Global Word Attribution (Sentiment Analysis) */}
      {isSentiment && (
        <div className="card animate-slide-up" style={{ marginTop: '1.5rem' }}>
          <div className="section-title" style={{ marginBottom: '0.75rem' }}>
            <MessageSquare size={14} /> Global Word Attribution (Top Sentiment Drivers)
          </div>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.8rem', marginBottom: '1rem' }}>
            Kata dan frasa paling berpengaruh secara global dalam model sentimen kandidat.
          </p>

          {wordAttrLoading && (
            <div style={{ padding: '1.5rem', textAlign: 'center', color: 'var(--text-muted)', fontSize: '0.85rem' }}>
              <RefreshCw size={14} className="animate-spin" style={{ display: 'inline', marginRight: 6 }} />
              Memuat atribusi kata…
            </div>
          )}

          {!wordAttrLoading && wordAttrError && (
            <div className="alert alert-error" style={{ fontSize: '0.8rem' }}>
              <AlertCircle size={14} />
              {wordAttrError}
            </div>
          )}

          {!wordAttrLoading && !wordAttrError && wordAttribution && (
            wordAttribution.positive.length === 0 && wordAttribution.negative.length === 0 ? (
              <div className="empty-state" style={{ padding: '1.5rem' }}>
                <AlertCircle size={22} style={{ marginBottom: '0.4rem', opacity: 0.5 }} />
                <p style={{ fontSize: '0.85rem' }}>Word attribution weights are not available for this model.</p>
              </div>
            ) : (
              <div className="grid-2" style={{ gap: '1rem' }}>
                <div style={{
                  background: 'var(--bg-inset)',
                  borderRadius: 10,
                  padding: '1rem',
                  border: '1px solid rgba(16, 185, 129, 0.25)',
                }}>
                  <div style={{ fontSize: '0.78rem', fontWeight: 700, color: '#059669', marginBottom: '0.65rem', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                    Top Positive Words ({wordAttribution.positive.length})
                  </div>
                  {wordAttribution.positive.length === 0 ? (
                    <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>No positive weights available.</div>
                  ) : (
                    <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem' }}>
                      {wordAttribution.positive.map((item, idx) => (
                        <span
                          key={`${item.word}-${idx}`}
                          style={{
                            display: 'inline-flex',
                            alignItems: 'center',
                            gap: '0.3rem',
                            padding: '4px 10px',
                            borderRadius: 8,
                            fontSize: '0.76rem',
                            fontWeight: 600,
                            background: 'rgba(16, 185, 129, 0.14)',
                            color: '#047857',
                            border: '1px solid rgba(16, 185, 129, 0.3)',
                          }}
                        >
                          <span>{item.word}</span>
                          <span style={{ fontSize: '0.68rem', opacity: 0.85 }}>
                            +{item.weight.toFixed(2)}
                          </span>
                        </span>
                      ))}
                    </div>
                  )}
                </div>

                <div style={{
                  background: 'var(--bg-inset)',
                  borderRadius: 10,
                  padding: '1rem',
                  border: '1px solid rgba(239, 68, 68, 0.25)',
                }}>
                  <div style={{ fontSize: '0.78rem', fontWeight: 700, color: '#dc2626', marginBottom: '0.65rem', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                    Top Negative Words ({wordAttribution.negative.length})
                  </div>
                  {wordAttribution.negative.length === 0 ? (
                    <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>No negative weights available.</div>
                  ) : (
                    <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem' }}>
                      {wordAttribution.negative.map((item, idx) => (
                        <span
                          key={`${item.word}-${idx}`}
                          style={{
                            display: 'inline-flex',
                            alignItems: 'center',
                            gap: '0.3rem',
                            padding: '4px 10px',
                            borderRadius: 8,
                            fontSize: '0.76rem',
                            fontWeight: 600,
                            background: 'rgba(239, 68, 68, 0.12)',
                            color: '#b91c1c',
                            border: '1px solid rgba(239, 68, 68, 0.3)',
                          }}
                        >
                          <span>{item.word}</span>
                          <span style={{ fontSize: '0.68rem', opacity: 0.85 }}>
                            {item.weight.toFixed(2)}
                          </span>
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            )
          )}
        </div>
      )}

      {/* ─── LIVE MODEL SERVING & INFERENCE PLAYGROUND ─── */}
      <div className="card animate-slide-up" style={{ marginTop: '1.5rem', border: '1px solid rgba(99, 102, 241, 0.3)' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.75rem', flexWrap: 'wrap', gap: '0.5rem' }}>
          <div className="section-title" style={{ margin: 0, display: 'flex', alignItems: 'center', gap: '0.5rem', fontSize: '1rem' }}>
            <Sparkles size={16} style={{ color: '#818cf8' }} /> Live Model Serving &amp; Inference
          </div>
          <span style={{
            display: 'inline-flex', alignItems: 'center', gap: '0.35rem',
            background: 'rgba(16, 185, 129, 0.15)', color: '#10b981',
            border: '1px solid rgba(16, 185, 129, 0.3)',
            padding: '2px 10px', borderRadius: '12px', fontSize: '0.72rem', fontWeight: 600,
          }}>
            <span style={{ width: 6, height: 6, borderRadius: '50%', background: '#10b981' }} />
            Endpoint Ready (POST /api/projects/{projectId}/predict)
          </span>
        </div>
        <p style={{ color: 'var(--text-secondary)', fontSize: '0.8rem', marginBottom: '1.25rem' }}>
          Test your trained model live with raw, unscaled inputs. Preprocessing and encoders run automatically inside the pipeline.
        </p>

        {/* Tab Navigation */}
        <div className="tabs" style={{ marginBottom: '1.25rem' }}>
          <button
            type="button"
            className={`tab ${servingTab === 'single' ? 'active' : ''}`}
            onClick={() => setServingTab('single')}
          >
            <Play size={13} /> Single Prediction
          </button>
          <button
            type="button"
            className={`tab ${servingTab === 'batch' ? 'active' : ''}`}
            onClick={() => setServingTab('batch')}
          >
            <Upload size={13} /> Batch CSV Prediction
          </button>
          <button
            type="button"
            className={`tab ${servingTab === 'api' ? 'active' : ''}`}
            onClick={() => setServingTab('api')}
          >
            <Terminal size={13} /> API Code Snippets
          </button>
        </div>

        {/* Tab 1: Single Prediction */}
        {servingTab === 'single' && (
          <div>
            {schemaLoading && (
              <div style={{ padding: '1.5rem', textAlign: 'center', color: 'var(--text-muted)', fontSize: '0.85rem' }}>
                <RefreshCw size={14} className="animate-spin" style={{ display: 'inline', marginRight: 6 }} />
                Loading feature schema…
              </div>
            )}

            {!schemaLoading && candidateSchema && (
              <form onSubmit={handleSinglePredict}>
                <div style={{
                  display: 'grid',
                  gridTemplateColumns: 'repeat(auto-fill, minmax(220px, 1fr))',
                  gap: '1rem',
                  marginBottom: '1.25rem',
                }}>
                  {candidateSchema.features.map(f => (
                    <div
                      key={f.name}
                      style={{
                        display: 'flex',
                        flexDirection: 'column',
                        gap: '0.35rem',
                        gridColumn: f.dtype === 'text' ? '1 / -1' : undefined,
                      }}
                    >
                      <label style={{ fontSize: '0.75rem', fontWeight: 600, color: 'var(--text-secondary)', display: 'flex', justifyContent: 'space-between' }}>
                        <span>{f.name}</span>
                        <span style={{ fontSize: '0.65rem', opacity: 0.7 }}>{f.dtype}</span>
                      </label>
                      {f.dtype === 'text' ? (
                        <textarea
                          rows={3}
                          className="form-input"
                          style={{
                            background: 'var(--surface-3)', border: '1px solid var(--border)',
                            color: 'var(--text-primary)', padding: '0.6rem 0.75rem', borderRadius: 6,
                            fontSize: '0.85rem', resize: 'vertical', width: '100%',
                          }}
                          value={singleInputs[f.name] ?? ''}
                          onChange={e => setSingleInputs({ ...singleInputs, [f.name]: e.target.value })}
                          placeholder={`Ketik teks untuk fitur "${f.name}" (misal: ulasan pelanggan baru)...`}
                        />
                      ) : f.dtype === 'categorical' && f.categories && f.categories.length > 0 ? (
                        <select
                          className="form-input"
                          style={{
                            background: 'var(--surface-3)', border: '1px solid var(--border)',
                            color: 'var(--text-primary)', padding: '0.45rem 0.6rem', borderRadius: 6, fontSize: '0.8rem',
                          }}
                          value={singleInputs[f.name] ?? ''}
                          onChange={e => setSingleInputs({ ...singleInputs, [f.name]: e.target.value })}
                        >
                          {f.categories.map(c => (
                            <option key={c} value={c}>{c}</option>
                          ))}
                        </select>
                      ) : (
                        <input
                          type={f.dtype === 'numeric' ? 'number' : 'text'}
                          step="any"
                          className="form-input"
                          style={{
                            background: 'var(--surface-3)', border: '1px solid var(--border)',
                            color: 'var(--text-primary)', padding: '0.45rem 0.6rem', borderRadius: 6, fontSize: '0.8rem',
                          }}
                          value={singleInputs[f.name] ?? ''}
                          onChange={e => setSingleInputs({ ...singleInputs, [f.name]: e.target.value })}
                          placeholder={f.dtype === 'numeric' ? `e.g. ${f.mean !== null && f.mean !== undefined ? Number(f.mean).toFixed(2) : (f.min ?? 0)}` : 'Value'}
                        />
                      )}
                    </div>
                  ))}
                </div>

                <div style={{ display: 'flex', gap: '0.75rem', alignItems: 'center', marginBottom: '1.25rem' }}>
                  <button
                    type="submit"
                    className="btn btn-primary"
                    disabled={predicting}
                    style={{ minWidth: 160 }}
                  >
                    {predicting ? (
                      <><RefreshCw size={14} className="animate-spin" /> Predicting…</>
                    ) : (
                      <><Send size={14} /> Run Live Prediction</>
                    )}
                  </button>
                  <button
                    type="button"
                    className="btn btn-ghost"
                    onClick={() => {
                      const reset: Record<string, any> = {};
                      candidateSchema.features.forEach(f => {
                        if (f.dtype === 'numeric') {
                          reset[f.name] = f.mean ?? f.min ?? 0;
                        } else if (f.dtype === 'text') {
                          reset[f.name] = f.example_value ?? '';
                        } else {
                          reset[f.name] = f.categories?.[0] ?? '';
                        }
                      });
                      setSingleInputs(reset);
                      setPredictionResult(null);
                    }}
                    style={{ fontSize: '0.75rem' }}
                  >
                    Reset Form
                  </button>
                </div>
              </form>
            )}

            {predictError && (
              <div className="alert alert-error" style={{ marginBottom: '1rem', fontSize: '0.8rem' }}>
                <AlertCircle size={14} />
                {predictError}
              </div>
            )}

            {/* Prediction Result Display */}
            {predictionResult && (
              <div style={{
                background: 'linear-gradient(135deg, rgba(30, 27, 75, 0.8), rgba(49, 46, 129, 0.5))',
                border: '1px solid rgba(99, 102, 241, 0.4)',
                borderRadius: 10,
                padding: '1.25rem',
                marginTop: '1rem',
              }}>
                <div style={{ fontSize: '0.72rem', textTransform: 'uppercase', letterSpacing: '0.05em', color: 'var(--text-muted)', marginBottom: '0.35rem' }}>
                  Live Model Output &middot; Target: <strong style={{ color: '#cdd6f4' }}>{candidateSchema?.target_column}</strong>
                </div>
                <div style={{ display: 'flex', alignItems: 'baseline', gap: '1rem', flexWrap: 'wrap' }}>
                  <div style={{ fontSize: '2rem', fontWeight: 800, color: '#a5b4fc' }}>
                    {typeof predictionResult.prediction === 'number'
                      ? predictionResult.prediction.toLocaleString(undefined, { maximumFractionDigits: 4 })
                      : predictionResult.prediction}
                  </div>
                  {predictionResult.confidence !== undefined && (
                    <span style={{
                      background: 'rgba(16, 185, 129, 0.2)',
                      color: '#10b981',
                      border: '1px solid rgba(16, 185, 129, 0.4)',
                      padding: '4px 10px',
                      borderRadius: 20,
                      fontSize: '0.82rem',
                      fontWeight: 700,
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: '0.35rem',
                    }}>
                      <CheckCircle2 size={13} />
                      {(predictionResult.confidence * 100).toFixed(1)}% Confidence
                      {predictionResult.confidence_metric ? ` (${predictionResult.confidence_metric})` : ''}
                    </span>
                  )}
                </div>

                {/* Regression Uncertainty & Prediction Interval */}
                {predictionResult.margin_of_error !== undefined && (
                  <div style={{ marginTop: '1rem', borderTop: '1px solid rgba(255,255,255,0.08)', paddingTop: '0.85rem' }}>
                    <div style={{
                      display: 'grid',
                      gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))',
                      gap: '0.75rem',
                      marginBottom: '0.65rem',
                    }}>
                      <div style={{
                        background: 'rgba(255, 255, 255, 0.04)',
                        padding: '0.65rem 0.85rem',
                        borderRadius: 8,
                        border: '1px solid rgba(255, 255, 255, 0.08)',
                      }}>
                        <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', marginBottom: '0.2rem' }}>
                          Margin of Error (&plusmn; MAE)
                        </div>
                        <div style={{ fontSize: '1.05rem', fontWeight: 700, color: '#e0e7ff' }}>
                          &plusmn; {predictionResult.margin_of_error.toLocaleString(undefined, { maximumFractionDigits: 2 })}
                        </div>
                      </div>

                      <div style={{
                        background: 'rgba(255, 255, 255, 0.04)',
                        padding: '0.65rem 0.85rem',
                        borderRadius: 8,
                        border: '1px solid rgba(255, 255, 255, 0.08)',
                      }}>
                        <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', marginBottom: '0.2rem' }}>
                          Rentang Estimasi (Expected Range)
                        </div>
                        <div style={{ fontSize: '1.05rem', fontWeight: 700, color: '#818cf8' }}>
                          {predictionResult.interval_lower?.toLocaleString(undefined, { maximumFractionDigits: 2 })} &mdash; {predictionResult.interval_upper?.toLocaleString(undefined, { maximumFractionDigits: 2 })}
                        </div>
                      </div>
                    </div>

                    <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)', lineHeight: 1.45 }}>
                      Prediksi model regresi tidak bersifat mutlak 100%. Berdasarkan evaluasi cross-validation, model memiliki daya jelas variansi keyakinan R&sup2; sebesar{' '}
                      <strong style={{ color: '#a5b4fc' }}>
                        {predictionResult.confidence !== undefined ? (predictionResult.confidence * 100).toFixed(1) : '—'}%
                      </strong>{' '}
                      dengan estimasi rata-rata deviasi &plusmn;{predictionResult.margin_of_error.toLocaleString(undefined, { maximumFractionDigits: 2 })}.
                    </div>
                  </div>
                )}

                {/* Classification Class Probabilities */}
                {predictionResult.probabilities && (
                  <div style={{ marginTop: '1rem', borderTop: '1px solid rgba(255,255,255,0.08)', paddingTop: '0.75rem' }}>
                    <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginBottom: '0.5rem' }}>
                      Class Probabilities:
                    </div>
                    <div style={{ display: 'flex', gap: '0.75rem', flexWrap: 'wrap' }}>
                      {Object.entries(predictionResult.probabilities).map(([cls, prob]) => (
                        <div
                          key={cls}
                          style={{
                            background: 'var(--surface-3)',
                            padding: '4px 10px',
                            borderRadius: 6,
                            fontSize: '0.75rem',
                            display: 'flex',
                            gap: '0.5rem',
                          }}
                        >
                          <span style={{ color: 'var(--text-secondary)' }}>Class {cls}:</span>
                          <strong style={{ color: '#cdd6f4' }}>{(Number(prob) * 100).toFixed(1)}%</strong>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {/* Sentiment Analysis Word Attribution Highlights */}
                {(() => {
                  const localWords = predictionResult.contributing_words ?? predictionResult.word_highlights ?? [];
                  if (localWords.length === 0) return null;
                  return (
                    <div style={{ marginTop: '1rem', borderTop: '1px solid rgba(255,255,255,0.08)', paddingTop: '0.85rem' }}>
                      <div style={{ fontSize: '0.74rem', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.05em', color: 'var(--text-muted)', marginBottom: '0.5rem' }}>
                        Word Attribution &middot; Kata Pendorong Sentimen:
                      </div>
                      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem' }}>
                        {localWords.map((item, idx) => (
                          <span
                            key={idx}
                            style={{
                              display: 'inline-flex',
                              alignItems: 'center',
                              gap: '0.3rem',
                              padding: '3px 9px',
                              borderRadius: '6px',
                              fontSize: '0.75rem',
                              fontWeight: 600,
                              background: item.sentiment === 'positive' ? 'rgba(16, 185, 129, 0.15)' : 'rgba(239, 68, 68, 0.15)',
                              color: item.sentiment === 'positive' ? '#10b981' : '#f87171',
                              border: item.sentiment === 'positive' ? '1px solid rgba(16, 185, 129, 0.3)' : '1px solid rgba(239, 68, 68, 0.3)',
                            }}
                          >
                            <span>{item.word}</span>
                            <span style={{ fontSize: '0.65rem', opacity: 0.8 }}>
                              ({item.weight > 0 ? '+' : ''}{item.weight.toFixed(2)})
                            </span>
                          </span>
                        ))}
                      </div>
                    </div>
                  );
                })()}
              </div>
            )}
          </div>
        )}

        {/* Tab 2: Batch CSV Prediction */}
        {servingTab === 'batch' && (
          <div style={{ padding: '0.5rem 0' }}>
            <p style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', marginBottom: '1rem' }}>
              Upload a new CSV file containing feature columns. The model will run inference on all rows and return a CSV with the predicted values.
            </p>
            <div style={{
              border: '2px dashed var(--border)',
              borderRadius: 8,
              padding: '1.5rem',
              textAlign: 'center',
              background: 'var(--surface-3)',
              marginBottom: '1rem',
            }}>
              <Upload size={24} style={{ margin: '0 auto 0.5rem auto', opacity: 0.6 }} />
              <input
                type="file"
                accept=".csv"
                id="batch-file-input"
                style={{ display: 'none' }}
                onChange={e => {
                  if (e.target.files?.[0]) setBatchFile(e.target.files[0]);
                }}
              />
              <label htmlFor="batch-file-input" className="btn btn-ghost" style={{ cursor: 'pointer' }}>
                {batchFile ? `Selected: ${batchFile.name}` : 'Choose CSV File…'}
              </label>
            </div>

            {batchError && (
              <div className="alert alert-error" style={{ marginBottom: '1rem', fontSize: '0.8rem' }}>
                <AlertCircle size={14} />
                {batchError}
              </div>
            )}

            {batchSuccess && (
              <div className="alert alert-success" style={{ marginBottom: '1rem', fontSize: '0.8rem' }}>
                <CheckCircle2 size={14} />
                Batch predictions completed and downloaded successfully!
              </div>
            )}

            <button
              type="button"
              className="btn btn-primary"
              disabled={!batchFile || batchPredicting}
              onClick={handleBatchPredict}
            >
              {batchPredicting ? (
                <><RefreshCw size={14} className="animate-spin" /> Running Batch Inference…</>
              ) : (
                <><Download size={14} /> Predict &amp; Download CSV</>
              )}
            </button>
          </div>
        )}

        {/* Tab 3: API Integration Snippets */}
        {servingTab === 'api' && (() => {
          const apiBaseUrl = (import.meta.env.VITE_API_BASE_URL || window.location.origin).replace(/\/$/, '');
          const snippetFeatures = buildParsedFeatures();
          const curlSnippet = `curl -X POST "${apiBaseUrl}/api/projects/${projectId}/predict" \\\n  -H "Content-Type: application/json" \\\n  -H "Authorization: Bearer <YOUR_JWT_TOKEN>" \\\n  -d '${JSON.stringify({ features: snippetFeatures }, null, 2)}'`;
          const pythonSnippet = `import requests\n\nurl = "${apiBaseUrl}/api/projects/${projectId}/predict"\nheaders = {\n    "Authorization": "Bearer <YOUR_JWT_TOKEN>",\n    "Content-Type": "application/json",\n}\npayload = {\n    "features": ${JSON.stringify(snippetFeatures, null, 4)}\n}\n\nresponse = requests.post(url, json=payload, headers=headers)\nprint(response.json())`;
          return (
            <div style={{ padding: '0.5rem 0' }}>
              <p style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', marginBottom: '1rem' }}>
                Integrate this candidate model directly into your external services, scripts, or microservices:
              </p>

              {/* cURL Snippet */}
              <div style={{ marginBottom: '1.25rem' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.4rem' }}>
                  <span style={{ fontSize: '0.75rem', fontWeight: 600, color: 'var(--text-secondary)' }}>cURL Command</span>
                  <button
                    type="button"
                    className="btn btn-ghost"
                    style={{ fontSize: '0.7rem', padding: '2px 8px' }}
                    onClick={() => handleCopy(curlSnippet, 'curl')}
                  >
                    {copiedSnippet === 'curl' ? <><Check size={12} /> Copied</> : <><Copy size={12} /> Copy cURL</>}
                  </button>
                </div>
                <pre style={{
                  background: 'var(--surface-3)', padding: '0.75rem', borderRadius: 6,
                  fontSize: '0.75rem', overflowX: 'auto', color: '#a6adc8', margin: 0,
                }}>
                  {curlSnippet}
                </pre>
              </div>

              {/* Python Snippet */}
              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.4rem' }}>
                  <span style={{ fontSize: '0.75rem', fontWeight: 600, color: 'var(--text-secondary)' }}>Python (requests)</span>
                  <button
                    type="button"
                    className="btn btn-ghost"
                    style={{ fontSize: '0.7rem', padding: '2px 8px' }}
                    onClick={() => handleCopy(pythonSnippet, 'python')}
                  >
                    {copiedSnippet === 'python' ? <><Check size={12} /> Copied</> : <><Copy size={12} /> Copy Python</>}
                  </button>
                </div>
                <pre style={{
                  background: 'var(--surface-3)', padding: '0.75rem', borderRadius: 6,
                  fontSize: '0.75rem', overflowX: 'auto', color: '#a6adc8', margin: 0,
                }}>
                  {pythonSnippet}
                </pre>
              </div>
            </div>
          );
        })()}
      </div>

      {/* Warnings */}
      {experiment.status !== 'completed' && (
        <div className="alert alert-warning" style={{ marginTop: '1.5rem' }}>
          <AlertCircle size={14} />
          This experiment did not complete successfully. Export may be unavailable.
        </div>
      )}

      {/* Export */}
      <div className="card animate-slide-up" style={{ marginTop: '1.5rem' }}>
        <div className="section-title" style={{ marginBottom: '1rem' }}>
          <Download size={14} /> Export &amp; Tracking
        </div>

        {downloadError && (
          <div className="alert alert-error" style={{ marginBottom: '1rem', fontSize: '0.8rem' }}>
            <AlertCircle size={14} />
            {downloadError}
          </div>
        )}

        {/* Generated Code & Report */}
        <div style={{ display: 'flex', gap: '0.75rem', flexWrap: 'wrap', marginBottom: '1rem' }}>
          <button
            type="button"
            className="btn btn-primary"
            disabled={downloading === 'code'}
            onClick={handleDownloadPythonCode}
            style={{
              display: 'flex', flexDirection: 'column', alignItems: 'flex-start',
              gap: '0.2rem', padding: '0.75rem 1.25rem', minWidth: 180,
            }}
          >
            <span style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', fontWeight: 600 }}>
              {downloading === 'code' ? <RefreshCw size={14} className="animate-spin" /> : <Code size={14} />}
              Python Script (.py)
            </span>
            <span style={{ fontSize: '0.68rem', opacity: 0.8, fontWeight: 400 }}>
              Reproducible sklearn code
            </span>
          </button>

          {projectId && (
            <button
              type="button"
              className="btn btn-primary"
              disabled={downloading === 'report'}
              onClick={handleDownloadReport}
              style={{
                display: 'flex', flexDirection: 'column', alignItems: 'flex-start',
                gap: '0.2rem', padding: '0.75rem 1.25rem', minWidth: 180,
                background: 'linear-gradient(135deg, #10b981, #059669)',
              }}
            >
              <span style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', fontWeight: 600 }}>
                {downloading === 'report' ? <RefreshCw size={14} className="animate-spin" /> : <FileText size={14} />}
                Project Report (.html)
              </span>
              <span style={{ fontSize: '0.68rem', opacity: 0.8, fontWeight: 400 }}>
                Full summary &amp; CM report
              </span>
            </button>
          )}
        </div>

        {/* Model Artifacts */}
        <div className="section-title" style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginBottom: '0.5rem' }}>
          Raw Model Artifacts
        </div>
        <div style={{ display: 'flex', gap: '0.75rem', flexWrap: 'wrap' }}>
          {[
            { type: 'pipeline', label: 'Pipeline (.pkl)', desc: 'Trained sklearn Pipeline' },
            { type: 'config', label: 'Config (.json)', desc: 'Preprocessing configuration' },
            { type: 'metrics', label: 'Metrics (.json)', desc: 'CV metrics per fold' },
          ].map(({ type, label, desc }) => {
            const available = artifactTypes.includes(type);
            return (
              <button
                key={type}
                className={`btn ${available ? 'btn-primary' : 'btn-ghost'}`}
                disabled={!available || downloading === type}
                onClick={() => handleDownload(type)}
                style={{
                  display: 'flex', flexDirection: 'column', alignItems: 'flex-start',
                  gap: '0.2rem', padding: '0.75rem 1.25rem',
                  opacity: available ? 1 : 0.4,
                  minWidth: 160,
                }}
                title={available ? `Download ${label}` : 'Artifact not available'}
              >
                <span style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', fontWeight: 600 }}>
                  {downloading === type ? (
                    <RefreshCw size={13} className="animate-spin" />
                  ) : (
                    <Download size={13} />
                  )}
                  {label}
                </span>
                <span style={{ fontSize: '0.68rem', opacity: 0.7, fontWeight: 400 }}>{desc}</span>
              </button>
            );
          })}
        </div>
        {artifactTypes.length === 0 && (
          <p style={{ color: 'var(--text-muted)', fontSize: '0.8rem', marginTop: '0.5rem' }}>
            No artifacts saved. Artifacts are generated when experiments run successfully.
          </p>
        )}
      </div>

      {/* Actions */}
      <div style={{ display: 'flex', gap: '0.75rem', marginTop: '1.5rem', flexWrap: 'wrap' }}>
        <button
          className="btn btn-ghost"
          onClick={() => navigate(`/projects/${projectId}/experiments`)}
        >
          <ArrowLeft size={14} /> Back to Experiments
        </button>
        <button
          className="btn btn-ghost"
          onClick={() => navigate('/')}
        >
          All Projects
        </button>
      </div>
    </div>
  );
}
