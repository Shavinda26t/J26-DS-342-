import React, { useState, useEffect, useRef } from 'react';
import { predictComponent3Csv } from '../../api/component3Api';
import UploadedHddVisualAnalysis from './UploadedHddVisualAnalysis';
import Modal from '../common/Modal';
import Button from '../common/Button';

const SMART_LABELS = {
  smart_1_raw: 'Read Error Rate',
  smart_4_raw: 'Start/Stop Activity',
  smart_5_raw: 'Reallocated Sectors',
  smart_7_raw: 'Seek Error Rate',
  smart_9_raw: 'Power-On Hours',
  smart_12_raw: 'Power Cycle Count',
  smart_187_raw: 'Reported Uncorrectable Errors',
  smart_188_raw: 'Command Timeout',
  smart_192_raw: 'Power-Off Retract Activity',
  smart_193_raw: 'Load/Unload Cycle Count',
  smart_194_raw: 'Temperature',
  smart_197_raw: 'Current Pending Sectors',
  smart_199_raw: 'UDMA CRC Errors',
  smart_240_raw: 'Head Flying Hours',
  smart_241_raw: 'Total LBAs Written',
  smart_242_raw: 'Total LBAs Read',
};

const parseFeature = (feature) => {
  let base = feature;
  let stat = '';
  let window = '';
  const statMatch = feature.match(/_(diff_1d|mean|std|max)_(\d+d)$/);
  if (statMatch) {
    stat = statMatch[1] === 'diff_1d' ? '1d change' : statMatch[1];
    window = statMatch[2];
    base = feature.slice(0, feature.length - statMatch[0].length);
  }
  const label = SMART_LABELS[base] || base;
  const parts = [label];
  if (window) parts.push(`${stat} over ${window}`);
  return parts.join(' · ');
};

// The thesis uses the 30-day model only.
const HORIZONS = ['30d'];

const simpleLabelStyle = {
  fontSize: '0.66rem',
  fontWeight: 700,
  letterSpacing: '0.05em',
  textTransform: 'uppercase',
  color: '#64748b',
  marginBottom: '2px',
};

const formatChance = (pct) => (pct == null ? 'n/a' : pct < 0.01 ? '<0.01%' : `${pct.toFixed(pct < 1 ? 2 : 1)}%`);

// The headline number is the calibrated chance (16e_calibration_30d). The
// raw model score is kept for ranking and the alert decision, but it is not
// a probability: class weighting inflates it at the top.
const RiskCard = ({ horizon, risk }) => {
  const flagged = risk.flagged;
  const chance = risk.calibrated_percent ?? risk.risk_percent;
  const calibrated = risk.calibration_method && risk.calibration_method !== 'raw';
  return (
    <div className="evidence-metric-item" style={{ textAlign: 'center' }}>
      <span className="stat-label">Estimated chance of failure within {horizon.replace('d', ' days')}</span>
      <span
        className="stat-val"
        style={{ fontSize: '1.4rem', color: flagged ? '#f87171' : '#38bdf8' }}
      >
        {formatChance(chance)}
      </span>
      <span style={{ fontSize: '0.7rem', color: '#94a3b8' }}>
        Model score {risk.risk_probability.toFixed(3)} · threshold {risk.decision_threshold.toFixed(3)}{' '}
        {flagged ? (
          <span className="badge badge-purple" style={{ fontSize: '0.65rem' }}>Above threshold</span>
        ) : (
          <span style={{ color: '#64748b' }}>(below threshold)</span>
        )}
      </span>
      {calibrated && (
        <span style={{ fontSize: '0.66rem', color: '#64748b' }}>
          Calibrated on October 2025; the raw score is not a probability.
        </span>
      )}
    </div>
  );
};

// Two-tier alerting: URGENT (model above threshold), WATCH (core error
// counter changed in the last 30 days), NONE. Mirrors 16c_recall_tradeoff_30d.
const TIER_STYLE = {
  URGENT: { icon: '\u26D4', color: '#f87171', border: '#b91c1c', bg: 'rgba(127, 29, 29, 0.35)' },
  WATCH: { icon: '\u26A0', color: '#fbbf24', border: '#b45309', bg: 'rgba(120, 53, 15, 0.30)' },
  NONE: { icon: '\u2713', color: '#4ade80', border: '#334155', bg: 'rgba(15, 23, 42, 0.5)' },
};

const TIER_ACTION = {
  URGENT: 'Back up the data and plan a replacement now.',
  WATCH: 'Keep on the watch list: check it daily and make sure backups are current.',
  NONE: 'No action needed.',
};

const pct = (v) => (v == null ? null : `${Math.round(v * 100)}%`);

const tierEvidence = (tier, perf) => {
  if (!perf) return null;
  if (tier === 'URGENT') {
    return `In evaluation, ${pct(perf.precision)} of Urgent drives failed within 30 days; this level caught ${pct(perf.share_of_failing_drives)} of failing drives.`;
  }
  if (tier === 'WATCH') {
    return `In evaluation, ${pct(perf.precision)} of Watch drives failed within 30 days; this level caught a further ${pct(perf.share_of_failing_drives)} of failing drives.`;
  }
  return `${pct(perf.share_of_failing_drives)} of failing drives gave no warning at either level, so a clean result is not a guarantee.`;
};

const formatCount = (v) => (Number.isInteger(v) ? v.toLocaleString() : v.toFixed(1));

export const AlertTierBanner = ({ alert }) => {
  if (!alert) return null;
  const style = TIER_STYLE[alert.tier] || TIER_STYLE.NONE;
  const evidence = tierEvidence(alert.tier, alert.expected_performance);
  return (
    <div
      role="status"
      style={{
        border: `1px solid ${style.border}`,
        backgroundColor: style.bg,
        borderRadius: '8px',
        padding: '12px 14px',
        display: 'flex',
        flexDirection: 'column',
        gap: '6px',
      }}
    >
      <div style={{ display: 'flex', alignItems: 'center', gap: '10px', flexWrap: 'wrap' }}>
        <span aria-hidden="true" style={{ fontSize: '1.1rem', color: style.color }}>{style.icon}</span>
        <span style={{ fontSize: '1rem', fontWeight: 700, color: style.color }}>
          Alert level: {alert.label}
        </span>
        <span style={{ fontSize: '0.8rem', color: '#e2e8f0' }}>{TIER_ACTION[alert.tier]}</span>
      </div>
      <p style={{ margin: 0, fontSize: '0.8rem', color: '#cbd5e1' }}>{alert.reason}</p>
      {alert.changed_counters?.length > 0 && (
        <ul style={{ margin: 0, paddingLeft: '18px', fontSize: '0.76rem', color: '#cbd5e1' }}>
          {alert.changed_counters.map((c) => (
            <li key={c.feature}>
              {c.label}: {formatCount(c.first_value)} {'\u2192'} {formatCount(c.latest_value)}{' '}
              ({c.change >= 0 ? '+' : ''}{formatCount(c.change)})
              {c.last_change_date ? `, last change ${c.last_change_date}` : ''}
            </li>
          ))}
        </ul>
      )}
      {evidence && <p style={{ margin: 0, fontSize: '0.72rem', color: '#94a3b8' }}>{evidence}</p>}
    </div>
  );
};

const AlertSummary = ({ summary, tiers }) => {
  if (!summary) return null;
  const perf = tiers?.expected_performance || {};
  return (
    <div style={{ border: '1px solid #334155', borderRadius: '8px', padding: '12px 14px', display: 'flex', flexDirection: 'column', gap: '10px' }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: '10px', flexWrap: 'wrap' }}>
        <span style={{ fontSize: '0.85rem', fontWeight: 600, color: '#e2e8f0' }}>Upload result</span>
        {['URGENT', 'WATCH', 'NONE'].map((tier) => (
          <span
            key={tier}
            style={{ border: `1px solid ${TIER_STYLE[tier].border}`, borderRadius: '999px', padding: '2px 10px', fontSize: '0.75rem', color: '#e2e8f0' }}
          >
            <span aria-hidden="true" style={{ color: TIER_STYLE[tier].color, marginRight: '5px' }}>{TIER_STYLE[tier].icon}</span>
            {tier === 'NONE' ? 'No alert' : tier.charAt(0) + tier.slice(1).toLowerCase()}: {summary[tier] ?? 0}
          </span>
        ))}
        <span style={{ fontSize: '0.72rem', color: '#64748b' }}>Drives are listed most urgent first.</span>
      </div>
      {tiers?.definition && (
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '8px', fontSize: '0.74rem', color: '#94a3b8' }}>
          {['URGENT', 'WATCH'].map((tier) => (
            <div key={tier}>
              <span style={{ color: TIER_STYLE[tier].color, fontWeight: 600 }}>
                {tier === 'URGENT' ? 'Urgent' : 'Watch'}
              </span>
              {': '}{tiers.definition[tier]}
              {perf[tier] && (
                <> Precision {pct(perf[tier].precision)}, catches {pct(perf[tier].share_of_failing_drives)} of failing drives.</>
              )}
            </div>
          ))}
        </div>
      )}
      {tiers?.evaluation && <span style={{ fontSize: '0.68rem', color: '#64748b' }}>{tiers.evaluation}</span>}
    </div>
  );
};

const EvidenceAlignment = ({ entry }) => {
  const fleet = entry.fleet_evidence || {};
  const facts = [];
  if (fleet.matched_risk_difference_pp != null) {
    facts.push(`${fleet.matched_risk_difference_pp >= 0 ? '+' : ''}${fleet.matched_risk_difference_pp.toFixed(1)} pp matched ATT`);
  }
  if (fleet.matched_evidence_class) {
    facts.push(fleet.matched_evidence_class.replace(/_/g, ' ').toLowerCase());
  }
  const pathway = (fleet.temporal_pathways || [])[0];
  if (pathway && pathway.counterpart_factor_name) {
    const arrow = pathway.direction === 'outgoing' ? '\u2192' : '\u2190';
    facts.push(`PCMCI ${arrow} ${pathway.counterpart_factor_name}`);
  }
  if (fleet.integrated_classification) {
    facts.push(fleet.integrated_classification.replace(/_/g, ' ').toLowerCase());
  }
  if (facts.length === 0) {
    facts.push('model-only, no strong fleet-level alignment');
  }
  return (
    <span style={{ fontSize: '0.68rem', color: '#94a3b8' }}>
      {facts.join(' · ')}
    </span>
  );
};

export const UploadedHddAnalysis = ({ pred }) => {
  const ranking = pred.local_factor_ranking || [];
  const narrative = pred.local_root_cause_explanation;
  const primaryRisk = pred.risks['30d'] || {};
  const predictedClass = primaryRisk.flagged ? 'HIGH RISK (flagged)' : 'LOW RISK (not flagged)';
  const sufficiency = pred.sufficient_history || {};
  const historyOk = sufficiency['30d'];
  const [showDetail, setShowDetail] = useState(false);
  const [showResearch, setShowResearch] = useState(false);

  return (
    <div
      style={{
        border: '1px solid #1e40af',
        backgroundColor: 'rgba(30, 58, 138, 0.18)',
        borderRadius: '8px',
        padding: '14px',
        display: 'flex',
        flexDirection: 'column',
        gap: '12px',
      }}
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '8px' }}>
        <span style={{ fontSize: '0.9rem', fontWeight: 700, color: '#93c5fd' }}>
          Uploaded HDD Analysis
        </span>
        <span className="badge badge-blue" style={{ fontSize: '0.65rem' }}>
          Dynamic · This Drive Only
        </span>
      </div>

      <div className="evidence-metrics" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(130px, 1fr))' }}>
        <div className="evidence-metric-item">
          <span className="stat-label">Serial Number</span>
          <span className="stat-val" style={{ fontSize: '0.95rem' }}>{pred.serial_number}</span>
        </div>
        <div className="evidence-metric-item">
          <span className="stat-label">Observation Date</span>
          <span className="stat-val" style={{ fontSize: '0.95rem' }}>{pred.as_of_date}</span>
        </div>
        <div className="evidence-metric-item">
          <span className="stat-label">History Status</span>
          <span className="stat-val" style={{ fontSize: '0.95rem' }}>
            {pred.history_rows} rows
          </span>
          <span style={{ fontSize: '0.68rem', color: historyOk ? '#4ade80' : '#fbbf24' }}>
            {historyOk ? 'sufficient (30d)' : 'partial window'}
          </span>
        </div>
        <div className="evidence-metric-item">
          <span className="stat-label">Chance of failure (30d)</span>
          <span className="stat-val" style={{ fontSize: '0.95rem', color: primaryRisk.flagged ? '#f87171' : '#38bdf8' }}>
            {formatChance(primaryRisk.calibrated_percent ?? primaryRisk.risk_percent)}
          </span>
        </div>
        <div className="evidence-metric-item">
          <span className="stat-label">Model score / threshold</span>
          <span className="stat-val" style={{ fontSize: '0.95rem' }}>
            {primaryRisk.risk_probability != null ? primaryRisk.risk_probability.toFixed(4) : 'n/a'}
            {' / '}
            {primaryRisk.decision_threshold != null ? primaryRisk.decision_threshold.toFixed(4) : 'n/a'}
          </span>
        </div>
        <div className="evidence-metric-item">
          <span className="stat-label">Predicted Class</span>
          <span className="stat-val" style={{ fontSize: '0.8rem', color: primaryRisk.flagged ? '#f87171' : '#4ade80' }}>
            {predictedClass}
          </span>
        </div>
      </div>

      {narrative && (
        <div style={{ fontSize: '0.82rem', color: '#cbd5e1', lineHeight: 1.55 }}>
          <div style={{ fontWeight: 600, color: '#e2e8f0', marginBottom: '8px' }}>
            Local Risk-Factor Explanation
          </div>

          {/* Plain-language summary (default) */}
          {narrative.simple && (
            <div
              style={{
                backgroundColor: 'rgba(15, 23, 42, 0.6)',
                border: '1px solid #334155',
                borderRadius: '8px',
                padding: '12px 14px',
                display: 'flex',
                flexDirection: 'column',
                gap: '8px',
              }}
            >
              {[
                { label: 'Result', text: narrative.simple.headline, color: '#e2e8f0' },
                { label: 'Main reason', text: narrative.simple.reason, color: '#cbd5e1' },
              ].filter((part) => part.text).map((part) => (
                <div key={part.label}>
                  <div style={simpleLabelStyle}>{part.label}</div>
                  <p style={{ margin: 0, color: part.color }}>{part.text}</p>
                </div>
              ))}

              {(narrative.simple.support || narrative.simple.caveat) && (
                <div>
                  <button
                    type="button"
                    className="btn-retry"
                    aria-expanded={showResearch}
                    onClick={() => setShowResearch((v) => !v)}
                    style={{ fontSize: '0.72rem', padding: '4px 10px' }}
                  >
                    {showResearch ? 'Hide details' : 'More details'}
                  </button>

                  {showResearch && (
                    <div
                      style={{
                        display: 'flex',
                        flexDirection: 'column',
                        gap: '8px',
                        marginTop: '10px',
                      }}
                    >
                      {[
                        { label: 'Research backing', text: narrative.simple.support, color: '#93c5fd' },
                        { label: 'Important', text: narrative.simple.caveat, color: '#94a3b8' },
                      ].filter((part) => part.text).map((part) => (
                        <div key={part.label}>
                          <div style={simpleLabelStyle}>{part.label}</div>
                          <p style={{ margin: 0, color: part.color }}>{part.text}</p>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          {/* Technical detail (collapsed by default) */}
          <div style={{ marginTop: '10px' }}>
            <button
              type="button"
              className="btn-retry"
              onClick={() => setShowDetail((v) => !v)}
              style={{ fontSize: '0.72rem', padding: '4px 10px' }}
            >
              {showDetail ? 'Hide technical details' : 'Show technical details'}
            </button>

            {showDetail && (
              <div style={{ marginTop: '10px' }}>
                {[
                  { label: 'Risk Assessment', text: narrative.headline, color: '#e2e8f0' },
                  { label: 'Dominant Driver', text: narrative.dominant_driver, color: '#cbd5e1' },
                  { label: 'Fleet-Level Evidence Alignment', text: narrative.fleet_alignment, color: '#93c5fd' },
                  { label: 'Other Locally Important Factors', text: narrative.supporting_drivers, color: '#cbd5e1' },
                  { label: 'Scope & Limitations', text: narrative.scope, color: '#64748b' },
                ].filter((part) => part.text).map((part) => (
                  <div key={part.label} style={{ marginBottom: '10px' }}>
                    <div
                      style={{
                        fontSize: '0.68rem',
                        fontWeight: 700,
                        letterSpacing: '0.04em',
                        textTransform: 'uppercase',
                        color: '#64748b',
                        marginBottom: '3px',
                      }}
                    >
                      {part.label}
                    </div>
                    <p style={{ margin: 0, color: part.color }}>{part.text}</p>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}

      <div>
        <div style={{ fontWeight: 600, color: '#e2e8f0', fontSize: '0.82rem', marginBottom: '8px' }}>
          Local Risk-Factor Ranking (30d)
        </div>
        <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
          {ranking.slice(0, 8).map((entry) => {
            const increases = entry.local_direction === 'increases_risk';
            return (
              <div
                key={entry.factor_id}
                style={{
                  display: 'flex',
                  flexDirection: 'column',
                  gap: '3px',
                  padding: '6px 8px',
                  backgroundColor: 'rgba(15, 23, 42, 0.5)',
                  borderRadius: '6px',
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', gap: '10px', alignItems: 'baseline' }}>
                  <span style={{ fontSize: '0.8rem', color: '#e2e8f0' }}>
                    <span style={{ color: '#64748b', marginRight: '6px' }}>#{entry.local_rank}</span>
                    {entry.factor_name}
                  </span>
                  <span style={{ fontSize: '0.78rem', fontWeight: 600, color: increases ? '#f87171' : '#4ade80', whiteSpace: 'nowrap' }}>
                    {increases ? '▲' : '▼'} {entry.local_shap_share_pct.toFixed(1)}%
                  </span>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between', gap: '10px' }}>
                  <span style={{ fontSize: '0.68rem', color: '#94a3b8' }}>
                    {entry.dominant_smart_label} · {entry.dominant_metric}
                  </span>
                  <EvidenceAlignment entry={entry} />
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};

const SUFFICIENCY_STYLE = {
  insufficient: { label: 'Insufficient', color: '#fca5a5', bg: 'rgba(127, 29, 29, 0.35)', border: '#991b1b' },
  limited: { label: 'Limited', color: '#fcd34d', bg: 'rgba(120, 83, 9, 0.3)', border: '#a16207' },
  sufficient: { label: 'Enough', color: '#86efac', bg: 'rgba(20, 83, 45, 0.3)', border: '#166534' },
};

const sufficiencyTitle = (worst) =>
  worst === 'insufficient' ? 'Insufficient data for analysis' : 'Limited history: results less reliable';

const SufficiencyTable = ({ predictions }) => (
  <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.85rem' }}>
    <thead>
      <tr style={{ color: '#94a3b8', textAlign: 'left' }}>
        <th style={{ padding: '6px 8px' }}>Drive</th>
        <th style={{ padding: '6px 8px' }}>Days in last 30</th>
        <th style={{ padding: '6px 8px' }}>Data</th>
      </tr>
    </thead>
    <tbody>
      {predictions.map((p) => {
        const suff = p.data_sufficiency;
        const style = SUFFICIENCY_STYLE[suff.level];
        return (
          <tr key={p.serial_number} style={{ borderTop: '1px solid rgba(148, 163, 184, 0.2)' }}>
            <td style={{ padding: '6px 8px', fontFamily: 'monospace' }}>{p.serial_number}</td>
            <td style={{ padding: '6px 8px' }}>
              {suff.days_in_last_30} / {suff.recommended_days}
            </td>
            <td style={{ padding: '6px 8px' }}>
              <span style={{ color: style.color, background: style.bg, border: `1px solid ${style.border}`, borderRadius: '999px', padding: '1px 10px', fontSize: '0.78rem', fontWeight: 600 }}>
                {style.label}
              </span>
            </td>
          </tr>
        );
      })}
    </tbody>
  </table>
);

const DataSufficiencyModal = ({ result, open, onClose, onUploadAnother }) => {
  const summary = result?.data_sufficiency_summary;
  if (!summary) return null;
  const short = result.predictions.filter((p) => p.data_sufficiency.level !== 'sufficient');
  const insufficient = summary.worst === 'insufficient';
  return (
    <Modal
      open={open}
      onClose={onClose}
      title={sufficiencyTitle(summary.worst)}
      footer={(
        <>
          <Button variant="ghost" size="sm" onClick={onUploadAnother}>Upload another file</Button>
          <Button size="sm" onClick={onClose}>View results anyway</Button>
        </>
      )}
    >
      <p style={{ marginTop: 0 }}>
        {insufficient
          ? 'This file does not contain enough daily readings for a reliable analysis. '
          : 'This file has less than a full month of daily readings. '}
        The model judges a drive by how its SMART values change over the last 7, 14 and 30 days.
        With {insufficient ? 'only a few days' : 'a partial month'}, it {insufficient ? 'cannot see those trends' : 'sees only part of those trends'}
        {' '}and the risk shown may be misleading.
      </p>
      <SufficiencyTable predictions={short} />
      <p style={{ marginBottom: 0, color: '#94a3b8', fontSize: '0.85rem' }}>
        Keep the HDD Data Collector running until it shows {summary.recommended_days} of{' '}
        {summary.recommended_days} days, then export the CSV again.
        {short.length < result.predictions.length && ' Drives not listed have enough data.'}
      </p>
    </Modal>
  );
};

const DataSufficiencyBanner = ({ result, onDetails }) => {
  const summary = result?.data_sufficiency_summary;
  if (!summary || summary.worst === 'sufficient') return null;
  const style = SUFFICIENCY_STYLE[summary.worst];
  const count = summary.insufficient + summary.limited;
  return (
    <div role="alert" style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '12px', flexWrap: 'wrap', backgroundColor: style.bg, border: `1px solid ${style.border}`, borderRadius: '8px', padding: '10px 14px', color: style.color, fontSize: '0.85rem' }}>
      <span>
        <strong>{sufficiencyTitle(summary.worst)}.</strong>{' '}
        {count} of {result.predictions.length} drive(s) have less than {summary.recommended_days} days of readings.
      </span>
      <button type="button" onClick={onDetails} style={{ background: 'none', border: 'none', color: style.color, textDecoration: 'underline', cursor: 'pointer', fontSize: '0.85rem', padding: 0 }}>
        Details
      </button>
    </div>
  );
};

const PredictPanel = ({ onPredictionChange }) => {
  const [file, setFile] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [showDataModal, setShowDataModal] = useState(false);
  const fileInputRef = useRef(null);

  useEffect(() => {
    if (onPredictionChange) {
      onPredictionChange(Boolean(result && result.predictions?.length));
    }
  }, [result, onPredictionChange]);

  const onFileChange = (e) => {
    setFile(e.target.files?.[0] || null);
    setResult(null);
    setError(null);
  };

  const onPredict = async () => {
    if (!file) {
      setError('Choose a CSV file first.');
      return;
    }
    setUploading(true);
    setError(null);
    setResult(null);
    try {
      const data = await predictComponent3Csv(file);
      setResult(data);
      if (data?.data_sufficiency_summary && data.data_sufficiency_summary.worst !== 'sufficient') {
        setShowDataModal(true);
      }
    } catch (err) {
      const detail = err?.response?.data?.detail;
      setError(typeof detail === 'string' ? detail : err.message || 'Prediction failed.');
    } finally {
      setUploading(false);
    }
  };

  const uploadAnother = () => {
    setShowDataModal(false);
    setResult(null);
    setFile(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
      fileInputRef.current.click();
    }
  };

  return (
    <div>
      <DataSufficiencyModal
        result={result}
        open={showDataModal}
        onClose={() => setShowDataModal(false)}
        onUploadAnother={uploadAnother}
      />
      <div className="section-header">
        <h2 className="section-title">Interactive Failure Prediction</h2>
        <span className="badge badge-blue">CSV Upload · Live Model · Dynamic</span>
      </div>

      <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
        <p style={{ fontSize: '0.8rem', color: '#94a3b8', margin: 0 }}>
          Upload a drive history CSV to run a fully dynamic per-drive analysis: risk scoring, local SHAP,
          local risk-factor ranking, local explanation narrative, and the single-HDD prediction
          dashboard (local factor evidence bars and the dynamic leading-indicator pathway for this drive).
          Fleet-level research evidence (PCMCI, matched ATT, evidence catalog, figures) is static and is
          reused read-only — it is never recomputed by an upload.
        </p>
        <div style={{ display: 'flex', alignItems: 'center', gap: '14px', flexWrap: 'wrap' }}>
          <input ref={fileInputRef} type="file" accept=".csv" onChange={onFileChange} style={{ color: '#cbd5e1', fontSize: '0.85rem' }} />
          <button
            className="btn-retry"
            onClick={onPredict}
            disabled={uploading}
            style={{ opacity: uploading ? 0.6 : 1 }}
          >
            {uploading ? 'Scoring…' : 'Predict Failure Risk'}
          </button>
          {file && (
            <span style={{ fontSize: '0.8rem', color: '#94a3b8' }}>
              {file.name} ({(file.size / 1024).toFixed(1)} KB)
            </span>
          )}
        </div>

        <p style={{ fontSize: '0.78rem', color: '#94a3b8', margin: 0 }}>
          CSV columns: <code style={{ color: '#cbd5e1' }}>serial_number</code>,{' '}
          <code style={{ color: '#cbd5e1' }}>date</code>, plus any of the 16 raw SMART columns
          (<code style={{ color: '#cbd5e1' }}>smart_5_raw</code>,{' '}
          <code style={{ color: '#cbd5e1' }}>smart_187_raw</code>, …). One row per drive per day;
          30+ days of history recommended. Up to 25 drives per upload. Risk is scored for the most
          recent day of each drive.
        </p>

        {error && (
          <div style={{ backgroundColor: 'rgba(127, 29, 29, 0.35)', border: '1px solid #991b1b', borderRadius: '8px', padding: '10px 14px', color: '#fca5a5', fontSize: '0.85rem' }}>
            {error}
          </div>
        )}

        <DataSufficiencyBanner result={result} onDetails={() => setShowDataModal(true)} />

        {result?.predictions?.length > 0 && (
          <AlertSummary summary={result.alert_summary} tiers={result.alert_tiers} />
        )}

        {result?.predictions?.map((pred) => (
          <div
            key={pred.serial_number}
            style={{ backgroundColor: 'rgba(15, 23, 42, 0.6)', border: '1px solid #334155', borderRadius: '8px', padding: '16px', display: 'flex', flexDirection: 'column', gap: '12px' }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '8px' }}>
              <div style={{ fontSize: '1rem', fontWeight: 600, color: '#38bdf8' }}>{pred.serial_number}</div>
              <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
                <span className="badge badge-purple" style={{ fontSize: '0.7rem' }}>As of {pred.as_of_date}</span>
                <span className="badge badge-blue" style={{ fontSize: '0.7rem' }}>{pred.history_rows} days history</span>
              </div>
            </div>

            <AlertTierBanner alert={pred.alert} />

            <div className="evidence-metrics" style={{ gridTemplateColumns: '1fr' }}>
              {HORIZONS.map((h) => (
                <RiskCard key={h} horizon={h} risk={pred.risks[h]} />
              ))}
            </div>

            <UploadedHddAnalysis pred={pred} />

            <UploadedHddVisualAnalysis pred={pred} />

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '12px' }}>
              {pred.top_factors_by_horizon.map((entry) => (
                <div key={entry.horizon} style={{ fontSize: '0.78rem' }}>
                  <div style={{ color: '#e2e8f0', fontWeight: 600, marginBottom: '6px' }}>
                    Top drivers · {entry.horizon}
                  </div>
                  {entry.top_factors.slice(0, 3).map((factor) => (
                    <div key={factor.feature} style={{ display: 'flex', justifyContent: 'space-between', gap: '8px', padding: '2px 0', color: '#cbd5e1' }}>
                      <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                        {parseFeature(factor.feature)}
                      </span>
                      <span style={{ color: factor.shap_value >= 0 ? '#f87171' : '#4ade80', fontWeight: 600, whiteSpace: 'nowrap' }}>
                        {factor.shap_value >= 0 ? '▲' : '▼'} {Math.abs(factor.shap_value).toFixed(2)}
                      </span>
                    </div>
                  ))}
                </div>
              ))}
            </div>

            <div style={{ fontSize: '0.8rem', color: '#94a3b8', borderTop: '1px solid #334155', paddingTop: '10px', display: 'flex', flexDirection: 'column', gap: '4px' }}>
              {pred.causal_context.map((note, idx) => (
                <p key={idx} style={{ margin: 0 }}>{note}</p>
              ))}
            </div>

            {pred.warnings.length > 0 && (
              <div style={{ fontSize: '0.78rem', color: '#fbbf24' }}>
                {pred.warnings.map((w, idx) => (
                  <p key={idx} style={{ margin: 0 }}>⚠ {w}</p>
                ))}
              </div>
            )}
          </div>
        ))}

        {result?.model_info && (
          <div style={{ fontSize: '0.75rem', color: '#64748b', borderTop: '1px solid #334155', paddingTop: '8px', display: 'flex', flexDirection: 'column', gap: '4px' }}>
            <span>
              {result.model_info.model} · {result.model_info.features} features · thresholds from validation best-F1.{' '}
              {result.model_info.note}
            </span>
            {result.model_info.dynamic_scope && (
              <span>
                <strong style={{ color: '#94a3b8' }}>Dynamic:</strong> {result.model_info.dynamic_scope}{' '}
                <strong style={{ color: '#94a3b8' }}>Static:</strong> {result.model_info.static_scope}
              </span>
            )}
          </div>
        )}
      </div>
    </div>
  );
};

export default PredictPanel;
