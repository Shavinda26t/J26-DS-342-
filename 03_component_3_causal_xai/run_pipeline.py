"""Run the Component 3 pipeline in order.

Every step is a script in scripts/. Steps run one after another with the
same Python interpreter, and the run stops at the first failure so later
steps never read stale outputs.

Examples
--------
    python run_pipeline.py --list                 # show the steps
    python run_pipeline.py                        # full run
    python run_pipeline.py --from 09b --to 16e    # retrain and re-evaluate
    python run_pipeline.py --from 13a             # rebuild the dashboard payloads
    python run_pipeline.py --only 16e             # one step
    python run_pipeline.py --from 09b --dry-run   # print what would run
    python run_pipeline.py --with-optional        # include comparison scripts
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

COMPONENT_ROOT = Path(__file__).resolve().parent
SCRIPTS_DIR = COMPONENT_ROOT / "scripts"
LOG_DIR = COMPONENT_ROOT / "logs"

# (step id, script file, stage, optional)
# Order matters: a step may read any output written by a step above it.
STEPS: list[tuple[str, str, str, bool]] = [
    # Stage 1-2: data audit, preprocessing, labels
    ("01", "01_dataset_audit.py", "data", False),
    ("03", "03_smart_attribute_audit.py", "data", False),
    ("03b", "03b_q3_model_check.py", "data", False),
    ("03c", "03c_q3_smart_compatibility.py", "data", False),
    ("04b", "04b_data_preprocessing_q3_q4.py", "data", False),
    ("06b", "06b_failure_horizon_labels_q3_q4.py", "data", False),
    ("06c", "06c_validate_failure_events.py", "data", False),
    ("06d", "06d_remove_anomalous_drives.py", "data", False),
    # Stage 3: temporal features and splits
    ("07a", "07a_temporal_continuity_audit.py", "features", False),
    ("07b", "07b_combined_duplicate_smart_check.py", "features", False),
    ("07c", "07c_temporal_feature_engineering_q3_q4.py", "features", False),
    ("08a", "08a_split_readiness_audit.py", "features", False),
    ("08b", "08b_create_event_aware_splits.py", "features", False),
    ("08c", "08c_feature_leakage_audit.py", "features", False),
    # Stage 4: 30-day reference model and its evaluation
    ("09a", "09a_reference_model_readiness.py", "model", False),
    ("09b", "09b_train_xgboost_reference.py", "model", False),
    ("09c", "09c_tune_xgboost_30d.py", "model", True),
    ("14", "14_reference_model_metrics_by_month.py", "model", False),
    ("14b", "14b_reference_model_operational_report.py", "model", False),
    ("16c", "16c_recall_tradeoff_30d.py", "model", False),
    ("16d", "16d_recall_tradeoff_figure.py", "model", False),
    ("16e", "16e_calibration_30d.py", "model", False),
    ("15", "15_retrain_reference_early_stopping.py", "model", True),
    # Stage 5: SHAP
    ("10a", "10a_global_shap_30d.py", "shap", False),
    ("10b", "10b_local_shap_30d.py", "shap", False),
    ("16b", "16b_shap_stability_30d.py", "shap", False),
    # Stage 6: PCMCI temporal discovery
    ("11a", "11a_prepare_causal_dataset.py", "pcmci", False),
    ("11b", "11b_finalize_causal_variables.py", "pcmci", False),
    ("11c", "11c_panel_causal_readiness_audit.py", "pcmci", False),
    ("11d", "11d_prepare_pcmci_panel.py", "pcmci", False),
    ("11e", "11e_run_pcmci_pilot.py", "pcmci", False),
    ("11f", "11f_pcmci_stability.py", "pcmci", False),
    # Stage 7: matched causal effect
    ("12a", "12a_failure_causal_effect_readiness.py", "matching", False),
    ("12b", "12b_prepare_pretreatment_cohort.py", "matching", False),
    ("12c", "12c_propensity_overlap_balance.py", "matching", False),
    ("12f", "12f_history_corrected_incident_matching.py", "matching", False),
    ("12g", "12g_estimate_matched_att.py", "matching", False),
    ("12h", "12h_clustered_att_robustness.py", "matching", False),
    ("16a", "16a_matched_att_sensitivity.py", "matching", False),
    ("16f", "16f_placebo_dose_response.py", "matching", False),
    # Stage 8: evidence integration and export for the backend
    ("13a", "13a_evidence_source_audit.py", "evidence", False),
    ("13b", "13b_create_canonical_factor_mapping.py", "evidence", False),
    ("13c", "13c_global_shap_factor_aggregation.py", "evidence", False),
    ("13d", "13d_pcmci_temporal_evidence_aggregation.py", "evidence", False),
    ("13e", "13e_matched_att_evidence_standardization.py", "evidence", False),
    ("13f", "13f_integrated_leading_indicator_evidence.py", "evidence", False),
    ("13g", "13g_final_c3_visualizations.py", "evidence", False),
    ("13h", "13h_local_leading_indicator_explanations.py", "evidence", False),
    ("13i", "13i_export_api_dashboard_payloads.py", "evidence", False),
]

STEP_IDS = [s[0] for s in STEPS]


def _index(step_id: str) -> int:
    key = step_id.lower()
    if key not in STEP_IDS:
        raise SystemExit(
            f"Unknown step '{step_id}'. Run with --list to see the step ids."
        )
    return STEP_IDS.index(key)


def select_steps(
    start: str | None = None,
    end: str | None = None,
    only: list[str] | None = None,
    with_optional: bool = False,
) -> list[tuple[str, str, str, bool]]:
    """Return the steps to run, in pipeline order."""
    if only:
        wanted = {_index(s) for s in only}
        # Steps named with --only always run, optional or not.
        return [STEPS[i] for i in sorted(wanted)]
    lo = _index(start) if start else 0
    hi = _index(end) if end else len(STEPS) - 1
    if lo > hi:
        raise SystemExit(f"--from {start} comes after --to {end} in the pipeline.")
    return [
        step for step in STEPS[lo : hi + 1] if with_optional or not step[3]
    ]


def _print_list() -> None:
    stage = None
    for step_id, script, step_stage, optional in STEPS:
        if step_stage != stage:
            stage = step_stage
            print(f"\n[{stage}]")
        flag = "  (optional, needs --with-optional)" if optional else ""
        print(f"  {step_id:<4} {script}{flag}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the Component 3 pipeline in order.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Examples", 1)[1],
    )
    parser.add_argument("--list", action="store_true", help="list the steps and exit")
    parser.add_argument("--from", dest="start", metavar="STEP", help="first step to run, e.g. 09b")
    parser.add_argument("--to", dest="end", metavar="STEP", help="last step to run, e.g. 13i")
    parser.add_argument("--only", nargs="+", metavar="STEP", help="run just these steps")
    parser.add_argument("--with-optional", action="store_true",
                        help="include the optional comparison scripts (09c, 15)")
    parser.add_argument("--dry-run", action="store_true", help="print the steps without running them")
    args = parser.parse_args(argv)

    if args.list:
        _print_list()
        return 0
    if args.only and (args.start or args.end):
        parser.error("--only cannot be combined with --from/--to")

    steps = select_steps(args.start, args.end, args.only, args.with_optional)
    if args.dry_run:
        for step_id, script, _, _ in steps:
            print(f"{step_id:<4} {script}")
        return 0

    LOG_DIR.mkdir(exist_ok=True)
    log_path = LOG_DIR / f"pipeline_{datetime.now():%Y%m%d_%H%M%S}.log"
    started = time.time()
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"python {sys.version.split()[0]}\nsteps: {' '.join(s[0] for s in steps)}\n")
        for n, (step_id, script, _, _) in enumerate(steps, 1):
            print(f"[{n}/{len(steps)}] {step_id} {script}", flush=True)
            t0 = time.time()
            result = subprocess.run([sys.executable, str(SCRIPTS_DIR / script)], cwd=COMPONENT_ROOT)
            took = time.time() - t0
            log.write(f"{step_id}\t{script}\texit={result.returncode}\t{took:.1f}s\n")
            log.flush()
            if result.returncode != 0:
                print(
                    f"\nStep {step_id} failed (exit {result.returncode}) after {took:.0f}s. "
                    f"Fix it, then resume with: python run_pipeline.py --from {step_id}",
                    file=sys.stderr,
                )
                return result.returncode
            print(f"      done in {took:.0f}s", flush=True)
    print(f"\nAll {len(steps)} steps finished in {(time.time() - started) / 60:.1f} min. Log: {log_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
