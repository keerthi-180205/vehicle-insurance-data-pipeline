"""
Checks a batch of new customer data for drift and retrains the model when drift is found.

    python monitor.py --current new_batch.csv
    python monitor.py --current new_batch.csv --reference reference.csv --check-only
"""
import argparse

from src.pipline.monitoring_pipeline import MonitoringPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect data drift and retrain when it is found.")
    parser.add_argument("--current", required=True, help="CSV file with the new data to check")
    parser.add_argument("--reference", help="local reference CSV (default: the one stored in S3 with the model)")
    parser.add_argument("--check-only", action="store_true", help="report drift without retraining")
    args = parser.parse_args()

    pipeline = MonitoringPipeline()
    drift, pushed = pipeline.run_pipeline(current_path=args.current, reference_path=args.reference,
                                          retrain=not args.check_only)
    threshold = pipeline.data_drift_config.column_threshold

    print(f"\n{'Column':<24}{'Distance':>10}   Drifted")
    for column, score in drift.column_scores.items():
        print(f"{column:<24}{score:>10.3f}   {'yes' if score >= threshold else 'no'}")
    print(f"\n{len(drift.drifted_columns)} of {len(drift.column_scores)} columns drifted "
          f"({drift.drifted_share:.0%}). Retraining threshold: {pipeline.data_drift_config.share_threshold:.0%}.")
    print(f"Report: {drift.report_file_path}")

    if not drift.drift_detected:
        print("Result: no significant drift, so no retraining is needed.")
    elif args.check_only:
        print("Result: drift detected. Retraining skipped because of --check-only.")
    elif pushed is not None:
        print("Result: drift detected. The retrained model was accepted and pushed to S3.")
    else:
        print("Result: drift detected. The retrained model was not better, so the current model stays.")


if __name__ == "__main__":
    main()
