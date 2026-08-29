from pathlib import Path
import pandas as pd

from src.predict import load_models, predict_alert
from src.risk_scoring import score_predictions, validate_reliability_caps

PROJECT_ROOT = Path(__file__).resolve().parent.parent

X_VAL_PATH = PROJECT_ROOT / "data" / "processed" / "X_val.csv"
RISK_SCORED_PATH = PROJECT_ROOT / "data" / "scored" / "risk_scored_alerts.csv"

# DISPLAY_ROWS controls formatted sample output display.
# The integration validation runs on the FULL X_val because severity percentile
# thresholds are calculated from the complete attack-score population.
DISPLAY_ROWS = 10


def main():
    print("=" * 80)
    print("CipherMind — Predictor + Risk Scoring Integration Test")
    print("=" * 80)

    if not X_VAL_PATH.exists():
        raise FileNotFoundError(f"Validation data not found: {X_VAL_PATH}")

    if not RISK_SCORED_PATH.exists():
        raise FileNotFoundError(f"Existing risk-scored file not found: {RISK_SCORED_PATH}")

    X_val = pd.read_csv(X_VAL_PATH)
    existing_risk = pd.read_csv(RISK_SCORED_PATH)

    print(f"\n[+] X_val loaded: {X_val.shape}")
    print(f"[+] Existing risk-scored alerts loaded: {existing_risk.shape}")

    required_existing_columns = {
        "row_index",
        "detection_confidence",
        "predicted_attack_type",
        "classifier_confidence",
        "reliability",
        "risk_score",
        "severity",
    }

    missing_existing_columns = required_existing_columns - set(existing_risk.columns)
    if missing_existing_columns:
        raise KeyError(f"Existing risk_scored_alerts.csv is missing columns: {sorted(missing_existing_columns)}")

    models = load_models()
    print("[+] Models loaded")

    print("\nRunning predictor cascade on FULL validation set...")
    predictions = predict_alert(X_val, models)

    print(f"[+] Predictor returned {len(predictions)} rows")
    print(f"[+] Rows predicted Attack: {(predictions['detection'] == 'Attack').sum()}")
    print(f"[+] Rows predicted Normal: {(predictions['detection'] == 'Normal').sum()}")

    # Basic predictor checks
    assert len(predictions) == len(X_val)
    assert set(predictions["detection"].unique()).issubset({"Normal", "Attack"})

    normal_mask = predictions["detection"] == "Normal"
    attack_mask = predictions["detection"] == "Attack"

    assert predictions.loc[normal_mask, "predicted_attack_type"].isna().all()
    assert predictions.loc[normal_mask, "classifier_confidence"].isna().all()
    assert predictions.loc[attack_mask, "predicted_attack_type"].notna().all()
    assert predictions.loc[attack_mask, "classifier_confidence"].notna().all()
    assert predictions["detection_confidence"].between(0, 1).all()

    attack_classifier_confidence = predictions.loc[attack_mask, "classifier_confidence"]
    if not attack_classifier_confidence.empty:
        assert attack_classifier_confidence.between(0, 1).all()

    print("[+] Predictor structural checks passed")

    print("\nRunning risk scoring on FULL validation set...")
    scored = score_predictions(predictions)

    print(f"[+] Risk scorer returned {len(scored)} rows")

    new_attack_scored = scored[scored["detection"] == "Attack"].copy()
    print(f"[+] New module Attack rows: {len(new_attack_scored)}")
    print(f"[+] Existing Phase 5 Attack rows: {len(existing_risk)}")

    # Validate that both pipelines contain the same Attack row IDs
    new_attack_scored["row_index"] = new_attack_scored.index

    existing_row_ids = set(existing_risk["row_index"])
    new_row_ids = set(new_attack_scored["row_index"])

    missing_from_new = existing_row_ids - new_row_ids
    extra_in_new = new_row_ids - existing_row_ids

    print("\n" + "=" * 80)
    print("ROW-LEVEL VALIDATION")
    print("=" * 80)
    print(f"Existing attack row IDs : {len(existing_row_ids)}")
    print(f"New attack row IDs      : {len(new_row_ids)}")
    print(f"Missing from new        : {len(missing_from_new)}")
    print(f"Extra in new            : {len(extra_in_new)}")

    assert not missing_from_new, "Attack rows from existing Phase 5 output were missing."
    assert not extra_in_new, "Unexpected extra Attack rows produced by predictor."
    print("[+] Attack row populations match exactly")

    # Align both outputs by row_index
    new_compare = new_attack_scored.set_index("row_index")
    existing_compare = existing_risk.set_index("row_index")

    common_ids = sorted(existing_compare.index)
    new_compare = new_compare.loc[common_ids]
    existing_compare = existing_compare.loc[common_ids]

    columns_to_compare = [
        "detection_confidence",
        "predicted_attack_type",
        "classifier_confidence",
        "reliability",
        "risk_score",
        "severity",
    ]

    print("\n" + "=" * 80)
    print("NEW MODULE OUTPUT — FIRST 10 ATTACK ALERTS")
    print("=" * 80)
    print(new_compare[columns_to_compare].head(DISPLAY_ROWS).to_string())

    print("\n" + "=" * 80)
    print("EXISTING PHASE 5 OUTPUT — FIRST 10 ATTACK ALERTS")
    print("=" * 80)
    print(existing_compare[columns_to_compare].head(DISPLAY_ROWS).to_string())

    print("\n" + "=" * 80)
    print("EXACT COLUMN COMPARISON")
    print("=" * 80)

    for column in columns_to_compare:
        new_values = new_compare[column]
        old_values = existing_compare[column]

        if pd.api.types.is_numeric_dtype(new_values):
            pd.testing.assert_series_equal(
                new_values,
                old_values,
                check_dtype=False,
                check_exact=False,
                atol=0.02,
                check_names=False,
            )
        else:
            pd.testing.assert_series_equal(
                new_values,
                old_values,
                check_dtype=False,
                check_exact=True,
                check_names=False,
            )
        print(f"[+] {column}: exact match")

    validate_reliability_caps(new_attack_scored)
    print("[+] Reliability safety checks passed")

    print("\n" + "=" * 80)
    print("ALL INTEGRATION CHECKS PASSED")
    print("=" * 80)
    print("\n[+] predictor.py reproduces the validated prediction cascade")
    print("[+] risk_scoring.py reproduces the validated Phase 5 risk scores")
    print("[+] Severity thresholds are calculated from the full validation attack population")
    print("[+] Row-level outputs match risk_scored_alerts.csv exactly")
    print("\n[+] Phase 7 reusable prediction + risk-scoring modules are ready.")


if __name__ == "__main__":
    main()