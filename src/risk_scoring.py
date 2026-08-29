from __future__ import annotations

from typing import Any
import pandas as pd

# Phase 5 exact validated lookup tables
ATTACK_SEVERITY = {
    "Worms": 95,
    "Backdoor": 90,
    "Shellcode": 85,
    "Exploits": 80,
    "DoS": 70,
    "Generic": 55,
    "Analysis": 45,
    "Fuzzers": 40,
    "Reconnaissance": 30,
}

CLASS_RELIABILITY = {
    "Generic": 1.0,
    "Exploits": 1.0,
    "Fuzzers": 0.9,
    "DoS": 0.9,
    "Reconnaissance": 0.85,
    "Analysis": 0.6,
    "Backdoor": 0.55,
    "Shellcode": 0.45,
    "Worms": 0.25,
}

# Phase 5 reliability cap constants
RELIABILITY_CAP_THRESHOLD = 0.6
CAPPED_MAX_SCORE = 65


def compute_risk_score(
    detection_confidence: float,
    attack_type: str,
    classifier_confidence: float,
) -> float:
    """Compute the validated Phase 5 V2 risk score."""
    severity = ATTACK_SEVERITY.get(attack_type, 50)
    reliability = CLASS_RELIABILITY.get(attack_type, 0.5)

    detection_component = detection_confidence * 25
    severity_component = (severity / 100) * 35
    confidence_component = classifier_confidence * reliability * 40

    raw_score = detection_component + severity_component + confidence_component

    # Exact Phase 5 reliability cap
    if reliability < RELIABILITY_CAP_THRESHOLD:
        raw_score = min(raw_score, CAPPED_MAX_SCORE)

    return round(min(raw_score, 100), 2)


def calculate_severity_cutoffs(risk_scores: pd.Series) -> dict[str, float]:
    """Calculate percentile-based severity thresholds (Critical=90th, High=65th, Medium=30th)."""
    if risk_scores.empty:
        raise ValueError("Cannot calculate severity cutoffs from empty scores.")

    return {
        "critical": risk_scores.quantile(0.90),
        "high": risk_scores.quantile(0.65),
        "medium": risk_scores.quantile(0.30),
    }


def score_to_severity_calibrated(
    score: float,
    attack_type: str,
    critical_cutoff: float,
    high_cutoff: float,
    medium_cutoff: float,
) -> str:
    """Assign severity using Phase 5 calibrated rules with hard ceiling for low-reliability classes."""
    reliability = CLASS_RELIABILITY.get(attack_type, 0.5)

    # Exact Phase 5 hard severity ceiling: low-reliability classes (reliability < 0.6) can NEVER receive High/Critical
    if reliability < RELIABILITY_CAP_THRESHOLD:
        return "Medium" if score >= medium_cutoff else "Low"

    if score >= critical_cutoff:
        return "Critical"
    elif score >= high_cutoff:
        return "High"
    elif score >= medium_cutoff:
        return "Medium"
    else:
        return "Low"


def score_predictions(predictions_df: pd.DataFrame) -> pd.DataFrame:
    """Apply the complete Phase 5 risk-scoring logic to the output of predict.py."""
    required_columns = {
        "detection",
        "detection_confidence",
        "predicted_attack_type",
        "classifier_confidence",
    }

    missing_columns = required_columns - set(predictions_df.columns)
    if missing_columns:
        raise KeyError(f"Missing required prediction columns: {sorted(missing_columns)}")

    if predictions_df.empty:
        result = predictions_df.copy()
        result["reliability"] = pd.Series(dtype=float, index=result.index)
        result["risk_score"] = pd.Series(dtype=float, index=result.index)
        result["severity"] = pd.Series(dtype=object, index=result.index)
        return result

    scored = predictions_df.copy()
    scored["reliability"] = pd.NA
    scored["risk_score"] = 0.0
    scored["severity"] = "Low"

    attack_mask = scored["detection"] == "Attack"

    # Compute risk scores for Attack predictions
    for idx in scored.index[attack_mask]:
        attack_type = scored.at[idx, "predicted_attack_type"]
        reliability = CLASS_RELIABILITY.get(attack_type, 0.5)

        scored.at[idx, "reliability"] = reliability
        scored.at[idx, "risk_score"] = compute_risk_score(
            detection_confidence=float(scored.at[idx, "detection_confidence"]),
            attack_type=attack_type,
            classifier_confidence=float(scored.at[idx, "classifier_confidence"]),
        )

    attack_scores = scored.loc[attack_mask, "risk_score"]
    if len(attack_scores) == 0:
        return scored

    cutoffs = calculate_severity_cutoffs(attack_scores)
    critical_cutoff = cutoffs["critical"]
    high_cutoff = cutoffs["high"]
    medium_cutoff = cutoffs["medium"]

    # Assign calibrated severity levels
    for idx in scored.index[attack_mask]:
        scored.at[idx, "severity"] = score_to_severity_calibrated(
            score=float(scored.at[idx, "risk_score"]),
            attack_type=scored.at[idx, "predicted_attack_type"],
            critical_cutoff=critical_cutoff,
            high_cutoff=high_cutoff,
            medium_cutoff=medium_cutoff,
        )

    return scored


def validate_reliability_caps(scored_df: pd.DataFrame) -> None:
    """Reproduce Phase 5 safety assertions for low-reliability class caps."""
    capped_classes = [
        class_name
        for class_name, reliability in CLASS_RELIABILITY.items()
        if reliability < RELIABILITY_CAP_THRESHOLD
    ]

    capped_rows = scored_df[scored_df["predicted_attack_type"].isin(capped_classes)]
    if len(capped_rows) == 0:
        return

    critical_capped_rows = capped_rows[capped_rows["severity"] == "Critical"]
    high_capped_rows = capped_rows[capped_rows["severity"] == "High"]

    assert len(critical_capped_rows) == 0, "ERROR: Low-reliability class assigned Critical severity."
    assert len(high_capped_rows) == 0, "ERROR: Low-reliability class assigned High severity."
    assert capped_rows["risk_score"].max() <= CAPPED_MAX_SCORE, "ERROR: Reliability risk-score cap violated."


if __name__ == "__main__":
    print("=" * 70)
    print("CipherMind risk_scoring.py smoke test")
    print("=" * 70)

    print("\nAttack severity:", ATTACK_SEVERITY)
    print("\nClass reliability:", CLASS_RELIABILITY)

    test_score = compute_risk_score(
        detection_confidence=0.95,
        attack_type="Exploits",
        classifier_confidence=0.90,
    )
    print("\nTest Exploits score:", test_score)

    capped_test_score = compute_risk_score(
        detection_confidence=1.0,
        attack_type="Worms",
        classifier_confidence=1.0,
    )
    print("Test Worms score:", capped_test_score)
    assert capped_test_score <= CAPPED_MAX_SCORE

    print("\n✓ Risk-score formula test passed.")
    print("✓ Reliability cap test passed.")