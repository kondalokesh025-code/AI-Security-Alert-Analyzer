from pathlib import Path
from typing import Dict

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = PROJECT_ROOT / "models"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

BINARY_MODEL_PATH = MODEL_DIR / "binary_detector_xgboost.pkl"
MULTICLASS_MODEL_PATH = MODEL_DIR / "attack_classifier_xgboost.pkl"
LABEL_ENCODER_PATH = MODEL_DIR / "attack_label_encoder.pkl"

TRAIN_FEATURES_PATH = PROCESSED_DIR / "X_train.csv"


def load_models() -> Dict[str, object]:
    """Load the trained CipherMind binary detector, multiclass classifier, and label encoder."""
    required_files = [
        BINARY_MODEL_PATH,
        MULTICLASS_MODEL_PATH,
        LABEL_ENCODER_PATH,
    ]

    missing = [str(path) for path in required_files if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing model artifacts:\n" + "\n".join(missing))

    binary_model = joblib.load(BINARY_MODEL_PATH)
    multiclass_model = joblib.load(MULTICLASS_MODEL_PATH)
    label_encoder = joblib.load(LABEL_ENCODER_PATH)

    return {
        "binary_model": binary_model,
        "multiclass_model": multiclass_model,
        "label_encoder": label_encoder,
    }


def _load_training_feature_columns() -> list[str]:
    """Load the exact feature order used during model training."""
    if not TRAIN_FEATURES_PATH.exists():
        raise FileNotFoundError(f"Training feature file not found: {TRAIN_FEATURES_PATH}")

    X_train = pd.read_csv(TRAIN_FEATURES_PATH)
    return X_train.columns.tolist()


def _align_features(row_df: pd.DataFrame) -> pd.DataFrame:
    """Align incoming preprocessed data to the exact training schema."""
    if not isinstance(row_df, pd.DataFrame):
        raise TypeError("row_df must be a pandas DataFrame.")

    training_columns = _load_training_feature_columns()
    aligned = row_df.reindex(columns=training_columns, fill_value=0)
    return aligned


def predict_alert(
    row_df: pd.DataFrame,
    models: Dict[str, object],
) -> pd.DataFrame:
    """
    Run the complete CipherMind prediction cascade.

    Parameters
    ----------
    row_df : pd.DataFrame
        One or more already-preprocessed rows.
    models : dict
        Output of load_models().

    Returns
    -------
    pd.DataFrame
        Results dataframe with detection, detection_confidence, predicted_attack_type,
        and classifier_confidence columns.
    """
    required_model_keys = {"binary_model", "multiclass_model", "label_encoder"}
    missing_keys = required_model_keys - models.keys()
    if missing_keys:
        raise KeyError(f"Missing model keys: {sorted(missing_keys)}")

    if row_df.empty:
        return pd.DataFrame(
            columns=[
                "detection",
                "detection_confidence",
                "predicted_attack_type",
                "classifier_confidence",
            ],
            index=row_df.index,
        )

    
    original_index = row_df.index.copy()

    
    X = _align_features(row_df)

    binary_model = models["binary_model"]
    multiclass_model = models["multiclass_model"]
    label_encoder = models["label_encoder"]

    
    binary_predictions = binary_model.predict(X)
    binary_probabilities = binary_model.predict_proba(X)

    results = pd.DataFrame(index=original_index)
    results["detection"] = [
        "Attack" if pred == 1 else "Normal"
        for pred in binary_predictions
    ]

   
    results["detection_confidence"] = binary_probabilities[:, 1]

    
    results["predicted_attack_type"] = None
    results["classifier_confidence"] = None

    attack_mask = binary_predictions == 1

    
    if attack_mask.any():
        X_attack = X.loc[attack_mask]
        multiclass_predictions = multiclass_model.predict(X_attack)
        multiclass_probabilities = multiclass_model.predict_proba(X_attack)

        predicted_attack_names = label_encoder.inverse_transform(multiclass_predictions)
        classifier_confidences = multiclass_probabilities.max(axis=1)

        results.loc[X_attack.index, "predicted_attack_type"] = predicted_attack_names
        results.loc[X_attack.index, "classifier_confidence"] = classifier_confidences

    
    results["detection_confidence"] = pd.to_numeric(results["detection_confidence"])
    results["classifier_confidence"] = pd.to_numeric(results["classifier_confidence"], errors="coerce")

    return results


if __name__ == "__main__":
    print("=" * 70)
    print("CipherMind predict.py smoke test")
    print("=" * 70)

    models = load_models()
    print("✓ Models loaded")

    X_val_path = PROCESSED_DIR / "X_val.csv"
    if not X_val_path.exists():
        raise FileNotFoundError(f"Validation data not found: {X_val_path}")

    X_val = pd.read_csv(X_val_path)
    print(f"✓ Loaded validation data: {X_val.shape}")

    sample = X_val.head(10)
    print(f"✓ Using smoke-test sample: {sample.shape}")

    predictions = predict_alert(sample, models)
    print("\nPrediction results:")
    print(predictions.to_string())

    assert len(predictions) == len(sample)
    assert set(predictions["detection"].unique()).issubset({"Normal", "Attack"})

    normal_rows = predictions["detection"] == "Normal"
    attack_rows = predictions["detection"] == "Attack"

    assert predictions.loc[normal_rows, "predicted_attack_type"].isna().all()
    assert predictions.loc[normal_rows, "classifier_confidence"].isna().all()
    assert predictions.loc[attack_rows, "predicted_attack_type"].notna().all()
    assert predictions.loc[attack_rows, "classifier_confidence"].notna().all()
    assert predictions["detection_confidence"].between(0, 1).all()

    attack_confidences = predictions.loc[attack_rows, "classifier_confidence"]
    if not attack_confidences.empty:
        assert attack_confidences.between(0, 1).all()

    print("\n✓ Cascade structure checks passed")
    print("✓ predict.py smoke test passed")