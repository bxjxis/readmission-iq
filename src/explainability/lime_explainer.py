"""
LIME TabularExplainer wrapper (A8-1 §3.2).
Wraps predict_fn to restore DataFrame feature names (fixes the UserWarning
encountered in A8-1 with MLPClassifier).
"""

import numpy as np
import pandas as pd
import lime.lime_tabular


def build_explainer(
    X_train: np.ndarray,
    feature_names: list[str],
    class_names: list[str] | None = None,
) -> lime.lime_tabular.LimeTabularExplainer:
    return lime.lime_tabular.LimeTabularExplainer(
        training_data=X_train,
        feature_names=feature_names,
        class_names=class_names or ["Not Readmitted", "Readmitted"],
        mode="classification",
    )


def explain_instance(
    lime_explainer: lime.lime_tabular.LimeTabularExplainer,
    model,
    x: np.ndarray,
    feature_names: list[str],
    num_features: int = 10,
    num_samples: int = 500,
) -> dict:
    """
    Compute LIME explanation for a single row x (1-D numpy array).
    Wraps model.predict_proba to pass a DataFrame with feature names,
    avoiding the UserWarning seen with models fitted on named DataFrames.
    """
    def _predict_fn(X_array: np.ndarray) -> np.ndarray:
        return model.predict_proba(pd.DataFrame(X_array, columns=feature_names))

    exp = lime_explainer.explain_instance(
        data_row=x,
        predict_fn=_predict_fn,
        num_features=num_features,
        num_samples=num_samples,
    )

    explanation = [
        {"feature_condition": feat, "weight": float(weight)}
        for feat, weight in exp.as_list()
    ]
    explanation.sort(key=lambda d: abs(d["weight"]), reverse=True)

    return {
        "explanation": explanation,
        "intercept": float(exp.intercept[1]),
        "local_model_score": float(exp.score),
        "predicted_class": int(exp.predict_proba.argmax()),
        "predicted_probability": float(exp.predict_proba.max()),
    }
