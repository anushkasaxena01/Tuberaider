"""
Extended TUBERAIDER-style educational implementation.

IMPORTANT:
- The included dataset is SYNTHETIC.
- This is a reproducible teaching prototype, not the original TUBERAIDER dataset.
- It is not a validated hate-speech detector.
- Lexicon hits, bursts, repeated text, and concentration are weak signals;
  they do not prove that an attack occurred.
"""

from pathlib import Path
import argparse
import json
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

# Weak screening vocabulary only. Do not treat a keyword hit as proof of hate.
HATE_TERMS = {
    "threat", "kill", "hurt", "dox", "harass", "abuse", "intimidate",
    "attack", "slur", "violence", "target", "insult", "stalk", "swat"
}
COORDINATION_PHRASES = {
    "everyone go", "share this", "flood comments", "same message",
    "mass report", "raid now", "copy paste", "at 8pm", "go comment"
}
BENIGN_CONTEXT = {
    "news report", "condemning hate", "research example", "quoted material"
}

FEATURE_COLUMNS = [
    "comment_count", "unique_users", "daily_mean", "daily_std",
    "daily_peak", "peak_ratio", "hate_keyword_rate",
    "coordination_phrase_rate", "duplicate_text_ratio",
    "user_concentration", "peak_detected"
]


def tokenize(value):
    return re.findall(r"[a-z0-9']+", str(value).lower())


def contains_phrase(value, phrases):
    value = str(value).lower()
    return sum(1 for phrase in phrases if phrase in value)


def load_inputs(data_dir):
    data_dir = Path(data_dir)
    required = ["youtube_comments.csv", "video_labels.csv"]
    missing = [name for name in required if not (data_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing {missing} in {data_dir}. Run: python generate_demo_data.py"
        )

    comments = pd.read_csv(data_dir / "youtube_comments.csv")
    labels = pd.read_csv(data_dir / "video_labels.csv")

    required_comment_cols = {"video_id", "comment_id", "user_id", "timestamp", "text"}
    required_label_cols = {"video_id", "gold_is_attack", "gold_source_community"}
    if not required_comment_cols.issubset(comments.columns):
        raise ValueError(f"youtube_comments.csv must contain {sorted(required_comment_cols)}")
    if not required_label_cols.issubset(labels.columns):
        raise ValueError(f"video_labels.csv must contain {sorted(required_label_cols)}")

    return comments, labels


def comment_features(comments):
    """Create one row of interpretable temporal/text/coordination features per video."""
    c = comments.copy()
    c["timestamp"] = pd.to_datetime(c["timestamp"], errors="coerce", utc=True)
    c = c.dropna(subset=["timestamp", "video_id"]).copy()
    c["date"] = c["timestamp"].dt.floor("D")
    c["text"] = c["text"].fillna("").astype(str)
    c["user_id"] = c["user_id"].fillna("unknown").astype(str)

    token_lists = c["text"].apply(tokenize)
    c["hate_hits"] = token_lists.apply(
        lambda words: sum(word in HATE_TERMS for word in words)
    )
    c["coord_hits"] = c["text"].apply(
        lambda value: contains_phrase(value, COORDINATION_PHRASES)
    )
    normalized = c["text"].str.lower().str.strip()
    c["is_duplicate_text"] = normalized.duplicated(keep=False).astype(int)

    rows = []
    for video_id, group in c.groupby("video_id"):
        daily = group.groupby("date").size()
        daily_mean = float(daily.mean()) if len(daily) else 0.0
        daily_std = float(daily.std(ddof=0)) if len(daily) else 0.0
        daily_peak = float(daily.max()) if len(daily) else 0.0
        peak_ratio = daily_peak / max(daily_mean, 1.0)
        n_comments = len(group)
        unique_users = int(group["user_id"].nunique())

        rows.append({
            "video_id": video_id,
            "comment_count": n_comments,
            "unique_users": unique_users,
            "daily_mean": daily_mean,
            "daily_std": daily_std,
            "daily_peak": daily_peak,
            "peak_ratio": peak_ratio,
            "hate_keyword_rate": float(group["hate_hits"].gt(0).mean()),
            "coordination_phrase_rate": float(group["coord_hits"].gt(0).mean()),
            "duplicate_text_ratio": float(group["is_duplicate_text"].mean()),
            "user_concentration": 1.0 - (unique_users / max(n_comments, 1)),
            "peak_detected": int(daily_peak > daily_mean + daily_std and daily_peak >= 8)
        })

    return pd.DataFrame(rows)


def rule_based_label(row):
    """Transparent candidate flag; human review is still required."""
    temporal = row["peak_detected"] == 1
    coordination = (
        row["coordination_phrase_rate"] >= 0.08
        or row["duplicate_text_ratio"] >= 0.12
        or row["user_concentration"] >= 0.35
    )
    harmful_language = row["hate_keyword_rate"] >= 0.12
    evidence_score = int(temporal) + int(coordination) + int(harmful_language)
    return int(evidence_score >= 2), evidence_score


def save_confusion_matrix(y_true, y_pred, model_name, path):
    labels = [0, 1]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=["Non-Attack", "Attack"]
    )
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    display.plot(ax=ax, cmap="Blues", colorbar=True, values_format="d")
    ax.set_title(f"Confusion Matrix - {model_name}")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def train_and_evaluate(data):
    X = data[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan).fillna(0)
    y = data["gold_is_attack"].astype(int)

    if y.nunique() < 2:
        raise ValueError("The labels must contain both attack and non-attack classes.")
    if len(data) < 12:
        raise ValueError("At least 12 labelled videos are recommended for this demo.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=42
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=42
        ),
        "SVM": SVC(
            kernel="rbf", class_weight="balanced", probability=True,
            random_state=42
        )
    }

    metrics_rows = []
    reports = {}
    fitted_models = {}
    predictions = {}

    for name, estimator in models.items():
        pipeline = Pipeline([
            ("scale", StandardScaler()),
            ("model", estimator)
        ])
        pipeline.fit(X_train, y_train)
        predicted = pipeline.predict(X_test)
        fitted_models[name] = pipeline
        predictions[name] = predicted

        metrics_rows.append({
            "model": name,
            "accuracy": accuracy_score(y_test, predicted),
            "precision": precision_score(y_test, predicted, zero_division=0),
            "recall": recall_score(y_test, predicted, zero_division=0),
            "macro_f1": f1_score(y_test, predicted, average="macro", zero_division=0),
            "weighted_f1": f1_score(y_test, predicted, average="weighted", zero_division=0)
        })
        reports[name] = classification_report(
            y_test, predicted, labels=[0, 1],
            target_names=["Non-Attack", "Attack"],
            output_dict=True, zero_division=0
        )
        safe_name = name.lower().replace(" ", "_")
        save_confusion_matrix(
            y_test, predicted, name, OUT / f"{safe_name}_confusion_matrix.png"
        )

    comparison = pd.DataFrame(metrics_rows).sort_values("macro_f1", ascending=False)
    comparison.to_csv(OUT / "model_comparison.csv", index=False)

    # Model comparison chart
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(comparison["model"], comparison["macro_f1"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Macro F1-score")
    ax.set_xlabel("Machine Learning Models")
    ax.set_title("Model Performance Comparison")
    ax.tick_params(axis="x", rotation=10)
    fig.tight_layout()
    fig.savefig(OUT / "model_comparison.png", dpi=160)
    plt.close(fig)

    # Feature importance is defined for Random Forest only.
    rf = fitted_models["Random Forest"].named_steps["model"]
    importance = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "importance": rf.feature_importances_
    }).sort_values("importance", ascending=False)
    importance.to_csv(OUT / "feature_importance.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    ordered = importance.sort_values("importance", ascending=True)
    ax.barh(ordered["feature"], ordered["importance"])
    ax.set_xlabel("Feature Importance")
    ax.set_ylabel("Features")
    ax.set_title("Random Forest - Feature Importance")
    fig.tight_layout()
    fig.savefig(OUT / "feature_importance.png", dpi=160)
    plt.close(fig)

    all_reports = {
        "evaluation_note": (
            "Synthetic demonstration only. Metrics are not real-world evidence "
            "and must not be compared directly with the original paper."
        ),
        "test_set_size": int(len(y_test)),
        "models": reports
    }
    (OUT / "all_model_reports.json").write_text(
        json.dumps(all_reports, indent=2), encoding="utf-8"
    )

    return comparison, fitted_models, predictions, X_test, y_test


def main():
    parser = argparse.ArgumentParser(
        description="Extended TUBERAIDER-style educational prototype"
    )
    parser.add_argument("--data", default=str(DEFAULT_DATA),
                        help="Folder containing input CSV files")
    args = parser.parse_args()

    comments, labels = load_inputs(args.data)
    features = comment_features(comments)

    rule_results = features[["video_id"]].copy()
    rule_values = features.apply(rule_based_label, axis=1)
    features["rule_is_attack"] = [value[0] for value in rule_values]
    features["rule_evidence_score"] = [value[1] for value in rule_values]
    rule_results["rule_is_attack"] = features["rule_is_attack"]
    rule_results["rule_evidence_score"] = features["rule_evidence_score"]
    rule_results.to_csv(OUT / "rule_based_results.csv", index=False)

    data = features.merge(labels, on="video_id", how="inner")
    if data.empty:
        raise ValueError("No matching video_id values between comments and labels.")

    data.to_csv(OUT / "video_level_features_and_labels.csv", index=False)
    comparison, models, predictions, X_test, y_test = train_and_evaluate(data)

    # Compact summary for quick terminal verification.
    best = comparison.iloc[0].to_dict()
    summary = {
        "number_of_videos": int(data["video_id"].nunique()),
        "number_of_comments": int(len(comments)),
        "best_model_by_macro_f1": str(best["model"]),
        "best_model_macro_f1": float(best["macro_f1"]),
        "outputs_folder": str(OUT),
        "warning": "Synthetic demo only; not validated real-world performance."
    }
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("\nGenerated files:")
    for path in sorted(OUT.iterdir()):
        if path.is_file():
            print(" -", path.name)


if __name__ == "__main__":
    main()
