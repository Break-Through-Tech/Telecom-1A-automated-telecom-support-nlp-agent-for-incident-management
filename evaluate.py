"""Score the frozen agent on the held-out test file (November Task #6).

1. Runs the full agent on data/twcs_labeled_3000_2.csv, cleaning the raw text
   with preprocess.py the same way any new tweet would be cleaned.
2. Runs the agent on hard_tweets.csv, 20 hand-written tweets that avoid the
   obvious category keywords.

Outputs go to results/. Replies use templates here because reply text doesn't
affect any metric and the LLM would add minutes to the run.

Run:  python evaluate.py
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
)

import agent

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
TEST_PATH = ROOT / "data" / "twcs_labeled_3000_2.csv"
HARD_PATH = ROOT / "hard_tweets.csv"

CLASS_ORDER = [
    "Device & Technical Support",
    "Network & Connectivity",
    "Billing & Payment",
    "Account & Plan Management",
    "Cancellation & Retention",
]
SHORT = {
    "Device & Technical Support": "Device/Tech",
    "Network & Connectivity": "Network",
    "Billing & Payment": "Billing",
    "Account & Plan Management": "Account/Plan",
    "Cancellation & Retention": "Cancellation",
}


def run_agent(texts):
    rows = []
    for result in agent.analyze_many(texts, use_llm=False):
        rows.append({
            "predicted_label": result["label"],
            "confidence": result["confidence"],
            "needs_human": result["needs_human"],
            "urgency": result["urgency"],
        })
    return pd.DataFrame(rows)


def score(y_true, out):
    y_pred = out["predicted_label"]
    report = classification_report(
        y_true, y_pred, labels=CLASS_ORDER, output_dict=True, zero_division=0
    )
    correct = (y_pred.values == y_true.values)
    kept = ~out["needs_human"].values

    metrics = {
        "rows": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "sent_to_human_rate": round(float(out["needs_human"].mean()), 4),
        "accuracy_when_confident": round(float(correct[kept].mean()), 4) if kept.sum() else None,
        "accuracy_when_flagged": round(float(correct[~kept].mean()), 4) if (~kept).sum() else None,
        "per_class": {},
    }
    for label in CLASS_ORDER:
        metrics["per_class"][label] = {
            "precision": round(report[label]["precision"], 4),
            "recall": round(report[label]["recall"], 4),
            "f1": round(report[label]["f1-score"], 4),
            "support": int(report[label]["support"]),
        }
    return metrics


def save_confusion_matrix(y_true, y_pred, title, path):
    short_labels = []
    for label in CLASS_ORDER:
        short_labels.append(SHORT[label])
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=CLASS_ORDER, display_labels=short_labels,
        cmap="Blues", values_format="d", xticks_rotation=30, ax=ax, colorbar=False,
    )
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_recall_chart(test_metrics, path):
    recalls = []
    for label in CLASS_ORDER:
        recalls.append(test_metrics["per_class"][label]["recall"])
    names = []
    for label in CLASS_ORDER:
        names.append(SHORT[label])

    fig, ax = plt.subplots(figsize=(7, 3.6))
    bars = ax.barh(names[::-1], recalls[::-1], color="#2a78d6", height=0.6)
    for bar in bars:
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{bar.get_width():.0%}", va="center")
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Recall on test set")
    ax.set_title("Test recall by category", loc="left", fontweight="bold")
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    RESULTS.mkdir(exist_ok=True)

    # ---- Held-out test set -------------------------------------------------
    test = pd.read_csv(TEST_PATH)
    test_out = run_agent(test["text"].tolist())
    test_metrics = score(test["label"], test_out)

    save_confusion_matrix(test["label"], test_out["predicted_label"],
                          "Test set confusion matrix (n=3,000)",
                          RESULTS / "test_confusion_matrix.png")
    save_recall_chart(test_metrics, RESULTS / "test_recall_by_category.png")

    detail = pd.DataFrame({
        "tweet_id": test["tweet_id"],
        "text": test["text"],
        "true_label": test["label"],
    }).join(test_out)
    detail.to_csv(RESULTS / "test_predictions.csv", index=False)
    errors = detail[detail["true_label"] != detail["predicted_label"]]
    errors.to_csv(RESULTS / "test_errors.csv", index=False)

    confusions = (
        errors.groupby(["true_label", "predicted_label"]).size()
        .sort_values(ascending=False).head(5)
    )
    test_metrics["top_confusions"] = []
    for (actual, predicted), count in confusions.items():
        test_metrics["top_confusions"].append(
            {"actual": actual, "predicted": predicted, "count": int(count)}
        )

    # ---- Hand-written hard tweets -------------------------------------------
    hard = pd.read_csv(HARD_PATH)
    hard_out = run_agent(hard["text"].tolist())
    hard_metrics = score(hard["label"], hard_out)
    hard_detail = hard.join(hard_out)
    hard_detail["correct"] = hard_detail["label"] == hard_detail["predicted_label"]
    hard_detail.to_csv(RESULTS / "hard_tweets_results.csv", index=False)

    with open(RESULTS / "metrics.json", "w") as f:
        json.dump({"test": test_metrics, "hard_tweets": hard_metrics}, f, indent=2)

    # ---- Console summary ---------------------------------------------------
    print("=== Test set (twcs_labeled_3000_2.csv) ===")
    print(f"Accuracy:  {test_metrics['accuracy']:.1%}   (target 70%)")
    print(f"Macro F1:  {test_metrics['macro_f1']:.3f}")
    print(f"Sent to human: {test_metrics['sent_to_human_rate']:.1%}")
    print(f"Accuracy when confident: {test_metrics['accuracy_when_confident']:.1%}")
    print(f"Accuracy when flagged:   {test_metrics['accuracy_when_flagged']:.1%}")
    print("Recall by category:")
    for label in CLASS_ORDER:
        print(f"  {label:<28} {test_metrics['per_class'][label]['recall']:.1%}")
    print("Top confusions:")
    for item in test_metrics["top_confusions"]:
        print(f"  {item['actual']} -> {item['predicted']}: {item['count']}")
    print("Urgency mix:", test_out["urgency"].value_counts().to_dict())

    print("\n=== Hand-written hard tweets ===")
    print(f"Accuracy: {hard_metrics['accuracy']:.0%} ({int(hard_detail['correct'].sum())}/20)")
    print(f"Sent to human: {hard_metrics['sent_to_human_rate']:.0%}")
    print(f"\nSaved outputs to {RESULTS}")


if __name__ == "__main__":
    main()
