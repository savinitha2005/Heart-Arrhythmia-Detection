"""Step 3: choose the decision threshold that reaches TARGET_RECALL.

Uses the validation predictions saved by train.py, in which every training
patient was scored by a model that never saw them. The threshold is found for
each training seed and then averaged. The test set is not used.
"""

import numpy as np
from sklearn.metrics import precision_score, recall_score

from config import OOF_PREDICTIONS, TARGET_RECALL, THRESHOLD_PATH


def threshold_for_recall(y_true, y_prob, target_recall):
    """Highest threshold that still detects target_recall of abnormal beats."""
    abnormal = np.sort(y_prob[y_true == 1])[::-1]
    needed = int(np.ceil(target_recall * len(abnormal)))
    return float(abnormal[needed - 1])


def main():
    data = np.load(OOF_PREDICTIONS)
    y_true, y_prob = data["y_true"], data["y_prob"]

    thresholds = [
        threshold_for_recall(y_true, run, TARGET_RECALL) for run in y_prob
    ]
    threshold = float(np.mean(thresholds))
    np.save(THRESHOLD_PATH, threshold)

    print(f"TARGET VALIDATION RECALL: {TARGET_RECALL:.0%}")
    print("Threshold for each seed:", np.round(thresholds, 4))
    print(f"Average threshold: {threshold:.4f}")
    for run in y_prob:
        predicted = run >= threshold
        print(f"  recall {recall_score(y_true, predicted):.4f}, "
              f"precision {precision_score(y_true, predicted):.4f}")
    print("Saved:", THRESHOLD_PATH)


if __name__ == "__main__":
    main()
