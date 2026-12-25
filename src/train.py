"""Step 2: train the ensemble with patient-wise cross-validation.

The training patients are divided into folds. Each fold model is trained on
the other folds and scores the patients it has never seen. Those out-of-fold
predictions cover every training patient and are used to choose the decision
threshold. The fold models together form the final ensemble.

This is repeated with several random seeds so that the threshold does not
depend on a single run. The ensemble itself uses the first seed only.

Every fold model also trains on the extra patients from the Supraventricular
database. Half of every batch comes from each database, because the extra one
is much larger and would otherwise dominate. Its patients are never used for validation, so the scores stay comparable.

The number of training steps is fixed, so the validation patients never influence
training and their scores stay unbiased.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from config import MODEL_PATH, OOF_PREDICTIONS, OUTPUT_DIR, PROCESSED_DATASET
from inference import get_device, predict_probabilities
from model import ECG1DCNN

FOLDS = 5
TRAINING_STEPS = 2480
LOG_EVERY = 155
BATCH_SIZE = 256
MAX_LEARNING_RATE = 2e-3
WEIGHT_DECAY = 1e-2
SPLIT_SEED = 42
TRAINING_SEEDS = [42, 43, 44]


def random_order(indices, length):
    """Shuffled indices, repeated in new orders until there are enough."""
    rounds = -(-length // len(indices))
    return torch.cat([
        indices[torch.randperm(len(indices))] for _ in range(rounds)
    ])[:length]


def train_model(X, rr, y, is_extra, device):
    """Train one model; return it with its mean loss over time."""
    # Balance the classes, given that batches draw equally on both databases
    abnormal_share = (y[is_extra].mean() + y[~is_extra].mean()) / 2
    if not 0 < abnormal_share < 1:
        raise ValueError("Both classes must be present in training data.")
    class_weights = [0.5 / (1 - abnormal_share), 0.5 / abnormal_share]

    # The dataset is small enough to keep on the device, which avoids
    # copying every batch
    X = torch.from_numpy(X).to(device)
    rr = torch.from_numpy(rr).to(device)
    y = torch.from_numpy(y).to(device)

    model = ECG1DCNN().to(device)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, MAX_LEARNING_RATE, total_steps=TRAINING_STEPS
    )

    half = BATCH_SIZE // 2
    batches = torch.cat([
        random_order(torch.from_numpy(np.flatnonzero(group)),
                     TRAINING_STEPS * half).view(TRAINING_STEPS, half)
        for group in (~is_extra, is_extra)
    ], dim=1).to(device)

    losses = []
    total_loss = torch.zeros((), device=device)
    model.train()
    for step, batch in enumerate(batches, 1):
        optimizer.zero_grad()
        loss = criterion(model(X[batch], rr[batch]), y[batch])
        loss.backward()
        optimizer.step()
        scheduler.step()
        total_loss += loss.detach()

        if step % LOG_EVERY == 0:
            losses.append((step, total_loss.item() / LOG_EVERY))
            total_loss.zero_()

    return model, losses


def cross_validate(X, rr, y, patients, extra, seed, device):
    """Return (out-of-fold probabilities, fold model weights, history)."""
    torch.manual_seed(seed)
    print(f"\nSEED {seed}")

    splitter = StratifiedGroupKFold(
        FOLDS, shuffle=True, random_state=SPLIT_SEED
    )
    oof_prob = np.zeros(len(y), dtype=np.float32)
    fold_states = []
    history = []

    for fold, (train, val) in enumerate(splitter.split(X, y, patients), 1):
        is_extra = np.arange(len(train) + len(extra[0])) >= len(train)
        model, losses = train_model(
            *(np.concatenate([own[train], more])
              for own, more in zip((X, rr, y), extra)),
            is_extra, device,
        )
        oof_prob[val] = predict_probabilities(model, X[val], rr[val], device)

        fold_states.append(
            {key: value.cpu() for key, value in model.state_dict().items()}
        )
        history.extend(
            {"seed": seed, "fold": fold, "step": step, "train_loss": loss}
            for step, loss in losses
        )
        print(
            f"Fold {fold}/{FOLDS}: "
            f"loss {losses[-1][1]:.4f}, "
            f"val ROC-AUC {roc_auc_score(y[val], oof_prob[val]):.4f}, "
            f"val patients {', '.join(np.unique(patients[val]))}"
        )

    print(
        f"All validation patients: "
        f"ROC-AUC {roc_auc_score(y, oof_prob):.4f}, "
        f"PR-AUC {average_precision_score(y, oof_prob):.4f}"
    )
    return oof_prob, fold_states, history


def main():
    device = get_device()
    print("Using device:", device)

    data = np.load(PROCESSED_DATASET)
    X, rr, y = data["X_train"], data["rr_train"], data["y_train"]
    patients = data["train_patient_ids"]
    extra = data["X_extra"], data["rr_extra"], data["y_extra"]
    print("Training data:", X.shape, "+ extra patients:", extra[0].shape)

    runs = [
        cross_validate(X, rr, y, patients, extra, seed, device)
        for seed in TRAINING_SEEDS
    ]
    # One row per seed
    oof_prob = np.stack([run[0] for run in runs])
    fold_states = runs[0][1]
    history = [row for run in runs for row in run[2]]

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"fold_states": fold_states}, MODEL_PATH)
    np.savez_compressed(OOF_PREDICTIONS, y_true=y, y_prob=oof_prob)
    pd.DataFrame(history).to_csv(
        OUTPUT_DIR / "training_history.csv", index=False
    )
    print("Saved:", MODEL_PATH)


if __name__ == "__main__":
    main()
