"""Device selection, model loading and prediction."""

import numpy as np
import torch

from config import MODEL_PATH
from model import ECG1DCNN


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def predict_probabilities(model, X, rr, device, batch_size=2048):
    """Probability that each beat is abnormal."""
    model.eval()
    probabilities = []

    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            stop = start + batch_size
            outputs = model(
                torch.from_numpy(X[start:stop]).to(device),
                torch.from_numpy(rr[start:stop]).to(device),
            )
            probabilities.append(torch.softmax(outputs, dim=1)[:, 1].cpu())

    return torch.cat(probabilities).numpy()


def load_models(device):
    """Load the models trained by train.py, one per validation fold."""
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)

    if "fold_states" not in checkpoint:
        raise ValueError(
            f"{MODEL_PATH} is from an older version. Run src/train.py again."
        )

    models = []
    for state in checkpoint["fold_states"]:
        model = ECG1DCNN()
        model.load_state_dict(state)
        models.append(model.to(device).eval())
    return models


def ensemble_probabilities(models, X, rr, device):
    """Average the probabilities of all fold models."""
    return np.mean(
        [predict_probabilities(model, X, rr, device) for model in models],
        axis=0,
    )
