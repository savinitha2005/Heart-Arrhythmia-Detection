import numpy as np
import pytest
import torch

from config import BEAT_LENGTH, THRESHOLD_PATH
from inference import ensemble_probabilities, load_models
from model import ECG1DCNN
from optimize_threshold import threshold_for_recall
from train import random_order


def test_model_output_shape():
    output = ECG1DCNN()(torch.randn(4, 1, BEAT_LENGTH), torch.randn(4, 5))
    assert output.shape == (4, 2)


def test_saved_models_separate_an_obvious_case():
    models = load_models(torch.device("cpu"))
    assert len(models) == 5
    # First beat: identical to the typical one and on time.
    # Second beat: very different and early.
    X = np.zeros((2, 1, BEAT_LENGTH), np.float32)
    X[1, 0, 35:60] = -6
    rr = np.zeros((2, 5), np.float32)
    rr[1] = [-0.5, 0.3, -0.5, 0.3, -0.8]
    normal, abnormal = ensemble_probabilities(
        models, X, rr, torch.device("cpu")
    )
    threshold = float(np.load(THRESHOLD_PATH))
    assert normal < threshold <= abnormal


@pytest.mark.parametrize("target", [0.5, 0.9, 1.0])
def test_threshold_reaches_the_target_recall(target):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 1000)
    probability = rng.random(1000)
    threshold = threshold_for_recall(y, probability, target)
    recall = np.mean(probability[y == 1] >= threshold)
    assert target <= recall < target + 0.01


def test_random_order_uses_everything_before_repeating():
    order = random_order(torch.arange(10), 25)
    assert len(order) == 25
    assert sorted(order[:10].tolist()) == list(range(10))
