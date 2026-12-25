"""Settings shared by every script. Change them here, not in the scripts."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "mitdb"
# MIT-BIH Supraventricular Arrhythmia Database, used only for training
SVDB_DIR = PROJECT_ROOT / "data" / "svdb"
PROCESSED_DATASET = PROJECT_ROOT / "data" / "processed" / "ecg_dataset.npz"
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pth"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OOF_PREDICTIONS = OUTPUT_DIR / "validation_predictions.npz"
THRESHOLD_PATH = OUTPUT_DIR / "optimal_threshold.npy"
TEST_PREDICTIONS = OUTPUT_DIR / "test_predictions.npz"

# AAMI-style heartbeat mapping
NORMAL_CLASSES = {"N", "L", "R", "e", "j"}
ABNORMAL_CLASSES = {"V", "E", "A", "a", "J", "S", "F"}

# Every annotation symbol that marks a heartbeat. Unclassified and paced beats
# are not used as samples, but they are needed to measure beat-to-beat timing.
BEAT_SYMBOLS = NORMAL_CLASSES | ABNORMAL_CLASSES | {
    "B", "r", "n", "/", "f", "Q", "?"
}

# Share of abnormal beats the threshold should catch in validation. Raising it
# misses fewer abnormal beats but gives more false alarms.
TARGET_RECALL = 0.90

LEAD = "MLII"
SVDB_LEAD = "ECG1"

# Rate the inputs are made at; other databases are resampled to it
SAMPLING_RATE = 360

# Samples kept before and after each R-peak (360 Hz)
BEFORE = 90
AFTER = 110

# Keep every 2nd sample (180 Hz). The signal is filtered to 40 Hz first, so
# nothing useful is lost and training is about twice as fast.
DOWNSAMPLE = 2
BEAT_LENGTH = (BEFORE + AFTER) // DOWNSAMPLE

# Standard inter-patient split (de Chazal et al., DS1 / DS2).
# Record 202 is left out on purpose: it is the same person as record 201,
# so putting it in the test set would leak a training patient.
TRAIN_RECORDS = [
    "101", "106", "108", "109", "112", "114", "115", "116", "118", "119",
    "122", "124", "201", "203", "205", "207", "208", "209", "215", "220",
    "223", "230",
]
TEST_RECORDS = [
    "100", "103", "105", "111", "113", "117", "121", "123", "200", "210",
    "212", "213", "214", "219", "221", "222", "228", "231", "232", "233",
    "234",
]
