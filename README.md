# Heart arrhythmia detection

Finds abnormal heartbeats in an ECG recording. It detects each heartbeat in the
raw signal and uses a small neural network to decide whether it is normal or
abnormal. Use it through a web app or from the command line.

**This is a research project. Do not use it for diagnosis or medical decisions.**

## Quick start

You need Python 3.11. The trained model is included, so no data download is
needed to analyze your own recordings.

```bash
python3.11 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Or analyze one recording from the command line:

```bash
python src/predict.py my_ecg.csv --rate 250 --lead II
python src/predict.py path/to/record      # WFDB record, without extension
```

A CSV file needs one column per lead, with the lead names in the first row, and
the correct sampling rate. Lead II or MLII works best. Use at least 5 minutes of
ECG, because the program has to learn what the patient's typical heartbeat
looks like.

The app only accepts connections from your own computer.

## How well it works

Neither test set was used for training. The decision threshold was chosen to
catch 90% of abnormal beats in cross-validation.

| Test set | Heartbeat positions | Recall | Precision | F1 |
|---|---|---|---|---|
| MIT-BIH (21 patients) | marked by experts | 0.738 | 0.620 | 0.674 |
| MIT-BIH (21 patients) | detected automatically | 0.731 | 0.590 | 0.653 |
| INCART (32 patients) | marked by experts | 0.990 | 0.732 | 0.842 |
| INCART (32 patients) | detected automatically | 0.984 | 0.643 | 0.778 |

*Recall* is the share of abnormal beats that are caught. *Precision* is the share
of flagged beats that really are abnormal. The automatic detector finds 99.7% or
more of all heartbeats.

Both test sets were looked at more than once during development, and some
decisions were influenced by what they showed. Expect somewhat lower results on
completely new data.

### Known weaknesses

- **Patients whose beats are mostly abnormal.** Each beat is compared with the
  patient's typical beat, which is then abnormal itself. MIT-BIH record 232
  alone accounts for about three quarters of the missed beats in that test.
- **Atrial fibrillation.** The irregular rhythm causes many false alarms.
- **Fusion beats.** Only about 28% are caught on MIT-BIH and 68% on INCART.
- **Tall T-waves** are sometimes counted as heartbeats. The app warns when this
  looks likely, but it missed one of the three affected INCART recordings.
- **Whole recordings only.** It cannot run live, because it uses the entire
  recording to learn the typical beat.

## How it works

1. **Find the heartbeats** (`src/heartbeat_detection.py`): looks for the sharp
   QRS complex and removes T-waves that were counted as beats.
2. **Prepare each beat** (`src/ecg_data.py`): filters the signal to 0.5-40 Hz and
   takes the difference between the beat and the patient's typical beat, plus
   five measures of how early or late it comes.
3. **Classify** (`src/model.py`): five small 1D convolutional networks, each
   trained on different patients, give an average probability.
4. **Decide**: beats at or above the threshold are flagged.

*Normal* means annotation symbols N, L, R, e and j. *Abnormal* means V, E, A, a,
J, S and F.

## Reproduce the results

Download the data (about 120 MB, or 950 MB with `--incart`), then run the steps
in order. Training took a few minutes on an Apple M5; it is much slower without
a GPU.

```bash
python src/download_data.py --incart
python src/preprocessing.py
python src/validate_dataset.py
python src/train.py                 # replaces models/best_model.pth
python src/optimize_threshold.py
python src/evaluate.py              # MIT-BIH; opens two plots
python src/src/incart_evaluation.py
python src/src/end_to_end_evaluation.py    # raw recordings
```

Results go to `outputs/`. Small differences are normal on other hardware.

These scripts look at the results or the data in more detail:

| Script in `src/src/` | Shows |
|---|---|
| `patient_evaluation.py` | results for each test patient |
| `category_evaluation.py` | results for each type of abnormal beat |
| `dataset_category_distribution.py` | beat types in the training and test sets |
| `record_distribution_analysis.py` | beat types in each training record |
| `abnormal_class_analysis.py` | abnormal beat types in each test record |
| `check_leads.py` | leads available in each record |

`src/explore_ecg.py` plots the start of one record. Shared settings, such as the
patient split and the target recall, are in `src/config.py`.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests take a few seconds. Two of them need the MIT-BIH data and are skipped
without it.

## Data

All three databases come from [PhysioNet](https://physionet.org) and are not part
of this repository.

| Database | Used for |
|---|---|
| [MIT-BIH Arrhythmia](https://physionet.org/content/mitdb/1.0.0/) | training (22 records) and testing (21 records) |
| [MIT-BIH Supraventricular Arrhythmia](https://physionet.org/content/svdb/1.0.0/) | training only (78 records) |
| [St Petersburg INCART 12-lead Arrhythmia](https://physionet.org/content/incartdb/1.0.0/) | testing only (75 records) |

No patient is in both the training and the test records. MIT-BIH record 202 is
left out because it is the same person as training record 201. The four records
with paced beats (102, 104, 107 and 217) are also not used.

If you publish work based on this data, cite the databases as described on their
PhysioNet pages.

## License

The code and the trained model are available under the [MIT License](LICENSE).
The ECG databases are not covered by it; they have their own licenses, listed on
their PhysioNet pages.
