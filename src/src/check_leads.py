"""List the ECG leads of each record used."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import wfdb

from config import DATA_DIR, LEAD, TEST_RECORDS, TRAIN_RECORDS

for record_id in TRAIN_RECORDS + TEST_RECORDS:
    leads = wfdb.rdheader(str(DATA_DIR / record_id)).sig_name
    warning = "" if LEAD in leads else f"  <-- {LEAD} missing"
    print(f"Record {record_id}: {leads}{warning}")
