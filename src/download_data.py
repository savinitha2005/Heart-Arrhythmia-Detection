"""Step 0: download the ECG databases from PhysioNet.

    python src/download_data.py             # needed for training and testing
    python src/download_data.py --incart    # also INCART (830 MB), test only

Files that are already there are kept. Every file is checked against the
checksums published with the database.
"""

import argparse
import hashlib
import http.client
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from config import PROJECT_ROOT

SOURCE = "https://physionet-open.s3.amazonaws.com/{name}/1.0.0/{file}"
ATTEMPTS = 5
EXTENSIONS = ("hea", "dat", "atr")


def fetch(name, file):
    url = SOURCE.format(name=name, file=file)
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return response.read()
        # Covers dropped connections, timeouts and incomplete downloads
        except (OSError, http.client.HTTPException) as error:
            if attempt == ATTEMPTS:
                raise SystemExit(f"Could not download {url}: {error}\n"
                                 "Run this again to continue.")
            time.sleep(2 ** attempt)


def download_file(name, file, checksum, folder):
    """Download one file unless a correct copy exists; return True if new."""
    path = folder / file
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() == checksum:
            return False
        raise SystemExit(f"{path} differs from the published file. "
                         "Move it away and run this again.")
    content = fetch(name, file)
    if hashlib.sha256(content).hexdigest() != checksum:
        raise SystemExit(f"{file} was damaged during download. Run this again.")
    path.write_bytes(content)
    return True


def download_database(name, folder):
    folder.mkdir(parents=True, exist_ok=True)
    checksums = {}
    for line in fetch(name, "SHA256SUMS.txt").decode().splitlines():
        checksum, file = line.split(maxsplit=1)
        checksums[file.strip()] = checksum

    records = fetch(name, "RECORDS").decode().split()
    files = ["RECORDS"] + [f"{r}.{e}" for r in records for e in EXTENSIONS]
    print(f"{name}: {len(records)} records...")
    with ThreadPoolExecutor(max_workers=8) as executor:
        new = sum(executor.map(
            lambda file: download_file(name, file, checksums[file], folder),
            files,
        ))
    print(f"{name}: {new} files downloaded, {len(files) - new} already there")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--incart", action="store_true",
                        help="also download INCART (830 MB)")
    names = ["mitdb", "svdb"]
    if parser.parse_args().incart:
        names.append("incartdb")
    for name in names:
        download_database(name, PROJECT_ROOT / "data" / name)


if __name__ == "__main__":
    main()
