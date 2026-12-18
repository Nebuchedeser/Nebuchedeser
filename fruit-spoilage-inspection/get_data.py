"""Restore the 880 selected photos from Kaggle or a local Kaggle ZIP."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import sleep
from urllib.parse import quote
from urllib.request import urlopen
from zipfile import ZipFile, is_zipfile

ROOT = Path(__file__).resolve().parent


def download(dataset, name):
    url = "https://www.kaggle.com/api/v1/datasets/download/" + dataset + "/" + quote(name, safe="")
    for attempt in range(3):
        try:
            with urlopen(url, timeout=60) as response:
                data = response.read()
            # Kaggle sometimes returns a ZIP containing the requested file.
            stream = BytesIO(data)
            if is_zipfile(stream):
                with ZipFile(stream) as archive:
                    files = [f for f in archive.namelist() if not f.endswith("/")]
                    if len(files) != 1:
                        raise ValueError("Expected one image in the download.")
                    return archive.read(files[0])
            return data
        except OSError:
            if attempt == 2:
                raise
            sleep(2 ** attempt)


def restore(archive=None):
    split = json.loads((ROOT / "results/split.json").read_text())
    for i, row in enumerate(split["records"], 1):
        path = (ROOT / "data" / row["local"]).resolve()
        if not path.is_relative_to(ROOT / "data/images"):
            raise ValueError("Unexpected image path.")
        if path.exists():
            data = path.read_bytes()
        elif archive:
            data = archive.read(row["source"])
        else:
            data = download(split["dataset"], row["source"])

        if sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"Check {path.name}. The file differs from the original sample.")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        if i % 100 == 0:
            print(i, "photos verified", flush=True)
    print("All", len(split["records"]), "photos verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", help="Path to the complete Kaggle ZIP")
    args = parser.parse_args()
    if args.archive:
        with ZipFile(args.archive) as source:
            restore(source)
    else:
        restore()
