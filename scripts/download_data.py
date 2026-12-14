"""Download and unzip the NDL furigana corpus (Aozora Bunko edition).

Source: NDL Lab, https://github.com/ndl-lab/huriganacorpus-aozora
License: "No Copyright" (see the repository's LICENSE).
The SHA-256 below is the archive used in the paper (downloaded 2026-12-14).
"""

import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://lab.ndl.go.jp/dataset/huriganacorpus/aozora_dataset.zip"
SHA256 = "8df5aa0722686cf6c9a2a87f4786ceb5453be8c7a7fe1259c457b1f261215500"
RAW = Path("data/raw")


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    zpath = RAW / "aozora_dataset.zip"
    if not zpath.exists():
        print(f"Downloading {URL} (about 240 MB) ...")
        urllib.request.urlretrieve(URL, zpath)
    digest = hashlib.sha256(zpath.read_bytes()).hexdigest()
    if digest != SHA256:
        print(f"WARNING: checksum differs from the paper's archive:\n  got      {digest}\n  expected {SHA256}")
    if not (RAW / "aozora_dataset").exists():
        print("Unzipping ...")
        with zipfile.ZipFile(zpath) as z:
            z.extractall(RAW)
    print("Done:", RAW / "aozora_dataset")


if __name__ == "__main__":
    sys.exit(main())
