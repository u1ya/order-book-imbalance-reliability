"""Download only the two official public sample archives into this workspace."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
receipts = []
for ticker in ["AAPL", "INTC"]:
    url = f"https://php.lobsterdata.com/info/sample/LOBSTER_SampleFile_{ticker}_2012-06-21_5.zip"
    archive = ROOT / "data/downloads" / f"{ticker}_5.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        urlretrieve(url, archive)
    destination = (ROOT / "data/raw" / ticker).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as z:
        for name in z.namelist():
            target = (destination / name).resolve()
            if not target.is_relative_to(destination):
                raise ValueError(f"Unsafe archive path: {name}")
        z.extractall(destination)
    receipts.append({"ticker": ticker, "source_url": url,
                     "sha256": hashlib.sha256(archive.read_bytes()).hexdigest()})
    print(ticker, "downloaded and extracted")
(ROOT / "data/sources.json").write_text(json.dumps(receipts, indent=2), encoding="utf-8")
