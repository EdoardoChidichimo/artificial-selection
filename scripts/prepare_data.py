import hashlib
import urllib.request
from pathlib import Path

import nltk

ROOT = Path(__file__).resolve().parents[1]
URL = "https://huggingface.co/datasets/google/IFEval/resolve/966cd89545d6b6acfd7638bc708b98261ca58e84/ifeval_input_data.jsonl"
SHA256 = "6a85310ca8ce15eff755aa08a3a4ff931c7e273e7515ebb3c492ea85fd8288f2"
dest = ROOT / "data/ifeval/ifeval_input_data.jsonl"
data = dest.read_bytes() if dest.exists() else urllib.request.urlopen(URL, timeout=120).read()
if hashlib.sha256(data).hexdigest() != SHA256:
    raise ValueError("IFEval checksum mismatch")
dest.parent.mkdir(parents=True, exist_ok=True)
dest.write_bytes(data)
nltk.download("punkt_tab", download_dir=str(ROOT / "vendor/nltk_data"), raise_on_error=True)
print("Verified IFEval and prepared NLTK resources")
