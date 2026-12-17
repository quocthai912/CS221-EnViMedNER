"""Local resources pinned to the published experiment manifests."""

import hashlib
import json
import shutil
import subprocess
import sys
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
from importlib import metadata
from pathlib import Path
from urllib.parse import unquote
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / ".resources"
VI = ROOT / "results/vietnamese_ner"
CROSS = ROOT / "results/cross_lingual_ner"
VNC = CACHE / "vncorenlp"
VNC_REV = "62bbc58fe5d113c898eae112656be97dcf50b3a0"
VNC_FILES = {
    "VnCoreNLP-1.2.jar": "9e2811cdbc2ddfc71d04be5dc36e185c88dcd1ad4d5d69e4ff2e1369dccf7793",
    "models/wordsegmenter/vi-vocab": "0a47c5b55bbce163029d37730a67b9479740388695c29c106c112b815613eaa5",
    "models/wordsegmenter/wordsegmenter.rdr": "9e62f96bd93e37a24f364238e8d8ae986fa5dad6dbc9f4eae622ab3651b7fa06",
}
SMALL = "ViPubMedDeBERTa-xsmall"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


VI_META = read_json(VI / "experiment_metadata.json")
META = read_json(CROSS / "experiment_metadata.json")
MODELS = {
    key: (META["model_ids"]["NLLB"][key], META["model_revisions"]["NLLB"][key])
    for key in ("direct", "translation", "ner_vi")
}
MODELS[SMALL] = (VI_META["model_ids"][SMALL], VI_META["model_revisions"][SMALL])


def fetch_range(url, start, end):
    for attempt in range(5):
        try:
            headers = {"Range": f"bytes={start}-{end}"}
            with urlopen(Request(url, headers=headers), timeout=90) as response:
                if not response.headers.get("Content-Range", "").startswith(
                    f"bytes {start}-{end}/"
                ):
                    raise OSError("Unexpected range")
                data = response.read()
            if len(data) != end - start + 1:
                raise OSError("Incomplete range")
            return data
        except (IncompleteRead, OSError):
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def download_large_file(url, part, size):
    # Append in order so a later run can resume at the current file size.
    offset = part.stat().st_size if part.exists() else 0
    chunk = 8 * 1024**2
    with ThreadPoolExecutor(max_workers=6) as pool, part.open("ab") as out:
        for base in range(offset, size, 12 * chunk):
            jobs = [
                pool.submit(fetch_range, url, start, min(start + chunk, size) - 1)
                for start in range(base, min(size, base + 12 * chunk), chunk)
            ]
            for job in jobs:
                out.write(job.result())
            print(part.relative_to(CACHE), out.tell() * 100 // size, "%", flush=True)


def download(url, path, size=None, digest=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    for attempt in range(5):
        try:
            if not path.exists() or (size and path.stat().st_size != size):
                print("Đang tải", path.relative_to(CACHE), flush=True)
                if size and size > 100 * 1024**2:
                    download_large_file(url, part, size)
                else:
                    with urlopen(url, timeout=90) as response, part.open("wb") as out:
                        shutil.copyfileobj(response, out, 1024 * 1024)
                if size and part.stat().st_size != size:
                    raise OSError("Incomplete download")
                part.replace(path)
            if digest:
                with path.open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                        path.unlink()
                        raise OSError("SHA256 mismatch")
            return
        except (IncompleteRead, OSError) as error:
            print(path.name, error, flush=True)
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def prepare(key):
    repo, rev = MODELS[key]
    folder = CACHE / rev
    manifest = folder / "manifest.json"
    download(f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true", manifest)
    info = read_json(manifest)
    if info["sha"] != rev or info["id"] != repo:
        raise ValueError("Unexpected model revision")
    for item in info["siblings"]:
        name = item["rfilename"]
        if Path(name).name == name and name.endswith((".json", ".model", ".safetensors")):
            download(
                f"https://huggingface.co/{repo}/resolve/{rev}/{name}",
                folder / name,
                item["size"],
                item.get("lfs", {}).get("sha256"),
            )
    print("Đã kiểm tra", key, flush=True)


def install_torch():
    """Resume the large CUDA wheel if a single uninterrupted transfer is impractical."""
    packages = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf8"))["package"]
    torch = next(pkg for pkg in packages if pkg["name"] == "torch")
    try:
        if metadata.version("torch") == torch["version"]:
            return
    except metadata.PackageNotFoundError:
        pass
    (wheel,) = torch["wheels"]
    url = wheel["url"]
    path = CACHE / unquote(url.rsplit("/", 1)[1])
    if not path.exists():
        with urlopen(Request(url, headers={"Range": "bytes=0-0"}), timeout=60) as response:
            size = int(response.headers["Content-Range"].split("/")[-1])
    else:
        size = path.stat().st_size
    download(url, path, size, wheel["hash"].removeprefix("sha256:"))
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            sys.executable,
            "--no-deps",
            "--link-mode",
            "copy",
            str(path),
        ],
        check=True,
    )


def prepare_all():
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(prepare, key) for key in (SMALL, "direct", "translation", "ner_vi")]
        for name, digest in VNC_FILES.items():
            download(
                f"https://raw.githubusercontent.com/vncorenlp/VnCoreNLP/{VNC_REV}/{name}",
                VNC / name,
                digest=digest,
            )
        for job in jobs:
            job.result()


if __name__ == "__main__":
    if sys.argv[1:] == ["--torch"]:
        install_torch()
    else:
        prepare_all()
