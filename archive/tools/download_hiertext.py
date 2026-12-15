"""Quiet, resumable downloader for official HierText images and pinned annotations."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "google-research-datasets/hiertext"
PINNED_COMMIT = "70b6620b2b112597d8219e11eee9773a1403827c"


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes((json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    temp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def get_json(url):
    request = urllib.request.Request(url, headers={"User-Agent": "SRProject-HierText-Preparation"})
    with urllib.request.urlopen(request, timeout=45) as response:
        return json.load(response)


def retrieve(url, target):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    metadata = target.with_suffix(target.suffix + ".download.json")
    partial = target.with_suffix(target.suffix + ".part")
    status = target.with_suffix(target.suffix + ".status.json")
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=45) as response:
        length = int(response.headers["Content-Length"]) if response.headers.get("Content-Length") else None
        etag = response.headers.get("ETag")
    if metadata.exists():
        previous = json.loads(metadata.read_text("utf-8"))
        if previous["url"] != url or previous["etag"] != etag:
            raise RuntimeError(f"Remote source changed; preserve existing files and use another data directory: {target.name}")
    if target.is_file():
        if length is not None and target.stat().st_size != length:
            raise RuntimeError(f"Existing final file has wrong size: {target}")
        digest = sha256(target)
        if metadata.exists() and previous.get("sha256") and previous["sha256"] != digest:
            raise RuntimeError(f"Existing file SHA256 mismatch: {target}")
        result = {"url": url, "bytes": target.stat().st_size, "etag": etag, "sha256": digest, "complete": True}
        save(metadata, result)
        return result
    base = {"url": url, "etag": etag, "expected_bytes": length}
    save(metadata, {**base, "complete": False})
    for attempt in range(6):
        offset = partial.stat().st_size if partial.exists() else 0
        if length is not None and offset > length:
            raise RuntimeError(f"Partial download exceeds remote length: {partial}")
        try:
            if length is None or offset != length:
                headers = {"User-Agent": "SRProject-HierText-Preparation"}
                if offset:
                    headers.update({"Range": f"bytes={offset}-", "If-Range": etag or ""})
                with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as response:
                    if offset and (response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-")):
                        raise RuntimeError("Server did not honor byte-range resume; partial file preserved.")
                    last_status = 0
                    with partial.open("ab") as stream:
                        while True:
                            block = response.read(1024 * 1024)
                            if not block:
                                break
                            stream.write(block)
                            offset += len(block)
                            if time.monotonic() - last_status > 5:
                                save(status, {**base, "received_bytes": offset, "stage": "downloading"})
                                last_status = time.monotonic()
            if length is not None and partial.stat().st_size != length:
                raise RuntimeError(f"Incomplete response: {partial.stat().st_size}/{length}")
            digest = sha256(partial)
            partial.replace(target)
            result = {"url": url, "bytes": target.stat().st_size, "etag": etag, "sha256": digest, "complete": True}
            save(metadata, result)
            save(status, {"stage": "complete", "bytes": result["bytes"]})
            return result
        except (OSError, RuntimeError) as error:
            save(status, {**base, "stage": "retry", "attempt": attempt + 1, "error": str(error)})
            if attempt == 5:
                raise
            time.sleep(min(2 ** attempt, 20))
    raise AssertionError("Unreachable")


def download(data_root):
    data_root = Path(data_root).resolve()
    data_root.mkdir(parents=True, exist_ok=True)
    source_path = data_root / "metadata/source.json"
    if source_path.exists():
        source = json.loads(source_path.read_text("utf-8"))
        commit = source["annotation_commit"]
    else:
        commit = PINNED_COMMIT
        source = {"dataset": "HierText", "repository": f"https://github.com/{REPOSITORY}",
                  "annotation_commit": commit, "license": "CC-BY-SA-4.0 per official repository",
                  "image_source": "CVDF / Open Images official public S3 bucket",
                  "purpose": "Latin printed text SR adaptation; original data are OCR images, not native x4 pairs",
                  "official_split_images": {"train": 8281, "validation": 1724, "test": 1634}}
        save(source_path, source)
    prefix = f"https://raw.githubusercontent.com/{REPOSITORY}/{commit}"
    assets = [(f"{prefix}/gt/{split}.jsonl.gz", data_root / "raw/annotations" / f"{split}.jsonl.gz")
              for split in ("train", "validation", "test")]
    assets += [(f"{prefix}/{name}", data_root / "metadata" / name) for name in ("README.md", "LICENSE")]
    assets += [(f"https://open-images-dataset.s3.amazonaws.com/ocr/{split}.tgz", data_root / "raw/archives" / f"{split}.tgz")
               for split in ("train", "validation", "test")]
    # Originals+extraction+prepared pairs+optional dataset ZIP fit within this budget.
    if shutil.disk_usage(data_root).free < 14 * 1024**3:
        raise RuntimeError("Need at least14GiB free for a fresh full download/preparation; originals are never deleted.")
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [(target, pool.submit(retrieve, url, target)) for url, target in assets]
        results = [{"path": path.relative_to(data_root).as_posix(), **future.result()} for path, future in futures]
    summary = {"status": "complete", "annotation_commit": commit, "assets": results,
               "total_downloaded_bytes": sum(row["bytes"] for row in results),
               "integrity": "HTTPS, byte counts, local SHA256 fingerprints; archive gzip CRC validated during extraction"}
    save(data_root / "metadata/download_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/text_sr/hiertext_x4_v1")
    parser.add_argument("--allow-local-download", action="store_true")
    args = parser.parse_args()
    if not Path("/kaggle/working").exists() and not args.allow_local_download:
        parser.error("Use the Kaggle preparation notebook. Local bulk download requires --allow-local-download explicitly.")
    try:
        summary = download(args.data_root)
        print(json.dumps({"status": summary["status"], "assets": len(summary["assets"]),
                          "GiB": round(summary["total_downloaded_bytes"] / 1024**3, 2),
                          "summary": str(args.data_root / "metadata/download_summary.json")}, ensure_ascii=False))
    except Exception as error:
        import traceback
        args.data_root.mkdir(parents=True, exist_ok=True)
        (args.data_root / "download_error.log").write_text(traceback.format_exc(), encoding="utf-8")
        print(json.dumps({"status": "failed", "error": str(error), "log": str(args.data_root / "download_error.log")}, ensure_ascii=False))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
