"""Parallel arXiv PDF downloader: Python orchestration + curl per file.

Usage: python download_papers.py <manifest.json> <target_root> [workers]
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126.0 Safari/537.36"


def is_pdf(path: str) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(5).startswith(b"%PDF")
    except OSError:
        return False


def fetch(paper: dict, root: str) -> tuple[str, str]:
    pid = paper["arxiv_id"]
    out_dir = os.path.join(root, paper.get("subdir", "")).replace("\\", "/")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, paper["filename"] + ".pdf").replace("\\", "/")
    if os.path.exists(out) and is_pdf(out):
        return pid, f"[skip] {paper['filename']}"
    for i in range(8):
        url = f"https://export.arxiv.org/pdf/{pid}" if i % 2 else f"https://arxiv.org/pdf/{pid}"
        try:
            subprocess.run(
                ["curl", "-sL", "--connect-timeout", "20", "--speed-time", "60",
                 "--speed-limit", "512", "-A", UA, "-C", "-", "-o", out, url],
                timeout=600, check=False,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        except subprocess.TimeoutExpired:
            pass
        if os.path.exists(out) and is_pdf(out):
            mb = os.path.getsize(out) / 1e6
            return pid, f"[ ok ] {paper['filename']} {mb:.1f}MB"
    if os.path.exists(out):
        os.remove(out)
    return pid, f"[FAIL] {pid} {paper['filename']}"


def main():
    manifest, root = sys.argv[1], sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    papers = json.load(open(manifest, encoding="utf-8"))
    print(f"downloading {len(papers)} papers with {workers} workers", flush=True)
    results = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fetch, p, root): p["arxiv_id"] for p in papers}
        for fut in as_completed(futs):
            pid, msg = fut.result()
            results[pid] = msg
            print(msg, flush=True)
    fails = [m for m in results.values() if m.startswith("[FAIL]")]
    print(f"\ndone: {len(results) - len(fails)} ok, {len(fails)} failed", flush=True)
    for m in fails:
        print(m)


if __name__ == "__main__":
    main()
