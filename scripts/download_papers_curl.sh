#!/bin/bash
# Parallel arXiv PDF downloader (curl-based, resume + retry + %PDF validation).
# usage: download_papers_curl.sh <manifest.json> <target_root> [parallel]
MANIFEST="$1"; ROOT="$2"; PAR="${3:-5}"
UA="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126.0 Safari/537.36"

fetch_one() {
  local id="$1" out="$2"
  [ -f "$out" ] && head -c 5 "$out" | grep -q "%PDF" && { echo "[skip] $(basename "$out")"; return 0; }
  for i in 1 2 3 4 5 6 7 8; do
    local ep="https://arxiv.org/pdf/$id"
    [ $((i % 2)) -eq 0 ] && ep="https://export.arxiv.org/pdf/$id"
    curl -sL --connect-timeout 20 --speed-time 60 --speed-limit 512 -A "$UA" -C - -o "$out" "$ep"
    if [ -f "$out" ] && head -c 5 "$out" | grep -q "%PDF"; then
      echo "[ ok ] $(basename "$out") $(du -k "$out" | cut -f1)KB"
      return 0
    fi
    sleep 2
  done
  echo "[FAIL] $id $(basename "$out")"
  rm -f "$out"
  return 1
}
export -f fetch_one
export UA

# manifest -> "id|path" lines
LINES=$("D:/project/DCU/.venv/Scripts/python.exe" - "$MANIFEST" "$ROOT" <<'PYEOF'
import json, os, sys
papers = json.load(open(sys.argv[1], encoding="utf-8"))
root = sys.argv[2]
for p in papers:
    d = os.path.join(root, p.get("subdir", ""))
    os.makedirs(d, exist_ok=True)
    print(f"{p['arxiv_id']}|{os.path.join(d, p['filename'] + '.pdf')}")
PYEOF
)

echo "$LINES" | while IFS='|' read -r id out; do echo "$id $out"; done | \
  xargs -P "$PAR" -n 2 bash -c 'fetch_one "$0" "$1"'
echo "ALL DONE"
