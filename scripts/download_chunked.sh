#!/bin/bash
# Chunked arXiv PDF download for large files that get cut mid-transfer.
# usage: download_chunked.sh <arxiv_id> <output_file> [chunk_mb]
ID="$1"; OUT="$2"; CHUNK_MB="${3:-2}"
UA="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126.0 Safari/537.36"
CHUNK=$((CHUNK_MB * 1024 * 1024))

# true size
TOTAL=""
for ep in "https://arxiv.org/pdf/$ID" "https://export.arxiv.org/pdf/$ID"; do
  TOTAL=$(curl -sIL --connect-timeout 20 -A "$UA" "$ep" 2>/dev/null | grep -i "^content-length" | tail -1 | tr -dc '0-9')
  [ -n "$TOTAL" ] && [ "$TOTAL" -gt 100000 ] && break
done
if [ -z "$TOTAL" ] || [ "$TOTAL" -lt 100000 ]; then echo "[FAIL] cannot determine size for $ID"; exit 1; fi
echo "total size: $TOTAL bytes"

rm -f "$OUT" "$OUT.tmp"
touch "$OUT.tmp"
POS=0
while [ "$POS" -lt "$TOTAL" ]; do
  END=$((POS + CHUNK - 1))
  [ "$END" -ge "$TOTAL" ] && END=$((TOTAL - 1))
  WANT=$((END - POS + 1))
  GOT=0
  for try in 1 2 3 4 5 6 7 8; do
    curl -sL --connect-timeout 20 -A "$UA" -r "$POS-$END" -o "$OUT.chunk" "https://arxiv.org/pdf/$ID"
    GOT=0; [ -f "$OUT.chunk" ] && GOT=$(stat -c %s "$OUT.chunk")
    [ "$GOT" -eq "$WANT" ] && break
    curl -sL --connect-timeout 20 -A "$UA" -r "$POS-$END" -o "$OUT.chunk" "https://export.arxiv.org/pdf/$ID"
    GOT=0; [ -f "$OUT.chunk" ] && GOT=$(stat -c %s "$OUT.chunk")
    [ "$GOT" -eq "$WANT" ] && break
    sleep 2
  done
  if [ "$GOT" -ne "$WANT" ]; then
    echo "[FAIL] chunk $POS-$END got $GOT/$WANT after retries"
    rm -f "$OUT.chunk" "$OUT.tmp"
    exit 1
  fi
  cat "$OUT.chunk" >> "$OUT.tmp"
  rm -f "$OUT.chunk"
  POS=$((END + 1))
  echo "  progress: $POS / $TOTAL ($(( POS * 100 / TOTAL ))%)"
done
mv "$OUT.tmp" "$OUT"
echo "[done] $OUT $(stat -c %s "$OUT") bytes (expected $TOTAL)"
