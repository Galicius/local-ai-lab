#!/usr/bin/env bash
# Download ARTUR 1.0 (CC BY-SA 4.0, CLARIN.SI) audio tars. Resumable; verifies size against the server.
# Usage: fetch_artur.sh N J [P B]   Parts run in the order given. Output: data/artur/tar/
cd "$(dirname "$0")/.."
BASE=https://www.clarin.si/repository/xmlui/bitstream/handle/11356/1776
OUT=data/artur/tar
mkdir -p "$OUT"
declare -A COUNT=([B]=19 [J]=7 [N]=4 [P]=6)
fails=0
for part in "$@"; do
  for ((i = 0; i < COUNT[$part]; i++)); do
    f=$(printf 'Artur-%s-Audio_%02d.tar' "$part" "$i")
    want=$(curl -sIL "$BASE/$f" | tr -d '\r' | awk 'tolower($1)=="content-length:"{v=$2} END{print v}')
    have=$(stat -c %s "$OUT/$f" 2>/dev/null || echo 0)
    if [ -n "$want" ] && [ "$have" = "$want" ]; then echo "SKIP $f"; continue; fi
    t=$SECONDS
    curl -fsSL --retry 5 --retry-delay 10 --retry-all-errors -C - -o "$OUT/$f" "$BASE/$f"
    rc=$?
    have=$(stat -c %s "$OUT/$f" 2>/dev/null || echo 0)
    if [ "$rc" = 0 ] && [ "$have" = "$want" ]; then
      echo "OK $f $((have / 1000000)) MB in $((SECONDS - t)) s"
    else
      echo "FAIL $f rc=$rc have=$have want=$want"; fails=$((fails + 1))
    fi
  done
done
echo "done, failures: $fails"
[ "$fails" = 0 ]
