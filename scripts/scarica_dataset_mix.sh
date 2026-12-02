#!/usr/bin/env bash
# Scarica i file parquet di SimpleStories e Cosmopedia (sottoinsieme stories) per il mix del 2026-11-23.
# Ripetibile: curl -C - riprende i file a metà, i file completi vengono saltati.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# Revisioni usate nello studio (v0.3). Per altre: REV_SS=<sha o main> REV_CS=<sha o main> bash scripts/scarica_dataset_mix.sh
REV_SS="${REV_SS:-e63b8adc3b1a1bdc7cac5b500d150b71346b0628}"
REV_CS="${REV_CS:-0ae6ec63f91742bd2d1eaef4f02232c55d719385}"
scarica() {  # repo, revisione, cartella remota, cartella locale
  local repo="$1" rev="$2" rem="$3" dst="$ROOT/data/raw/$4"
  mkdir -p "$dst"
  curl -s "https://huggingface.co/api/datasets/$repo/tree/$rev/$rem" | python3 -c "import sys,json; [print(f['path'], f['size']) for f in json.load(sys.stdin) if f['path'].endswith('.parquet')]" |
  while read -r path size; do
    f="$dst/$(basename "$path")"
    if [ -f "$f" ] && [ "$(stat -c %s "$f")" = "$size" ]; then continue; fi
    echo "scarico $path ($size byte)"
    curl -sSfL -C - --retry 5 -o "$f" "https://huggingface.co/datasets/$repo/resolve/$rev/$path"
    [ "$(stat -c %s "$f")" = "$size" ] || { echo "dimensione errata: $f"; exit 1; }
  done
  echo "fatto: $repo/$rem -> $dst"
}
scarica SimpleStories/SimpleStories "$REV_SS" data simplestories
scarica HuggingFaceTB/cosmopedia "$REV_CS" data/stories cosmopedia_stories
