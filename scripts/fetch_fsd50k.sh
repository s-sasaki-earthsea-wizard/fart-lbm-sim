#!/usr/bin/env bash
# Fetch the FSD50K evaluation set (Zenodo record 4060432, version 1.0), on
# request its development set too, and the PANNs CNN14 weights (Zenodo record
# 3987831) into data/.
#
# data/fsd50k and data/panns must already be symlinks to the NAS; create them
# before the first run so that nothing lands on the SSD:
#
#   NAS=/mnt/nas/Projects/personal-dev/fart-lbm-sim/data
#   mkdir -p "$NAS/fsd50k" "$NAS/panns" data
#   ln -s "$NAS/fsd50k" data/fsd50k && ln -s "$NAS/panns" data/panns
#
# Usage: ./scripts/fetch_fsd50k.sh [dev]
#
# With "dev" the development set (about 18.4 GB, 40,966 clips) is fetched too;
# joined, it takes as much again on the NAS.
#
# Needs curl, md5sum, zip and unzip on the host. Safe to re-run: finished
# downloads are verified and skipped, interrupted ones are resumed.
set -euo pipefail

cd "$(dirname "$0")/.."

FSD50K_URL="https://zenodo.org/api/records/4060432/files"
PANNS_URL="https://zenodo.org/api/records/3987831/files"

# name, md5 (from the Zenodo API, checked 2026-12-16)
FSD50K_FILES=(
  "FSD50K.doc.zip 3516162b82dc2945d3e7feba0904e800"
  "FSD50K.ground_truth.zip ca27382c195e37d2269c4c866dd73485"
  "FSD50K.metadata.zip b9ea0c829a411c1d42adb9da539ed237"
  "FSD50K.eval_audio.zip 6fa47636c3a3ad5c7dfeba99f2637982"
  "FSD50K.eval_audio.z01 3090670eaeecc013ca1ff84fe4442aeb"
)
# name, md5 (from the Zenodo API, checked 2026-12-19)
DEV_FILES=(
  "FSD50K.dev_audio.zip c480d119b8f7a7e32fdb58f3ea4d6c5a"
  "FSD50K.dev_audio.z01 faa7cf4cc076fc34a44a479a5ed862a3"
  "FSD50K.dev_audio.z02 8f9b66153e68571164fb1315d00bc7bc"
  "FSD50K.dev_audio.z03 1196ef47d267a993d30fa98af54b7159"
  "FSD50K.dev_audio.z04 d088ac4e11ba53daf9f7574c11cccac9"
  "FSD50K.dev_audio.z05 81356521aa159accd3c35de22da28c7f"
)
SETS=(eval)
if [[ "${1:-}" == "dev" ]]; then
  FSD50K_FILES+=("${DEV_FILES[@]}")
  SETS+=(dev)
elif [[ $# -gt 0 ]]; then
  echo "usage: $0 [dev]" >&2
  exit 2
fi
PANNS_FILES=(
  "Cnn14_mAP=0.431.pth 541141fa2ee191a88f24a3219fff024e"
)

fetch() {
  local dir=$1 base=$2 name=$3 md5=$4
  if [[ ! -L "$dir" ]]; then
    echo "error: $dir is not a symlink to the NAS; see the header of this script" >&2
    exit 1
  fi
  local path="$dir/$name"
  if [[ -f "$path" ]] && echo "$md5  $path" | md5sum --check --status; then
    echo "ok (cached): $name"
    return
  fi
  curl --fail --silent --show-error --location --retry 5 --retry-delay 10 \
    --continue-at - --user-agent "fetch-script" --output "$path" "$base/$name/content"
  echo "$md5  $path" | md5sum --check --quiet
  echo "ok: $name"
}

# One connection per file, all at once: Zenodo serves about 0.8 MB/s per connection.
pids=()
for entry in "${FSD50K_FILES[@]}"; do
  read -r name md5 <<<"$entry"
  fetch data/fsd50k "$FSD50K_URL" "$name" "$md5" &
  pids+=($!)
done
for entry in "${PANNS_FILES[@]}"; do
  read -r name md5 <<<"$entry"
  fetch data/panns "$PANNS_URL" "$name" "$md5" &
  pids+=($!)
done
for pid in "${pids[@]}"; do
  wait "$pid"
done

# AudioSet class names in the order of the classifier outputs (same commit as
# the model code in src/panns_cnn14.py).
labels=data/panns/class_labels_indices.csv
if ! echo "68c0b5c199d6cc789852b144cc3ab500  $labels" | md5sum --check --status 2>/dev/null; then
  curl --fail --silent --show-error --location --output "$labels" \
    "https://raw.githubusercontent.com/qiuqiangkong/audioset_tagging_cnn/d2f4b8c18eab44737fcc0de1248ae21eb43f6aa4/metadata/class_labels_indices.csv"
  echo "68c0b5c199d6cc789852b144cc3ab500  $labels" | md5sum --check --quiet
fi

# The small archives hold the labels, the per-clip licences and the README.
for name in doc ground_truth metadata; do
  unzip -q -o "data/fsd50k/FSD50K.$name.zip" -d data/fsd50k
done

# The audio is a split archive; unzip cannot read it until it is joined.
for name in "${SETS[@]}"; do
  if [[ ! -f "data/fsd50k/${name}_audio_joined.zip" ]]; then
    zip -q -s 0 "data/fsd50k/FSD50K.${name}_audio.zip" --out "data/fsd50k/${name}_audio_joined.zip"
  fi
done
echo "done; score with scripts/score_likeness.py"
