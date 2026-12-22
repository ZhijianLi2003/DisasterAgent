#!/usr/bin/env bash
# Download service weights and restore missing retrieval index files.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

usage() {
    cat <<'HELP'
Usage: bash scripts/download_weights.sh [TARGET] [--check | --dry-run]

Targets:
  all          All online perception tools and RAG (default)
  perception   SAM3, DTR with DINOv3, ChangeOS, and both ChangeMamba models
  sam3 | dtr | changeos | changemamba
  rag          Qwen3-VL-Embedding-2B and the retrieval index
  rag-model    Qwen3-VL-Embedding-2B only
  rag-index    Keep existing index files and restore missing ones from GitHub

Options:
  --check      Verify model assets and check index file presence without downloading
  --dry-run    Show the selected paths without writing or downloading
  -h, --help   Show this help

Model assets use SHA-256 checksums and support resumable downloads.
Index files have no fixed size or checksum. Existing files are never overwritten.
Optional settings: HF_ENDPOINT, MODELSCOPE_ENDPOINT, RAG_INDEX_BASE_URL.
The index is included in the repository. RAG_INDEX_BASE_URL overrides the
GitHub fallback URL for missing index files.
HELP
}

target=""
mode=download
for arg in "$@"; do
    case "$arg" in
        -h|--help) usage; exit 0 ;;
        --check|--dry-run)
            [[ "$mode" == download ]] || { echo "Choose one mode." >&2; exit 2; }
            mode="${arg#--}" ;;
        all|perception|sam3|dtr|changeos|changemamba|rag|rag-model|rag-index)
            [[ -z "$target" ]] || { echo "Choose one target." >&2; exit 2; }
            target="$arg" ;;
        *) echo "Unknown argument: $arg" >&2; usage >&2; exit 2 ;;
    esac
done
target="${target:-all}"
[[ -d disasteragent ]] || { echo "Missing disasteragent/ under $ROOT" >&2; exit 1; }

hf="${HF_ENDPOINT:-https://huggingface.co}"
dataset="${hf%/}/datasets/warriorLZJ/DisasterAgent/resolve/main"
weights="$dataset/online_tool_weight"
ms="${MODELSCOPE_ENDPOINT:-https://www.modelscope.cn}"
models="${ms%/}/models"
index_url="${RAG_INDEX_BASE_URL:-https://raw.githubusercontent.com/ZhijianLi2003/DisasterAgent/main/disasteragent/rag/embedding_lib}"
tools=disasteragent/tool/server/on_line

file_ready() {
    [[ -f "$1" ]] || return 1
    # The retrieval index can be customized independently of the model release.
    [[ -n "$2" ]] || return 0
    local sum
    sum=$(sha256sum < "$1") || return 1
    [[ "${sum%% *}" == "$2" ]]
}

# Keep partial downloads separate from the files read by running services.
download() (
    local dest="$1" url="$2" size="$3" hash="$4" part="$1.part"
    local dir="${dest%/*}"
    mkdir -p -- "$dir" || return 1
    exec 9< "$dir" || return 1
    flock -n 9 || { echo "Another download is using $dir" >&2; return 1; }
    [[ ! -e "$dest" && ! -L "$dest" ]] || { file_ready "$dest" "$hash"; return; }
    if [[ -L "$part" || ( -e "$part" && ! -f "$part" ) ]]; then
        echo "Invalid partial file: $part" >&2
        return 1
    fi
    # Always restart incomplete index downloads to avoid mixing index versions.
    local -a resume=()
    if [[ -n "$hash" ]]; then
        resume=(--continue-at -)
    fi
    if [[ -z "$hash" || ! -f "$part" || $(stat -c %s -- "$part") -lt "$size" ]]; then
        printf '[GET]  %s\n' "$dest"
        curl -q --fail --location --show-error --progress-bar \
            --proto '=https' --proto-redir '=https' --retry 3 --retry-delay 2 \
            --connect-timeout 20 --speed-limit 1024 --speed-time 90 \
            "${resume[@]}" --output "$part" "$url" || return 1
    fi
    if ! file_ready "$part" "$hash"; then
        echo "Missing download or checksum mismatch. Inspect $part before retrying." >&2
        return 1
    fi
    mv -nT -- "$part" "$dest" && [[ ! -e "$part" ]]
)

count=0
failed=0
fetch() {
    local dest="$1/$2" url="${3%/}/$2" size="" hash=""
    if [[ "$4" != index ]]; then
        size="$4"
        hash="${5:?Missing model checksum for $dest}"
    fi
    count=$((count + 1))
    if [[ "$mode" == dry-run ]]; then
        printf '[PLAN] %s%s\n' "$dest" "${size:+ ($size bytes)}"
        return
    fi
    if [[ -e "$dest" || -L "$dest" ]]; then
        if file_ready "$dest" "$hash"; then
            printf '[OK]   %s\n' "$dest"
            return
        fi
        echo "[FAIL] Invalid file path or checksum mismatch. Kept $dest" >&2
    elif [[ "$mode" == check ]]; then
        echo "[MISS] $dest" >&2
    elif download "$dest" "$url" "$size" "$hash"; then
        printf '[OK]   %s\n' "$dest"
        return
    else
        echo "[FAIL] Could not download $dest" >&2
    fi
    failed=$((failed + 1))
}

printf 'DisasterAgent | %s | %s\n' "$target" "$mode"

if [[ "$target" == all || "$target" == perception || "$target" == sam3 ]]; then
    dir="$tools/sam3_tool/weight/sam3"
    fetch "$dir" sam3.pt "$models/facebook/sam3/resolve/master" 3450062241 9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e
fi

if [[ "$target" == all || "$target" == perception || "$target" == dtr ]]; then
    dir="$tools/DTR_tool/weight"
    fetch "$dir" DTR_tool_weight.pth "$weights" 48171730 cd4825fd1de272e98f3925c5a7e294db80279a478f555f8a26586911302b7841
    dir="$dir/dinov3_L16"
    dino="$models/facebook/dinov3-vitl16-pretrain-sat493m/resolve/master"
    fetch "$dir" config.json "$dino" 745 135ecd23e34a70b6fbed8b083fdecb319b7e3a54e3d849258bbe4ddcf1783bb5
    fetch "$dir" configuration.json "$dino" 74 2e298ee07ca76e112e8cb5524061000871a464b0088d14becb7d0564215a9380
    fetch "$dir" model.safetensors "$dino" 1212559808 4e6356d992c1301b5e7c275f465e47296c5c4ad17052e262b29fc21e82ccc698
    fetch "$dir" preprocessor_config.json "$dino" 585 75df1d1f640a714fc160a5041554c5624e5d0cc4c81af2ca7695725f2c9d8c01
fi

if [[ "$target" == all || "$target" == perception || "$target" == changeos ]]; then
    dir="$tools/ChangeOS_tool/weight"
    fetch "$dir" changeos_r101.pt "$weights" 233553904 5e8c3dd967c03cb63f9f1c327a90532126e8e9433d6c792c93661f33e440a2c5
fi

if [[ "$target" == all || "$target" == perception || "$target" == changemamba ]]; then
    dir="$tools/ChangeMamba_tool/building_tool/weight"
    fetch "$dir" building_weight.pth "$weights" 676111780 e3fe34e5e237c77fc2848ce7a3ac8d32ff171bf64e6b87e2336d681a9f0d2f72
    dir="$tools/ChangeMamba_tool/road_tool/weight"
    fetch "$dir" road_weight.pth "$weights" 676111780 eadaeec3f3af45aea32c867549f3c6b16d35b0029ae69f5b635fd1085aa27725
fi

if [[ "$target" == all || "$target" == rag || "$target" == rag-model ]]; then
    dir="disasteragent/rag/weight/QwenVL_embedding"
    qwen="$models/Qwen/Qwen3-VL-Embedding-2B/resolve/master"
    fetch "$dir" added_tokens.json "$qwen" 707 c0284b582e14987fbd3d5a2cb2bd139084371ed9acbae488829a1c900833c680
    fetch "$dir" chat_template.jinja "$qwen" 5519 a47e6afb389f86f45be7810f17d2686fd42b2bec7ba6e6958abf85845af258c5
    fetch "$dir" config.json "$qwen" 1570 9172f55b0b9cce70b7f67b10c58a408ccf3ec15c587e6efd4d5f41631237fded
    fetch "$dir" configuration.json "$qwen" 54 ab5336ae1ae17295c692c8164145540b8992abe63d59a09b259142ea7358b911
    fetch "$dir" merges.txt "$qwen" 1671853 8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5
    fetch "$dir" model.safetensors "$qwen" 4255140312 c73fa9caeddeb3ff831d46c085a7a5708343248ca777e90f2d486964464509c1
    fetch "$dir" preprocessor_config.json "$qwen" 783 d75c1f9f474add87cb0188d43c4fbf5c232d2af64f156fcefc5311089049100d
    fetch "$dir" special_tokens_map.json "$qwen" 613 76862e765266b85aa9459767e33cbaf13970f327a0e88d1c65846c2ddd3a1ecd
    fetch "$dir" tokenizer_config.json "$qwen" 5404 355f2b4e5bad7b01f11ef6cb68ebc176f61b95c3276092ea225b1bea0e01e95c
    fetch "$dir" tokenizer.json "$qwen" 11423705 def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a
    fetch "$dir" video_preprocessor_config.json "$qwen" 817 59c5c9eb52182eb14c06ffb10ca9effd29adce5f238a95de23ca14a38dbd2cb1
    fetch "$dir" vocab.json "$qwen" 2776833 ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910
fi

if [[ "$target" == all || "$target" == rag || "$target" == rag-index ]]; then
    dir="disasteragent/rag/embedding_lib"
    before_index=$failed
    for file in embedding_ids.json embedding_vectors.npy rag_retrieval_targets.json; do
        fetch "$dir" "$file" "$index_url" index
    done
    if (( failed > before_index )); then
        echo "To restore missing files, run: bash scripts/download_weights.sh rag-index" >&2
    fi
fi

if (( failed )); then
    printf 'Failed: %d of %d files. See the paths above.\n' "$failed" "$count" >&2
    exit 1
fi
if [[ "$mode" == dry-run ]]; then
    printf 'Planned %d files. No changes made.\n' "$count"
else
    printf 'Ready: %d files.\n' "$count"
fi
