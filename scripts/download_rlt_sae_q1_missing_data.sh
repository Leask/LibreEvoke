#!/usr/bin/env bash

set -Eeuo pipefail

# Download the Q1-DATA sources that are intentionally not produced by GPU
# precomputation: TREC DL deep qrels and StackExchange raw dumps.

DATA_ROOT="${DATA_ROOT:-/home/huoju/leask/data}"
MODE="${1:-all}"
FORCE="${FORCE:-0}"
DRY_RUN="${DRY_RUN:-0}"
ALLOW_DOWNLOAD_FAILURES="${ALLOW_DOWNLOAD_FAILURES:-0}"

TREC_DL_ROOT="${TREC_DL_ROOT:-$DATA_ROOT/trec_dl}"
STACKEXCHANGE_ROOT="${STACKEXCHANGE_ROOT:-$DATA_ROOT/stackexchange}"
STACKEXCHANGE_ARCHIVE_ROOT="${STACKEXCHANGE_ARCHIVE_ROOT:-$STACKEXCHANGE_ROOT/archive/raw}"
STACKEXCHANGE_MANUAL_ROOT="${STACKEXCHANGE_MANUAL_ROOT:-$STACKEXCHANGE_ROOT/manual_current}"
STACKEXCHANGE_HF_ROOT="${STACKEXCHANGE_HF_ROOT:-$STACKEXCHANGE_ROOT/hf_duplicates}"

ARCHIVE_BASE_URL="${ARCHIVE_BASE_URL:-https://archive.org/download/stackexchange}"

DEFAULT_STACKEXCHANGE_SITES=(
    stats.stackexchange.com
    datascience.stackexchange.com
    cs.stackexchange.com
    dba.stackexchange.com
    unix.stackexchange.com
    serverfault.com
    superuser.com
    electronics.stackexchange.com
    economics.stackexchange.com
    math.stackexchange.com
)

if [ -n "${STACKEXCHANGE_SITES:-}" ]; then
    # shellcheck disable=SC2206
    STACKEXCHANGE_SITE_LIST=($STACKEXCHANGE_SITES)
else
    STACKEXCHANGE_SITE_LIST=("${DEFAULT_STACKEXCHANGE_SITES[@]}")
fi

usage() {
    cat <<EOF
Usage:
  $0 [all|trec_dl|stackexchange|stackexchange_archive|hf_duplicates|readmes]

Environment:
  DATA_ROOT                         Default: $DATA_ROOT
  TREC_DL_ROOT                      Default: $TREC_DL_ROOT
  STACKEXCHANGE_ROOT                Default: $STACKEXCHANGE_ROOT
  STACKEXCHANGE_SITES               Space-separated site archive names without .7z
  FORCE=1                           Re-download existing files
  DRY_RUN=1                         Print planned downloads only
  ALLOW_DOWNLOAD_FAILURES=1         Continue if one URL fails

Examples:
  scripts/download_rlt_sae_q1_missing_data.sh trec_dl
  STACKEXCHANGE_SITES="stats.stackexchange.com datascience.stackexchange.com" \\
    scripts/download_rlt_sae_q1_missing_data.sh stackexchange_archive
  DRY_RUN=1 scripts/download_rlt_sae_q1_missing_data.sh all
EOF
}

log() {
    printf '[q1-download] %s\n' "$*" >&2
}

die() {
    printf '[q1-download] ERROR: %s\n' "$*" >&2
    exit 1
}

need_downloader() {
    if command -v curl >/dev/null 2>&1; then
        DOWNLOADER="curl"
    elif command -v wget >/dev/null 2>&1; then
        DOWNLOADER="wget"
    else
        die "missing downloader: install curl or wget"
    fi
}

run_or_print() {
    if [ "$DRY_RUN" = "1" ]; then
        printf '[dry-run] %q' "$1"
        shift
        for arg in "$@"; do
            printf ' %q' "$arg"
        done
        printf '\n'
    else
        "$@"
    fi
}

download_file_once() {
    local url="$1"
    local dest="$2"
    local tmp="${dest}.part"

    mkdir -p "$(dirname "$dest")"
    if [ "$FORCE" != "1" ] && [ -s "$dest" ]; then
        log "skip existing $dest"
        return 0
    fi
    if [ "$FORCE" = "1" ]; then
        rm -f "$dest" "$tmp"
    fi

    log "download $url -> $dest"
    if [ "$DRY_RUN" = "1" ]; then
        return 0
    fi

    if [ "$DOWNLOADER" = "curl" ]; then
        curl -fL --retry 5 --retry-delay 5 --continue-at - \
            --output "$tmp" "$url"
    else
        wget --tries=5 --continue --output-document="$tmp" "$url"
    fi
    mv "$tmp" "$dest"
}

download_file() {
    local url="$1"
    local dest="$2"
    if download_file_once "$url" "$dest"; then
        return 0
    fi
    if [ "$ALLOW_DOWNLOAD_FAILURES" = "1" ]; then
        log "download failed but continuing: $url"
        return 0
    fi
    return 1
}

write_trec_readme() {
    local path="$TREC_DL_ROOT/README.q1-data.txt"
    mkdir -p "$TREC_DL_ROOT"
    if [ "$DRY_RUN" = "1" ]; then
        log "would write $path"
        return 0
    fi
    cat >"$path" <<EOF
RLT-SAE-Q1 TREC DL download notes

Downloaded by: scripts/download_rlt_sae_q1_missing_data.sh

Layout:
  2019/
    2019qrels-pass.txt
    2019qrels-docs.txt
    msmarco-test2019-queries.tsv.gz
    msmarco-passagetest2019-top1000.tsv.gz
    msmarco-doctest2019-top100.gz
  2020/
    2020qrels-pass.txt
    2020qrels-docs.txt
    msmarco-test2020-queries.tsv.gz
    msmarco-passagetest2020-top1000.tsv.gz
    msmarco-doctest2020-top100.gz

Important:
  NIST passage qrels use 0/1/2/3 judgments, where level 1 is same-topic
  but does not answer the question. For binary passage relevance, use rel >= 2.

Sources:
  https://trec.nist.gov/data/deep2019.html
  https://trec.nist.gov/data/deep2020.html
  https://microsoft.github.io/msmarco/TREC-Deep-Learning-2019.html
  https://microsoft.github.io/msmarco/TREC-Deep-Learning-2020.html
EOF
}

download_trec_dl() {
    need_downloader
    mkdir -p "$TREC_DL_ROOT/2019" "$TREC_DL_ROOT/2020"

    download_file \
        "https://trec.nist.gov/data/deep/2019qrels-pass.txt" \
        "$TREC_DL_ROOT/2019/2019qrels-pass.txt"
    download_file \
        "https://trec.nist.gov/data/deep/2019qrels-docs.txt" \
        "$TREC_DL_ROOT/2019/2019qrels-docs.txt"
    download_file \
        "https://msmarco.z22.web.core.windows.net/msmarcoranking/msmarco-test2019-queries.tsv.gz" \
        "$TREC_DL_ROOT/2019/msmarco-test2019-queries.tsv.gz"
    download_file \
        "https://msmarco.z22.web.core.windows.net/msmarcoranking/msmarco-passagetest2019-top1000.tsv.gz" \
        "$TREC_DL_ROOT/2019/msmarco-passagetest2019-top1000.tsv.gz"
    download_file \
        "https://msmarco.z22.web.core.windows.net/msmarcoranking/msmarco-doctest2019-top100.gz" \
        "$TREC_DL_ROOT/2019/msmarco-doctest2019-top100.gz"

    download_file \
        "https://trec.nist.gov/data/deep/2020qrels-pass.txt" \
        "$TREC_DL_ROOT/2020/2020qrels-pass.txt"
    download_file \
        "https://trec.nist.gov/data/deep/2020qrels-docs.txt" \
        "$TREC_DL_ROOT/2020/2020qrels-docs.txt"
    download_file \
        "https://msmarco.z22.web.core.windows.net/msmarcoranking/msmarco-test2020-queries.tsv.gz" \
        "$TREC_DL_ROOT/2020/msmarco-test2020-queries.tsv.gz"
    download_file \
        "https://msmarco.z22.web.core.windows.net/msmarcoranking/msmarco-passagetest2020-top1000.tsv.gz" \
        "$TREC_DL_ROOT/2020/msmarco-passagetest2020-top1000.tsv.gz"
    download_file \
        "https://msmarco.z22.web.core.windows.net/msmarcoranking/msmarco-doctest2020-top100.gz" \
        "$TREC_DL_ROOT/2020/msmarco-doctest2020-top100.gz"

    write_trec_readme
}

write_stackexchange_readme() {
    local path="$STACKEXCHANGE_ROOT/README.q1-data.txt"
    mkdir -p "$STACKEXCHANGE_ROOT" "$STACKEXCHANGE_MANUAL_ROOT"
    if [ "$DRY_RUN" = "1" ]; then
        log "would write $path"
        return 0
    fi
    cat >"$path" <<EOF
RLT-SAE-Q1 StackExchange download notes

Downloaded by: scripts/download_rlt_sae_q1_missing_data.sh

Archive.org mirror layout:
  archive/raw/<site>.7z

Manual current dump layout:
  manual_current/<site>.7z

Current official Stack Exchange dumps are not directly scriptable because
Stack Exchange now exposes the newest per-site dumps through a logged-in
profile settings flow:
  profile -> Settings -> Data dump access -> Download data

Place manually downloaded current .7z files under:
  $STACKEXCHANGE_MANUAL_ROOT

For RLT-SAE-Q1 extraction:
  - accepted-answer rows come from Posts.xml
    PostTypeId=1 question rows with AcceptedAnswerId pointing to answer rows.
  - duplicate-question rows come from PostLinks.xml
    LinkTypeId=3 means PostId is a duplicate of RelatedPostId.
  - each .7z archive should contain XML files such as Posts.xml,
    PostLinks.xml, Tags.xml, Comments.xml, Users.xml, Votes.xml.

Archive mirror:
  https://archive.org/download/stackexchange
Schema references:
  https://meta.stackexchange.com/questions/2677/database-schema-documentation-for-the-public-data-dump-and-sede
  https://meta.stackexchange.com/questions/226837/what-is-the-meaning-of-postlinks-table
EOF
}

download_stackexchange_archive() {
    need_downloader
    mkdir -p "$STACKEXCHANGE_ARCHIVE_ROOT"
    for site in "${STACKEXCHANGE_SITE_LIST[@]}"; do
        download_file \
            "$ARCHIVE_BASE_URL/${site}.7z" \
            "$STACKEXCHANGE_ARCHIVE_ROOT/${site}.7z"
    done
    write_stackexchange_readme
}

download_hf_duplicates() {
    mkdir -p "$STACKEXCHANGE_HF_ROOT"
    if ! command -v huggingface-cli >/dev/null 2>&1; then
        die "huggingface-cli not found. Install huggingface_hub or skip mode hf_duplicates."
    fi
    log "download HuggingFace stackexchange duplicate pairs -> $STACKEXCHANGE_HF_ROOT"
    run_or_print huggingface-cli \
        huggingface-cli download sentence-transformers/stackexchange-duplicates \
        --repo-type dataset \
        --local-dir "$STACKEXCHANGE_HF_ROOT" \
        --local-dir-use-symlinks False
}

case "$MODE" in
    -h|--help|help)
        usage
        ;;
    all)
        download_trec_dl
        download_stackexchange_archive
        ;;
    trec_dl)
        download_trec_dl
        ;;
    stackexchange|stackexchange_archive)
        download_stackexchange_archive
        ;;
    hf_duplicates)
        download_hf_duplicates
        ;;
    readmes)
        write_trec_readme
        write_stackexchange_readme
        ;;
    *)
        usage >&2
        die "unknown mode: $MODE"
        ;;
esac
