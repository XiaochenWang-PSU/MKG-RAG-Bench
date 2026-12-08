#!/usr/bin/env bash
# Download the images used by MKG-RAG-Bench (the text data is already in this repository).
#
#   bash download_data.sh          # both subsets
#   bash download_data.sh m        # MKG-RAG-Bench-M only: 2,358 MIMIC-CXR-JPG images (~4 GB)
#   bash download_data.sh g        # MKG-RAG-Bench-G only: 5,130 MARS images (1.7 GB)
#
# M images come from PhysioNet and need your own credentialed PhysioNet account with access to
# MIMIC-CXR-JPG 2.0.0 (https://physionet.org/content/mimic-cxr-jpg/2.0.0/). The script asks for your
# PhysioNet username and password; the password is only passed to wget and is never stored.
# G images are the MARS images (https://github.com/zjunlp/MKG_Analogy) that the benchmark uses,
# downloaded from the release page of this repository.
#
# Re-running the script resumes an interrupted download and skips images that are already complete.
#
# Optional environment variables:
#   PHYSIONET_USER, PHYSIONET_PASSWORD   skip the prompts (e.g. for unattended runs)
#   M_OUT     M download root   (default: MKG-RAG-BENCH-M; images go to $M_OUT/physionet.org/files/...)
#   G_OUT     G image folder    (default: MKG-RAG-BENCH-G/images_subset_kg)
#   G_TMP     where the G archive is stored while extracting (default: MKG-RAG-BENCH-G/.download)
#   KEEP_ARCHIVE=1   keep the G archive after a successful extraction

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WHAT="${1:-all}"

M_MAP="${ROOT}/MKG-RAG-BENCH-M/image_mapping.csv"
M_OUT="${M_OUT:-${ROOT}/MKG-RAG-BENCH-M}"
PHYSIONET_BASE="${PHYSIONET_BASE:-https://physionet.org/files/mimic-cxr-jpg/2.0.0/}"
M_PREFIX="physionet.org/files/mimic-cxr-jpg/2.0.0/"

G_LIST="${G_LIST:-${ROOT}/MKG-RAG-BENCH-G/images_subset_kg.txt}"
G_OUT="${G_OUT:-${ROOT}/MKG-RAG-BENCH-G/images_subset_kg}"
G_TMP="${G_TMP:-${ROOT}/MKG-RAG-BENCH-G/.download}"
G_URL="${G_URL:-https://github.com/XiaochenWang-PSU/MKG-RAG-Bench/releases/download/v2.0/MKG-RAG-Bench-G-images.tar.gz}"
G_SIZE="${G_SIZE:-1681932186}"
G_SHA256="${G_SHA256:-cbd5cca3fa252a44a6fb872c5834b0d9cdf0bcf66e5e70d91b6a3935f1eecb3c}"

say()  { printf '\n==> %s\n' "$*"; }
die()  { printf '\nERROR: %s\n' "$*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || die "'$1' is required but not installed."; }

is_jpeg() {  # complete JPEG: ends with the FF D9 marker
    [ -s "$1" ] && [ "$(tail -c 2 "$1" | od -An -tx1 | tr -d ' \n')" = "ffd9" ]
}

free_gb() {  # free space (GB) on the file system holding $1
    local d="$1"; while [ ! -d "$d" ]; do d="$(dirname "$d")"; done
    df -Pk "$d" | awk 'NR==2 {printf "%d", $4 / 1048576}'
}

# --------------------------------------------------------------------------------------------
# MKG-RAG-Bench-M: MIMIC-CXR-JPG images from PhysioNet
# --------------------------------------------------------------------------------------------
download_m() {
    need wget
    [ -f "$M_MAP" ] || die "missing $M_MAP"
    say "MKG-RAG-Bench-M: MIMIC-CXR-JPG images -> ${M_OUT}/${M_PREFIX}"

    local work="$WORK"

    # Paths inside MIMIC-CXR-JPG 2.0.0 that are not on disk yet (or are incomplete)
    local total=0 todo=0 path inside
    : > "$work/todo.txt"
    while IFS=, read -r _ path; do
        path="${path%$'\r'}"
        total=$((total + 1))
        is_jpeg "${M_OUT}/${path}" && continue
        # An interrupted download or a saved error page: fetch the whole image again
        rm -f "${M_OUT}/${path}"
        inside="${path#"$M_PREFIX"}"
        printf '%s%s\n' "$PHYSIONET_BASE" "$inside" >> "$work/todo.txt"
        todo=$((todo + 1))
    done < <(tail -n +2 "$M_MAP")
    echo "${total} images needed, $((total - todo)) already complete, ${todo} to download."

    if [ "$todo" -gt 0 ]; then
        [ "$(free_gb "$M_OUT")" -ge $(( todo * 2 / 1000 + 1 )) ] || \
            echo "Warning: about $(( todo * 2 / 1000 + 1 )) GB may be needed in ${M_OUT}."

        local user="${PHYSIONET_USER:-}" pass="${PHYSIONET_PASSWORD:-}"
        [ -n "$user" ] || read -rp "PhysioNet username: " user
        [ -n "$pass" ] || { read -rsp "PhysioNet password for ${user}: " pass; echo; }
        # Credentials go to wget through a private config file, so they never show up in `ps`.
        ( umask 077; printf 'http_user = %s\nhttp_password = %s\n' "$user" "$pass" > "$work/wgetrc" )
        unset pass

        local wg=(wget --tries=5 --waitretry=10 --timeout=60 -x -nH -P "${M_OUT}/physionet.org")

        # Try one file first so that a wrong password or missing access stops right away.
        local first rc=0
        first="$(head -n 1 "$work/todo.txt")"
        WGETRC="$work/wgetrc" "${wg[@]}" -q "$first" || rc=$?
        case "$rc" in
            0) ;;
            6) die "PhysioNet rejected the username/password (use your PhysioNet username, not your email)." ;;
            8) die "PhysioNet refused the request (HTTP 403/404). Make sure your account is credentialed,
       has completed the CITI training, and has signed the data use agreement on
       https://physionet.org/content/mimic-cxr-jpg/2.0.0/ ." ;;
            *) die "wget failed with exit code ${rc} on ${first} (network problem?). Re-run to retry." ;;
        esac

        tail -n +2 "$work/todo.txt" > "$work/rest.txt"
        if [ -s "$work/rest.txt" ]; then
            WGETRC="$work/wgetrc" "${wg[@]}" -nv -i "$work/rest.txt" || \
                echo "Some downloads failed; they are listed below and will be retried if you re-run."
        fi
    fi

    # Verify every image
    local ok=0 missing="${M_OUT}/missing_m_images.txt"
    : > "$missing"
    while IFS=, read -r _ path; do
        path="${path%$'\r'}"
        if is_jpeg "${M_OUT}/${path}"; then ok=$((ok + 1)); else echo "$path" >> "$missing"; fi
    done < <(tail -n +2 "$M_MAP")
    if [ "$ok" -eq "$total" ]; then
        rm -f "$missing"
        say "MKG-RAG-Bench-M: ${ok}/${total} images present and complete."
    else
        die "MKG-RAG-Bench-M: only ${ok}/${total} images complete; missing ones are listed in ${missing}. Re-run to retry."
    fi
}

# --------------------------------------------------------------------------------------------
# MKG-RAG-Bench-G: MARS images (the subset the benchmark uses, from this repository's release)
# --------------------------------------------------------------------------------------------
count_g() {  # number of listed G images present
    local n=0 f
    while IFS= read -r f; do
        f="${f%$'\r'}"; [ -n "$f" ] || continue
        [ -s "${G_OUT}/${f}" ] && n=$((n + 1))
    done < "$G_LIST"
    echo "$n"
}

sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
    elif command -v shasum >/dev/null 2>&1; then shasum -a 256 "$1" | cut -d' ' -f1
    fi
}

download_g() {
    need wget
    need tar
    [ -f "$G_LIST" ] || die "missing $G_LIST"
    local total have
    total="$(grep -c . "$G_LIST")"
    have="$(count_g)"
    say "MKG-RAG-Bench-G: MARS images -> ${G_OUT}"
    echo "${total} images needed, ${have} already present."
    if [ "$have" -eq "$total" ]; then
        say "MKG-RAG-Bench-G: ${have}/${total} images present."
        return
    fi

    mkdir -p "$G_TMP" "$G_OUT"
    local archive="${G_TMP}/MKG-RAG-Bench-G-images.tar.gz" size=0
    [ -f "$archive" ] && size="$(wc -c < "$archive" | tr -d ' ')"
    if [ "$size" -gt "$G_SIZE" ]; then rm -f "$archive"; size=0; fi
    if [ "$size" -ne "$G_SIZE" ]; then
        [ "$(free_gb "$G_TMP")" -ge 4 ] || echo "Warning: about 4 GB of free space is needed in ${G_TMP}."
        echo "Downloading the MKG-RAG-Bench-G images (1.7 GB) ..."
        wget --tries=10 --waitretry=10 --timeout=60 -c --progress=dot:giga -O "$archive" "$G_URL" || true
        size=0; [ -f "$archive" ] && size="$(wc -c < "$archive" | tr -d ' ')"
        [ "$size" -eq "$G_SIZE" ] || die "the download is incomplete (${size} of ${G_SIZE} bytes) from
       ${G_URL}
       Re-run the script to resume."
    fi

    local sum; sum="$(sha256_of "$archive")"
    if [ -n "$sum" ] && [ "$sum" != "$G_SHA256" ]; then
        rm -f "$archive"
        die "the downloaded file is corrupted (SHA-256 mismatch) and has been removed. Re-run the script."
    fi

    echo "Extracting ..."
    tar -xzf "$archive" -C "$G_OUT" --strip-components=1

    have="$(count_g)"
    if [ "$have" -eq "$total" ]; then
        if [ "${KEEP_ARCHIVE:-0}" != "1" ]; then rm -f "$archive"; rmdir "$G_TMP" 2>/dev/null || true; fi
        say "MKG-RAG-Bench-G: ${have}/${total} images present."
    else
        die "MKG-RAG-Bench-G: only ${have}/${total} images present after extraction. The archive is kept at ${archive}."
    fi
}

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT   # also removes the temporary wget config holding the PhysioNet password

case "$WHAT" in
    all) download_m; download_g ;;
    m|M) download_m ;;
    g|G) download_g ;;
    -h|--help) sed -n '2,21p' "$0" ;;
    *) die "unknown argument '$WHAT' (use: all, m or g)" ;;
esac
