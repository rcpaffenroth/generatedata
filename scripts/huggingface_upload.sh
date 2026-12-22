#! /bin/bash
#
# Release generatedata vX.Y.Z together with the data it reads.
#
# Run this when the committed code is what you want to release and
# data/processed/ holds the data it should serve.  It checks everything it can,
# shows you what it found, asks once, and then does every step:
#
#   1. upload the dataset card and data/processed/ to the HuggingFace repo
#   2. tag that Hub commit vX.Y.Z
#   3. pin generatedata/config.py to the Hub commit's hash
#   4. check that the pinned code really loads the new snapshot
#   5. commit config.py and the card as "Release vX.Y.Z", tag it, push both
#
# Each command is echoed as it runs and listed again at the end, as a crib
# sheet for doing it by hand.
#
# Why this order: config.py pins a commit *hash* (a hash can never be moved to
# point at different bytes, so a release always reads the same data), and the
# hash does not exist until the upload is done.  So the git release commit and
# tag have to come last.  That is also the safe order: if the upload fails,
# nothing has been tagged or committed, and you simply run the script again.
#
# The upload is additive: files on the Hub with no local counterpart are left
# alone.  But info.json, the index load_data reads, is overwritten, and a
# dataset missing from the index is invisible.  So the checks below refuse a
# data/processed/ whose index has lost any dataset the current release serves.

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
data_dir="$repo_root/data/processed"
config_py="$repo_root/generatedata/config.py"
card_md="$repo_root/scripts/hf_dataset_card.md"
token_file="$repo_root/do_not_commit/huggingface_token"

HF_REPO_ID=$(sed -n "s/^HF_REPO_ID = '\(.*\)'/\1/p" "$config_py")
current_revision=$(sed -n "s/^HF_REVISION = '\([^']*\)'.*/\1/p" "$config_py")

refuse() { echo "Refusing: $*" >&2; exit 1; }

ran=()
run() { echo "+ $*"; ran+=("$*"); "$@"; }

latest=$(git tag --list 'v*.*.*' --sort=-v:refname | head -1)
read -rp "Release tag (latest is ${latest:-none}): " tag

# --- Checks: nothing below is created or changed until you say yes ----------
echo
echo "Checking..."

# Strictly vX.Y.Z, and newer than the latest release: catches v03.1 and v0.5.1
# typed for v0.5.3.
[[ "$tag" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] || refuse "tag must look like v0.5.0, got '$tag'."
if [[ -n "$latest" ]]; then
    newest=$(printf '%s\n' "$latest" "$tag" | sort -V | tail -1)
    [[ "$newest" == "$tag" && "$tag" != "$latest" ]] || refuse "$tag is not newer than $latest."
fi
! git rev-parse -q --verify "refs/tags/$tag" >/dev/null || refuse "git tag $tag already exists locally."
[[ -z "$(git ls-remote --tags origin "refs/tags/$tag")" ]] || refuse "git tag $tag already exists on origin."
if uv run python -c "
import sys
from huggingface_hub import HfApi
refs = HfApi().list_repo_refs('$HF_REPO_ID', repo_type='dataset')
sys.exit(0 if '$tag' in [t.name for t in refs.tags] else 1)
"; then
    refuse "$HF_REPO_ID already has a tag $tag."
fi

# The release is the committed code, so there must be nothing uncommitted, and
# nothing on origin that this branch has not seen.
[[ -z "$(git status --porcelain)" ]] || refuse "uncommitted changes (git status)."
git fetch -q origin
behind=$(git rev-list --count 'HEAD..@{upstream}')
[[ "$behind" == 0 ]] || refuse "branch is $behind commit(s) behind origin; pull first."

# The CHANGELOG entry is prose only you can write, so it must already be there.
grep -q "^## \[$tag\] - [0-9]\{4\}-[0-9]\{2\}-[0-9]\{2\}" CHANGELOG.md \
    || refuse "CHANGELOG.md has no '## [$tag] - YYYY-MM-DD' heading."
grep -q '^Current snapshot: ' "$card_md" || refuse "no 'Current snapshot: ' line in $card_md to rewrite."
[[ -n "${HF_TOKEN:-}" || -s "$token_file" ]] || refuse "no HF_TOKEN and no $token_file; uploading needs one."

# The data itself: was it generated, is every indexed dataset's data present,
# and does the index still contain everything the current release serves?
# Prints a summary to stderr and the number of datasets to stdout.
n_local=$(uv run python - "$data_dir" "$HF_REPO_ID" "$current_revision" <<'EOF'
import json, sys
from datetime import datetime
from pathlib import Path
from huggingface_hub import hf_hub_download

data_dir, repo_id, revision = Path(sys.argv[1]), sys.argv[2], sys.argv[3]

index = data_dir / "info.json"
if not index.exists():
    sys.exit(f"Refusing: no {index}.  Has the data been generated?")
local = json.loads(index.read_text())

# The files load_data reads for each dataset (see load_data.py).
missing = []
for name, meta in local.items():
    if meta.get("storage") == "npy":
        parts = ["final_means.npy", "ut_fixed.npy"]
    else:
        parts = ["start.parquet", "target.parquet"]
    missing += [f"{name}_{p}" for p in parts if not (data_dir / f"{name}_{p}").exists()]
if missing:
    sys.exit(f"Refusing: info.json lists {len(missing)} file(s) that are not in "
             f"{data_dir}, e.g. {missing[:5]}")

published = json.loads(Path(hf_hub_download(
    repo_id, "info.json", repo_type="dataset", revision=revision)).read_text())
dropped = sorted(set(published) - set(local))
if dropped:
    sys.exit(f"Refusing: the current release serves {len(dropped)} dataset(s) that "
             f"the local info.json lacks, and uploading would hide them: {dropped[:10]}")

added = sorted(set(local) - set(published))
newest = max(p.stat().st_mtime for p in data_dir.iterdir())
print(f"  datasets: {len(local)} local, {len(published)} in the current release, "
      f"{len(added)} new", file=sys.stderr)
if added:
    print(f"  new: {added[:10]}{' ...' if len(added) > 10 else ''}", file=sys.stderr)
print(f"  newest file in data/processed: "
      f"{datetime.fromtimestamp(newest):%Y-%m-%d %H:%M}", file=sys.stderr)
print(len(local))
EOF
)

cat <<EOF

All checks passed.
  branch:   $(git rev-parse --abbrev-ref HEAD) at $(git rev-parse --short HEAD)
  Hub repo: $HF_REPO_ID (currently pinned: ${current_revision:0:12})
  release:  $tag

This will upload data/processed/ and the dataset card to the Hub, tag it $tag,
pin config.py to it, commit "Release $tag", tag that commit, and push.

EOF
read -rp "Proceed [y/N]? " answer
[[ "$answer" =~ ^[Yy]$ ]] || { echo "Nothing done."; exit 0; }

# --- Do it -------------------------------------------------------------------
: "${HF_TOKEN:=$(cat "$token_file")}"
export HF_TOKEN

# The card goes up from a temporary copy and is written back into the repo only
# once the upload has succeeded, so a failed upload leaves the tree clean and
# the script can simply be run again.
card_tmp=$(mktemp)
sed "s|^Current snapshot: .*|Current snapshot: \`$tag\`, read by generatedata \`$tag\`.|" \
    "$card_md" > "$card_tmp"

run uv run hf upload "$HF_REPO_ID" "$card_tmp" README.md \
    --repo-type dataset --commit-message "Dataset card for $tag"
run uv run hf upload "$HF_REPO_ID" "$data_dir" . \
    --repo-type dataset --commit-message "Snapshot $tag"
run uv run hf repos tag create "$HF_REPO_ID" "$tag" --repo-type dataset

sha=$(uv run python -c "
from huggingface_hub import HfApi
print(HfApi().repo_info('$HF_REPO_ID', repo_type='dataset', revision='$tag').sha)
")
echo "Hub tag $tag is commit $sha"

cp "$card_tmp" "$card_md"
run sed -i "s|^HF_REVISION = .*|HF_REVISION = '$sha'  # tag $tag|" "$config_py"

# The end-to-end check: the code as it is about to be committed downloads the
# index from the new pin and sees every dataset.  If this fails, nothing in git
# has been committed or tagged yet.
n_remote=$(uv run python -c "from generatedata import load_data; print(len(load_data.data_names()))")
[[ "$n_remote" == "$n_local" ]] \
    || refuse "the pinned snapshot lists $n_remote datasets, data/processed/ has $n_local."
echo "The pinned snapshot lists all $n_remote datasets."

run git commit -m "Release $tag" -- "$config_py" "$card_md"
run git tag -a "$tag" -m "Release $tag"
run git push
run git push origin "$tag"

echo
echo "Done.  Release $tag is published.  The commands were:"
printf '  %s\n' "${ran[@]}"
echo "(The Hub commit hash came from HfApi().repo_info(..., revision='$tag').sha.)"
