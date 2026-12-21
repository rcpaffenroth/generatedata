#! /bin/bash
#
# Publish everything in data/processed/ as a new commit of the HuggingFace
# dataset repo, tagged with the generatedata release that will read it, then pin
# generatedata/config.py to that commit.
#
# Every upload changes config.py, so every upload is a code change that deserves
# a release.  The snapshot therefore takes the release's name: Hub tag v0.5.0 is
# the data that generatedata v0.5.0 reads.  The git tag itself is left to you,
# because it must go on the commit that contains the new config.py, which does
# not exist until this script has run.  The commands are printed at the end.
#
# Re-run it as often as you like.  `hf upload` hashes each file and skips the
# unchanged ones, so uploading a handful of core datasets today and the full
# `generate_all(..., all=True)` sweep next month is the same command twice, and
# the second run transfers only what is new.
#
# The upload is additive: files already on the Hub with no local counterpart are
# left alone.  That is deliberate.  A half-generated data/processed/ is a normal
# state to be in, and it must never be able to delete a published dataset.

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
data_dir="$repo_root/data/processed"
config_py="$repo_root/generatedata/config.py"
card_md="$repo_root/scripts/hf_dataset_card.md"

# The repo id lives in config.py, so there is one place to change it.
HF_REPO_ID=$(sed -n "s/^HF_REPO_ID = '\(.*\)'/\1/p" "$config_py")

# --- Choose the tag, and refuse a bad one before anything is uploaded --------
# All of these checks run first because the Hub tag is created only *after* the
# upload, which can take a long time; a clash discovered then is a wasted run.
read -rp "Release tag for this snapshot (e.g. v0.5.0): " tag
# Strictly vX.Y.Z: a typo such as v03.1 is still a valid git tag, and would be
# published before anyone noticed.
if [[ ! "$tag" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    echo "Refusing: tag must look like v0.5.0, got '$tag'." >&2
    exit 1
fi
if git -C "$repo_root" rev-parse -q --verify "refs/tags/$tag" >/dev/null; then
    echo "Refusing: git tag $tag already exists, so that release is already made." >&2
    exit 1
fi
if uv run python -c "
import sys
from huggingface_hub import HfApi
refs = HfApi().list_repo_refs('$HF_REPO_ID', repo_type='dataset')
sys.exit(0 if '$tag' in [t.name for t in refs.tags] else 1)
"; then
    echo "Refusing: $HF_REPO_ID already has a tag $tag." >&2
    exit 1
fi
# The card line rewritten below must exist, or the card would silently go out
# naming the previous snapshot.
if ! grep -q '^Current snapshot: ' "$card_md"; then
    echo "Refusing: no 'Current snapshot: ' line in $card_md to rewrite." >&2
    exit 1
fi

# Writing to the Hub needs a token; reading from a public repo does not, which
# is why nothing in generatedata/ ever asks for one.
: "${HF_TOKEN:=$(cat "$repo_root/do_not_commit/huggingface_token")}"
export HF_TOKEN

echo "Uploading $data_dir -> $HF_REPO_ID (tag $tag)"

uv run hf repos create "$HF_REPO_ID" --repo-type dataset --public --exist-ok

# The dataset card is version-controlled here rather than in data/processed/,
# which is generated and gitignored.  It is rewritten in place, like config.py,
# so that git always holds exactly the card the Hub shows.
sed -i "s|^Current snapshot: .*|Current snapshot: \`$tag\`, read by generatedata \`$tag\`.|" "$card_md"
uv run hf upload "$HF_REPO_ID" "$card_md" README.md \
    --repo-type dataset --commit-message "Dataset card for $tag"

uv run hf upload "$HF_REPO_ID" "$data_dir" . \
    --repo-type dataset --commit-message "Snapshot $tag"

# A tag is for humans reading the repo history; config.py pins the commit hash
# the tag names, because a hash cannot be moved to point at different bytes.
uv run hf repos tag create "$HF_REPO_ID" "$tag" --repo-type dataset
sha=$(uv run python -c "
from huggingface_hub import HfApi
print(HfApi().repo_info('$HF_REPO_ID', repo_type='dataset', revision='$tag').sha)
")

echo "Pinning HF_REVISION = '$sha' in $config_py"
sed -i "s|^HF_REVISION = .*|HF_REVISION = '$sha'  # tag $tag|" "$config_py"

cat <<EOF

Done.  The Hub side of $tag is published.  To finish the release, give the
release heading in CHANGELOG.md the name [$tag] and today's date, then:

  git add generatedata/config.py scripts/hf_dataset_card.md CHANGELOG.md
  git commit -m "Release $tag"
  git tag -a $tag -m "Release $tag"
  git push
  git push origin $tag

Try it with:
  uv run python -c "from generatedata import load_data; print(load_data.data_names())"
EOF
