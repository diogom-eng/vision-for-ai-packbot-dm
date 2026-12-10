#!/usr/bin/env bash

set -euo pipefail

usage() {
  cat <<'EOF'
Usage: private_backup_snapshot.sh REPOSITORY_URL LABEL [SSH_KEY]

Creates a clean snapshot of the current workspace and pushes it to a private
backup repository. Git-ignored datasets, outputs, checkpoints, videos, bags,
caches, and build artifacts are not copied.
EOF
}

if [[ $# -lt 2 || $# -gt 3 ]]; then
  usage >&2
  exit 2
fi

repository_url=$1
label=$2
ssh_key=${3:-}
workspace=$(git rev-parse --show-toplevel)
snapshot_dir=$(mktemp -d "${TMPDIR:-/tmp}/gdrnpp-private-backup.XXXXXX")

cleanup() {
  find "$snapshot_dir" -depth -delete 2>/dev/null || true
}
trap cleanup EXIT

if [[ -n "$ssh_key" ]]; then
  if [[ ! -f "$ssh_key" ]]; then
    echo "SSH key not found: $ssh_key" >&2
    exit 1
  fi
  export GIT_SSH_COMMAND="ssh -i $ssh_key -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new"
fi

git clone --depth 1 --quiet "$repository_url" "$snapshot_dir"
git -C "$snapshot_dir" rm -rq --ignore-unmatch .

file_list=$(mktemp "${TMPDIR:-/tmp}/gdrnpp-private-backup-files.XXXXXX")
trap 'find "$snapshot_dir" -depth -delete 2>/dev/null || true; rm -f "$file_list"' EXIT

git -C "$workspace" ls-files --cached --others --exclude-standard -z > "$file_list"
rsync -a --from0 --files-from="$file_list" --ignore-missing-args \
  "$workspace/" "$snapshot_dir/"

git -C "$snapshot_dir" add -A

oversized=$(
  git -C "$snapshot_dir" ls-files -z \
    | xargs -0 -r -I{} find "$snapshot_dir/{}" -maxdepth 0 -type f -size +95M -print 2>/dev/null \
    || true
)
if [[ -n "$oversized" ]]; then
  printf 'Refusing to back up files larger than 95 MiB:\n%s\n' "$oversized" >&2
  exit 1
fi

if git -C "$snapshot_dir" diff --cached --quiet; then
  echo "Backup is already up to date."
  exit 0
fi

git -C "$snapshot_dir" config user.name "${BACKUP_GIT_NAME:-Diogo Martins}"
git -C "$snapshot_dir" config user.email "${BACKUP_GIT_EMAIL:-diogom-eng@users.noreply.github.com}"
git -C "$snapshot_dir" commit -q -m "Backup $label $(date -Iseconds)"
git -C "$snapshot_dir" push origin HEAD:main
git -C "$snapshot_dir" log -1 --oneline
