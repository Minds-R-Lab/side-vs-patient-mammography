#!/usr/bin/env bash
# ================================================================
#  push.sh — initialise and push this repository to GitHub.
#
#  Run from a bash shell (Linux, macOS, or Git Bash on Windows)
#  inside the repository folder. The first push will prompt for
#  your GitHub username and a Personal Access Token (PAT). Your
#  OS keychain (osxkeychain on macOS, libsecret on Linux,
#  Windows Credential Manager via Git Credential Manager on
#  Windows/Git Bash) will remember them after the first push.
#
#  Important security notes:
#    * NEVER paste a PAT into a chat, an email, a screenshot, or
#      any document. Treat any PAT that has touched a transcript
#      as compromised and revoke it immediately at
#         https://github.com/settings/tokens
#    * Generate a fresh PAT with the minimum scopes you need
#      (for pushing to a public repo, only "repo" is required;
#      for a private repo, also "repo:status").
#    * Set an expiration on the PAT (e.g. 90 days).
# ================================================================
set -euo pipefail

REMOTE_URL="https://github.com/Minds-R-Lab/side-vs-patient-mammography.git"
DEFAULT_BRANCH="main"
COMMIT_MESSAGE="Initial commit: code, per-case predictions, and reanalysis scripts"

if ! command -v git >/dev/null 2>&1; then
    echo "[ERROR] git is not installed. Install it via your package manager and re-run."
    exit 1
fi

if [[ ! -d .git ]]; then
    git init
else
    echo "[info] .git directory already exists; skipping git init."
fi

git add .

if ! git diff --cached --quiet; then
    git commit -m "$COMMIT_MESSAGE"
else
    echo "[info] Nothing to commit; working tree clean."
fi

git branch -M "$DEFAULT_BRANCH"

if ! git remote get-url origin >/dev/null 2>&1; then
    git remote add origin "$REMOTE_URL"
else
    echo "[info] Remote 'origin' already configured."
fi

echo
echo "[info] About to push to $REMOTE_URL (branch $DEFAULT_BRANCH)."
echo "[info] If this is your first push, GitHub will prompt for your"
echo "[info] username and Personal Access Token (used as the password)."
echo

git push -u origin "$DEFAULT_BRANCH"

echo
echo "[done] Repository pushed successfully."
echo "[next] Recommended next steps:"
echo "  1. Visit https://github.com/Minds-R-Lab/side-vs-patient-mammography"
echo "     and confirm the README renders correctly."
echo "  2. Enable Zenodo integration to mint a DOI:"
echo "       https://zenodo.org/account/settings/github/"
echo "  3. Cut a release: git tag v1.0 && git push --tags"
