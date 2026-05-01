@echo off
REM ================================================================
REM  push.bat — initialise and push this repository to GitHub.
REM
REM  Run from a Windows command prompt (cmd.exe) inside the repo
REM  folder. The first push will prompt for your GitHub username and
REM  a Personal Access Token (PAT). Windows Credential Manager will
REM  remember them after the first successful push.
REM
REM  Important security notes:
REM    * NEVER paste a PAT into a chat, an email, a screenshot, or
REM      any document. Treat any PAT that has touched a transcript
REM      as compromised and revoke it immediately at:
REM         https://github.com/settings/tokens
REM    * Generate a fresh PAT with the minimum scopes you need
REM      (for pushing to a public repo, only "repo" is required;
REM      for a private repo, also "repo:status").
REM    * Set an expiration on the PAT (e.g. 90 days).
REM ================================================================

setlocal

REM ---- Configurable variables --------------------------------------
set "REMOTE_URL=https://github.com/Minds-R-Lab/side-vs-patient-mammography.git"
set "DEFAULT_BRANCH=main"
set "COMMIT_MESSAGE=Initial commit: code, per-case predictions, and reanalysis scripts"
REM ------------------------------------------------------------------

where git >nul 2>&1
if errorlevel 1 (
    echo [ERROR] git is not on PATH. Install Git for Windows from https://git-scm.com/download/win and re-run.
    exit /b 1
)

if exist ".git" (
    echo [info] .git directory already exists; skipping git init.
) else (
    git init
    if errorlevel 1 exit /b 1
)

git add .
if errorlevel 1 exit /b 1

REM Only commit if there are staged changes.
git diff --cached --quiet
if errorlevel 1 (
    git commit -m "%COMMIT_MESSAGE%"
    if errorlevel 1 exit /b 1
) else (
    echo [info] Nothing to commit; working tree clean.
)

git branch -M %DEFAULT_BRANCH%

git remote get-url origin >nul 2>&1
if errorlevel 1 (
    git remote add origin %REMOTE_URL%
) else (
    echo [info] Remote 'origin' already configured.
)

echo.
echo [info] About to push to %REMOTE_URL% (branch %DEFAULT_BRANCH%).
echo [info] If this is your first push, GitHub will prompt for your
echo [info] username and Personal Access Token (used as the password).
echo.

git push -u origin %DEFAULT_BRANCH%
if errorlevel 1 (
    echo.
    echo [ERROR] Push failed. Common causes:
    echo   * The repository does not yet exist on GitHub. Create an
    echo     EMPTY repo at %REMOTE_URL% first (no README, no LICENSE).
    echo   * Your PAT does not have the "repo" scope or has expired.
    echo   * Your local branch name does not match the remote default.
    exit /b 1
)

echo.
echo [done] Repository pushed successfully.
echo [next] Recommended next steps:
echo   1. Visit https://github.com/Minds-R-Lab/side-vs-patient-mammography
echo      and confirm the README renders correctly.
echo   2. Enable Zenodo integration to mint a DOI:
echo        https://zenodo.org/account/settings/github/
echo   3. Cut a release: git tag v1.0 ^&^& git push --tags
echo.

endlocal
