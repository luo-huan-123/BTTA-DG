# Run in PowerShell from this folder:  .\setup_github.ps1
# Before running: create an EMPTY repository on GitHub (no README/license), then set $RepoUrl below.

$ErrorActionPreference = "Stop"
$RepoUrl = ""   # e.g. "https://github.com/YOUR_USERNAME/BTTA-DG.git"

if (-not $RepoUrl) {
    Write-Host "Edit setup_github.ps1 and set `$RepoUrl to your GitHub repo HTTPS URL, then run again." -ForegroundColor Yellow
    exit 1
}

git init
git branch -M main
git add .
git status
git commit -m "Initial commit: BTTA-DG (ICLR 2026 official code)"
git remote remove origin 2>$null
git remote add origin $RepoUrl
git push -u origin main

Write-Host "Done. If push failed, ensure GitHub repo exists, you are logged in (git credential / SSH), and branch is main." -ForegroundColor Green
