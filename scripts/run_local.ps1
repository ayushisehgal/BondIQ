<#
.SYNOPSIS
    Starts BondIQ backend and frontend locally on Windows for development.
#>
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$PythonCmd = Get-Command python -ErrorAction SilentlyContinue
if ($PythonCmd) {
    $PythonExe = $PythonCmd.Source
} else {
    $PythonExe = Join-Path $env:LOCALAPPDATA "Python\bin\python.exe"
}

Write-Host "Bootstrapping BondIQ artifacts if needed..." -ForegroundColor Cyan
& $PythonExe "$RepoRoot\scripts\bootstrap_demo.py"

Write-Host "Starting BondIQ Backend on http://localhost:8000 ..." -ForegroundColor Cyan
$BackendProc = Start-Process -FilePath $PythonExe -ArgumentList "-m", "uvicorn", "app.main:app", "--app-dir", "$RepoRoot\backend", "--host", "127.0.0.1", "--port", "8000" -PassThru

Write-Host "Starting BondIQ Frontend on http://localhost:5173 ..." -ForegroundColor Cyan
Push-Location "$RepoRoot\frontend"
try {
    npm run dev
} finally {
    Pop-Location
    if ($BackendProc -and -not $BackendProc.HasExited) {
        Stop-Process -Id $BackendProc.Id -Force
    }
}
