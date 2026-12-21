# Launch WaveMem-FSAD FastAPI backend (:8000) and Vite React frontend (:5173).
# PowerShell 5.1 compatible.

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $PythonExe)) {
    Write-Error "Virtual environment python not found at $PythonExe"
    exit 1
}

Write-Host "Starting WaveMem-FSAD Workbench..." -ForegroundColor Cyan
Write-Host "  Backend API : http://127.0.0.1:8000/docs"
Write-Host "  Frontend UI : http://localhost:5173"
Write-Host "Press Ctrl+C to stop both services." -ForegroundColor Gray

$apiProc = Start-Process -FilePath $PythonExe `
    -ArgumentList "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", "8000", "--reload" `
    -WorkingDirectory $RepoRoot `
    -PassThru -NoNewWindow

$webProc = Start-Process -FilePath "npm.cmd" `
    -ArgumentList "--prefix", "frontend", "run", "dev" `
    -WorkingDirectory $RepoRoot `
    -PassThru -NoNewWindow

try {
    while (-not $apiProc.HasExited -and -not $webProc.HasExited) {
        Start-Sleep -Milliseconds 500
    }
}
finally {
    Write-Host "`nStopping WaveMem-FSAD Workbench processes..." -ForegroundColor Yellow
    if ($apiProc -and -not $apiProc.HasExited) {
        Stop-Process -Id $apiProc.Id -Force -ErrorAction SilentlyContinue
    }
    if ($webProc -and -not $webProc.HasExited) {
        Stop-Process -Id $webProc.Id -Force -ErrorAction SilentlyContinue
    }
}
