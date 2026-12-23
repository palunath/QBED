$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path $projectRoot ".venv\Scripts\python.exe"
$app = Join-Path $projectRoot "qbed\web\app.py"

if (-not (Test-Path $python)) {
    throw "Project virtual environment not found at $python"
}

Set-Location $projectRoot
& $python -m streamlit run $app --server.address=127.0.0.1 --server.port=8501 --browser.gatherUsageStats=false
