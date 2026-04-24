# RAG project startup script
# Sets OLLAMA_MAX_LOADED_MODELS=2 for this session only (not system-wide).
# Run this instead of starting Ollama manually when working on this project.

Write-Host "Stopping any running Ollama instance..."
Stop-Process -Name "ollama" -ErrorAction SilentlyContinue
Start-Sleep -Seconds 1

Write-Host "Starting Ollama with 2-model VRAM limit..."
$env:OLLAMA_MAX_LOADED_MODELS = "2"
Start-Process -NoNewWindow -FilePath "ollama" -ArgumentList "serve"
Start-Sleep -Seconds 2

Write-Host "Starting backend..."
Start-Process -NoNewWindow -FilePath "C:/Users/aniru/miniconda3/envs/rag_py312/python.exe" `
    -ArgumentList "-m uvicorn src.rag.api.app:app --host 127.0.0.1 --port 8000 --reload"

Write-Host "Starting frontend..."
Set-Location frontend
Start-Process -NoNewWindow -FilePath "npm" -ArgumentList "run dev"
Set-Location ..

Write-Host ""
Write-Host "All services started."
Write-Host "  Frontend: http://localhost:5173"
Write-Host "  Backend:  http://localhost:8000"
Write-Host "  Ollama:   http://localhost:11434"
