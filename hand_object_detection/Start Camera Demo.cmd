@echo off
setlocal
set "OLLAMA_MODELS=E:\ShoppingVision\models"
set "OLLAMA_HOST=127.0.0.1:11435"
set "OLLAMA_MAX_LOADED_MODELS=1"
set "OLLAMA_CONTEXT_LENGTH=4096"
set "OLLAMA_EXE=E:\ShoppingVision\ollama\ollama.exe"
set "DEMO_PYTHON=%~dp0..\.venv\Scripts\python.exe"
if not exist "%DEMO_PYTHON%" (
    echo Project Python environment not found. See README.md for setup.
    exit /b 1
)
if not exist "%OLLAMA_EXE%" (
    echo Ollama was not found in E:\ShoppingVision\ollama.
    exit /b 1
)
powershell.exe -NoProfile -Command "$endpoint = 'http://127.0.0.1:11435/api/tags'; try { Invoke-RestMethod $endpoint -TimeoutSec 1 -ErrorAction Stop | Out-Null; exit 0 } catch {}; Start-Process $env:OLLAMA_EXE -ArgumentList serve -WindowStyle Hidden; for ($i = 0; $i -lt 20; $i++) { try { Invoke-RestMethod $endpoint -TimeoutSec 1 -ErrorAction Stop | Out-Null; exit 0 } catch { Start-Sleep -Milliseconds 500 } }; Write-Error 'Local Ollama failed to start'; exit 1"
if errorlevel 1 exit /b 1
"%DEMO_PYTHON%" "%~dp0qwen_camera_demo.py" %*
exit /b %errorlevel%
