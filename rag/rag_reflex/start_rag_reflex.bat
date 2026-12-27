@echo off
title PackScale AI - RAG Assistant (Reflex)
echo ============================================
echo   PackScale AI RAG Assistant (Reflex)
echo ============================================
echo.
echo Starting Reflex app...
echo   Frontend: http://localhost:3000
echo   Backend:  http://localhost:8000
echo.
echo Press Ctrl+C to stop.
echo ============================================
echo.

cd /d "%~dp0"
if exist "..\.venv\Scripts\python.exe" (
    ..\.venv\Scripts\python.exe -m reflex run
) else (
    python -m reflex run
)

echo.
echo Server stopped.
pause
