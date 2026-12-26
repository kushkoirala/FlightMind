@echo off
title FlightMind RAG Assistant
echo ============================================
echo   FlightMind RAG Assistant - Starting...
echo ============================================
echo.
echo Loading index (4.6M chunks) and model...
echo This takes about 90 seconds.
echo.
echo Once ready, open in browser:
echo   Local:     http://localhost:7860
echo.
echo Press Ctrl+C or use the Shutdown button in the UI to stop.
echo ============================================
echo.

cd /d "%~dp0"
.venv\Scripts\python.exe rag_ui.py %*

echo.
echo Server stopped.
pause
