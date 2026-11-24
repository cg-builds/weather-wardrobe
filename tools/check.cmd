@echo off
rem Project check: byte-compile the sources, then run the unit tests.
setlocal
cd /d "%~dp0.."
if exist ".venv\Scripts\python.exe" (set "PY=.venv\Scripts\python.exe") else (set "PY=python")

"%PY%" -m compileall -q app.py weather.py wardrobe.py ollama_client.py tagger.py recommender.py style.py packing.py tests || exit /b 1
"%PY%" -m unittest discover -s tests || exit /b 1
echo CHECK PASSED
