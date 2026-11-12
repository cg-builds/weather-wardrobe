@echo off
rem Starts Weather Wardrobe. Double-click this file.
rem The first run sets up a private Python environment in the .venv folder (needs internet).
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" goto :packages

echo First run: setting up Weather Wardrobe. This takes a minute or two...
where py >nul 2>nul
if not errorlevel 1 (
    py -3 -m venv .venv
) else (
    python -m venv .venv
)
if not exist ".venv\Scripts\python.exe" goto :nopython

:packages
".venv\Scripts\python.exe" -c "import sys; sys.exit(sys.version_info < (3, 10))"
if errorlevel 1 goto :oldpython

rem Install packages on first run and again whenever requirements.txt changes.
fc /b requirements.txt ".venv\requirements.installed" >nul 2>nul
if not errorlevel 1 goto :start
echo Installing required packages...
".venv\Scripts\python.exe" -m pip install --quiet --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto :nopackages
copy /y requirements.txt ".venv\requirements.installed" >nul

:start
echo.
echo Weather Wardrobe is starting. Your browser will open in a moment.
echo Keep this window open while you use the app. Close it to stop the app.
echo.
".venv\Scripts\python.exe" -m streamlit run app.py %*
goto :eof

:nopython
echo.
echo Could not set up Python. Install Python 3.10 or newer from https://www.python.org/downloads/
echo and tick "Add python.exe to PATH" during the install. Then run this file again.
pause
exit /b 1

:oldpython
echo.
echo Weather Wardrobe needs Python 3.10 or newer, and an older version was found.
echo Install a newer Python from https://www.python.org/downloads/, delete the .venv folder
echo next to this file, and run this file again.
pause
exit /b 1

:nopackages
echo.
echo Could not install the required packages. Check your internet connection and run this file again.
pause
exit /b 1
