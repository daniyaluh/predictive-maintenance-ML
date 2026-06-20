@echo off
REM Sets up a fresh virtual environment and installs pinned dependencies.
REM Run this once after copying/cloning the project onto a new machine.

py -3 -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt

echo.
echo Setup complete. Run run.bat to launch the app.
