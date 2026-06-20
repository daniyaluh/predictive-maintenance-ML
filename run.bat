@echo off
REM Launches the Streamlit app using the project's virtual environment.

call .venv\Scripts\activate.bat
streamlit run app.py
