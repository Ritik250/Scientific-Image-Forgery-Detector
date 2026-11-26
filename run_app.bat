@echo off
title Scientific Image Forgery Detector

cd /d "%~dp0"

echo Activating scientific_unet311 environment...

call "E:\anaconda3\Scripts\activate.bat" scientific_unet311

if errorlevel 1 (
    echo ERROR: Environment activation failed.
    pause
    exit /b 1
)

echo Checking Python version...
python --version

echo Starting Scientific Image Forgery Detector...

python -m streamlit run app.py

pause