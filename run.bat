@echo off
cd /d "%~dp0"

echo ========================================
echo    NBA ARCHETYPE SCOUT - STARTUP
echo ========================================
echo.

:: Check if .venv folder exists
if exist ".venv\" (
    echo [OK] Virtual environment found.
    echo.
) else (
    echo [INFO] Virtual environment not found. Creating .venv...
    echo This may take a minute on first run...
    echo.
    
    :: Create virtual environment
    python -m venv .venv
    
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        echo Please make sure Python is installed and in your PATH.
        pause
        exit /b 1
    )
    
    echo [OK] Virtual environment created successfully!
    echo.
)

:: Activate virtual environment
echo [INFO] Activating virtual environment...
call .venv\Scripts\activate.bat

if errorlevel 1 (
    echo [ERROR] Failed to activate virtual environment.
    pause
    exit /b 1
)

:: Check if requirements are installed (by checking for streamlit)
echo [INFO] Checking dependencies...
pip show streamlit >nul 2>&1

if errorlevel 1 (
    echo [INFO] Installing required packages from requirements.txt...
    echo This may take a minute on first run...
    echo.
    pip install -r requirements.txt
    
    if errorlevel 1 (
        echo [ERROR] Failed to install requirements.
        echo Please check your internet connection and try again.
        pause
        exit /b 1
    )
    
    echo [OK] Packages installed successfully!
    echo.
) else (
    echo [OK] Dependencies already installed.
    echo.
)

:: Launch Streamlit
echo ========================================
echo    STARTING STREAMLIT APPLICATION
echo ========================================
echo.
echo The application will open in your browser shortly...
echo Press Ctrl+C in this window to stop the application.
echo.

streamlit run app.py

:: If Streamlit fails or user exits
if errorlevel 1 (
    echo.
    echo [ERROR] Application stopped unexpectedly.
)

pause