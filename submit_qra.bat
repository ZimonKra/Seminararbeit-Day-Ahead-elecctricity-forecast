@echo off
REM Daily QRA Pipeline and Submission to Energy Arena Challenge 7
REM Runs daily at 11:10 CET
REM
REM Workflow:
REM   1) Data Pipeline: Fetch current SMARD/ENTSO-E/Weather/Commodities data
REM   2) QRA Submission: Load features and submit forecast to Energy Arena

setlocal enabledelayedexpansion

set PROJECTDIR=c:\Users\simon\Downloads\Neuer Ordner\EW1 Modular
set SRCDIR=%PROJECTDIR%\src
set EADIR=%PROJECTDIR%\energy-arena-participate
set LOGSDIR=%PROJECTDIR%\logs

REM Create logs directory
if not exist "%LOGSDIR%" mkdir "%LOGSDIR%"

REM Log file with timestamp
for /f "tokens=2-4 delims=/ " %%a in ('date /t') do (set mydate=%%c%%a%%b)
for /f "tokens=1-2 delims=/:" %%a in ('time /t') do (set mytime=%%a%%b)
set LOGFILE=%LOGSDIR%\qra_daily_%mydate%_%mytime%.log

REM Start
echo ======================================================= > "%LOGFILE%"
echo EW1 Daily QRA Pipeline - %date% %time% >> "%LOGFILE%"
echo ======================================================= >> "%LOGFILE%"
echo. >> "%LOGFILE%"

REM ===== STEP 1: FETCH DAILY DATA =====
echo [%time%] STEP 1: Fetching daily data (SMARD/ENTSO-E/Weather)... >> "%LOGFILE%"
cd /d "%PROJECTDIR%"

REM Activate venv if exists
if exist ".venv\Scripts\activate.bat" (
    call .venv\Scripts\activate.bat >> "%LOGFILE%" 2>&1
)

REM Run daily pipeline
python src/daily_pipeline.py >> "%LOGFILE%" 2>&1

if errorlevel 1 (
    echo. >> "%LOGFILE%"
    echo ERROR: Daily pipeline failed >> "%LOGFILE%"
    exit /b 1
)

echo [%time%] OK: Daily data pipeline completed >> "%LOGFILE%"
echo. >> "%LOGFILE%"

REM ===== STEP 2: QRA SUBMISSION =====
echo [%time%] STEP 2: Submitting QRA forecast to Energy Arena... >> "%LOGFILE%"
cd /d "%EADIR%"

if errorlevel 1 (
    echo ERROR: Cannot change to %EADIR% >> "%LOGFILE%"
    exit /b 1
)

REM Run QRA submission with custom model (creates payload)
set PAYLOAD_FILE=submitted_payloads\challenge_7_qra_%mydate%_%mytime%.json
python run_forecast_model.py --challenge_id 8 --save_payload %PAYLOAD_FILE% >> "%LOGFILE%" 2>&1

if errorlevel 1 (
    echo. >> "%LOGFILE%"
    echo ERROR: QRA Payload generation failed >> "%LOGFILE%"
    exit /b 1
)

echo [%time%] OK: QRA payload created >> "%LOGFILE%"
echo. >> "%LOGFILE%"

REM Submit payload to Energy Arena API (will use ARENA_API_KEY from local .env)
echo [%time%] STEP 3: Submitting payload to Energy Arena API... >> "%LOGFILE%"
python submit_forecast_to_energy_arena.py --payload_path %PAYLOAD_FILE% >> "%LOGFILE%" 2>&1

if errorlevel 1 (
    echo. >> "%LOGFILE%"
    echo ERROR: Energy Arena submission failed >> "%LOGFILE%"
    exit /b 1
)

echo [%time%] OK: Energy Arena submission completed >> "%LOGFILE%"
echo. >> "%LOGFILE%"
echo ======================================================= >> "%LOGFILE%"
echo OK - Daily QRA Pipeline completed successfully >> "%LOGFILE%"
echo ======================================================= >> "%LOGFILE%"

exit /b 0
