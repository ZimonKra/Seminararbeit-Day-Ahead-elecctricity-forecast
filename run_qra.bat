@echo off
setlocal enabledelayedexpansion

REM Simple wrapper to run QRA submission
REM Absolute paths to avoid issues with spaces in directory names

set BASEDIR=c:\Users\simon\Downloads\Neuer Ordner\EW1 Modular
cd /d "%BASEDIR%"

REM Call the main submit script
call "%BASEDIR%\submit_qra.bat"
exit /b %errorlevel%
