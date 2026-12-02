@echo off
setlocal
rem No Python prerequisite. Install local uv/Python when needed, then prepare ELS.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\bootstrap.ps1" %*
exit /b %errorlevel%
