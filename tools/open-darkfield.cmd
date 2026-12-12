@echo off
setlocal
"%~dp0primordia.exe" --desktop %*
exit /b %errorlevel%
