@echo off
set OMP_NUM_THREADS=16
set MKL_NUM_THREADS=16
set CMAKE_BUILD_PARALLEL_LEVEL=16
start "" /b /wait /belownormal /affinity FFFF pwsh.exe -NoProfile -File "%~dp0qualify-windows.ps1"
exit /b %errorlevel%
