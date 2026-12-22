@echo off
setlocal
cd /d "%~dp0"

rem The version: the numbers of __version__ = "MAJOR.MINOR.PATCH" in the Python
rem program (app.h uses 1.0.0 if they cannot be read)
set VERSION=
set VERSION_DEFINES=
for /f tokens^=2^ delims^=^" %%v in ('findstr /b /c:"__version__" ..\src\NanoPeriod.py') do set VERSION=%%v
for /f "tokens=1-3 delims=." %%a in ("%VERSION%") do (
    if not "%%c"=="" set VERSION_DEFINES=-DAPP_MAJOR=%%a -DAPP_MINOR=%%b -DAPP_PATCH=%%c
)

windres %VERSION_DEFINES% app.rc app.o
gcc "-DMAIN_APP_PATH=\"\\src\"" -Wall -std=gnu99 -s -Os -g0 -DNDEBUG app.c console.c pipes.c text.c app.o -municode -mwindows -lshell32 -o ..\NanoPeriod.exe
