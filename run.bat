@echo off
chcp 1251 >nul
title MAKROS-PNT

if not exist "D:\Shared\Татьяна\venv_pnt\Scripts\activate.bat" (
    echo [ERROR] venv not found
    pause
    exit /b 1
)

if not exist "D:\Shared\Татьяна\МАКРОС-ПНТ" (
    echo [ERROR] project folder not found
    pause
    exit /b 1
)

call D:\Shared\Татьяна\venv_pnt\Scripts\activate
if errorlevel 1 (
    echo [ERROR] failed to activate venv
    pause
    exit /b 1
)

cd /d "D:\Shared\Татьяна\МАКРОС-ПНТ"

if not exist "output" mkdir output

python main.py

pause