@echo off
cd /d "%~dp0"
echo Starte Nano Banana 3 Studio auf http://127.0.0.1:8765 ...
uv run nb3_studio.py --open
pause
