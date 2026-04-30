@echo off
cd /d "c:\Users\mihai\paper-trader"
:loop
echo Starting Paper Trader server...
python web/app.py
echo Server stopped. Restarting in 5 seconds...
timeout /t 5 /nobreak
goto loop
