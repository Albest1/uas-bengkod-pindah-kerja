@echo off
cd /d "%~dp0"
echo Menjalankan Aplikasi Web Lokal Streamlit (Versi Final 14 Fitur)...
echo Buka browser di: http://localhost:8501
py -3.12 -m streamlit run app.py --browser.gatherUsageStats false
pause
