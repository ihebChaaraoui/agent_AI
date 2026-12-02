@echo off
cd /d C:\Users\TAKOS-Dev\Desktop\sowhen-local
set API_TOKEN=test123
set GGUF_HOST=127.0.0.1
set PYTHONUTF8=1
"C:\Users\TAKOS-Dev\.unsloth\studio\unsloth_studio\Scripts\python.exe" -m uvicorn deploy.api:app --host 127.0.0.1 --port 8000
