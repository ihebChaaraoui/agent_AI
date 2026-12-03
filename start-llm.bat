@echo off
rem Serveur llama.cpp (Llama 3.2 3B + LoRA SoWhen v5) sur 127.0.0.1:8091, utilisé par l'API (start.bat).
cd /d C:\Users\TAKOS-Dev\Desktop\sowhen-local
"C:\Users\TAKOS-Dev\.unsloth\llama.cpp\build\bin\Release\llama-server.exe" -m "C:/Users/TAKOS-Dev/.ollama/models/Llama-3.2-3B-Instruct-Q4_K_M.gguf" --port 8091 --host 127.0.0.1 -ngl 99 -c 4096 -np 1 --repeat-penalty 1.15 --lora sowhen-gguf/sowhen-lora-adapter-v5.gguf
