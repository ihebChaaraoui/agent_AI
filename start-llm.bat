@echo off
rem Serveur llama.cpp (Llama 3.2 3B + LoRA SoWhen) sur 127.0.0.1:8091, utilisé par l'API (start.bat).
rem Adaptateur : v5 par défaut ; « set SOWHEN_LORA=sowhen-lora-adapter-v6.gguf » avant de lancer
rem pour en servir un autre (fichier de sowhen-gguf\).
cd /d C:\Users\TAKOS-Dev\Desktop\sowhen-local
if not defined SOWHEN_LORA set SOWHEN_LORA=sowhen-lora-adapter-v5.gguf
"C:\Users\TAKOS-Dev\.unsloth\llama.cpp\build\bin\Release\llama-server.exe" -m "C:/Users/TAKOS-Dev/.ollama/models/Llama-3.2-3B-Instruct-Q4_K_M.gguf" --port 8091 --host 127.0.0.1 -ngl 99 -c 4096 -np 1 --repeat-penalty 1.15 --lora "sowhen-gguf/%SOWHEN_LORA%"
