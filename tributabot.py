import os
from dotenv import load_dotenv

load_dotenv()

AGENT_NAME = os.getenv("AGENT_NAME", "TributaBot")
TEMPERATURE = float(os.getenv("TEMPERATURE", 0.05))

print(f"✅ {AGENT_NAME} iniciando | Temperatura: {TEMPERATURE}")

# Leer system prompt
with open("system_prompt.txt", "r") as f:
    SYSTEM_PROMPT = f.read()

print(f"✅ System prompt cargado ({len(SYSTEM_PROMPT)} caracteres)")
print("🤖 Configuración lista.")
