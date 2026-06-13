
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.agents import AgentExecutor, create_react_agent
from langchain.prompts import PromptTemplate
from herramientas import TOOLS

load_dotenv()

# ── LLM ───────────────────────────────────────────────────────
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=float(os.getenv("TEMPERATURE", 0.05)),
    api_key=os.environ["GROQ_API_KEY"]
)

# ── System Prompt ─────────────────────────────────────────────
with open("system_prompt.txt", "r") as f:
    base_prompt = f.read()

PROMPT_TEMPLATE = base_prompt + """


Tienes acceso a las siguientes herramientas:
{tools}

Nombres de herramientas disponibles: {tool_names}

Usa el siguiente formato:
Question: la pregunta del usuario
Thought: razona qué herramienta usar y por qué
Action: nombre_de_la_herramienta
Action Input: entrada para la herramienta
Observation: resultado de la herramienta
... (repite si es necesario)
Thought: tengo suficiente información
Final Answer: respuesta completa al usuario

Historial: {chat_history}
Question: {input}
Thought:{agent_scratchpad}"""

prompt = PromptTemplate.from_template(PROMPT_TEMPLATE)

# ── Agente ReAct ──────────────────────────────────────────────
agent = create_react_agent(llm=llm, tools=TOOLS, prompt=prompt)

agent_executor = AgentExecutor(
    agent=agent,
    tools=TOOLS,
    verbose=True,
    max_iterations=15,
    handle_parsing_errors=True,
    max_execution_time=120
)
# ── Salida estructurada con Pydantic ──────────────────────────
from pydantic_schema import RespuestaTributaria

from langchain_groq import ChatGroq as ChatGroqMini
llm_mini = ChatGroqMini(
    model="llama-3.3-70b-versatile",
    temperature=0,
    api_key=os.environ["GROQ_API_KEY"]
)
llm_mini = ChatGroq(model="llama-3.3-70b-versatile", temperature=0, api_key=os.environ["GROQ_API_KEY"])
llm_estructurado = llm_mini.with_structured_output(RespuestaTributaria)

def respuesta_estructurada(pregunta: str) -> RespuestaTributaria:
    """Toma la respuesta del agente y la estructura con Pydantic."""
    resultado = agent_executor.invoke({
        "input": pregunta,
        "chat_history": ""
    })
    texto = resultado["output"]
    return llm_estructurado.invoke(
        f"""Estructura en JSON con 3 campos:
- respuesta: respuesta principal (max 2 oraciones)
- fuente_normativa: articulo o ley citada
- disclaimer: aviso contador certificado

TEXTO: {texto[:500]}"""
    )
print(f"✅ TributaBot listo | Modelo: llama-3.3-70b | Temp: 0.05")

# ── Prueba rápida ─────────────────────────────────────────────
if __name__ == "__main__":
    resultado = agent_executor.invoke({
        "input": "¿Cuánto vale la UVT en 2025?",
        "chat_history": ""
    })
    print(f"\n🤖 TributaBot:\n{resultado['output']}")
