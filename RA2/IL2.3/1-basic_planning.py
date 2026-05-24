"""
IL2.3: Planificación Básica con LangChain
=========================================
Ejemplo de cómo un agente LangChain puede planificar y ejecutar pasos simples.

CAMBIOS RESPECTO A LA VERSIÓN ANTERIOR:
- langchain.llms.OpenAI  →  langchain_openai.ChatOpenAI  (OpenAI LLM deprecado)
- initialize_agent / Tool  →  create_react_agent + AgentExecutor  (initialize_agent deprecado)
- AgentType.ZERO_SHOT_REACT_DESCRIPTION  →  prompt de hub  (AgentType deprecado)
"""

# Requiere: pip install langchain langchain-openai langchain-community
import os
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain import hub
from langchain.agents import create_react_agent, AgentExecutor

# ── Configurar API key ────────────────────────────────────────────────────────
# Opción A: GitHub Models / Azure
# os.environ["GITHUB_BASE_URL"] = "https://models.inference.ai.azure.com"
# os.environ["GITHUB_TOKEN"] = "ghp_..."

# Opción B: OpenAI directo
os.environ["OPENAI_API_KEY"] = "sk-..."

# ── Definir herramienta con el decorador @tool (forma moderna) ────────────────
@tool
def pasos_cafe(consulta: str) -> str:
    """Devuelve los pasos para preparar café. Úsala cuando te pregunten sobre preparar café."""
    return (
        "1. Calentar agua a 90-95°C\n"
        "2. Colocar el filtro en el porta-filtros\n"
        "3. Añadir café molido (10g por taza)\n"
        "4. Verter el agua lentamente en círculos\n"
        "5. Esperar 3-4 minutos y servir"
    )

# ── Configurar el LLM ─────────────────────────────────────────────────────────
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

# ── Crear el agente con la API moderna ───────────────────────────────────────
# hub.pull descarga el prompt ReAct estándar de LangChain Hub
prompt = hub.pull("hwchase17/react")

herramientas = [pasos_cafe]
agente = create_react_agent(llm, herramientas, prompt)
agente_executor = AgentExecutor(agent=agente, tools=herramientas, verbose=True)

# ── Ejecutar ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Planificación básica con LangChain (API moderna):")
    resultado = agente_executor.invoke({
        "input": "¿Cuáles son los pasos para preparar café?"
    })
    print("\nRespuesta final:", resultado["output"])
