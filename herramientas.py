import os
import spacy
from langchain.tools import Tool
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

# ── Cargar índice FAISS ────────────────────────────────────────
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
vectorstore = FAISS.load_local(
    "docs/faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# ── Herramienta 1: RAG Tributario ─────────────────────────────
def buscar_norma_tributaria(query: str) -> str:
    docs = retriever.invoke(query)
    if not docs:
        return "No se encontró información en la base normativa."
    resultado = []
    for doc in docs:
        fuente = doc.metadata.get("fuente", "Fuente desconocida")
        resultado.append(f"[{fuente}]\n{doc.page_content}")
    return "\n\n---\n\n".join(resultado)

tool_rag = Tool(
    name="buscar_norma_tributaria",
    func=buscar_norma_tributaria,
    description=(
        "Consulta la base normativa tributaria colombiana. "
        "Úsala para preguntas sobre ET, IVA, retención, renta, "
        "patrimonio, UVT, obligaciones de declarar, calendario DIAN. "
        "Input: pregunta o término tributario en español."
    )
)

# ── Herramienta 2: Búsqueda web ───────────────────────────────
duckduckgo = DuckDuckGoSearchRun()

tool_web = Tool(
    name="buscar_actualizacion_tributaria",
    func=duckduckgo.run,
    description=(
        "Busca información tributaria reciente en internet. "
        "Usar solo cuando la base normativa no tenga la respuesta "
        "o se necesite confirmar cambios de 2024-2025."
    )
)

# ── Herramienta 3: NER Tributario ─────────────────────────────
nlp = spacy.load("es_core_news_sm")

TERMINOS_TRIBUTARIOS = [
    "UVT", "IVA", "DIAN", "GMF", "RUT", "NIT",
    "renta", "retención", "patrimonio", "declaración",
    "régimen", "contribuyente", "Estatuto Tributario"
]

def extraer_entidades_tributarias(texto: str) -> str:
    doc = nlp(texto)
    entidades = [(ent.text, ent.label_) for ent in doc.ents]
    terminos = list(dict.fromkeys([
        token.text for token in doc
        if any(t.lower() in token.text.lower() for t in TERMINOS_TRIBUTARIOS)
    ]))
    resultado = []
    if entidades:
        resultado.append("Entidades detectadas:")
        for txt, label in entidades:
            resultado.append(f"  • {txt} → {label}")
    if terminos:
        resultado.append(f"\nTérminos tributarios: {', '.join(terminos)}")
    return "\n".join(resultado) if resultado else "No se identificaron entidades tributarias."

tool_ner = Tool(
    name="extraer_entidades_tributarias",
    func=extraer_entidades_tributarias,
    description=(
        "Extrae entidades de un texto tributario: artículos, "
        "valores UVT, fechas, tipos de contribuyente. "
        "Input: fragmento de texto o pregunta del usuario."
    )
)

TOOLS = [tool_rag, tool_web, tool_ner]
print(f"🛠️ {len(TOOLS)} herramientas listas: {[t.name for t in TOOLS]}")
