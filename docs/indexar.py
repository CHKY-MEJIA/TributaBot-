from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from docs.base_normativa import DOCUMENTOS_TRIBUTARIOS

print("⏳ Indexando base normativa tributaria...")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=700,
    chunk_overlap=100,
    separators=["\n\nArtículo", "\nArtículo", "\n\n", "\n", ". ", " "]
)

documentos_lc = []
for doc in DOCUMENTOS_TRIBUTARIOS:
    chunks = splitter.split_text(doc["texto"])
    for chunk in chunks:
        documentos_lc.append(
            Document(
                page_content=chunk,
                metadata={"fuente": doc["fuente"]}
            )
        )

print(f"📄 {len(documentos_lc)} chunks generados")

print("⏳ Cargando modelo de embeddings...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

vectorstore = FAISS.from_documents(documentos_lc, embeddings)
vectorstore.save_local("docs/faiss_index")

print("✅ Índice FAISS guardado en docs/faiss_index")
