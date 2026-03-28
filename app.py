from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

from loader import load_documents
from chunking import chunk_documents
from embedding import get_embedding_model
from vector_store import create_vector_store
from hybrid_retriever import HybridRetriever
from llm import generate_answer

# Initialize FastAPI
app = FastAPI(title="RAG API", version="1.0")

# ✅ Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request Schema
class QueryRequest(BaseModel):
    query: str


# 🔥 Load pipeline at startup
print("🚀 Loading documents...")

pdf_path = r"C:\Users\Ramji Bhure\Desktop\project\data\nasa_systems_engineering_handbook_0.pdf"

documents = load_documents(pdf_path)

print("📄 Chunking...")
chunks = chunk_documents(documents)

print("🧠 Loading embeddings...")
embedding_model = get_embedding_model()

print("📦 Creating vector store...")
vector_store = create_vector_store(chunks, embedding_model)

print("🔍 Initializing Hybrid Retriever...")
retriever = HybridRetriever(vector_store, chunks, embedding_model)

print("✅ System Ready!")


# 🚀 API Endpoint
@app.post("/query")
def query_rag(request: QueryRequest):
    try:
        user_query = request.query

        # Step 1: Retrieve documents
        retrieved_docs = retriever.search(user_query, k=5)

        # Step 2: Generate answer
        answer = generate_answer(user_query, retrieved_docs)

        # Step 3: Return response
        return {
            "query": user_query,
            "answer": answer,
            "sources": [
                {
                    "content": doc.page_content[:200],
                    "metadata": doc.metadata
                }
                for doc in retrieved_docs
            ]
        }

    except Exception as e:
        return {"error": str(e)}


# Run server
if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)

# from fastapi import FastAPI
# from pydantic import BaseModel
# import uvicorn

# # Import your modules
# from loader import load_documents
# from chunking import chunk_documents
# from embedding import get_embedding_model
# from vector_store import create_vector_store
# from hybrid_retriever import HybridRetriever
# from llm import generate_answer

# # Initialize FastAPI
# app = FastAPI(title="RAG API", version="1.0")

# # Request Schema
# class QueryRequest(BaseModel):
#     query: str


# # 🔥 Load & Build Pipeline (runs once at startup)
# print("🚀 Loading documents...")

# documents = load_documents(
#     r"C:\Users\Ramji Bhure\Desktop\project\data\nasa_systems_engineering_handbook_0.pdf"
# )     # folder where your PDFs/images exist

# print("📄 Chunking...")
# chunks = chunk_documents(documents)

# print("🧠 Loading embeddings...")
# embedding_model = get_embedding_model()

# print("📦 Creating vector store...")
# vector_store = create_vector_store(chunks, embedding_model)

# print("🔍 Initializing Hybrid Retriever...")


# retriever = HybridRetriever(vector_store, chunks, embedding_model)
# print("✅ System Ready!")


# # 🚀 API Endpoint
# @app.post("/query")

# def query_rag(request: QueryRequest):
#     try:
#         user_query = request.query

#         # Step 1: Retrieve documents
#         retrieved_docs = retriever.search(user_query, k=5)

#         # Step 2: Prepare context
#         context = "\n\n".join([doc.page_content for doc in retrieved_docs])

#         # Step 3: Generate answer
#         answer = generate_answer(user_query, context)

#         return {
#             "query": user_query,
#             "answer": answer,
#             "sources": [
#                 {
#                     "content": doc.page_content[:200],
#                     "metadata": doc.metadata
#                 }
#                 for doc in retrieved_docs
#             ]
#         }

#     except Exception as e:
#         return {"error": str(e)}


# # 🔥 Run Server
# if __name__ == "__main__":
#     uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)