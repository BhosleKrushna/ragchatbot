from langchain_community.vectorstores import FAISS


def create_vector_store(chunks, embedding_model):
    try:
        print("Chunks received for FAISS:", len(chunks))

        if not chunks:
            raise ValueError("No chunks provided to FAISS")

        vector_store = FAISS.from_documents(chunks, embedding_model)

        print("Vector store created successfully")

        return vector_store

    except Exception as e:
        print(f"[ERROR] FAISS creation failed: {e}")
        return None