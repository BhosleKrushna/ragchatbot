from langchain_huggingface import HuggingFaceEmbeddings

def get_embedding_model():
    try:
        model = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        return model
    except Exception as e:
        print(f"Embedding model error: {e}")
        return None