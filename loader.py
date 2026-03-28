from langchain_community.document_loaders import PyMuPDFLoader

def load_documents(file_path: str):
    try:
        print(f"📥 Loading PDF: {file_path}")

        loader = PyMuPDFLoader(file_path)
        documents = loader.load()

        if not documents:
            print("[ERROR] No documents loaded.")
            return []

        print(f"✅ Loaded documents: {len(documents)}")
        return documents

    except Exception as e:
        print(f"[ERROR] Loading documents failed: {e}")
        return []

# from langchain_community.document_loaders import PyMuPDFLoader

# def load_documents(file_path: str):
#     try:
#         loader = PyMuPDFLoader(file_path)
#         documents = loader.load()
#         print("Loaded documents:", len(documents))
#         return documents
#     except Exception as e:
#         print(f"Error loading documents: {e}")
#         return []