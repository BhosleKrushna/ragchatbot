from langchain_text_splitters import RecursiveCharacterTextSplitter

def chunk_documents(documents):
    try:
        if not documents:
            print("[WARNING] No documents received for chunking.")
            return []

        print("Documents received:", len(documents))

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=150,
            separators=[
                "\n\n",
                "\n",
                ".",
                " ",
                ""
            ],
        )

        chunks = splitter.split_documents(documents)

        print("Chunks created:", len(chunks))
        return chunks

    except Exception as e:
        print(f"[ERROR] Chunking failed: {e}")
        return []

# from langchain_text_splitters import RecursiveCharacterTextSplitter

# def chunk_documents(documents):
#     try:
#         print("Documents received:", len(documents))

#         splitter = RecursiveCharacterTextSplitter(
#             chunk_size=200,
#             chunk_overlap=50
#         )

#         chunks = splitter.split_documents(documents)

#         print("Chunks created:", len(chunks))

#         return chunks

#     except Exception as e:
#         print(f"[ERROR] Chunking failed: {e}")
#         return []