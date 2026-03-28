from rank_bm25 import BM25Okapi
import re


def tokenize(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    return text.split()


class HybridRetriever:
    def __init__(self, vector_store, documents, embedding_model):
        self.vector_store = vector_store
        self.documents = documents or []

        self.texts = [doc.page_content for doc in self.documents]

        if len(self.texts) == 0:
            print("[WARNING] No documents found. BM25 disabled.")
            self.bm25 = None
        else:
            self.tokenized = [tokenize(text) for text in self.texts]
            self.bm25 = BM25Okapi(self.tokenized)

    def search(self, query, k=5):
        try:
            # ---- Semantic Search ----
            semantic_docs = self.vector_store.similarity_search(query, k=k)

            # ---- Keyword Search (BM25) ----
            keyword_docs = []
            if self.bm25:
                tokenized_query = tokenize(query)
                scores = self.bm25.get_scores(tokenized_query)

                top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
                keyword_docs = [self.documents[i] for i in top_idx]

            # ---- Merge with simple priority ----
            combined = semantic_docs + keyword_docs

            # Deduplicate using object id instead of text
            seen = set()
            unique_docs = []
            for doc in combined:
                doc_id = doc.page_content[:100]  # fallback identifier
                if doc_id not in seen:
                    seen.add(doc_id)
                    unique_docs.append(doc)

            return unique_docs[:k]

        except Exception as e:
            print(f"[ERROR] Hybrid retrieval failed: {e}")
            return []
        
        
# from rank_bm25 import BM25Okapi


# class HybridRetriever:
#     def __init__(self, vector_store, documents, embedding_model):
#         self.vector_store = vector_store
#         self.documents = documents or []
#         self.embedding_model = embedding_model

#         self.texts = [doc.page_content for doc in self.documents]

#         if len(self.texts) == 0:
#             print("[WARNING] No documents found. BM25 disabled.")
#             self.tokenized = []
#             self.bm25 = None
#         else:
#             self.tokenized = [text.split() for text in self.texts]
#             self.bm25 = BM25Okapi(self.tokenized)

#     def search(self, query, k=5):
#         try:
#             # Semantic
#             semantic_docs = self.vector_store.similarity_search(query, k=k)

#             # Keyword
#             tokenized_query = query.split()
#             scores = self.bm25.get_scores(tokenized_query)

#             top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
#             keyword_docs = [self.documents[i] for i in top_idx]

#             # Merge
#             combined = semantic_docs + keyword_docs
#             unique = {doc.page_content: doc for doc in combined}

#             return list(unique.values())[:k]

#         except Exception as e:
#             print(f"[ERROR] Hybrid retrieval failed: {e}")
#             return []