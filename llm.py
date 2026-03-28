import ollama
import json
import re

def generate_answer(query, docs):
    try:
        # Build context from documents
        context = "\n\n".join([
            f"(Page {doc.metadata.get('page', 'N/A')}): {doc.page_content}"
            for doc in docs
        ])

        prompt = f"""
You are an expert technical assistant specialized in NASA engineering documents.

STRICT RULES:
- Use ONLY the provided context
- Do NOT hallucinate
- If not found, say: "Not found in the provided context."
- Return ONLY valid JSON (no extra text)

TASK:
Answer the question using the context.

OUTPUT FORMAT:
{{
  "answer": "Detailed, clear answer",
  "citations": [
    {{
      "page": number,
      "section": "if available",
      "type": "text"
    }}
  ],
  "confidence": "high | medium | low"
}}

Context:
{context}

Question:
{query}
"""

        response = ollama.chat(
            model="mistral",
            messages=[{"role": "user", "content": prompt}]
        )

        text = response["message"]["content"]

        # Extract JSON safely
        json_match = re.search(r"\{.*\}", text, re.DOTALL)

        if json_match:
            return json.loads(json_match.group())

        # Fallback if JSON parsing fails
        return {
            "answer": text,
            "citations": [],
            "confidence": "low"
        }

    except Exception as e:
        print(f"[ERROR] LLM failed: {e}")
        return {
            "answer": "Error generating response",
            "citations": [],
            "confidence": "low"
        }