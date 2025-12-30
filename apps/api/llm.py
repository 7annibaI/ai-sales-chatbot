import os
from typing import List, Dict, Any
from llama_index.llms.openai import OpenAI
from llama_index.core.llms import ChatMessage, MessageRole

# Simple LLM Interface
# In a real scenario, we might use LlamaIndex's LLM abstractions directly, 
# but wrapping it gives us control over the specific "Futwa" prompt engineering.

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "mock")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

class FutwaLLM:
    def __init__(self):
        self.provider = LLM_PROVIDER
        if self.provider == "openai" and OPENAI_API_KEY:
            self.llm = OpenAI(model="gpt-3.5-turbo", api_key=OPENAI_API_KEY)
        else:
            self.llm = None

    async def generate_response(self, query: str, context_chunks: List[str]) -> Dict[str, Any]:
        """
        Generates a response based on the query and retrieved context.
        Returns a dictionary with 'answer_ar' and 'confidence'.
        """
        
        system_prompt = (
            "You are a helpful assistant for Futwa AI. "
            "You answer questions ONLY based on the provided fatwa context. "
            "If the answer is not in the context, strictly refuse to answer and say 'لم أجد فتوى صريحة في المصادر المتاحة'. "
            "Do not fabricate fatwas. "
            "Answer in Arabic."
        )
        
        context_text = "\n\n".join(context_chunks)
        user_prompt = (
            f"Context:\n{context_text}\n\n"
            f"Question: {query}\n\n"
            "Answer (in Arabic):"
        )

        if self.llm:
            try:
                response = await self.llm.achat(
                    messages=[
                        ChatMessage(role=MessageRole.SYSTEM, content=system_prompt),
                        ChatMessage(role=MessageRole.USER, content=user_prompt),
                    ]
                )
                return {
                    "answer_ar": response.message.content,
                    "confidence": "HIGH" # Simplified for MVP
                }
            except Exception as e:
                print(f"LLM Error: {e}")
                return {
                    "answer_ar": "عذراً، حدث خطأ أثناء معالجة طلبك.",
                    "confidence": "LOW"
                }
        else:
            # Mock response for when no LLM is configured
            return {
                "answer_ar": f"هذا رد تجريبي (Mock) لأن نموذج اللغة غير متصل. بناءً على السياق: {context_text[:100]}...",
                "confidence": "MEDIUM"
            }

futwa_llm = FutwaLLM()
