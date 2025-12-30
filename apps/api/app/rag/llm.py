"""LLM provider interface."""
from typing import Optional
from app.config import settings
from openai import OpenAI


class LLMProvider:
    """LLM provider wrapper."""
    
    def __init__(self):
        self.provider = settings.LLM_PROVIDER
        self.model = settings.LLM_MODEL
        if self.provider == "openai":
            self.client = OpenAI(api_key=settings.LLM_API_KEY)
    
    def generate_answer(
        self,
        question: str,
        context_chunks: list,
        language: str = "ar"
    ) -> str:
        """Generate answer from context chunks."""
        if self.provider == "openai":
            return self._generate_openai(question, context_chunks, language)
        else:
            raise ValueError(f"Unsupported LLM provider: {self.provider}")
    
    def _generate_openai(
        self,
        question: str,
        context_chunks: list,
        language: str
    ) -> str:
        """Generate answer using OpenAI."""
        # Build context from chunks
        context_text = "\n\n---\n\n".join([
            f"[مصدر {i+1}]\n{chunk['content']}"
            for i, chunk in enumerate(context_chunks)
        ])
        
        system_prompt = """أنت مساعد بحث في فتاوى الشيخ أحمد الخليلي. مهمتك هي:
1. الإجابة فقط بناءً على النصوص المقدمة في السياق
2. إذا لم تجد إجابة واضحة في السياق، قل "لم أجد فتوى صريحة في المصادر المتاحة"
3. اذكر المصادر عند الإجابة
4. استخدم اللغة العربية الفصحى
5. لا تقدم فتاوى شخصية أو آراء خاصة"""
        
        user_prompt = f"""السؤال: {question}

السياق من المصادر:
{context_text}

أجب بناءً على السياق فقط. إذا لم تجد إجابة واضحة، قل "لم أجد فتوى صريحة في المصادر المتاحة"."""
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.3,
            max_tokens=1000
        )
        
        return response.choices[0].message.content


llm_provider = LLMProvider()
