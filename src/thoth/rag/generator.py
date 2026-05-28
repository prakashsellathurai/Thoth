from __future__ import annotations

from openai import OpenAI

from thoth.models import RAGResponse, SearchResult
from thoth.rag.context import ContextBuilder
from thoth.rag.prompts import RAG_PROMPT_TEMPLATE, SYSTEM_PROMPT


class RAGGenerator:
    def __init__(
        self,
        model: str = "gpt-4o",
        context_builder: ContextBuilder | None = None,
    ):
        self.client = OpenAI()
        self.model = model
        self.context_builder = context_builder or ContextBuilder()

    def generate(self, query: str, results: list[SearchResult]) -> RAGResponse:
        context = self.context_builder.build(results, query)
        user_prompt = RAG_PROMPT_TEMPLATE.format(context=context, query=query)

        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
        )

        return RAGResponse(
            answer=resp.choices[0].message.content or "",
            sources=results,
        )
