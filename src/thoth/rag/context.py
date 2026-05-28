from __future__ import annotations

from thoth.models import SearchResult


class ContextBuilder:
    def __init__(self, max_tokens: int = 100_000):
        self.max_tokens = max_tokens

    def build(self, results: list[SearchResult], query: str) -> str:
        sections = []
        total_chars = 0

        for r in results:
            source = r.metadata.get("filename", r.metadata.get("source", "unknown"))
            section = f"[Source: {source}]\n{r.text}\n"
            section_chars = len(section)

            if total_chars + section_chars > self.max_tokens * 4:
                break

            sections.append(section)
            total_chars += section_chars

        return "\n---\n".join(sections)
