from typing import Any

import regex as re
from rank_bm25 import BM25Okapi


def simple_tokenize(text: str) -> list[str]:
    return re.findall(r"\b\p{L}+\p{M}*[\p{L}\p{M}\p{N}_-]*\b", text.lower())


def truncate_text(text: str, max_chars: int = 800) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


class WikiPageSession:
    def __init__(self) -> None:
        self.current_page: dict[str, Any] | None = None

    def set_current_page(self, page: dict[str, Any]) -> None:
        self.current_page = {
            "title": page["title"],
            "sentences": list(page["sentences"]),
            "lookup_cursor": 0,
            "last_lookup_query": None,
        }

    def lookup(self, needle: str) -> str:
        if self.current_page is None:
            return "No current page. Please use Search first."

        normalized_needle = needle.strip().lower()
        if not normalized_needle:
            return "No more results."

        sentences = self.current_page["sentences"]
        if self.current_page["last_lookup_query"] != normalized_needle:
            self.current_page["lookup_cursor"] = 0
            self.current_page["last_lookup_query"] = normalized_needle

        matches = [
            sentence.strip()
            for sentence in sentences
            if normalized_needle in sentence.lower()
        ]
        if not matches:
            return "No more results."

        cursor = self.current_page["lookup_cursor"]
        if cursor >= len(matches):
            return "No more results."

        result_index = cursor + 1
        total = len(matches)
        result_sentence = matches[cursor]
        self.current_page["lookup_cursor"] = cursor + 1
        return f"(Result {result_index} / {total}) {result_sentence}"


class BM25Retriever:
    def __init__(self, context: dict[str, Any]):
        self.session = WikiPageSession()
        self.documents = self._build_documents(context)
        tokenized_corpus = [simple_tokenize(doc["text"]) for doc in self.documents]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def _build_documents(self, context: dict[str, Any]) -> list[dict[str, Any]]:
        titles = context.get("title", [])
        sentences_list = context.get("sentences", [])

        documents: list[dict[str, Any]] = []
        for title, sentences in zip(titles, sentences_list):
            merged_text = " ".join(sentence.strip() for sentence in sentences if sentence.strip())
            doc_text = f"{title}. {merged_text}".strip()
            documents.append(
                {
                    "title": title,
                    "sentences": list(sentences),
                    "text": truncate_text(doc_text, max_chars=800),
                }
            )

        return documents

    def search(self, query: str, topk: int = 3) -> list[dict[str, Any]]:
        if not self.documents:
            return []

        query_tokens = simple_tokenize(query)
        scores = self.bm25.get_scores(query_tokens)

        ranked = sorted(
            (
                {
                    "title": doc["title"],
                    "score": float(score),
                    "text": doc["text"],
                    "sentences": doc["sentences"],
                }
                for doc, score in zip(self.documents, scores)
            ),
            key=lambda item: item["score"],
            reverse=True,
        )

        top_results = ranked[:topk]
        if top_results:
            self.session.set_current_page(top_results[0])
        return [
            {
                "title": item["title"],
                "score": item["score"],
                "text": item["text"],
            }
            for item in top_results
        ]

    def lookup(self, needle: str) -> str:
        return self.session.lookup(needle)
