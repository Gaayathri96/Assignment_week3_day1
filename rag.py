"""RAG core: load scraped schemes, index them with BM25, retrieve, and answer with OpenAI."""

import json
import math
import os
import re
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()  # picks up OPENAI_API_KEY (and optional OPENAI_MODEL) from a local .env file

DATA_PATH = Path(__file__).parent / "data" / "schemes.json"
MODEL = os.getenv("OPENAI_MODEL", "gpt-5.4-mini")

# Fields that carry no useful information for answering questions
SKIP_FIELDS = {"Scheme Type", "Uploaded File", "Scheme Title/Name"}
EMPTY_VALUES = {"", "-", "na", "n/a", "nil"}

STOPWORDS = set(
    """a an the and or of to in on for is are was were be by with at from as it its this that
    which what who whom how when where why can i me my we our you your do does did any all
    there their them they scheme schemes about tell give list please under get""".split()
)

SYSTEM_PROMPT = """You are a helpful assistant for Tamil Nadu Government welfare schemes \
(Agriculture - Farmers Welfare Department listing on tn.gov.in).

Answer ONLY from the scheme records provided inside <context>. Each record has an id like [S3].
- Cite the records you used inline, e.g. "Rs.300 per farmer for 2 days [S1]".
- If the context does not contain the answer, say you could not find it in the scheme listing \
and suggest contacting the local Agricultural Officer or visiting tn.gov.in. Do not invent amounts, \
eligibility rules, or deadlines.
- Be concise. Use short bullet points for lists of schemes or steps.
- If the user writes in Tamil, reply in Tamil."""


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+|[஀-௿]+", text.lower())
    out = []
    for t in tokens:
        if t in STOPWORDS:
            continue
        # crude plural stemming: seeds -> seed, subsidies -> subsidy
        if len(t) > 4 and t.endswith("ies"):
            t = t[:-3] + "y"
        elif len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
        out.append(t)
    return out


def scheme_to_text(s: dict) -> str:
    lines = [f"Scheme: {s['title']}"]
    for k, v in s["fields"].items():
        if k in SKIP_FIELDS or v.strip().lower() in EMPTY_VALUES:
            continue
        lines.append(f"{k}: {v}")
    lines.append(f"Source: {s['url']}")
    return "\n".join(lines)


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(d) for d in docs]
        self.lens = [len(d) for d in docs]
        self.avgdl = sum(self.lens) / max(len(docs), 1)
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for tf, dl in zip(self.docs, self.lens):
            s = 0.0
            for t in query:
                if t not in tf:
                    continue
                f = tf[t]
                s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            out.append(s)
        return out


class SchemeRAG:
    def __init__(self, data_path: Path = DATA_PATH):
        if not data_path.exists():
            raise FileNotFoundError(f"{data_path} not found - run `python scraper.py` first.")
        self.schemes = json.loads(data_path.read_text(encoding="utf-8"))
        self.texts = [scheme_to_text(s) for s in self.schemes]
        # Title is weighted x3 so title matches rank first
        self.index = BM25([tokenize(s["title"]) * 3 + tokenize(t) for s, t in zip(self.schemes, self.texts)])
        self.client = OpenAI()

    def retrieve(self, query: str, k: int = 6) -> list[dict]:
        scores = self.index.scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        hits = [i for i in ranked[:k] if scores[i] > 0]
        return [
            {"id": f"S{n}", "score": round(scores[i], 2), "title": self.schemes[i]["title"],
             "url": self.schemes[i]["url"], "text": self.texts[i]}
            for n, i in enumerate(hits, 1)
        ]

    def build_context(self, hits: list[dict]) -> str:
        if not hits:
            return "<context>\n(no matching scheme records)\n</context>"
        body = "\n\n".join(f"[{h['id']}]\n{h['text']}" for h in hits)
        titles = "; ".join(s["title"] for s in self.schemes)
        return f"<context>\n{body}\n</context>\n\n<all_scheme_titles>\n{titles}\n</all_scheme_titles>"

    def answer_stream(self, question: str, history: list[dict], k: int = 6):
        """Yield ("sources", hits) once, then ("text", chunk) pieces of the answer."""
        # Fold the previous user turn into the search query so follow-ups
        # like "what is its funding pattern?" still find the right scheme.
        prev_user = next((m["content"] for m in reversed(history) if m["role"] == "user"), "")
        hits = self.retrieve(f"{question} {question} {prev_user}", k=k)
        yield "sources", hits

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages += [{"role": m["role"], "content": m["content"]} for m in history[-8:]]
        messages.append({"role": "user", "content": f"{self.build_context(hits)}\n\nQuestion: {question}"})

        stream = self.client.chat.completions.create(model=MODEL, messages=messages, stream=True)
        finish = None
        for chunk in stream:
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            if choice.delta and choice.delta.content:
                yield "text", choice.delta.content
            finish = choice.finish_reason or finish
        if finish == "content_filter":
            yield "text", "\n\n_Sorry, I can't help with that request._"
        elif finish == "length":
            yield "text", "\n\n_(answer truncated)_"


if __name__ == "__main__":
    # Quick CLI: python rag.py "which schemes give seeds?"
    import sys

    rag = SchemeRAG()
    q = " ".join(sys.argv[1:]) or "Which schemes distribute seeds to farmers?"
    for kind, payload in rag.answer_stream(q, []):
        if kind == "sources":
            print("Retrieved:", ", ".join(f"[{h['id']}] {h['title']} ({h['score']})" for h in payload), "\n")
        else:
            print(payload, end="", flush=True)
    print()
