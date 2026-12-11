# TN Agriculture Schemes – RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot over the Tamil Nadu Government scheme list for the
**Agriculture - Farmers Welfare Department**: <https://www.tn.gov.in/scheme_list.php?dep_id=Mg==>

## How it works

```
tn.gov.in list page ──► scraper.py ──► data/schemes.json (53 schemes, one record each)
                                              │
user question ──► BM25 retrieval (rag.py) ──► top-k scheme records
                                              │
                         OpenAI (gpt-5.4-mini) answers ONLY from those records,
                         citing them as [S1], [S2]…  ──► Streamlit chat UI (app.py)
```

1. **Ingest** – `scraper.py` fetches the list page, follows every `scheme_details.php` link and parses
   the label/value table (department, sponsor, funding pattern, beneficiaries, benefits, how to avail,
   description) into `data/schemes.json`.
2. **Index** – each scheme becomes one document (they are short, so no further chunking is needed).
   `rag.py` builds a dependency-free BM25 keyword index with the title weighted higher.
3. **Retrieve** – the question (plus the previous user turn, so follow-ups work) is scored against the
   index and the top-k schemes are selected.
4. **Generate** – the retrieved records are passed to the OpenAI model inside `<context>` with instructions to
   answer only from them, cite sources and say so when the answer isn't there. Answers stream to the UI,
   with a "Sources" panel linking back to tn.gov.in.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env          # then put your OpenAI API key in .env
python scraper.py             # optional: data/schemes.json is already included
streamlit run app.py
```

Quick terminal test without the UI:

```bash
python rag.py "Which schemes distribute seeds to farmers?"
```

## Files

| File | Purpose |
|---|---|
| `scraper.py` | Scrapes the scheme list + detail pages → `data/schemes.json` (`--dep-id` for other departments) |
| `rag.py` | Document building, BM25 retriever, prompt and streaming OpenAI call |
| `app.py` | Streamlit chat interface with sources and top-k setting |
| `data/schemes.json` | Scraped knowledge base |

## Notes

- Model: `gpt-5.4-mini` by default; set `OPENAI_MODEL` in `.env` to use another model.
- Some schemes on the tn.gov.in page are MSME/industry schemes that the site lists under this
  department; they are kept as-is.
- Data is a snapshot from the scrape date; rerun `python scraper.py` to refresh.
