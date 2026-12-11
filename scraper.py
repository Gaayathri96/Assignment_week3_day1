"""Scrape the Tamil Nadu Government scheme list for one department into data/schemes.json.

Source: https://www.tn.gov.in/scheme_list.php?dep_id=Mg==
(Agriculture - Farmers Welfare Department)

Usage:
    python scraper.py                 # default department (dep_id=Mg==)
    python scraper.py --dep-id Mg==   # any other department id from tn.gov.in
"""

import argparse
import html
import json
import re
import time
from pathlib import Path

import requests

BASE = "https://www.tn.gov.in/"
HEADERS = {"User-Agent": "Mozilla/5.0 (scheme-rag-chatbot)"}
DATA_DIR = Path(__file__).parent / "data"


def clean(fragment: str) -> str:
    """Strip tags, decode entities, collapse whitespace."""
    fragment = re.sub(r"(?i)<br\s*/?>", ", ", fragment)
    text = html.unescape(re.sub(r"<[^>]+>", " ", fragment))
    text = re.sub(r"\s+", " ", text).strip()
    return text.strip(" ,")


def fetch(url: str, retries: int = 3) -> str:
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=60)
            r.raise_for_status()
            r.encoding = r.apparent_encoding or "utf-8"
            return r.text
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("unreachable")


def parse_list(page: str) -> tuple[str, list[dict]]:
    dept = ""
    m = re.search(r'(?is)<div[^>]*>\s*([^<]*Department)\s*</div>', page)
    if m:
        dept = clean(m.group(1))
    links = re.findall(r'(?is)<a href="(scheme_details\.php\?id=[^"]+)"\s*>(.*?)</a>', page)
    seen, schemes = set(), []
    for href, title in links:
        if href in seen:
            continue
        seen.add(href)
        schemes.append({"url": BASE + href, "title": clean(title)})
    return dept, schemes


def parse_detail(page: str) -> dict:
    """Detail pages are a 2-column table: <td><b>Label:</b></td><td>value</td>."""
    fields = {}
    table = re.search(r'(?is)<table class="table table-condensed.*?</table>', page)
    body = table.group(0) if table else page
    for row in re.findall(r"(?is)<tr>(.*?)</tr>", body):
        cells = re.findall(r"(?is)<td[^>]*>(.*?)</td>", row)
        if len(cells) != 2:
            continue
        label = clean(cells[0]).rstrip(":").strip()
        value = clean(cells[1])
        # keep links (application forms, G.O.s, websites) as plain URLs
        hrefs = [h for h in re.findall(r'href="([^"]+)"', cells[1]) if not h.startswith("#")]
        if hrefs:
            full = [h if h.startswith("http") else BASE + h.lstrip("/") for h in hrefs]
            value = (value + " " + " ".join(full)).strip()
        if label and value:
            fields[label] = value
    return fields


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dep-id", default="Mg==")
    args = ap.parse_args()

    list_url = f"{BASE}scheme_list.php?dep_id={args.dep_id}"
    print(f"Fetching list: {list_url}")
    dept, schemes = parse_list(fetch(list_url))
    print(f"Department: {dept or '?'} | {len(schemes)} schemes")

    out = []
    for i, s in enumerate(schemes, 1):
        try:
            fields = parse_detail(fetch(s["url"]))
        except Exception as e:  # keep going if one page fails
            print(f"  [{i}] FAILED {s['url']}: {e}")
            fields = {}
        title = fields.get("Scheme Title/Name") or s["title"]
        out.append({"title": title, "url": s["url"], "department": dept, "fields": fields})
        print(f"  [{i}/{len(schemes)}] {title} ({len(fields)} fields)")
        time.sleep(0.3)  # be polite to the government server

    DATA_DIR.mkdir(exist_ok=True)
    path = DATA_DIR / "schemes.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(out)} schemes -> {path}")


if __name__ == "__main__":
    main()
