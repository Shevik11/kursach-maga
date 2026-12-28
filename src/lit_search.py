"""Крок 2: пошук літератури за literature/protocol.md.

uv run src/lit_search.py            пошук в OpenAlex, Semantic Scholar, arXiv + злиття
uv run src/lit_search.py retry      повторити лише невдалі запити
uv run src/lit_search.py merge      лише злиття (після додавання literature/raw/scopus_Q1.csv … Q3)
uv run src/lit_search.py scopus     надрукувати рядки запитів для Scopus
"""

import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import pandas as pd

LIT = Path(__file__).resolve().parent.parent / "literature"
RAW = LIT / "raw"
YEARS = (2016, 2026)

KG = ["knowledge graph", "knowledge graphs", "linked data", "wikidata", "dbpedia"]
KG_ONTO = KG + ["knowledge base", "RDF", "ontology", "ontologies"]
ERRORS = [
    "error detection", "detecting errors", "erroneous triples", "incorrect triples",
    "noisy triples", "noise detection", "confidence-aware", "anomaly detection",
    "inconsistency detection", "constraint violations", "relation assertion errors",
    "triple trustworthiness",
]
QUALITY = [
    "quality assessment", "data quality", "quality management", "refinement", "SHACL",
    "property constraints", "quality of",
]
ONTO_ERRORS = [
    "taxonomic errors", "subclass cycles", "anti-patterns", "ontology pitfalls",
    "disjointness axioms", "ontology debugging", "inconsistent ontologies",
    "taxonomic hierarchies",
]
# назва: (поле, терміни графа, терміни помилок)
QUERIES = {
    "Q1": ("abstract", KG, ERRORS),
    "Q2": ("title", KG, QUALITY),
    "Q3": ("abstract", KG_ONTO, ONTO_ERRORS),
}


def any_of(terms, sep=" OR ", prefix=""):
    return "(" + sep.join(f'{prefix}"{t}"' for t in terms) + ")"


def fetch(url, pause, tries=6):
    for i in range(tries):
        time.sleep(pause)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "kg-anomaly-coursework/0.1"})
            return urllib.request.urlopen(req, timeout=40).read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503) or i == tries - 1:
                raise RuntimeError(f"HTTP {e.code} {e.read()[:80]}") from e
            time.sleep(min(int(e.headers.get("Retry-After") or 2 ** (i + 1)), 30))


def record(source, query, **kw):
    return {"source": source, "query": query, **kw}


def openalex(q):
    field, kg, err = QUERIES[q]
    key = "title.search" if field == "title" else "title_and_abstract.search"
    flt = (f"publication_year:{YEARS[0]}-{YEARS[1]},language:en,primary_topic.field.id:17,"
           f"{key}:{any_of(kg)} AND {any_of(err)}")
    number, out = 1, []
    while True:
        page = json.loads(fetch("https://api.openalex.org/works?" + urllib.parse.urlencode({
            "filter": flt, "per-page": 100, "page": number,
            "select": "id,doi,title,publication_year,type,cited_by_count,authorships,"
                      "primary_location,abstract_inverted_index"}), 1.1))
        for w in page["results"]:
            words = sorted((p, t) for t, ps in (w["abstract_inverted_index"] or {}).items() for p in ps)
            loc = w["primary_location"] or {}
            out.append(record(
                "openalex", q, id=w["id"], doi=w["doi"], title=w["title"], year=w["publication_year"],
                type=w["type"], venue=(loc.get("source") or {}).get("display_name"),
                authors="; ".join(a["author"]["display_name"] for a in w["authorships"]),
                citations=w["cited_by_count"], url=loc.get("landing_page_url") or w["id"],
                abstract=" ".join(t for _, t in words)))
        if number * 100 >= page["meta"]["count"]:
            return out
        number += 1


def semanticscholar(q):
    field, kg, err = QUERIES[q]
    params = {"query": f"{any_of(kg, ' | ')} + {any_of(err, ' | ')}",
              "year": f"{YEARS[0]}-{YEARS[1]}", "fieldsOfStudy": "Computer Science",
              "fields": "title,abstract,year,venue,externalIds,citationCount,authors,publicationTypes,url"}
    out = []
    while True:
        page = json.loads(fetch("https://api.semanticscholar.org/graph/v1/paper/search/bulk?"
                                + urllib.parse.urlencode(params), 10))
        for w in page.get("data") or []:
            title = (w["title"] or "").lower()
            # API шукає і в анотації, тому для Q2 перевіряємо назву самі
            if field == "title" and not (any(t.lower() in title for t in kg)
                                         and any(t.lower() in title for t in err)):
                continue
            ids = w["externalIds"] or {}
            out.append(record(
                "semanticscholar", q, id=w["paperId"], doi=ids.get("DOI"), arxiv=ids.get("ArXiv"),
                title=w["title"], year=w["year"], type="; ".join(w["publicationTypes"] or []),
                venue=w["venue"], authors="; ".join(a["name"] for a in w["authors"]),
                citations=w["citationCount"], url=w["url"], abstract=w["abstract"]))
        if not page.get("token"):
            return out
        params["token"] = page["token"]


def arxiv(q):
    field, kg, err = QUERIES[q]
    p = "ti:" if field == "title" else "abs:"
    query = (f"{any_of(kg, prefix=p)} AND {any_of(err, prefix=p)} "
             f"AND submittedDate:[{YEARS[0]}01010000 TO {YEARS[1]}12312359]")
    a = "{http://www.w3.org/2005/Atom}"
    out, start = [], 0
    while True:
        root = ET.fromstring(fetch("https://export.arxiv.org/api/query?" + urllib.parse.urlencode(
            {"search_query": query, "start": start, "max_results": 200}), 3))
        entries = root.findall(a + "entry")
        for e in entries:
            get = lambda t: re.sub(r"\s+", " ", e.findtext(a + t) or "").strip()
            doi = e.findtext("{http://arxiv.org/schemas/atom}doi")
            num = re.sub(r"v\d+$", "", get("id").split("/abs/")[-1])
            out.append(record(
                "arxiv", q, id=num, arxiv=num, doi=doi, title=get("title"), year=int(get("published")[:4]),
                type="preprint", venue="arXiv", url=get("id"), abstract=get("summary"),
                authors="; ".join(x.findtext(a + "name") for x in e.findall(a + "author"))))
        start += 200
        if len(entries) < 200:
            return out


def scopus_strings():
    out = {}
    for q, (field, kg, err) in QUERIES.items():
        f = "TITLE" if field == "title" else "TITLE-ABS"
        out[q] = (f"{f}({any_of(kg)}) AND {f}({any_of(err)}) AND PUBYEAR > {YEARS[0] - 1} "
                  f"AND PUBYEAR < {YEARS[1] + 1} AND LANGUAGE(english) AND SUBJAREA(COMP)")
    return out


def load_scopus():
    out = []
    for path in sorted(RAW.glob("scopus_Q?.csv")):
        df = pd.read_csv(path, encoding="utf-8-sig").astype(object)
        df = df.where(df.notna(), None)
        out += [record("scopus", path.stem[-2:], id=r.get("EID"), doi=r.get("DOI"), title=r["Title"], year=r["Year"],
                   type=r.get("Document Type"), venue=r.get("Source title"), authors=r.get("Authors"),
                   citations=r.get("Cited by"), url=r.get("Link"), abstract=r.get("Abstract"))
            for r in df.to_dict("records")]
    return out


def norm_title(t):
    t = unicodedata.normalize("NFKD", re.sub(r"<[^>]+>", "", t or "")).lower()
    return re.sub(r"[^a-z0-9]+", "", t)


def norm_doi(d):
    d = re.sub(r"^https?://(dx\.)?doi\.org/", "", (d or "").strip().lower())
    return "" if d.startswith("10.48550/") else d  # DOI arXiv не поєднує версії


def merge(records):
    """Об'єднує записи зі спільним DOI або назвою (транзитивно)."""
    parent = list(range(len(records)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, r in enumerate(records):
        for key in (("d", norm_doi(r.get("doi"))), ("t", norm_title(r["title"]))):
            if key[1]:
                parent[find(i)] = find(seen.setdefault(key, i))
    groups = {}
    for i, r in enumerate(records):
        groups.setdefault(find(i), []).append(r)

    rows = []
    for g in groups.values():
        # опублікована версія важливіша за препринт
        g.sort(key=lambda r: (not norm_doi(r.get("doi")), r["source"] == "arxiv"))
        first = lambda k: next((r[k] for r in g if r.get(k) not in (None, "")), "")
        rows.append({
            "title": re.sub(r"\s+", " ", first("title")), "year": first("year"), "venue": first("venue"),
            "type": first("type"), "authors": first("authors"), "doi": norm_doi(first("doi")),
            "arxiv": first("arxiv"), "url": first("url"),
            "citations": max((int(r["citations"]) for r in g if r.get("citations")), default=0),
            "sources": "; ".join(sorted({r["source"] for r in g})),
            "queries": "; ".join(sorted({r["query"] for r in g})),
            "abstract": max((r.get("abstract") or "" for r in g), key=len)})
    df = pd.DataFrame(rows).sort_values(["year", "title"]).reset_index(drop=True)
    df.insert(0, "key", [re.sub(r"[^a-z0-9]", "", norm_title(t))[:40] for t in df["title"]])
    return df


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    RAW.mkdir(parents=True, exist_ok=True)
    mode = sys.argv[1] if len(sys.argv) > 1 else "search"
    if mode == "scopus":
        for q, s in scopus_strings().items():
            print(f"{q}:\n{s}\n")
        return
    if mode in ("search", "retry"):
        old = pd.read_csv(LIT / "search_log.csv", dtype=str) if mode == "retry" else None
        done = set() if old is None else {
            (r.source, r.query) for r in old.itertuples() if r.records.isdigit()}

        def run(fn):
            log = []
            for q in QUERIES:
                if (fn.__name__, q) in done:
                    continue
                try:
                    rows = fn(q)
                except Exception as e:
                    log.append((fn.__name__, q, f"ПОМИЛКА {e}"))
                    continue
                (RAW / f"{fn.__name__}_{q}.json").write_text(
                    json.dumps(rows, ensure_ascii=False), encoding="utf-8")
                log.append((fn.__name__, q, len(rows)))
            return log
        with ThreadPoolExecutor() as pool:
            log = [x for part in pool.map(run, [openalex, semanticscholar, arxiv]) for x in part]
        df = pd.DataFrame(log, columns=["source", "query", "records"])
        df["date"] = date.today().isoformat()
        if old is not None:
            df = pd.concat([old[old.records.str.isdigit()], df]).sort_values(["source", "query"])
        df.to_csv(LIT / "search_log.csv", index=False)
        print(df.to_string(index=False))
    records = [r for p in sorted(RAW.glob("*_Q?.json")) for r in json.loads(p.read_text(encoding="utf-8"))]
    records += load_scopus()
    merged = merge([r for r in records if r["title"]])
    merged.to_json(RAW / "merged.json", orient="records", force_ascii=False, indent=1)
    merged.drop(columns="abstract").to_csv(LIT / "records.csv", index=False, encoding="utf-8-sig")
    print(f"\nУсього записів: {len(records)}, після видалення дублікатів: {len(merged)}, "
          f"без анотації: {(merged.abstract == '').sum()}")


if __name__ == "__main__":
    main()
