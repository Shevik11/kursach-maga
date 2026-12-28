"""Крок 4а: сирі таблиці з Wikidata і DBpedia.

Запуск: uv run src/collect_raw.py [назва ...]
Без аргументів завантажує все, чого ще немає в data/raw/. Час отримання кожної
таблиці записано в data/raw/sources.csv. Wikidata читаємо з
дзеркала QLever: офіційний WDQS під навантаженням дозволяє 1 запит на хвилину,
тому він запасний.
"""

import csv
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
AGENT = "kg-anomaly-coursework/0.1"
WDQS = "https://query.wikidata.org/sparql"
QLEVER = "https://qlever.dev/api/wikidata"
DBPEDIA = "https://dbpedia.org/sparql"

W = """PREFIX wd: <http://www.wikidata.org/entity/>
PREFIX wdt: <http://www.wikidata.org/prop/direct/>
PREFIX p: <http://www.wikidata.org/prop/>
PREFIX ps: <http://www.wikidata.org/prop/statement/>
PREFIX psv: <http://www.wikidata.org/prop/statement/value/>
PREFIX pq: <http://www.wikidata.org/prop/qualifier/>
PREFIX wikibase: <http://wikiba.se/ontology#>
"""
D = """PREFIX dbo: <http://dbpedia.org/ontology/>
PREFIX dbp: <http://dbpedia.org/property/>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
"""
# Корені домену: ПЗ, мови програмування, операційні системи, алгоритми
ROOTS = "VALUES ?root { wd:Q7397 wd:Q9143 wd:Q9135 wd:Q8366 } ?c wdt:P279* ?root ."
ITEM = "?s wdt:P31 ?c . " + ROOTS


def dates(prop: str) -> str:
    return (f"SELECT ?s ?v ?prec ?rank WHERE {{ {{ SELECT DISTINCT ?s WHERE {{ {ITEM} }} }} ?s p:{prop} ?st . "
            f"?st psv:{prop} ?n ; wikibase:rank ?rank . "
            "?n wikibase:timeValue ?v ; wikibase:timePrecision ?prec }")


WIKIDATA = {
    "wd_classes": f"SELECT DISTINCT ?c ?root WHERE {{ {ROOTS} }}",
    "wd_games": "SELECT DISTINCT ?c WHERE { ?c wdt:P279* wd:Q7889 }",
    # Дозволені значення P277 за обмеженням Wikidata: мови, бібліотеки, API
    "wd_lang_classes": "SELECT DISTINCT ?c WHERE { VALUES ?root { wd:Q9143 wd:Q629206 wd:Q188860 wd:Q165194 } ?c wdt:P279* ?root }",
    "wd_items": f"SELECT DISTINCT ?s ?c WHERE {{ {ITEM} }}",
    "wd_P277": "SELECT ?s ?o WHERE { ?s wdt:P277 ?o }",
    "wd_P306": "SELECT ?s ?o WHERE { ?s wdt:P306 ?o }",
    "wd_P178": f"SELECT DISTINCT ?s ?o WHERE {{ {ITEM} ?s wdt:P178 ?o }}",
    "wd_P144": f"SELECT DISTINCT ?s ?o WHERE {{ {ITEM} ?s wdt:P144 ?o }}",
    "wd_P155": f"SELECT DISTINCT ?s ?o WHERE {{ {ITEM} ?s wdt:P155 ?o }}",
    "wd_P155_mutual": f"SELECT DISTINCT ?s ?o WHERE {{ {ITEM} ?s wdt:P155 ?o . ?o wdt:P155 ?s }}",
    "wd_P156_mutual": f"SELECT DISTINCT ?s ?o WHERE {{ {ITEM} ?s wdt:P156 ?o . ?o wdt:P156 ?s }}",
    "wd_P279": f"SELECT DISTINCT ?s ?o WHERE {{ {ROOTS} ?c wdt:P279 ?o . BIND(?c AS ?s) }}",
    "wd_P279_mutual": "SELECT DISTINCT ?s ?o WHERE { ?s wdt:P279 ?o . ?o wdt:P279 ?s }",
    "wd_P361": f"SELECT DISTINCT ?s ?o WHERE {{ {ITEM} ?s wdt:P361 ?o }}",
    "wd_P361_mutual": "SELECT DISTINCT ?s ?o WHERE { ?s wdt:P361 ?o . ?o wdt:P361 ?s }",
    "wd_P31_human": f"SELECT DISTINCT ?s ?c WHERE {{ ?s wdt:P31 wd:Q5 . {ITEM} }}",
    "wd_human_lang": "SELECT DISTINCT ?s ?p ?o WHERE { ?s wdt:P31 wd:Q5 . VALUES ?p { wdt:P277 wdt:P306 wdt:P275 wdt:P1547 wdt:P348 } ?s ?p ?o }",
    "wd_P31_P279_same": f"SELECT DISTINCT ?s ?c WHERE {{ {ITEM} ?s wdt:P279 ?c }}",
    "wd_t_P277": "SELECT DISTINCT ?o ?t WHERE { ?s wdt:P277 ?o . ?o wdt:P31 ?t }",
    "wd_t_P306": "SELECT DISTINCT ?o ?t WHERE { ?s wdt:P306 ?o . ?o wdt:P31 ?t }",
    "wd_t_P178": f"SELECT DISTINCT ?o ?t WHERE {{ {ITEM} ?s wdt:P178 ?o . ?o wdt:P31 ?t }}",
    "wd_P571": dates("P571"), "wd_P576": dates("P576"), "wd_P577": dates("P577"),
    "wd_deprecated": f"SELECT ?s ?prop ?o ?reason WHERE {{ {{ SELECT DISTINCT ?s WHERE {{ {ITEM} }} }} "
                     + " UNION ".join(f"{{ ?s p:{p} ?st . ?st wikibase:rank wikibase:DeprecatedRank ; ps:{p} ?o . BIND(wd:{p} AS ?prop) }}"
                                      for p in ("P31", "P178", "P275", "P277", "P306", "P571", "P577", "P144"))
                     + " OPTIONAL { ?st pq:P2241 ?reason } }",
    "wd_size": f"SELECT DISTINCT ?s ?o WHERE {{ {ITEM} ?s wdt:P3575 ?o }}",
}


def db_types(prop: str) -> str:
    return (f"SELECT DISTINCT ?s ?o ?t WHERE {{ ?s a dbo:Software ; dbo:{prop} ?o . ?o a ?t . "
            "VALUES ?t { dbo:Place dbo:Agent dbo:Person dbo:Organisation dbo:Species dbo:ChemicalSubstance "
            "dbo:Mineral dbo:WrittenWork dbo:MusicalWork dbo:Film dbo:Device dbo:Food dbo:Website } "
            "FILTER NOT EXISTS { ?o a dbo:ProgrammingLanguage } FILTER NOT EXISTS { ?o a dbo:Software } }")


DBP = {
    "db_programmingLanguage": db_types("programmingLanguage"),
    "db_operatingSystem": db_types("operatingSystem"),
    "db_developer_bad": "SELECT DISTINCT ?s ?o ?t WHERE { ?s a dbo:Software ; dbo:developer ?o . ?o a ?t . VALUES ?t { dbo:Place dbo:Software dbo:ProgrammingLanguage dbo:Food dbo:MusicalWork dbo:Film } FILTER NOT EXISTS { ?o a dbo:Agent } }",
    "db_latest_before": "SELECT DISTINCT ?s ?a ?b WHERE { ?s a dbo:Software ; dbo:releaseDate ?a ; dbo:latestReleaseDate ?b . FILTER(?b < ?a) }",
    "db_dates_odd": "SELECT DISTINCT ?s ?p ?o WHERE { VALUES ?p { dbo:releaseDate dbo:latestReleaseDate } ?s a dbo:Software ; ?p ?o . FILTER(?o < '1955-01-01'^^xsd:date || ?o > '2027-06-01'^^xsd:date) }",
    "db_fileSize": "SELECT DISTINCT ?s ?o WHERE { ?s a dbo:Software ; dbo:fileSize ?o }",
    "db_num_lang": "SELECT DISTINCT ?s ?o WHERE { ?s a dbo:Software ; dbp:programmingLanguage ?o . FILTER(isNumeric(?o)) }",
    "db_num_os": "SELECT DISTINCT ?s ?o WHERE { ?s a dbo:Software ; dbp:operatingSystem ?o . FILTER(isNumeric(?o)) }",
    "db_num_dev": "SELECT DISTINCT ?s ?o WHERE { ?s a dbo:Software ; dbp:developer ?o . FILTER(isNumeric(?o)) }",
    "db_num_license": "SELECT DISTINCT ?s ?o WHERE { ?s a dbo:Software ; dbp:license ?o . FILTER(isNumeric(?o)) }",
    "db_two_types": "SELECT DISTINCT ?s ?t WHERE { ?s a dbo:Software, ?t . VALUES ?t { dbo:Person dbo:Place dbo:Species dbo:Food dbo:ChemicalSubstance dbo:MusicalWork dbo:Film dbo:Device dbo:Event } }",
    **{f"db_software_{i}": f"SELECT ?s WHERE {{ SELECT DISTINCT ?s WHERE {{ ?s a dbo:Software . FILTER NOT EXISTS {{ ?s a dbo:VideoGame }} }} ORDER BY ?s }} LIMIT 10000 OFFSET {i * 10000}" for i in range(4)},
    "db_languages": "SELECT DISTINCT ?s WHERE { ?s a dbo:ProgrammingLanguage }",
    "db_lang_types": "SELECT DISTINCT ?s ?t WHERE { ?s a dbo:ProgrammingLanguage, ?t . VALUES ?t { dbo:Person dbo:Place dbo:Agent dbo:Species dbo:Food dbo:MusicalWork dbo:Device } }",
}
lock = Lock()


def get(url: str, query: str) -> bytes:
    params = {"query": query} if url != DBPEDIA else {"query": query, "format": "text/csv"}
    request = urllib.request.Request(f"{url}?{urllib.parse.urlencode(params)}",
                                     headers={"User-Agent": AGENT, "Accept": "text/csv"})
    body = urllib.request.urlopen(request, timeout=65).read()
    # WDQS може обірвати відповідь на півслові й дописати трасування Java
    if b"java.util.concurrent" in body or b"TimeoutException" in body:
        raise OSError("відповідь обірвано через ліміт часу")
    return body


def fetch(name: str) -> str:
    out = RAW / f"{name}.csv"
    if out.exists():
        return f"{name}: уже є"
    wikidata = name in WIKIDATA
    query = W + WIKIDATA[name] if wikidata else D + DBP[name]
    started, errors = time.time(), []
    for url in (QLEVER, WDQS) if wikidata else (DBPEDIA,):
        try:
            body = get(url, query)
            break
        except urllib.error.HTTPError as e:
            message = e.read().decode(errors="replace")
            wait = re.search(r"retry in (\d+)s", message)
            if url == QLEVER and wait:  # вичерпано годинний ліміт: чекаємо, скільки просить сервер
                print(f"{name}: ліміт QLever, чекаю {wait[1]} с", flush=True)
                time.sleep(int(wait[1]) + 5)
                return fetch(name)
            errors.append(f"{e.code} {message[:80]}")
        except OSError as e:
            errors.append(str(e)[:60])
    else:
        return f"{name}: ПОМИЛКА {errors}"
    out.write_bytes(body)
    rows = body.count(b"\n") - 1
    with lock, (RAW / "sources.csv").open("a", encoding="utf-8", newline="") as f:
        csv.writer(f).writerow([name, url, datetime.now(timezone.utc).isoformat(timespec="seconds"), rows])
    return f"{name}: {rows} рядків, {time.time() - started:.0f} с" + (f" ({errors})" if errors else "")


def fetch_wikidata(names: list[str]) -> None:
    """По черзі й з паузою, щоб не перевантажувати публічний сервіс."""
    for name in names:
        cached = (RAW / f"{name}.csv").exists()
        print(fetch(name), flush=True)
        if not cached and name != names[-1]:
            time.sleep(3)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    RAW.mkdir(parents=True, exist_ok=True)
    names = sys.argv[1:] or [*WIKIDATA, *DBP]
    with ThreadPoolExecutor(4) as pool:
        wikidata = pool.submit(fetch_wikidata, [n for n in names if n in WIKIDATA])
        for line in pool.map(fetch, [n for n in names if n not in WIKIDATA]):
            print(line, flush=True)
        wikidata.result()


if __name__ == "__main__":
    main()
