"""Крок 1: перевірка середовища. Запуск: uv run src/check_env.py"""

import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import owlready2
import pandas as pd
from jdk4py import JAVA
from pyshacl import validate
from rdflib import Graph
from sklearn.metrics import cohen_kappa_score
from SPARQLWrapper import JSON, SPARQLWrapper
from SPARQLWrapper.SPARQLExceptions import SPARQLWrapperException

USER_AGENT = "kg-anomaly-coursework/0.1 (SPARQLWrapper)"
WDQS = "https://query.wikidata.org/sparql"
QLEVER = "https://qlever.dev/api/wikidata"
RESULTS = Path(__file__).resolve().parent.parent / "results"


def sparql(endpoint: str, query: str) -> list[dict]:
    client = SPARQLWrapper(endpoint, agent=USER_AGENT)
    client.setQuery(query)
    client.setReturnFormat(JSON)
    client.setTimeout(25)
    rows = client.query().convert()["results"]["bindings"]
    return [{k: v["value"] for k, v in row.items()} for row in rows]


def check_wikidata() -> str:
    """Цикли довжини 2 в ієрархії підкласів (P279).

    Якщо офіційний сервіс недоступний, запит іде до публічного дзеркала QLever.
    """
    query = """PREFIX wdt: <http://www.wikidata.org/prop/direct/>
        SELECT ?a ?b WHERE {
          ?a wdt:P279 ?b . ?b wdt:P279 ?a .
          FILTER(STR(?a) < STR(?b))
        } LIMIT 5"""
    try:
        source, rows = "WDQS", sparql(WDQS, query)
    except (OSError, SPARQLWrapperException) as e:
        source = f"QLever, бо WDQS недоступний ({str(e)[:40]})"
        rows = sparql(QLEVER, query)
    assert rows, "порожня відповідь"
    pd.DataFrame(rows).to_csv(RESULTS / "check_wikidata.csv", index=False)
    return f"[{source}] {len(rows)} рядків, перший: {rows[0]}"


def check_dbpedia() -> str:
    """Люди, у яких дата смерті раніша за дату народження."""
    rows = sparql(
        "https://dbpedia.org/sparql",
        """PREFIX dbo: <http://dbpedia.org/ontology/>
        SELECT ?s ?birth ?death WHERE {
          ?s a dbo:Person ; dbo:birthDate ?birth ; dbo:deathDate ?death .
          FILTER(?death < ?birth)
        } LIMIT 5""",
    )
    assert rows, "порожня відповідь"
    pd.DataFrame(rows).to_csv(RESULTS / "check_dbpedia.csv", index=False)
    return f"{len(rows)} рядків, перший: {rows[0]}"


def check_shacl() -> str:
    """SHACL має знайти порушення range: місце народження є професією."""
    data = Graph().parse(format="turtle", data="""
        @prefix : <http://ex.org/> .
        :ann a :Person ; :birthPlace :teacher . :teacher a :Profession .
        :bob a :Person ; :birthPlace :kyiv . :kyiv a :Place .""")
    shapes = Graph().parse(format="turtle", data="""
        @prefix : <http://ex.org/> . @prefix sh: <http://www.w3.org/ns/shacl#> .
        :S a sh:NodeShape ; sh:targetClass :Person ;
           sh:property [ sh:path :birthPlace ; sh:class :Place ] .""")
    conforms, report, _ = validate(data, shacl_graph=shapes)
    found = len(list(report.query(
        "SELECT ?r WHERE { ?r a <http://www.w3.org/ns/shacl#ValidationResult> }")))
    assert not conforms and found == 1, f"очікувалось 1 порушення, знайдено {found}"
    return "знайдено 1 порушення з 1"


def check_hermit() -> str:
    """HermiT має визнати суперечливою онтологію з диз'юнктними класами."""
    owlready2.JAVA_EXE = str(JAVA)
    world = owlready2.World(filename=str(Path(tempfile.mkdtemp()) / "w.sqlite3"))
    onto = world.get_ontology("http://ex.org/check.owl")
    with onto:
        class Person(owlready2.Thing): pass
        class Place(owlready2.Thing): pass
        owlready2.AllDisjoint([Person, Place])
        item = Person("item")
    owlready2.sync_reasoner_hermit(world, debug=0)  # узгоджена: без помилки
    item.is_a.append(Place)
    try:
        owlready2.sync_reasoner_hermit(world, debug=0)
    except owlready2.OwlReadyInconsistentOntologyError:
        return "узгоджену онтологію прийнято, суперечність знайдено"
    raise AssertionError("суперечність не знайдено")


def check_kappa() -> str:
    k = cohen_kappa_score([1, 1, 0, 0], [1, 1, 0, 1])
    assert abs(k - 0.5) < 1e-9
    return f"κ = {k:.2f}"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    checks = {
        "Wikidata": check_wikidata, "DBpedia": check_dbpedia, "SHACL": check_shacl,
        "HermiT + Java": check_hermit, "scikit-learn": check_kappa,
    }
    failed = 0
    with ThreadPoolExecutor() as pool:
        jobs = {name: pool.submit(check) for name, check in checks.items()}
        for name, job in jobs.items():
            try:
                print(f"OK    {name}: {job.result()}")
            except Exception as e:
                failed += 1
                print(f"FAIL  {name}: {type(e).__name__}: {e}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
