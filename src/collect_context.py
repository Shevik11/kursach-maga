"""Крок 8а: дані, які отримують усі базові методи.

Запуск: uv run src/collect_context.py
Пише у data/context (мітки ніде не використано):
  facts.csv         твердження про суб'єкти й об'єкти набору
  hierarchy.csv     ієрархія класів та частин над ними (P279, P361, rdfs:subClassOf)
  schema.csv        офіційна схема: обмеження властивостей Wikidata, domain, range і диз'юнктність DBpedia
  type_counts.csv   скільки разів властивість має суб'єкт чи об'єкт певного типу в усьому графі
  literal_counts.csv  роки й розміри, які трапляються у властивостей
Сирі відповіді лежать у data/raw/ctx_*.json, наявні вдруге не завантажуються.
"""

import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import build_candidates as bc
import make_pilot as mp
from build_dataset import DATASET
from collect_raw import QLEVER, WDQS, W
from make_full import table, write

CONTEXT = DATASET.parent / "context"
HIERARCHY = ("P279", "P361")
is_item = re.compile(r"Q\d+").fullmatch
WD_LITERALS = {"P571": "wd_P571", "P576": "wd_P576", "P577": "wd_P577"}
QUALIFIERS = {"P2308": "values", "P2305": "values", "P2309": "relation", "P2306": "properties", "P2303": "exceptions",
              "P2310": "min", "P2313": "min", "P2311": "max", "P2312": "max", "P2316": "status"}
FIELDS = ["kg", "property", "rule", "relation", "properties", "values", "min", "max", "exceptions", "status"]


def sparql(query: str, url: str = QLEVER) -> list[dict]:
    """QLever має годинний ліміт запитів, тому малі запити йдуть до офіційного WDQS."""
    body = bc.load(url, {"query": W + query, "format": "json"} if url == WDQS else {"query": W + query})
    return [{k: bc.short(v["value"]) for k, v in b.items()} for b in json.loads(body)["results"]["bindings"]]


# ---------- Wikidata ----------

def property_schema(entity: dict) -> list[dict]:
    """Усі обмеження P2302 з кваліфікаторами."""
    result = []
    for s in entity.get("claims", {}).get("P2302", []):
        if s["rank"] == "deprecated" or s["mainsnak"]["snaktype"] != "value":
            continue
        rule = {k: [] for k in FIELDS} | {"rule": s["mainsnak"]["datavalue"]["value"]["id"]}
        for prop, snaks in s.get("qualifiers", {}).items():
            for snak in snaks if prop in QUALIFIERS else []:
                if snak["snaktype"] != "value":  # «невідоме значення» у P2311 означає «сьогодні»
                    rule[QUALIFIERS[prop]].append("now" if snak["snaktype"] == "somevalue" else "none")
                    continue
                value = snak["datavalue"]["value"]
                rule[QUALIFIERS[prop]].append(value.get("id") or value.get("time", "").lstrip("+").split("T")[0]
                                              or value.get("amount", "").lstrip("+"))
        result.append(rule)
    return result


def wikidata(rows: list[dict]) -> tuple[list, list, list]:
    ids = {x for r in rows for x in (r["subject"], r["object"]) if is_item(x)}
    facts = mp.wikidata(ids, "entities", bc.slim)
    predicates = {r["predicate"] for r in rows}
    rules = mp.wikidata(predicates | set(HIERARCHY), "constraints", property_schema)

    keep = predicates | set(mp.WD_FACTS)
    keep |= {other for p in predicates for rule in rules[p] for other in rule["properties"]}
    statements = [dict(kg="Wikidata", entity=x, property=p, value=v)
                  for x in sorted(ids) for p, values in sorted(facts[x]["claims"].items()) if p in keep
                  for v in dict.fromkeys(values)]

    starts = {r["value"] for r in statements if r["property"] in ("P31", *HIERARCHY)} | ids
    starts |= {x for p in predicates for rule in rules[p] if rule["rule"] in ("Q21503250", "Q21510865") for x in rule["values"]}

    def edges() -> list:
        """Усі зв'язки вище за стартові сутності, рівень за рівнем: рекурсивний запит QLever не витримує."""
        found, known, frontier = set(), set(), set(starts)
        while frontier:
            part = sorted(frontier)
            known |= frontier
            for i in range(0, len(part), 3000):
                values = " ".join(f"wd:{x}" for x in part[i:i + 3000])
                for r in sparql(f"SELECT ?a ?p ?b WHERE {{ VALUES ?a {{ {values} }} VALUES ?p {{ wdt:P279 wdt:P361 }} ?a ?p ?b }}"):
                    if is_item(r["b"]):
                        found.add((r["a"], r["p"], r["b"]))
            frontier = {b for _, _, b in found} - known
            print(f"  ієрархія Wikidata: зв'язків {len(found)}, далі {len(frontier)}", flush=True)
        return sorted(found)
    hierarchy = [dict(kg="Wikidata", child=a, property=p, parent=b) for a, p, b in bc.cached("ctx_hierarchy.json", edges)]
    schema = [{k: " ".join(v) if isinstance(v, list) else v for k, v in rule.items()} | dict(kg="Wikidata", property=p)
              for p in sorted(predicates) for rule in rules[p]]
    empty = dict.fromkeys(FIELDS, "") | {"kg": "Wikidata"}
    # Тип значення (сутність, дата, число) і клас самої властивості: асиметрична, транзитивна
    about = bc.cached("ctx_property_kinds.json", lambda: sparql(
        f"SELECT ?p ?t ?k WHERE {{ VALUES ?p {{ {' '.join('wd:' + p for p in sorted(predicates))} }} ?p wikibase:propertyType ?t ; wdt:P31 ?k }}", WDQS))
    schema += [empty | dict(property=p, rule="propertyType", values=t) for p, t in sorted({(r["p"], r["t"]) for r in about})]
    schema += [empty | dict(property=p, rule="propertyClass", values=k) for p, k in sorted({(r["p"], r["k"]) for r in about})]
    # P2738 «диз'юнктне об'єднання»: перелічені підкласи не мають спільних екземплярів
    unions = bc.cached("ctx_disjoint.json", lambda: sparql("SELECT ?c ?st ?m WHERE { ?c p:P2738 ?st . ?st pq:P11260 ?m }", WDQS))
    known = {x for r in hierarchy for x in (r["child"], r["parent"])} | starts
    for members in bc.group(unions, "st", "m").values():
        if len(members & known) > 1:
            schema.append(empty | dict(rule="disjointUnion", values=" ".join(sorted(members & known))))
    return statements, hierarchy, schema


def wikidata_counts(rows: list[dict]) -> list[dict]:
    """Типи суб'єктів та об'єктів у всіх твердженнях Wikidata з цією властивістю."""
    with_items = {r["predicate"] for r in rows if is_item(r["object"])}
    wanted = [(p, side) for p in sorted({r["predicate"] for r in rows} - {"P31"})
              for side in ("subject", "object") if side == "subject" or p in with_items]
    path = lambda p, side: mp.RAW / f"ctx_count_{p}_{side}.json"
    # По одному запиту на властивість: QLever дає 30 с обчислень на хвилину
    for p, side in wanted:
        if path(p, side).exists():
            continue
        node = "?s" if side == "subject" else "?o"
        if side == "object":  # тверджень стільки ж, скільки пораховано для суб'єктів
            total = json.loads(path(p, "subject").read_text(encoding="utf-8"))[0][1]
        else:
            total = int(sparql(f"SELECT (COUNT(*) AS ?n) WHERE {{ ?s wdt:{p} ?o }}")[0]["n"])
        found = sparql(f"SELECT ?t (COUNT(*) AS ?n) WHERE {{ ?s wdt:{p} ?o . {node} wdt:P31 ?t }} GROUP BY ?t ORDER BY DESC(?n) LIMIT 3000")
        path(p, side).write_text(json.dumps([["", total], *([r["t"], int(r["n"])] for r in found)]), encoding="utf-8")
        print(f"  {p} {side}: {len(found)} типів", flush=True)
    result = [dict(kg="Wikidata", property=p, side=side, type=t, count=n)
              for p, side in wanted for t, n in json.loads(path(p, side).read_text(encoding="utf-8"))]
    together = Counter()  # P31: як часто клас трапляється разом з іншими типами програм домену
    items = bc.group(bc.rows("wd_items"), "s", "c")
    for types in items.values():
        together.update(types)
    result += [dict(kg="Wikidata", property="P31", side="object", type=t, count=n) for t, n in together.most_common()]
    return [dict(kg="Wikidata", property="P31", side="object", type="", count=len(items))] + result


# ---------- DBpedia ----------

OWL = "PREFIX owl: <http://www.w3.org/2002/07/owl#> "


def dbpedia(rows: list[dict]) -> tuple[list, list, list]:
    known = json.loads((mp.RAW / "pilot_dbpedia.json").read_text(encoding="utf-8"))["facts"]
    about = json.loads((mp.RAW / "db_about.json").read_text(encoding="utf-8"))
    names = sorted({x for r in rows for x in (r["subject"], r["object"])} & (set(known) | set(about)))
    statements = [dict(kg="DBpedia", entity=x, property=p, value=v)
                  for x in names for p, values in [("rdf:type", about.get(x, {}).get("types", [])), *known.get(x, {}).items()]
                  for v in values]
    shorten = lambda x: bc.short(x).replace(mp.XSD, "xsd:")
    ontology = bc.cached("ctx_ontology.json", lambda: {
        "parents": [[shorten(r["a"]), shorten(r["b"])] for r in bc.dbpedia(
            f"{OWL} SELECT DISTINCT ?a ?b WHERE {{ ?a rdfs:subClassOf ?b . ?a a owl:Class . FILTER(isIRI(?b)) }}")],
        "disjoint": [[shorten(r["a"]), shorten(r["b"])] for r in bc.dbpedia(
            f"{OWL} SELECT DISTINCT ?a ?b WHERE {{ ?a owl:disjointWith ?b . FILTER(isIRI(?a) && isIRI(?b)) }}")],
        "properties": [[shorten(r["p"]), shorten(r["k"]).rsplit("#")[-1], shorten(r["v"]).rsplit("#")[-1]] for r in bc.dbpedia(
            f"{OWL} SELECT DISTINCT ?p ?k ?v WHERE {{ VALUES ?p {{ "
            + " ".join(f"<{bc.DBO}{r.removeprefix('dbo:')}>" for r in sorted({r['predicate'] for r in rows}) if r.startswith("dbo:"))
            + " } VALUES ?k { rdfs:domain rdfs:range rdf:type } ?p ?k ?v }")]})
    is_dbo = lambda x: x.startswith("dbo:")
    hierarchy = [dict(kg="DBpedia", child=a, property="rdfs:subClassOf", parent=b) for a, b in ontology["parents"] if is_dbo(a) and is_dbo(b)]
    empty = dict.fromkeys(FIELDS, "") | {"kg": "DBpedia"}
    schema = [empty | dict(property=p, rule=k, values=v) for p, k, v in sorted(ontology["properties"])]
    schema += [empty | dict(rule="disjointWith", property=a, values=b) for a, b in sorted(ontology["disjoint"])]
    return statements, hierarchy, schema


def dbpedia_counts(rows: list[dict]) -> list[dict]:
    """Те саме для DBpedia, а також скільки значень є числами, датами, рядками чи ресурсами.

    Одне твердження там лежить у кількох графах, тому рахуємо різні пари, а не рядки відповіді.
    """
    software = "?s a <http://dbpedia.org/ontology/Software>"
    result = []
    for p in sorted({r["predicate"] for r in rows}):
        uri = f"<{bc.DBO}{p.removeprefix('dbo:')}>" if p.startswith("dbo:") else f"<{bc.DBP}{p.removeprefix('dbp:')}>"
        if p == "rdf:type":
            queries = {"object": f"SELECT DISTINCT ?s ?t WHERE {{ {software} ; a ?t }}"}
        else:
            queries = {"subject": f"SELECT DISTINCT ?s ?o ?t WHERE {{ ?s {uri} ?o . ?s a ?t }}",
                       "object": f"SELECT DISTINCT ?s ?o ?t WHERE {{ ?s {uri} ?o . ?o a ?t }}",
                       "value": f"SELECT DISTINCT ?s ?o (IF(isIRI(?o), 'resource', STR(DATATYPE(?o))) AS ?t) WHERE {{ {software} ; {uri} ?o }}"}
        for side, inner in queries.items():
            def ask() -> list:
                found = [[bc.short(r.get("t") or "text").replace(mp.XSD, "xsd:"), int(r["n"])]
                         for r in bc.dbpedia(f"SELECT ?t (COUNT(*) AS ?n) WHERE {{ {{ {inner} }} }} GROUP BY ?t")]
                if side == "value":
                    return [["", sum(n for _, n in found)], *found]
                pairs = f"SELECT DISTINCT ?s WHERE {{ {software} }}" if p == "rdf:type" else f"SELECT DISTINCT ?s ?o WHERE {{ ?s {uri} ?o }}"
                total = bc.dbpedia(f"SELECT (COUNT(*) AS ?n) WHERE {{ {{ {pairs} }} }}")[0]["n"]
                return [["", int(total)]] + [x for x in found if x[0].startswith("dbo:")]
            result += [dict(kg="DBpedia", property=p, side=side, type=t, count=n)
                       for t, n in bc.cached(f"ctx_count_{re.sub(r'[^A-Za-z]', '_', p)}_{side}.json", ask)]
    return result


def literals() -> list[dict]:
    """Розподіл років і розмірів у програмах домену."""
    result = []
    for prop, name in WD_LITERALS.items():
        years = Counter(bc.year(d) for dates in bc.exact_dates(name).values() for d, _ in dates)
        result += [dict(kg="Wikidata", property=prop, value=y, count=n) for y, n in sorted(years.items())]
    for prop in ("releaseDate", "latestReleaseDate"):
        # Рік беремо самі: YEAR() на боці DBpedia падає на зіпсованих датах
        days = bc.cached(f"ctx_days_{prop}.json", lambda: [[r["d"], int(r["n"])] for r in bc.dbpedia(
            f"SELECT ?d (COUNT(*) AS ?n) WHERE {{ {{ SELECT DISTINCT ?s ?d WHERE {{ "
            f"?s a <http://dbpedia.org/ontology/Software> ; <{bc.DBO}{prop}> ?d }} }} }} GROUP BY ?d")])
        years = Counter()
        for day, n in days:
            years[bc.year(day)] += n
        result += [dict(kg="DBpedia", property=f"dbo:{prop}", value=y, count=n) for y, n in sorted(years.items())]
    sizes = Counter(float(r["o"]) for r in bc.rows("db_fileSize"))
    return result + [dict(kg="DBpedia", property="dbo:fileSize", value=v, count=n) for v, n in sorted(sizes.items())]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    rows = table(DATASET)
    wd = [r for r in rows if r["kg"] == "Wikidata"]
    db = [r for r in rows if r["kg"] == "DBpedia"]
    CONTEXT.mkdir(exist_ok=True)

    def save(name: str, data: list[dict]) -> None:
        write(CONTEXT / f"{name}.csv", data)
        print(f"{name}.csv: {len(data)}")
    for name, x, y in zip(("facts", "hierarchy", "schema"), wikidata(wd), dbpedia(db)):
        save(name, x + y)
    save("literal_counts", literals())
    with ThreadPoolExecutor() as pool:  # два різні сервери, кожен отримує запити по черзі
        a, b = pool.submit(wikidata_counts, wd), pool.submit(dbpedia_counts, db)
        save("type_counts", a.result() + b.result())
    return 0


if __name__ == "__main__":
    sys.exit(main())
