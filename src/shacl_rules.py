"""Крок 8, метод 1: правила SHACL зі вставками SPARQL.

Два варіанти:
  official  лише схема графів: обмеження властивостей Wikidata, domain, range і диз'юнктність DBpedia.
            Форми створюємо автоматично й зберігаємо в rules/official.ttl.
  own       офіційні правила, пом'якшені для сутностей без типів, і власні з rules/own.ttl.
"""

import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from urllib.parse import quote

from pyshacl import validate
from rdflib import RDF, Graph, Literal, Namespace, URIRef

import context as cx

EX, F, SH = (Namespace(x) for x in ("http://ex.org/", "http://ex.org/fact/", "http://www.w3.org/ns/shacl#"))
OFFICIAL = cx.RULES / "official.ttl"
PREFIXES = """@prefix ex: <http://ex.org/> .
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix wd: <http://www.wikidata.org/entity/> .
@prefix dbo: <http://dbpedia.org/ontology/> .
"""
SPARQL = "PREFIX ex: <http://ex.org/> PREFIX f: <http://ex.org/fact/> "
RELATION = {"Q21503252": "Class", "Q21514624": "Sub", "Q30208840": "Any"}  # екземпляр, підклас, одне з двох


# ---------- дані ----------

def node(kg: str, name: str) -> URIRef:
    if name.startswith("dbo:"):
        return URIRef("http://dbpedia.org/ontology/" + quote(name[4:], safe="()_,"))
    return URIRef(("http://www.wikidata.org/entity/" if kg == "Wikidata" else "http://dbpedia.org/resource/") + quote(name, safe="()_,"))


def year(value: str) -> int | None:
    found = re.match(r"-?\d+", value)
    return int(found[0]) if found else None


def types_of(r: dict, side: str) -> list[str]:
    """Прямі типи. Для тверджень про тип сам приписаний тип не враховуємо."""
    entity = r[side]
    if r["kg"] == "Wikidata":
        found = cx.facts[entity]["P31"] if cx.is_item(entity) else []
    else:
        found = [t for t in r[f"{side}_types"].split("; ") if t.startswith("dbo:")]
    if side == "subject" and r["predicate"] in ("P31", "rdf:type"):
        found = [t for t in found if t != r["object"]]
    return found


def data_graph(rows: list[dict]) -> Graph:
    g = Graph()
    used = set()
    for r in rows:
        case, kg = EX[r["id"]], r["kg"]
        g.add((case, RDF.type, EX.Case))
        g.add((case, RDF.type, EX["Case_" + r["predicate"].replace(":", "_").replace("/", "_")]))
        g.add((case, EX.property, Literal(r["predicate"])))
        g.add((case, EX.subject, node(kg, r["subject"])))
        for side, key in (("subject", "s"), ("object", "o")):
            entity = r[side]
            if side == "object" and cx.is_literal(r):
                continue
            used.add((kg, entity))
            direct = types_of(r, side)
            above = cx.facts[entity].get("P279", []) if kg == "Wikidata" else []
            if side == "subject" and r["predicate"] == "P279":
                above = [x for x in above if x != r["object"]]
            closed, sub = cx.closure(direct, cx.parents), cx.closure([entity, *above], cx.parents)
            if kg == "DBpedia" and entity.startswith("dbo:"):  # об'єкт rdf:type сам є класом
                sub = cx.closure([entity], cx.parents)
            for name, values in (("Type", direct), ("Class", closed), ("Sub", sub), ("Any", closed | sub)):
                for v in values:
                    g.add((case, EX[key + name], node(kg, v)))
        g.add((case, EX.objectDesc, Literal(r["object_desc"])))
        if cx.is_literal(r):
            g.add((case, EX.object, Literal(r["object"])))
            if r["predicate"] in DATES:
                if (y := year(r["object"])) is not None:
                    g.add((case, EX.year, Literal(y)))
            else:
                try:
                    g.add((case, EX.number, Literal(float(r["object"].split()[0]))))
                except ValueError:
                    pass  # версія на зразок 1.7.1
        else:
            g.add((case, EX.object, node(kg, r["object"])))
    for kg, entity in used:
        n, own = node(kg, entity), cx.facts[entity]
        for prop, values in own.items():
            for v in values if prop != "rdf:type" else []:
                item = cx.is_item(v) if kg == "Wikidata" else prop not in DATES and not v[:1].isdigit()
                g.add((n, F[prop.removeprefix("dbo:")], node(kg, v) if item else Literal(v)))
        if own.get("P571"):
            g.add((n, F.inceptions, Literal(len(set(own["P571"])))))
        numbers = lambda *props: [y for p in props for v in own.get(p, []) if (y := year(v)) is not None]
        for name, found, pick in (("startYear", numbers("P569", "P571", "dbo:birthDate", "dbo:foundingDate"), min),
                                  ("endYear", numbers("P570", "P576", "dbo:deathDate"), max),
                                  ("deathYear", numbers("P570", "dbo:deathDate"), max)):
            if found:
                g.add((n, F[name], Literal(pick(found))))
    for r in cx.table(cx.CONTEXT / "hierarchy.csv"):  # для пошуку кіл
        if r["kg"] == "Wikidata":
            g.add((node("Wikidata", r["child"]), F[r["property"]], node("Wikidata", r["parent"])))
    return g


DATES = {"P571", "P576", "P577", "dbo:releaseDate", "dbo:latestReleaseDate", "dbo:foundingDate", "dbo:birthDate", "dbo:deathDate"}


# ---------- офіційні правила ----------

def official_shapes(properties: set[str]) -> str:
    """Кожне обмеження схеми стає однією формою. Обмеження про пропущені твердження не беремо: це не аномалії."""
    by_kind = defaultdict(set)
    for r in cx.schema:
        if r["rule"] in ("propertyType", "propertyClass", "type", "domain", "range"):
            by_kind[r["property"]].add((r["rule"], r["values"]))
    turtle, n = [PREFIXES, "# Файл створює src/shacl_rules.py зі схеми графів, вручну не змінювати."], 0

    def shape(prop: str, label: str, message: str, body: str) -> None:
        nonlocal n
        n += 1
        target = "Case_" + prop.replace(":", "_").replace("/", "_")
        turtle.append(f'ex:Official{n} a sh:NodeShape ; sh:targetClass ex:{target} ; ex:label "{label}" ;\n'
                      f'    sh:message "{prop}: {message}" ;\n    {body} .')

    def names(values: str) -> str:
        return " ".join(f"wd:{v}" if cx.is_item(v) else v for v in values.split() if cx.is_item(v) or v.startswith("dbo:"))

    def has(path: str, values: str) -> str:
        return f"[ sh:path ex:{path} ; sh:qualifiedValueShape [ sh:in ( {names(values)} ) ] ; sh:qualifiedMinCount 1 ]"

    def select(where: str) -> str:
        return f'sh:sparql [ sh:select """{SPARQL}SELECT $this WHERE {{ {where} }}""" ]'

    for r in cx.schema:
        p, rule, values = r["property"], r["rule"], r["values"]
        if p not in properties and rule != "disjointWith":
            continue
        excluded = f" [ sh:path ex:subject ; sh:in ( {names(r['exceptions'])} ) ]" if r["exceptions"] else ""
        relation = RELATION.get(r["relation"], "Class")
        if rule == "Q21503250":
            shape(p, "domain/range", "тип суб'єкта не дозволено", f"sh:or ( {has('s' + relation, values)}{excluded} )")
        elif rule == "Q21510865":
            shape(p, "domain/range", "тип значення не дозволено", f"sh:or ( {has('o' + relation, values)}{excluded} )")
        elif rule == "Q52558054" and values:
            shape(p, "domain/range", "це значення заборонено", f"sh:not [ sh:path ex:object ; sh:in ( {names(values)} ) ]")
        elif rule == "Q21502838" and r["properties"] == "P31" and values:
            shape(p, "domain/range", "властивість несумісна з типом суб'єкта", f"sh:not {has('sType', values)}")
        elif rule in ("Q19474404", "Q52060874"):
            shape(p, "суперечності", "має бути одне значення",
                  select(f"$this ex:subject ?s ; ex:object ?o . ?s f:{p} ?other . FILTER(STR(?other) != STR(?o))"))
        elif rule == "Q21510854":
            q = r["properties"]
            shape(p, "суперечності", f"різниця з {q} поза межами", select(
                f"$this ex:subject ?s ; ex:year ?y . ?s f:{q} ?d . BIND(<http://www.w3.org/2001/XMLSchema#integer>(SUBSTR(?d, 1, 4)) AS ?z) "
                f"FILTER(?y - ?z < {r['min']} || ?y - ?z > {r['max']})"))
        elif rule == "Q21510860" and p in DATES:
            limits = [f"?y {sign} {year_of(v)}" for sign, v in (("<", r["min"]), (">", r["max"])) if v not in ("", "none", "now")]
            shape(p, "неправдоподібні", "дата поза дозволеними межами", select(f"$this ex:year ?y . FILTER({' || '.join(limits)})"))
        elif rule == "Q25796498":
            shape(p, "неправдоподібні", "суб'єкт і значення не існували одночасно", select(
                "$this ex:subject ?s ; ex:object ?o . { ?o f:endYear ?e . ?s f:startYear ?b } UNION { ?s f:endYear ?e . ?o f:startYear ?b } FILTER(?e < ?b)"))
        elif rule == "propertyType" and values == "WikibaseItem":
            shape(p, "типи", "значенням має бути сутність, а не літерал", select("$this ex:object ?o . FILTER(isLiteral(?o))"))
        elif rule == "propertyClass" and values == "Q18647519" and p in ("P279", "P361"):
            shape(p, "ієрархії", "асиметрична й транзитивна властивість утворює коло", select(
                f"$this ex:subject ?s ; ex:object ?o . ?o f:{p}* ?s ."))
        elif rule == "type" and values == "ObjectProperty":
            shape(p, "типи", "значенням має бути сутність, а не літерал", select("$this ex:object ?o . FILTER(isLiteral(?o))"))
        elif rule == "domain":
            shape(p, "domain/range", f"суб'єкт має бути {values}", f"sh:or ( {has('sClass', values)} )")
        elif rule == "range" and values.startswith("dbo:"):
            shape(p, "domain/range", f"об'єкт має бути {values}", f"sh:or ( {has('oClass', values)} )")
    # Стандарт SHACL забороняє VALUES у вставках, тому пари перелічено у FILTER
    pairs = " || ".join(f"(?a = <{node('DBpedia', x)}> && ?b = <{node('DBpedia', y)}>)" for r in cx.schema if r["rule"] == "disjointWith"
                        for x, y in ((r["property"], r["values"]), (r["values"], r["property"])))
    shape("rdf:type", "типи", "тип диз'юнктний з іншим типом суб'єкта", select(
        f"$this ex:oSub ?a ; ex:sClass ?b . FILTER({pairs})"))
    return "\n\n".join(turtle) + "\n"


def year_of(value: str) -> int:
    return (-1 if value.startswith("-") else 1) * int(value.lstrip("-").split("-")[0])


# ---------- перевірка ----------

def check(rows: list[dict], shapes: Graph, data: Graph) -> dict[str, list[tuple[str, str]]]:
    _, report, _ = validate(data, shacl_graph=shapes, advanced=True, inplace=True)
    if not isinstance(report, Graph):  # pyshacl повертає помилку в правилах як значення
        raise report
    labels = {s: str(o) for s, o in shapes.subject_objects(EX.label)}
    found = defaultdict(list)
    for result in report.subjects(RDF.type, SH.ValidationResult):
        case = str(report.value(result, SH.focusNode)).rsplit("/")[-1]
        found[case].append((labels[report.value(result, SH.sourceShape)], str(report.value(result, SH.resultMessage))))
    return found


def answer(found: dict[str, list[tuple[str, str]]]) -> dict[str, tuple[str, float, str]]:
    """Одна мітка на трипл: перша за порядком дерева рішень."""
    best = {}
    for case, results in found.items():
        label, message = min(results, key=lambda x: (cx.ORDER.index(x[0]), x[1]))
        best[case] = (label, 1.0, message)
    return best


REPLACED = ("P571: має бути одне значення", "dbo:developer: об'єкт має бути", "dbo:author: об'єкт має бути")


def official_and_own(rows: list[dict]) -> tuple[dict, dict]:
    data = data_graph(rows)
    return tuple(check(rows, Graph().parse(cx.RULES / name), data) for name in ("official.ttl", "own.ttl"))


def run(rows: list[dict]) -> dict[str, dict]:
    OFFICIAL.write_text(official_shapes({r["predicate"] for part in ("tune", "test") for r in cx.load(part)}), encoding="utf-8")
    official, own = {}, {}
    # Трипли незалежні один від одного, тому перевіряємо їх порціями в кількох процесах
    with ProcessPoolExecutor(6) as pool:
        for a, b in pool.map(official_and_own, [rows[i::6] for i in range(6)]):
            official |= a
            own |= b
    # Пропущений тип не аномалія, тому без типів перевірку domain/range не застосовуємо.
    # Для REPLACED схема суворіша за таксономію (правила 10 і 11), ці випадки перевіряють власні правила.
    typed = {r["id"]: (bool(types_of(r, "subject")), cx.is_literal(r) or bool(types_of(r, "object"))) for r in rows}
    both = defaultdict(list)
    for case, results in official.items():
        for label, message in results:
            side = 1 if "тип значення" in message or "об'єкт має" in message else 0
            if not message.startswith(REPLACED) and (label != "domain/range" or typed[case][side]):
                both[case].append((label, message))
    for case, results in own.items():
        both[case] += results
    return {"shacl_official": answer(official), "shacl_own": answer(both)}
