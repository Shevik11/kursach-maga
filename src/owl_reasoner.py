"""Крок 8, метод 2: OWL-міркувач HermiT.

Кожен трипл описуємо класом: екземпляр типів суб'єкта, пов'язаний властивістю з екземпляром типів об'єкта.
Якщо аксіоми схеми не дозволяють такому класу мати жодного екземпляра, трипл суперечить схемі.
Так одна перевірка охоплює всі трипли, а помилка в одному не псує решти.

Два варіанти:
  official  domain, range і диз'юнктність з онтології DBpedia; обмеження типів і P2738 з Wikidata.
  own       без тих груп P2738, що суперечать ієрархії Wikidata; додатково диз'юнктність верхніх класів
            і range властивостей DBpedia, де його не оголошено.
Кіл, дат і чисел цей метод не бачить: коло підкласів для OWL означає лише рівність класів.
"""

import re
import subprocess
import tempfile
from importlib.util import find_spec
from pathlib import Path

from jdk4py import JAVA
from rdflib import OWL, RDF, RDFS, BNode, Graph, URIRef
from rdflib.collection import Collection

import context as cx
from shacl_rules import EX, types_of

# HermiT постачається разом з owlready2. Онтологію пишемо самі: тисячі класів Wikidata
# з множинним успадкуванням owlready2 будує надто довго.
HERMIT = Path(find_spec("owlready2").origin).parent / "hermit" / "HermiT.jar"
ABOUT_CLASS = {"P31", "P279", "rdf:type"}
SUBJECT, VALUE = "Q21503250", "Q21510865"
# Верхні класи без спільних екземплярів: програма, мова, API ⊥ людина, організація, річ, твір, жива істота
OWN_DISJOINT = {
    "Wikidata": [[x, y] for x in ("Q7397", "Q629206", "Q165194") for y in ("Q5", "Q43229", "Q223557", "Q838948", "Q16521")]
                + [["Q5", "Q43229"], ["Q7397", "Q177634"], ["Q7397", "Q895526"]]  # спільнота й орган організації (правило 11)
                + [["Q7397", "Q8513"], ["Q9143", "Q188267"]],  # СКБД не база даних (правило 9), мова не парадигма
    "DBpedia": [[x, y] for x in ("dbo:Software", "dbo:Language") for y in ("dbo:Agent", "dbo:Person", "dbo:Place", "dbo:Device")]
               + [["own:License", x] for x in ("dbo:Software", "dbo:Agent", "dbo:Person", "dbo:Place")]
               + [["dbo:Place", "dbo:Person"]],
}
OWN_RANGE = {"dbo:operatingSystem": ["dbo:Software"], "dbo:programmingLanguage": ["dbo:Language", "dbo:Software"],
             "dbo:developer": ["dbo:Agent", "dbo:Person"], "dbo:author": ["dbo:Agent", "dbo:Person"], "dbo:license": ["own:License"],
             # сирі властивості з інфобоксів: значенням має бути сутність, а не число
             "dbp:developer": [], "dbp:license": [], "dbp:operatingSystem": [], "dbp:programmingLanguage": []}


def axioms(kg: str, own: bool) -> tuple[dict, dict, list]:
    """Дозволені типи суб'єкта й об'єкта для кожної властивості та групи диз'юнктних класів."""
    domain, range_, disjoint = {}, {}, []
    for r in cx.schema:
        if r["kg"] != kg:
            continue
        p, rule, values = r["property"], r["rule"], [v for v in r["values"].split() if cx.is_item(v) or v.startswith("dbo:")]
        if rule in (SUBJECT, "domain") and values:
            domain[p] = values
        elif rule in (VALUE, "range") and values:
            range_[p] = values
        elif rule == "propertyType" and values == [] and r["values"] == "WikibaseItem" or rule == "type" and r["values"] == "ObjectProperty":
            range_.setdefault(p, [])  # значенням має бути сутність, хоч тип і не обмежено
        elif rule == "disjointUnion":
            disjoint.append(values)
        elif rule == "disjointWith":
            disjoint.append([p, *values])
    if own:
        # Частина оголошень P2738 суперечить самій ієрархії Wikidata: їхні класи мають спільні підкласи.
        # Такі групи роблять порожніми сотні справних класів, тому у власному варіанті їх пропускаємо.
        above = [cx.closure([c], cx.parents) for c in list(cx.parents)]
        disjoint = [g for g in disjoint if not any(len(up.intersection(g)) > 1 for up in above)] + OWN_DISJOINT[kg]
        if kg == "DBpedia":
            range_ |= OWN_RANGE
    return domain, range_, disjoint


def superclasses(r: dict) -> list[str]:
    """Інші надкласи суб'єкта, без самого твердження, яке перевіряємо."""
    return [c for c in cx.facts[r["subject"]]["P279"] if c != r["object"]]


def ontology(rows: list[dict], kg: str, own: bool) -> Graph:
    domain, range_, disjoint = axioms(kg, own)
    g = Graph()
    entity, literal = EX.Entity, EX.LiteralValue  # об'єктна властивість не може вказувати на літерал
    cls = lambda c: EX["C_" + re.sub(r"\W", "_", c)]
    listed = lambda items: Collection(g, BNode(), items).uri

    def declare(c: URIRef, *above: URIRef) -> URIRef:
        g.add((c, RDF.type, OWL.Class))
        for up in above:
            g.add((c, RDFS.subClassOf, up))
        return c

    def separate(members: list[URIRef]) -> None:
        node = BNode()
        g.add((node, RDF.type, OWL.AllDisjointClasses))
        g.add((node, OWL.members, listed(members)))

    def union(names: list[str]) -> URIRef | BNode:
        if len(names) < 2:
            return cls(names[0]) if names else entity
        node = declare(BNode())
        g.add((node, OWL.unionOf, listed([cls(c) for c in names])))
        return node

    declare(entity), declare(literal), separate([entity, literal])
    cases = []
    for r in rows:
        subject = superclasses(r) if r["predicate"] == "P279" else types_of(r, "subject")
        object_ = [r["object"]] if r["predicate"] in ABOUT_CLASS else types_of(r, "object")
        cases.append((r["id"], r["predicate"], subject, None if cx.is_literal(r) else object_))
    predicates = {p for _, p, _, _ in cases} - ABOUT_CLASS
    needed = {c for _, _, a, b in cases for c in a + (b or [])}
    needed |= {c for limits in (domain, range_) for p in predicates for c in limits.get(p, ())}
    used = cx.closure(needed, cx.parents)
    for c in sorted(used):
        declare(cls(c), entity, *(cls(up) for up in sorted(cx.parents.get(c, ()))))
    for group in disjoint:  # група впливає на висновок, лише коли серед наших класів є хоча б два її члени
        if len(members := [cls(c) for c in group if c in used]) > 1:
            separate(members)
    for p in sorted(predicates):
        node = EX["p_" + re.sub(r"\W", "_", p)]
        g.add((node, RDF.type, OWL.ObjectProperty))
        if domain.get(p):
            g.add((node, RDFS.domain, union(domain[p])))
        if p in range_:
            g.add((node, RDFS.range, union(range_[p])))
    for i, p, subject, object_ in cases:
        s = declare(EX[f"S_{i}"], entity, *map(cls, subject))
        o = declare(EX[f"O_{i}"], *([literal] if object_ is None else [entity, *map(cls, object_)]))
        both = declare(EX[f"T_{i}"], s)
        if p in ABOUT_CLASS:
            g.add((both, RDFS.subClassOf, o))
        else:
            some = BNode()
            g.add((some, RDF.type, OWL.Restriction))
            g.add((some, OWL.onProperty, EX["p_" + re.sub(r"\W", "_", p)]))
            g.add((some, OWL.someValuesFrom, o))
            g.add((both, RDFS.subClassOf, some))
    return g


def unsatisfiable(rows: list[dict], kg: str, own: bool) -> dict[str, str]:
    """Трипли, для яких описаний клас порожній, і клас аномалії."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "cases.owl"
        ontology(rows, kg, own).serialize(path, format="xml")
        done = subprocess.run([str(JAVA), "-cp", str(HERMIT), "org.semanticweb.HermiT.cli.CommandLine", "-U", path.as_uri()],
                              capture_output=True, text=True, encoding="utf-8", timeout=600)
    if done.returncode or "owl:Nothing" not in done.stdout:
        raise RuntimeError(f"HermiT не відповів: {done.stdout[-500:]} {done.stderr[-1500:]}")
    empty = set(re.findall(r"\b([SOT]_K\d+)\b", done.stdout))
    result = {}
    for r in rows:
        i = r["id"]
        # Якщо порожні вже самі типи сутності, помилка в ієрархії класів, а не в цьому триплі
        if f"T_{i}" in empty and not {f"S_{i}", f"O_{i}"} & empty:
            result[i] = "типи" if r["predicate"] in ABOUT_CLASS or cx.is_literal(r) else "domain/range"
    return result


def run(rows: list[dict]) -> dict[str, dict]:
    # Дати, розміри й версії належать до властивостей даних, їх не перевіряємо
    data_properties = {r["property"] for r in cx.schema if (r["rule"], r["values"]) in {("type", "DatatypeProperty"), ("propertyType", "Time"), ("propertyType", "Quantity")}}
    checked = [r for r in rows if r["predicate"] not in data_properties]
    answers = {}
    for own in (False, True):
        found = {}
        for kg in ("Wikidata", "DBpedia"):
            found |= unsatisfiable([r for r in checked if r["kg"] == kg], kg, own)
        answers["owl_own" if own else "owl_official"] = {i: (label, 1.0, "типи й властивість несумісні за аксіомами схеми") for i, label in found.items()}
    return answers
