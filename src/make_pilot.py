"""Крок 5а: 100 триплів для пілоту і дві форми розмітки.

Запуск: uv run src/make_pilot.py
Результат: data/labeled/pilot/form_1.html і form_2.html (ті самі трипли, різний порядок).
Припущений клас, правило й походження у форму не потрапляють.
uv run src/make_pilot.py second – чиста form_2_human.html на 50 із цих триплів для другої людини.
Наявні форми скрипт не перезаписує.
"""

import csv
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import build_candidates as bc
from collect_raw import RAW
from decision_tree import EXAMPLES, TREE
from kappa import TRAINING

ROOT = Path(__file__).resolve().parent.parent
PILOT = ROOT / "data" / "labeled" / "pilot"
TEMPLATE = Path(__file__).with_name("pilot_form.html")
CLASSES = [bc.RANGE, bc.TYPES, bc.CONTRA, bc.CYCLE, bc.ODD]
NATURAL, SYNTHETIC = 8, 5       # на кожен із п'яти класів
RANDOM, DEPRECATED = 25, 10
XSD = "http://www.w3.org/2001/XMLSchema#"
HIERARCHY = {"P31", "P279", "P361"}
# Властивості, які показуємо про кожну сутність незалежно від того, як відібрано трипл.
WD_FACTS = ["P31", "P279", "P361", "P571", "P577", "P576", "P569", "P570", "P178", "P170", "P112", "P277",
            "P306", "P400", "P144", "P155", "P156", "P275", "P106", "P17"]
DB_FACTS = ["developer", "author", "programmingLanguage", "operatingSystem", "computingPlatform", "license",
            "genre", "releaseDate", "latestReleaseDate", "latestReleaseVersion", "fileSize", "foundingDate",
            "birthDate", "deathDate", "industry", "country"]
DB_NAMES = {"developer": "розробник", "programmingLanguage": "мова програмування", "operatingSystem": "операційна система",
            "license": "ліцензія", "genre": "жанр або різновид", "releaseDate": "дата випуску",
            "latestReleaseDate": "дата останнього випуску", "fileSize": "розмір файлу, у байтах", "type": "є екземпляром",
            "author": "автор", "title": "назва", "computingPlatform": "обчислювальна платформа",
            "foundingDate": "дата заснування", "influencedBy": "зазнав впливу від",
            "latestReleaseVersion": "остання версія", "latestPreviewVersion": "остання попередня версія",
            "Software/fileSize": "розмір файлу, у мегабайтах"}
rng = random.Random(5)


# ---------- відбір ----------

def pick(pool: list[dict], n: int, used: set) -> list[dict]:
    """n триплів по колу з різних правил; кожен суб'єкт у пілоті лише раз."""
    by_rule = defaultdict(list)
    for c in pool:
        by_rule[c["rule"], c["kg"]].append(c)
    queues = list(by_rule.values())
    for q in queues:
        rng.shuffle(q)
    rng.shuffle(queues)
    result = []
    while len(result) < n and any(queues):
        for q in queues:
            while q and q[-1]["subject"] in used:
                q.pop()
            if q and len(result) < n:
                result.append(q.pop())
                used.add(result[-1]["subject"])
    return result


def select() -> list[dict]:
    with bc.OUT.open(encoding="utf-8-sig", newline="") as f:
        candidates = list(csv.DictReader(f))
    with EXAMPLES.open(encoding="utf-8-sig", newline="") as f:
        shown = {r["subject"] for r in csv.DictReader(f)}  # анотатори вже бачили ці сутності з відповідями
    pool = [c for c in candidates if not {c["subject"], c["object"]} & shown]
    used, chosen = set(), []
    for name in CLASSES:
        same = [c for c in pool if c["suspected"] == name]
        natural = pick([c for c in same if c["origin"] == "природний"], NATURAL, used)
        chosen += natural + pick([c for c in same if c["origin"] == "синтетичний"],
                                 NATURAL + SYNTHETIC - len(natural), used)
    chosen += pick([c for c in pool if c["rule"] == "wd_застаріле_твердження"], DEPRECATED, used)
    chosen += pick([c for c in pool if c["origin"] == "випадковий"], RANDOM, used)
    return chosen


# ---------- факти для форми ----------

def wikidata(ids: set[str], name: str, make) -> dict:
    """Відповіді API лежать окремо від кроку 4, щоб не міняти дату отримання кандидатів."""
    path = RAW / f"pilot_{name}.json"
    known = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    missing = sorted(ids - set(known))
    size, props = (50, "labels") if name == "labels" else (25, "labels|descriptions|claims")
    for i in range(0, len(missing), size):
        part = missing[i:i + size]
        answer = json.loads(bc.load(bc.API, dict(action="wbgetentities", format="json", ids="|".join(part),
                                                 props=props, languages="en|uk|mul")))
        known |= {x: make(answer["entities"].get(x, {})) for x in part}
        path.write_text(json.dumps(known, ensure_ascii=False), encoding="utf-8")
        time.sleep(0.5)
    return known


def property_rules(e: dict) -> dict:
    """Українська назва й опис властивості та класи, які дозволяють її обмеження."""
    text = lambda d: next((d[x]["value"] for x in ("uk", "en", "mul") if x in d), "")
    allowed = {"Q21503250": [], "Q21510865": []}  # обмеження типу суб'єкта і типу значення
    for s in e.get("claims", {}).get("P2302", []):
        kind = s["mainsnak"].get("datavalue", {}).get("value", {}).get("id")
        if kind in allowed and s["rank"] != "deprecated":
            allowed[kind] += [q["datavalue"]["value"]["id"] for q in s.get("qualifiers", {}).get("P2308", [])
                              if q["snaktype"] == "value"]
    return dict(uk=text(e.get("labels", {})), desc=text(e.get("descriptions", {})),
                subject=allowed["Q21503250"], object=allowed["Q21510865"])


def dbpedia_facts(names: list[str], props: list[str]) -> dict:
    """Твердження DBpedia і правила властивостей dbo:."""
    path = RAW / "pilot_dbpedia.json"
    known = json.loads(path.read_text(encoding="utf-8")) if path.exists() else dict(facts={}, props={})
    missing = [n for n in names if n not in known["facts"]]
    wanted = " ".join(f"<{bc.DBO}{p}>" for p in DB_FACTS)
    for i in range(0, len(missing), 10):
        part = missing[i:i + 10]
        found = {n: defaultdict(list) for n in part}
        for r in bc.dbpedia(f"SELECT DISTINCT ?s ?p ?o WHERE {{ VALUES ?s {{ {bc.uris(part)} }} VALUES ?p {{ {wanted} }} ?s ?p ?o }}"):
            found[bc.short(r["s"])][bc.short(r["p"])].append(bc.short(r["o"]))
        known["facts"] |= {n: {p: sorted(v) for p, v in f.items()} for n, f in found.items()}
        path.write_text(json.dumps(known, ensure_ascii=False), encoding="utf-8")
    for p in [p for p in props if p not in known["props"]]:
        rule = dict(desc="", subject=[], object=[])
        if p.startswith("dbo:"):
            uri = bc.DBO + p.removeprefix("dbo:")
            for r in bc.dbpedia(f"SELECT ?k ?v WHERE {{ <{uri}> ?k ?v . FILTER(?k IN (rdfs:domain, rdfs:range) || "
                                "(?k = rdfs:comment && LANG(?v) = 'en')) }"):
                kind = r["k"].rsplit("#")[-1]
                if kind == "comment":
                    rule["desc"] = r["v"]
                else:
                    rule["subject" if kind == "domain" else "object"].append(bc.short(r["v"]).replace(XSD, "xsd:"))
        known["props"][p] = rule
        path.write_text(json.dumps(known, ensure_ascii=False), encoding="utf-8")
    return known


def loop_finder():
    """Шлях від об'єкта назад до суб'єкта за завантаженими зв'язками P279 і P361, до трьох кроків."""
    up = defaultdict(set)
    for prop in ("P279", "P361"):
        for table in (f"wd_{prop}", f"wd_{prop}_mutual"):
            for r in bc.rows(table):
                up[r["s"]].add((prop, r["o"]))
                if table.endswith("mutual"):
                    up[r["o"]].add((prop, r["s"]))

    def find(start: str, goal: str) -> list[tuple]:
        frontier = [(start, [])]
        for _ in range(3):
            step = []
            for node, path in frontier:
                for prop, parent in sorted(up[node]):
                    new = path + [(node, prop, parent)]
                    if parent == goal:
                        return new
                    step.append((parent, new))
            frontier = step
        return []
    return find


def year(date: str) -> str:
    """Для дат життя людей досить року."""
    sign, digits = re.match(r"(-?)0*(\d+)", date).groups()  # Wikidata пише -0100, DBpedia -100
    return digits + (" до н. е." if sign else "")


def clip(values: list[str], n: int = 8) -> str:
    values = list(dict.fromkeys(values))
    return "; ".join(values[:n]) + (f"; … ще {len(values) - n}" if len(values) > n else "")


def cards(chosen: list[dict]) -> list[dict]:
    wd = [c for c in chosen if c["kg"] == "Wikidata"]
    db = [c for c in chosen if c["kg"] == "DBpedia"]
    is_item = re.compile(r"Q\d+").fullmatch
    facts = wikidata({x for c in wd for x in (c["subject"], c["object"]) if is_item(x)}, "entities", bc.slim)
    rules = wikidata({c["predicate"] for c in wd} | set(WD_FACTS), "properties", property_rules)
    find = loop_finder()
    loops = {c["id"]: find(c["object"], c["subject"]) for c in wd if c["predicate"] in HIERARCHY}
    mentioned = {v for e in facts.values() for p in WD_FACTS for v in e["claims"].get(p, []) if is_item(v)}
    mentioned |= {x for r in rules.values() for x in r["subject"] + r["object"]}
    mentioned |= {x for path in loops.values() for s, _, o in path for x in (s, o)}
    names = {**wikidata(mentioned - set(facts), "labels", lambda e: dict(label=bc.slim(e)["label"])), **facts}
    label = lambda x: (names[x]["label"] or x) if x in names else x

    resource = lambda x: not x.startswith("dbo:") and not bc.is_literal(x)
    dbp = dbpedia_facts(sorted({x for c in db for x in (c["subject"], c["object"]) if resource(x)}),
                        sorted({c["predicate"] for c in db}))
    plain = lambda x: x.replace("_", " ")

    result = []
    for c in chosen:
        original = c["original"].split(" | ") if c["original"] else []
        replaced = original[:2] == [c["subject"], c["predicate"]] and c["predicate"] not in ("P31", "rdf:type")

        def known(entity: str, own: bool) -> list[list[str]]:
            """Інші твердження про сутність: без самого трипла і без значення, яке замінила синтетика."""
            hidden = {c["object"]} | ({original[2]} if replaced else set()) if own else set()
            if c["kg"] == "Wikidata":
                claims = facts.get(entity, {}).get("claims", {})
                show = lambda p, v: year(v) if p in ("P569", "P570") else label(v)
                return [[rules[p]["uk"], clip([show(p, v) for v in claims[p] if p != c["predicate"] or v not in hidden])]
                        for p in WD_FACTS if set(claims.get(p, [])) - (hidden if p == c["predicate"] else set())]
            claims = dbp["facts"].get(entity, {})
            show = lambda p, v: year(v) if p in ("dbo:birthDate", "dbo:deathDate") else plain(v)
            return [[p, clip([show(p, v) for v in claims[p] if p != c["predicate"] or v not in hidden])]
                    for p in (f"dbo:{x}" for x in DB_FACTS)
                    if set(claims.get(p, [])) - (hidden if p == c["predicate"] else set())]

        if c["kg"] == "Wikidata":
            r = rules[c["predicate"]]
            prop = dict(label=c["predicate_label"], uk=r["uk"], desc=r["desc"],
                        subject=clip([label(x) for x in r["subject"]], 12), object=clip([label(x) for x in r["object"]], 12))
            link = lambda x: f"https://www.wikidata.org/wiki/{x}" if is_item(x) else ""
        else:
            r = dbp["props"][c["predicate"]]
            raw = "Необроблене значення з картки у Вікіпедії, правил немає" if c["predicate"].startswith("dbp:") else ""
            prop = dict(label=c["predicate"], uk=DB_NAMES[c["predicate"].split(":")[1]], desc=r["desc"] or raw, subject=clip(r["subject"]), object=clip(r["object"]))
            link = lambda x: f"https://dbpedia.org/page/{x}" if resource(x) else ""

        loop = None
        if c["id"] in loops:
            loop = " → ".join([label(c["object"])] + [f"({rules[p]['uk']}) {label(o)}" for _, p, o in loops[c["id"]]])
            loop = loop if loops[c["id"]] else ""
        types = [t for t in c["subject_types"].split("; ") if t]
        if c["predicate"] in ("P31", "rdf:type"):
            types = [t for t in types if t != c["object_label"]]
        result.append(dict(
            id=c["id"], kg=c["kg"], loop=loop, property=prop,
            subject=dict(label=c["subject_label"], desc=c["subject_desc"], types="; ".join(types),
                         link=link(c["subject"]), facts=known(c["subject"], True)),
            object=dict(label=c["object_label"], desc=c["object_desc"], types=c["object_types"],
                        link=link(c["object"]), facts=known(c["object"], False))))
    return result


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    chosen = select()
    print("трипли:", len(chosen), dict(Counter(c["kg"] for c in chosen)), dict(Counter(c["origin"] for c in chosen)))
    print("припущення:", dict(Counter(c["suspected"] or "без припущення" for c in chosen)))
    data = cards(chosen)
    PILOT.mkdir(parents=True, exist_ok=True)
    template = TEMPLATE.read_text(encoding="utf-8")
    second = sys.argv[1:] == ["second"]
    if second:
        keep = {c["id"] for name in CLASSES + [""] for c in random.Random(7).sample(
            [c for c in chosen if c["suspected"] == name and c["id"] not in TRAINING], 7 if name else 15)}
        data = [x for x in data if x["id"] in keep]
    for seed, number in ((103, "2_human"),) if second else ((101, 1), (102, 2)):
        target = PILOT / f"form_{number}.html"
        if target.exists():
            print("вже існує, не змінюю:", target.name)
            continue
        order = data[:]
        random.Random(seed).shuffle(order)
        payload = json.dumps(dict(annotator=number, tree=TREE, items=order), ensure_ascii=False).replace("</", "<\\/")
        target.write_text(template.replace("/*DATA*/null", payload), encoding="utf-8", newline="\n")
    print("форми:", PILOT)


if __name__ == "__main__":
    main()
