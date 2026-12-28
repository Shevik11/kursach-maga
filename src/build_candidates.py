"""Крок 4б: кандидати для розмітки з таблиць data/raw/.

Запуск: uv run src/build_candidates.py
Результат: data/candidates.csv. Мітки «suspected» ставить правило відбору, це не
відповідь: анотаторам її не показуємо.
"""

import csv
import gzip
import json
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from collect_raw import AGENT, DBPEDIA, RAW

OUT = RAW.parent / "candidates.csv"
API = "https://www.wikidata.org/w/api.php"
WD, DBR, DBO, DBP = ("http://www.wikidata.org/entity/", "http://dbpedia.org/resource/",
                     "http://dbpedia.org/ontology/", "http://dbpedia.org/property/")
FIELDS = ["id", "kg", "subject", "subject_label", "subject_desc", "subject_types", "predicate",
          "predicate_label", "object", "object_label", "object_desc", "object_types", "context",
          "in_domain", "is_example", "origin", "suspected", "rule", "original", "source", "retrieved_at"]
RANGE, TYPES, CONTRA, CYCLE, ODD = "domain/range", "типи", "суперечності", "ієрархії", "неправдоподібні"
# Формально підкласи ПЗ, але не ІТ-домен: службові модулі й мовні розділи Вікімедіа, настільні ігри,
# моди та версії Minecraft, вебінари. Відеоігри вилучаємо окремо, за таблицею wd_games.
NOT_DOMAIN = {"Q15184295", "Q116152754", "Q18711811", "Q21623879", "Q10876391", "Q22001389", "Q71631512",
              "Q4686479", "Q60474521", "Q22815098", "Q865493", "Q142327211", "Q142327213", "Q7935096", "Q442781",
              "Q15633582", "Q123407493", "Q15156455", "Q20671729", "Q22001390", "Q138754677"}
PER_OBJECT = 3      # не більше трьох кандидатів правила з тим самим об'єктом
rng = random.Random(42)


# ---------- читання ----------

def rows(name: str) -> list[dict]:
    with (RAW / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        data = [{k: short(v) for k, v in r.items()} for r in csv.DictReader(f)]
    return sorted(data, key=lambda r: tuple(r.values()))  # порядок відповіді сервера не сталий


def short(value: str) -> str:
    for prefix, new in ((WD, ""), (DBR, ""), (DBO, "dbo:"), (DBP, "dbp:"),
                        ("http://www.wikidata.org/prop/direct/", ""), ("http://wikiba.se/ontology#", "")):
        if value.startswith(prefix):
            return new + value[len(prefix):]
    return value


def group(data: list[dict], key: str, value: str) -> dict[str, set]:
    result = defaultdict(set)
    for r in data:
        result[r[key]].add(r[value])
    return result


# ---------- відбір ----------

candidates: list[dict] = []
seen: set[tuple] = set()


def add(kg, s, p, o, suspected, rule, origin="природний", context="", original="", in_domain="так") -> bool:
    if (kg, s, p, o) in seen:
        return False
    seen.add((kg, s, p, o))
    candidates.append(dict(kg=kg, subject=s, predicate=p, object=o, context=context, origin=origin,
                           in_domain=in_domain, suspected=suspected, rule=rule, original=original))
    return True


def take(kg: str, items: list[tuple], suspected: str, rule: str, limit: int, **kw) -> None:
    """Випадкові limit трійок (s, p, o[, context]) без переваги одного об'єкта."""
    items = sorted(set(items))
    rng.shuffle(items)
    per_object, taken = Counter(), 0
    for s, p, o, *context in items:
        if taken == limit:
            break
        if kw.get("diverse", True) and per_object[o] >= PER_OBJECT:
            continue
        if add(kg, s, p, o, suspected, rule, context=context[0] if context else "",
               in_domain=kw.get("in_domain", "так")):
            per_object[o] += 1
            taken += 1
    print(f"  {rule:32} знайдено {len(items):5}, взято {taken}")


def closure(roots: set[str], parents: dict[str, set]) -> set[str]:
    """Усі підкласи roots."""
    children = defaultdict(set)
    for child, ups in parents.items():
        for up in ups:
            children[up].add(child)
    found, stack = set(roots), list(roots)
    while stack:
        for child in children[stack.pop()] - found:
            found.add(child)
            stack.append(child)
    return found


def day(value: str) -> str:
    return re.sub(r"T.*", "", value)


def year(value: str) -> int:
    return int(re.match(r"-?\d+", value)[0])


def exact_dates(name: str) -> dict[str, list]:
    """Лише дати з точністю року, місяця чи дня: століття і десятиліття відкидаємо."""
    result = defaultdict(list)
    for r in rows(name):
        if r["v"][0] in "-0123456789" and int(r["prec"]) >= 9 and r["rank"] != "DeprecatedRank":
            result[r["s"]].append((day(r["v"]), int(r["prec"])))
    return result


def show(date: tuple[str, int]) -> str:
    value, precision = date
    return value[:-6] if precision == 9 else value[:-3] if precision == 10 else value


def before(a: tuple[str, int], b: tuple[str, int]) -> bool:
    """a точно раніше за b: порівнюємо з меншою з двох точностей."""
    cut = {9: 4, 10: 7, 11: 10}[min(a[1], b[1])]
    return a[0][0] != "-" and b[0][0] != "-" and a[0][:cut] < b[0][:cut]


def cycles(edges: dict[str, set], longest: int = 4) -> dict[tuple, list]:
    """Прості цикли до longest ребер; ключ не залежить від вершини, з якої почали."""
    found = {}
    for start in edges:
        stack = [(start, [start])]
        while stack:
            node, path = stack.pop()
            for nxt in edges.get(node, ()):
                if nxt == start and len(path) > 1:
                    found.setdefault(tuple(sorted(path)), path)
                elif nxt not in path and len(path) < longest:
                    stack.append((nxt, path + [nxt]))
    return found


def natural(items: dict[str, set], software: set[str], outside_items: set[str], db_software: set[str]) -> None:
    core = {s for s in items if s not in outside_items}
    parents = group(rows("wd_P279"), "s", "o")
    langs = {r["c"] for r in rows("wd_lang_classes")}
    systems = {r["c"] for r in rows("wd_classes") if r["root"] == "Q9135"}

    print("domain/range")
    take("Wikidata", [(r["s"], r["p"], r["o"]) for r in rows("wd_human_lang")], RANGE, "wd_людина_з_мовою", 40)
    for prop, allowed in (("P277", langs), ("P306", systems)):
        types = group(rows(f"wd_t_{prop}"), "o", "t")
        bad = [(r["s"], prop, r["o"]) for r in rows(f"wd_{prop}")
               if r["s"] in core and r["o"] not in allowed and types.get(r["o"]) and not types[r["o"]] & allowed]
        take("Wikidata", bad, RANGE, f"wd_{prop}_range", 40)
    types = group(rows("wd_t_P178"), "o", "t")
    take("Wikidata", [(r["s"], "P178", r["o"]) for r in rows("wd_P178")
                      if r["s"] in core and types.get(r["o"]) and types[r["o"]] <= software], RANGE, "wd_P178_range", 25)
    for prop, limit in (("programmingLanguage", 15), ("operatingSystem", 35), ("developer_bad", 40)):
        data = [(r["s"], "dbo:" + prop.removesuffix("_bad"), r["o"]) for r in rows(f"db_{prop}") if r["s"] in db_software]
        take("DBpedia", data, RANGE, f"db_{prop.removesuffix('_bad')}_range", limit)

    print("типи")
    human = [(s, "P31", o) for r in rows("wd_P31_human") if r["s"] not in outside_items
             for s, o in ((r["s"], "Q5"), (r["s"], r["c"]))]
    take("Wikidata", human, TYPES, "wd_людина_і_програма", 40, diverse=False)
    take("Wikidata", [(r["s"], "P279", r["c"], f"{r['s']} P31 {r['c']}") for r in rows("wd_P31_P279_same")
                      if r["s"] in core and r["c"] in items[r["s"]]], TYPES, "wd_P31_і_P279_той_самий", 50)
    for prop, name, limit in (("programmingLanguage", "lang", 10), ("operatingSystem", "os", 12),
                              ("developer", "dev", 30), ("license", "license", 20)):
        take("DBpedia", [(r["s"], "dbp:" + prop, r["o"]) for r in rows(f"db_num_{name}") if r["s"] in db_software],
             TYPES, f"db_число_{prop}", limit)
    take("DBpedia", [(r["s"], "rdf:type", r["t"]) for r in rows("db_two_types") if r["s"] in db_software]
         + [(r["s"], "rdf:type", r["t"]) for r in rows("db_lang_types")], TYPES, "db_несумісний_тип", 25, diverse=False)

    print("суперечності")
    based = [(r["s"], r["o"]) for r in rows("wd_P144")]
    take("Wikidata", [(s, "P144", o, f"{o} P144 {s}") for s, o in based if (o, s) in set(based) and s <= o and s in core],
         CONTRA, "wd_взаємне_P144", 40)
    for prop in ("P155", "P156"):
        take("Wikidata", [(r["s"], prop, r["o"], f"{r['o']} {prop} {r['s']}") for r in rows(f"wd_{prop}_mutual")
                          if r["s"] <= r["o"] and r["s"] in core], CONTRA, f"wd_взаємне_{prop}", 25)
    start, end, published = (exact_dates(f"wd_{p}") for p in ("P571", "P576", "P577"))
    take("Wikidata", [(s, "P576", show(b), f"P571 {show(a)}") for s in end if s in core and s in start
                      for b in end[s] if all(before(b, a) for a in start[s]) for a in start[s][:1]],
         CONTRA, "wd_кінець_до_початку", 40)
    take("Wikidata", [(s, "P577", show(min(published[s])), f"P571 {show(min(start[s]))}") for s in published
                      if s in core and s in start and year(min(published[s])[0]) < year(min(start[s])[0]) - 1],
         CONTRA, "wd_випуск_до_створення", 40, diverse=False)
    # Основа чи попередник, створені пізніше за похідну сутність
    for prop, pairs in (("P144", based), ("P155", [(r["s"], r["o"]) for r in rows("wd_P155")])):
        take("Wikidata", [(s, prop, o, f"{s} P571 {show(max(start[s]))}; {o} P571 {show(min(start[o]))}")
                          for s, o in pairs if s in core and s in start and o in start and before(max(start[s]), min(start[o]))],
             CONTRA, f"wd_{prop}_молодша_основа", 40)
    take("Wikidata", [(s, "P571", show(max(d)), f"P571 {show(min(d))}") for s, d in start.items()
                      if s in core and before(min(d), max(d)) and year(max(d)[0]) - year(min(d)[0]) >= 1],
         CONTRA, "wd_дві_дати_створення", 60, diverse=False)
    latest = defaultdict(list)
    for r in rows("db_latest_before"):
        if r["s"] in db_software:
            latest[r["s"], r["b"]].append(r["a"])
    take("DBpedia", [(s, "dbo:latestReleaseDate", b, "dbo:releaseDate " + ", ".join(a)) for (s, b), a in latest.items()],
         CONTRA, "db_останній_до_першого", 10)

    print("ієрархії")
    whole = group(rows("wd_P361"), "s", "o")
    # Цикл відриває класи від кореня ПЗ, тому домен визначаємо ще й за вживанням як мови чи ОС
    it = core | software | {r["o"] for p in ("P277", "P306") for r in rows(f"wd_{p}") if r["s"] in core}
    for prop, edges, mutual in (("P279", parents, rows("wd_P279_mutual")), ("P361", whole, rows("wd_P361_mutual"))):
        inside = [(r["s"], prop, r["o"], f"{r['o']} {prop} {r['s']}") for r in mutual
                  if r["s"] < r["o"] and {r["s"], r["o"]} & it]
        inside += [(path[0], prop, path[1], "; ".join(f"{a} {prop} {b}" for a, b in zip(path[1:], path[2:] + path[:1])))
                  for path in cycles(edges).values() if len(path) > 2 and it & set(path)]
        take("Wikidata", inside, CYCLE, f"wd_цикл_{prop}", 40)
        outside = [(r["s"], prop, r["o"], f"{r['o']} {prop} {r['s']}") for r in mutual
                   if r["s"] < r["o"] and not {r["s"], r["o"]} & it]
        take("Wikidata", outside, CYCLE, f"wd_цикл_{prop}_поза_доменом", 30, in_domain="ні")

    print("неправдоподібні")
    for prop, dates in (("P571", start), ("P577", published), ("P576", end)):
        take("Wikidata", [(s, prop, show(d)) for s in dates if s in core for d in dates[s]
                          if d[0][0] == "-" or not 1940 <= year(d[0]) <= 2030], ODD, f"wd_{prop}_поза_межами", 45)
    take("DBpedia", [(r["s"], r["p"], r["o"]) for r in rows("db_dates_odd") if r["s"] in db_software], ODD, "db_дата_поза_межами", 10)
    take("DBpedia", [(r["s"], "dbo:fileSize", r["o"]) for r in rows("db_fileSize")
                     if r["s"] in db_software and not 3e5 <= float(r["o"]) <= 2e9], ODD, "db_розмір_поза_межами", 45)

    print("без припущення про клас")
    skip = re.compile(r"http|statement/|genid")
    take("Wikidata", [(r["s"], r["prop"], day(r["o"]), f"причина застарілості: {r['reason'] or 'не вказано'}")
                      for r in rows("wd_deprecated") if r["s"] in core and not skip.search(r["o"])],
         "", "wd_застаріле_твердження", 60)


# ---------- запити до API ----------

def load(url: str, params: dict) -> bytes:
    data = urllib.parse.urlencode(params)
    get = url == DBPEDIA  # DBpedia не завжди приймає POST
    request = urllib.request.Request(f"{url}?{data}" if get else url, data=None if get else data.encode(),
                                     headers={"User-Agent": AGENT, "Accept-Encoding": "gzip"})
    for attempt in range(1, 7):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                body = response.read()
                return gzip.decompress(body) if response.headers.get("Content-Encoding") == "gzip" else body
        except urllib.error.HTTPError as e:
            if e.code not in (405, 429, 500, 502, 503, 504):
                raise
            reason, wait = f"HTTP {e.code}", int(e.headers.get("Retry-After") or 10 * attempt)
        except OSError as e:
            reason, wait = str(e), 5
        print(f"  {urllib.parse.urlparse(url).netloc}: {reason}, повтор через {wait} с", flush=True)
        time.sleep(wait)
    raise RuntimeError(f"{url} не відповідає, запустіть скрипт пізніше")


def cached(name: str, make) -> object:
    path = RAW / name
    if not path.exists():
        path.write_text(json.dumps(make(), ensure_ascii=False), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


def entities(ids) -> dict:
    """Підписи, описи й твердження сутностей; уже отримані лежать у data/raw/api_entities.json."""
    path = RAW / "api_entities.json"
    known = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    missing = sorted(set(ids) - set(known))
    for i in range(0, len(missing), 25):
        part = missing[i:i + 25]
        body = load(API, dict(action="wbgetentities", format="json", props="labels|descriptions|claims",
                              languages="en|uk|mul", ids="|".join(part)))
        answer = json.loads(body)
        if "entities" not in answer:
            raise RuntimeError(answer.get("error"))
        known |= {x: slim(answer["entities"].get(x, {})) for x in part}
        path.write_text(json.dumps(known, ensure_ascii=False), encoding="utf-8")
        time.sleep(0.5)
    return {x: known[x] for x in ids}


def slim(e: dict) -> dict:
    """Лише потрібне: підпис, опис і твердження простих типів."""
    pick = lambda d: next((d[x]["value"] for x in ("en", "mul", "uk") if x in d), "")
    claims = defaultdict(list)
    for prop, statements in e.get("claims", {}).items():
        for s in statements:
            snak = s["mainsnak"]
            if snak["snaktype"] != "value" or s["rank"] == "deprecated":
                continue
            value, kind = snak["datavalue"]["value"], snak["datatype"]
            if kind == "wikibase-item":
                claims[prop].append(value["id"])
            elif kind == "time" and value["precision"] >= 9:
                claims[prop].append(show((value["time"].split("T")[0].lstrip("+"), value["precision"])))
            elif kind == "quantity":
                claims[prop].append(f"{value['amount'].lstrip('+')} {value['unit'].removeprefix(WD).removeprefix('1')}".strip())
    return dict(label=pick(e.get("labels", {})), desc=pick(e.get("descriptions", {})), claims=claims)


def dbpedia(query: str) -> list[dict]:
    body = load(DBPEDIA, {"query": query, "format": "application/sparql-results+json"})
    return [{k: v["value"] for k, v in b.items()} for b in json.loads(body)["results"]["bindings"]]


def dbpedia_about(names: list[str]) -> dict:
    """Типи dbo: й короткі описи; уже отримані лежать у data/raw/db_about.json."""
    path = RAW / "db_about.json"
    known = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    missing = [n for n in names if n not in known]
    for i in range(0, len(missing), 20):  # більші порції DBpedia виконує в десятки разів довше
        part = missing[i:i + 20]
        found = {n: dict(types=set(), desc="") for n in part}
        ask = f"WHERE {{ VALUES ?s {{ {uris(part)} }} ?s "
        # типи фільтруємо в себе: FILTER на боці DBpedia сповільнює запит уп'ятеро
        for r in (dbpedia("SELECT ?s ?t " + ask + "a ?t }")
                  + dbpedia("SELECT ?s ?c " + ask + "<http://dbpedia.org/ontology/description> ?c . FILTER(LANG(?c) = 'en') }")):
            name = short(r["s"])
            if name in found and r.get("t", "").startswith(DBO):
                found[name]["types"].add(short(r["t"]))
            elif name in found and "c" in r:
                found[name]["desc"] = r["c"][:300]
        known |= {n: dict(types=sorted(v["types"]), desc=v["desc"]) for n, v in found.items()}
        path.write_text(json.dumps(known, ensure_ascii=False), encoding="utf-8")
    return known


def is_literal(value: str) -> bool:
    """Число, дата чи версія; назви на кшталт 3D_computer_graphics або 360_Total_Security сюди не належать."""
    return bool(re.fullmatch(r"-?\d[\d.\-+e]*", value))


def uris(names: list[str]) -> str:
    return " ".join(f"<{DBR}{n}>" for n in names if not re.search(r'[<>"{}|^`\\\s]', n))


def dbpedia_triples(names: list[str]) -> dict:
    """Твердження dbo: з короткими значеннями для вказаних сутностей."""
    def make():
        parts = [names[i:i + 25] for i in range(0, len(names), 25)]
        ask = lambda part: dbpedia(f"SELECT DISTINCT ?s ?p ?o WHERE {{ VALUES ?s {{ {uris(part)} }} ?s ?p ?o . "
                                   f"FILTER(STRSTARTS(STR(?p), '{DBO}')) FILTER(!REGEX(STR(?p), 'wikiPage|abstract|description|thumbnail')) }}")
        result = defaultdict(list)
        with ThreadPoolExecutor(3) as pool:
            for part in pool.map(ask, parts):
                for r in part:
                    if len(r["o"]) < 120:
                        result[short(r["s"])].append((short(r["p"]), short(r["o"])))
        return {k: sorted(v) for k, v in sorted(result.items())}
    return cached("db_sample.json", make)


# ---------- випадкова вибірка і синтетика ----------

def random_sample(items, outside_items, db_software) -> tuple[dict, dict]:
    print("випадкова вибірка")
    pool = sorted(s for s in items if s not in outside_items)
    wd = entities(rng.sample(pool, 500))
    names = [n for n in rng.sample(sorted(db_software), 600)]
    db = dbpedia_triples(names)
    service = re.compile(r"wikiPage|abstract|description|thumbnail|dbo:id$")  # серверний фільтр частину пропускає
    db = {s: [(p, o) for p, o in v if not service.search(p)] for s, v in db.items()}
    boring = {"P373", "P910", "P1424", "P7867", "P8989", "P5008", "P6104", "P1343"}  # службові властивості Wikidata
    for kg, source in (("Wikidata", {s: [(p, o) for p, v in e["claims"].items() if p not in boring for o in v]
                                     for s, e in wd.items()}), ("DBpedia", db)):
        order, taken, used = sorted(source), 0, Counter()
        rng.shuffle(order)
        for s in order:
            if taken == 250:
                break
            # спершу обираємо властивість: інакше переважали б ті, що мають багато значень
            by_prop = group([dict(p=p, o=o) for p, o in source[s]], "p", "o")
            free = [p for p in sorted(by_prop) if used[p] < 40]  # інакше п'яту частину й більше займав би P31
            if free:
                p = rng.choice(free)
                if add(kg, s, p, rng.choice(sorted(by_prop[p])), "", "випадковий", origin="випадковий"):
                    taken, used[p] = taken + 1, used[p] + 1
        print(f"  {kg}: {taken}")
    return wd, db


PLACES = {"Wikidata": ["Q90", "Q84", "Q142", "Q36", "Q513", "Q3392", "Q1085", "Q38",
                       "Q64", "Q220", "Q1492", "Q1899", "Q183", "Q29", "Q17", "Q1726"],
          "DBpedia": ["Paris", "London", "France", "Poland", "Mount_Everest", "Nile", "Prague", "Italy",
                      "Berlin", "Rome", "Barcelona", "Kyiv", "Germany", "Spain", "Japan", "Munich"]}
CLASSES = {"Wikidata": ["Q5", "Q515", "Q4022", "Q11424", "Q16521", "Q6256", "Q3305213", "Q34442"],
           "DBpedia": ["dbo:Person", "dbo:City", "dbo:River", "dbo:Species", "dbo:Country", "dbo:Painting"]}
ANCIENT = {"Wikidata": ["Q517", "Q692", "Q859", "Q868", "Q762", "Q935", "Q1048", "Q5592", "Q9439", "Q720", "Q8409", "Q1067"],
           "DBpedia": ["Napoleon", "William_Shakespeare", "Plato", "Aristotle", "Leonardo_da_Vinci",
                       "Isaac_Newton", "Julius_Caesar", "Michelangelo",
                       "Queen_Victoria", "Genghis_Khan", "Alexander_the_Great", "Dante_Alighieri"]}


def synthetic(wd: dict, db: dict, start: dict, core: set[str], parents: dict, limits: dict) -> None:
    """Псуємо правильні на вигляд трипли; початковий трипл лишається в колонці original."""
    print("синтетичні")
    made = Counter()

    def corrupt(kg, base, new, suspected, rule, context=""):
        s, p, o = new
        if made[rule] < limits[rule] and add(kg, s, p, o, suspected, rule, origin="синтетичний",
                                             context=context, original=" | ".join(base)):
            made[rule] += 1

    flat = [("Wikidata", s, p, o) for s, e in wd.items() for p, v in e["claims"].items() for o in v]
    flat += [("DBpedia", s, p, o) for s, v in db.items() for p, o in v]
    flat = [t for t in flat if t not in seen]
    rng.shuffle(flat)
    relations = {"P277", "P306", "P178", "dbo:programmingLanguage", "dbo:operatingSystem", "dbo:developer"}
    half = Counter()
    for kg, s, p, o in flat:
        base = (s, p, o)
        if p in relations:
            for rule, suspected, value in (("син_місце_замість_об'єкта", RANGE, rng.choice(PLACES[kg])),
                                           ("син_число_замість_об'єкта", TYPES, str(rng.choice([2, 7, 64, 2014, 6502])))):
                if half[rule, kg] < limits[rule] // 2:
                    before_count = made[rule]
                    corrupt(kg, base, (s, p, value), suspected, rule)
                    half[rule, kg] += made[rule] - before_count
                    if made[rule] > before_count:
                        break
        if p in ("P178", "dbo:developer") and half["давні", kg] < limits["син_давній_розробник"] // 2:
            before_count = made["син_давній_розробник"]
            corrupt(kg, base, (s, p, rng.choice(ANCIENT[kg])), ODD, "син_давній_розробник")
            half["давні", kg] += made["син_давній_розробник"] - before_count
        if p == "P31":
            corrupt(kg, base, (s, p, rng.choice(CLASSES[kg])), TYPES, "син_хибний_тип")
        if p in ("P571", "P577", "dbo:releaseDate") and re.match(r"(19|20)\d\d", o):
            y, rest = o[:4], o[4:]
            wrong = rng.choice([("1" if y[0] == "2" else "2") + y[1:], "0" + y[0] + y[2:]])  # 2014 → 1014 або 0214
            if not 1940 <= int(wrong) <= 2030:
                corrupt(kg, base, (s, p, wrong + rest), ODD, "син_рік")
        if p == "dbo:fileSize":
            wrong = -float(o) if rng.random() < .5 else float(o) * 1e6
            corrupt(kg, base, (s, p, str(wrong)), ODD, "син_розмір")
        if p == "dbo:releaseDate" and re.match(r"\d{4}", o):
            corrupt(kg, base, (s, "dbo:latestReleaseDate", f"{int(o[:4]) - rng.randint(1, 5)}{o[4:]}"), CONTRA,
                    "син_останній_до_першого", f"dbo:releaseDate {o}")

    names = sorted(s for s in start if s in core)
    rng.shuffle(names)
    for s in names:
        first = min(start[s])
        if 1960 <= year(first[0]) <= 2026 and made["син_кінець_до_початку"] < limits["син_кінець_до_початку"]:
            corrupt("Wikidata", (s, "P571", show(first)), (s, "P576", str(year(first[0]) - rng.randint(1, 5))),
                    CONTRA, "син_кінець_до_початку", f"P571 {show(first)}")

    based = [(r["s"], r["o"]) for r in rows("wd_P144")]
    known = set(based)
    rng.shuffle(based)
    for s, o in based:
        if s in core and o in core and (o, s) not in known:
            corrupt("Wikidata", (s, "P144", o), (o, "P144", s), CONTRA, "син_взаємне_P144", f"{s} P144 {o}")

    edges = sorted((a, b) for a, ups in parents.items() for b in ups)
    rng.shuffle(edges)
    for a, b in edges:
        if a not in parents.get(b, ()) and a != b and b in parents:
            corrupt("Wikidata", (a, "P279", b), (b, "P279", a), CYCLE, "син_цикл_2", f"{a} P279 {b}")
            for c in sorted(parents[b] - {a, b}):
                if a not in parents.get(c, ()):
                    corrupt("Wikidata", (a, "P279", b), (c, "P279", a), CYCLE, "син_цикл_3", f"{a} P279 {b}; {b} P279 {c}")
                    break
    for rule, limit in limits.items():
        print(f"  {rule:32} {made[rule]} з {limit}")


# ---------- підписи ----------

def describe(sources: dict[str, tuple]) -> None:
    ids = {x for c in candidates if c["kg"] == "Wikidata"
           for x in [c["subject"], c["predicate"], c["object"], *c["context"].split(), *c["original"].split(" | ")]}
    ids |= {i for x in ids for i in re.findall(r"^[QP]\d+$", x.rstrip(";"))}
    ids = {x.rstrip(";") for x in ids}
    ids = {x for x in ids if re.fullmatch(r"[QP]\d+", x)}
    units = {u for c in candidates for u in re.findall(r"^-?[\d.]+ (Q\d+)$", c["object"])}
    facts = entities(sorted(ids | units))
    classes = {t for e in facts.values() for t in e["claims"].get("P31", [])}
    names = {**entities(sorted(classes - set(facts))), **facts}
    label = lambda x: names[x]["label"] or x if x in names else x
    readable = lambda text: re.sub(r"\b[QP]\d+\b", lambda m: f"{label(m[0])} ({m[0]})", text)

    resources = sorted({x for c in candidates if c["kg"] == "DBpedia" for x in (c["subject"], c["object"])
                        if not x.startswith("dbo:") and not is_literal(x)})

    about = dbpedia_about(resources)

    # дата отримання відповіді, а не запуску скрипта
    when = {kg: datetime.fromtimestamp((RAW / name).stat().st_mtime, timezone.utc).isoformat(timespec="seconds")
            for kg, name in (("Wikidata", "api_entities.json"), ("DBpedia", "db_sample.json"))}
    for c in candidates:
        for side in ("subject", "object"):
            x = c[side]
            if c["kg"] == "Wikidata":
                c[f"{side}_label"] = readable(x) if re.search(r" Q\d+$", x) else label(x)
                c[f"{side}_desc"] = names.get(x, {}).get("desc", "")
                c[f"{side}_types"] = "; ".join(label(t) for t in names.get(x, {}).get("claims", {}).get("P31", []))
            else:
                c[f"{side}_label"] = x.replace("_", " ")
                c[f"{side}_desc"] = about.get(x, {}).get("desc", "")
                c[f"{side}_types"] = "; ".join(about.get(x, {}).get("types", []))
        c["predicate_label"] = label(c["predicate"])
        c["context"] = readable(c["context"])
        c["source"], c["retrieved_at"] = source_of(c, sources, when[c["kg"]])


def source_of(c: dict, sources: dict[str, tuple], today: str) -> tuple[str, str]:
    tables = {"wd_людина_з_мовою": "wd_human_lang", "wd_людина_і_програма": "wd_P31_human",
              "wd_P31_і_P279_той_самий": "wd_P31_P279_same", "wd_взаємне_P144": "wd_P144", "wd_взаємне_P155": "wd_P155_mutual",
              "wd_взаємне_P156": "wd_P156_mutual", "wd_P144_молодша_основа": "wd_P144",
              "wd_P155_молодша_основа": "wd_P155", "wd_дві_дати_створення": "wd_P571", "wd_кінець_до_початку": "wd_P576", "wd_випуск_до_створення": "wd_P577",
              "wd_цикл_P279": "wd_P279", "wd_цикл_P361": "wd_P361", "wd_цикл_P279_поза_доменом": "wd_P279_mutual",
              "wd_цикл_P361_поза_доменом": "wd_P361_mutual", "wd_застаріле_твердження": "wd_deprecated",
              "db_останній_до_першого": "db_latest_before", "db_дата_поза_межами": "db_dates_odd",
              "db_розмір_поза_межами": "db_fileSize", "db_developer_range": "db_developer_bad",
              "db_число_programmingLanguage": "db_num_lang", "db_число_operatingSystem": "db_num_os",
              "db_число_developer": "db_num_dev", "db_число_license": "db_num_license", "db_несумісний_тип": "db_two_types",
              "син_кінець_до_початку": "wd_P571", "син_взаємне_P144": "wd_P144", "син_цикл_2": "wd_P279", "син_цикл_3": "wd_P279"}
    table = tables.get(c["rule"]) or re.sub(r"_(range|поза_межами)$", "", c["rule"])
    if table in sources:
        return sources[table]
    return (API if c["kg"] == "Wikidata" else DBPEDIA), today


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    with (RAW / "sources.csv").open(encoding="utf-8", newline="") as f:
        sources = {r[0]: (r[1], r[2]) for r in csv.reader(f)}  # лишається останнє завантаження
    items = group(rows("wd_items"), "s", "c")
    software = {r["c"] for r in rows("wd_classes")}
    parents = group(rows("wd_P279"), "s", "o")
    games = {r["c"] for r in rows("wd_games")} | closure(NOT_DOMAIN, parents)
    outside_items = {s for s, c in items.items() if c & games}
    db_software = {r["s"] for i in range(4) for r in rows(f"db_software_{i}")} | {r["s"] for r in rows("db_languages")}
    print(f"сутностей Wikidata: {len(items)}, з них поза доменом {len(outside_items)}; DBpedia без ігор: {len(db_software)}")

    natural(items, software, outside_items, db_software)
    wd, db = random_sample(items, outside_items, db_software)
    limits = {"син_місце_замість_об'єкта": 50, "син_число_замість_об'єкта": 20, "син_хибний_тип": 30,
              "син_взаємне_P144": 20, "син_кінець_до_початку": 25, "син_останній_до_першого": 15,
              "син_цикл_2": 50, "син_цикл_3": 40, "син_рік": 40, "син_розмір": 10, "син_давній_розробник": 20}
    synthetic(wd, db, exact_dates("wd_P571"), set(items) - outside_items,
              {c: ups for c, ups in parents.items() if c not in games}, limits)

    describe(sources)
    with (RAW.parent.parent / "taxonomy" / "examples.csv").open(encoding="utf-8-sig", newline="") as f:
        examples = {(r["kg"], r["subject"], r["predicate"]) for r in csv.DictReader(f)}
    rng.shuffle(candidates)  # щоб порядок рядків не підказував клас
    for n, c in enumerate(candidates, 1):
        c["id"] = f"K{n:04}"
        c["is_example"] = "так" if (c["kg"], c["subject"], c["predicate"]) in examples and c["origin"] != "синтетичний" else "ні"
    with OUT.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(candidates)
    print(f"разом {len(candidates)}:", dict(Counter((c["origin"], c["suspected"] or "?") for c in candidates)))


if __name__ == "__main__":
    main()
