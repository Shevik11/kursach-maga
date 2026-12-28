"""Крок 6а: відбір 800 триплів і форми повної розмітки.

uv run src/make_full.py select – відбирає трипли, завантажує факти, пише картки для ШІ без підказок.
uv run src/make_full.py forms  – після розмітки ШІ (data/labeled/full/ai_labels.csv) створює
    check_1.html … check_5.html: автор перевіряє мітки ШІ,
    second.html: друга людина розмічає свою частину, міток ШІ там немає.
Припущений клас, правило й походження не бачить ніхто: ні ШІ, ні автор, ні друга людина.
Наявні форми скрипт не перезаписує.
"""

import csv
import json
import random
import sys
from collections import Counter, defaultdict

import build_candidates as bc
import make_pilot as mp
from collect_raw import RAW
from decision_tree import EXAMPLES, TREE
from kappa import TRAINING

FULL = mp.ROOT / "data" / "labeled" / "full"
CARDS = RAW / "full_cards.json"
BATCHES = RAW / "ai_batches"
# (природні, синтетичні); відсоток підтверджених класів узято з пілоту, мета – близько 100 на клас
QUOTA = {bc.RANGE: (85, 25), bc.TYPES: (80, 35), bc.CONTRA: (80, 50), bc.ODD: (57, 68), bc.CYCLE: (39, 61)}
DEPRECATED, TOTAL = 30, 800
SECOND_SHARE = 0.25
AI_BATCHES, CHECK_FORMS = 8, 5


def table(path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(f, rows[0])
        out.writeheader()
        out.writerows(rows)


# ---------- відбір ----------

def pick(pool: list[dict], n: int, taken: Counter, ids: set, rng) -> list[dict]:
    """n триплів по колу з різних правил. Другий і третій трипл того самого суб'єкта – лише коли бракує інших."""
    result = []
    for cap in (1, 2, 3):
        queues = defaultdict(list)
        for c in pool:
            if c["id"] not in ids:
                queues[c["rule"], c["kg"]].append(c)
        queues = list(queues.values())
        for q in queues:
            rng.shuffle(q)
        while len(result) < n and any(queues):
            for q in queues:
                while q and taken[q[-1]["subject"]] >= cap:
                    q.pop()
                if q and len(result) < n:
                    c = q.pop()
                    result.append(c)
                    ids.add(c["id"])
                    taken[c["subject"]] += 1
    return result


def select() -> list[dict]:
    rng = random.Random(6)
    candidates = table(bc.OUT)
    shown = {r["subject"] for r in table(EXAMPLES)}
    # Сутності з прикладів інструкції пропускаємо. Виняток – кола: природних в ІТ лише три, усі з прикладів.
    pool = [c for c in candidates if c["suspected"] == bc.CYCLE or not {c["subject"], c["object"]} & shown]
    pilot = {r["id"] for r in table(mp.PILOT / "annotator_1.csv")}
    chosen = [c for c in candidates if c["id"] in pilot]
    ids, taken = set(pilot), Counter(c["subject"] for c in chosen)

    def fill(n: int, match) -> None:
        have = sum(match(c) for c in chosen)
        chosen.extend(pick([c for c in pool if match(c)], n - have, taken, ids, rng))

    for name, sizes in QUOTA.items():
        for origin, n in zip(("природний", "синтетичний"), sizes):
            fill(n, lambda c: c["suspected"] == name and c["origin"] == origin)
    fill(DEPRECATED, lambda c: c["rule"] == "wd_застаріле_твердження")
    fill(TOTAL - len(chosen) + sum(c["origin"] == "випадковий" for c in chosen), lambda c: c["origin"] == "випадковий")
    return chosen


def second_part(chosen: list[dict], done: set) -> set:
    """Чверть кожної групи для другої людини; 50 карток пілоту вже враховано."""
    rng, shown, result = random.Random(7), {r["subject"] for r in table(EXAMPLES)}, set()
    groups = defaultdict(list)
    for c in chosen:
        groups[c["suspected"]].append(c)
    for name in [*QUOTA, ""]:
        group = groups[name]
        free = [c["id"] for c in group if c["id"] not in done | TRAINING and not {c["subject"], c["object"]} & shown]
        target = round(TOTAL * SECOND_SHARE) - len(done) - len(result) if name == "" else \
            round(len(group) * SECOND_SHARE) - sum(c["id"] in done for c in group)
        result |= set(rng.sample(free, target))
    return result


# ---------- картки ----------

def seed_caches() -> None:
    """Сутності з кроку 4 вже завантажено: копіюємо їх у кеш форм, щоб не питати API вдруге."""
    known = json.loads((RAW / "api_entities.json").read_text(encoding="utf-8"))
    for name, make in (("entities", lambda e: e), ("labels", lambda e: dict(label=e["label"]))):
        path = RAW / f"pilot_{name}.json"
        cache = {k: make(e) for k, e in known.items()} | json.loads(path.read_text(encoding="utf-8"))
        path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    path = RAW / "pilot_dbpedia.json"
    cache = json.loads(path.read_text(encoding="utf-8"))
    wanted = {f"dbo:{p}" for p in mp.DB_FACTS}
    for name, pairs in json.loads((RAW / "db_sample.json").read_text(encoding="utf-8")).items():
        if name not in cache["facts"]:
            facts = defaultdict(list)
            for p, o in pairs:
                if p in wanted:
                    facts[p].append(o)
            cache["facts"][name] = facts
    path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")


def as_text(x: dict) -> str:
    """Картка для ШІ: ті самі дані, що й у формі для людини."""
    def side(name, s):
        facts = " | ".join(f"{k}: {v}" for k, v in s["facts"])
        return (f"{name}: {s['label']}" + (f" – {s['desc']}" if s["desc"] else "") +
                f"\n  типи: {s['types'] or 'не вказано'}" + (f"\n  твердження: {facts}" if facts else ""))
    p = x["property"]
    loop = "" if x["loop"] is None else f"\nПеревірка кола: {x['loop'] or 'шляху назад немає'}"
    return (f"### {x['id']} ({x['kg']})\n{side('Суб’єкт', x['subject'])}\nВластивість: {p['uk'] or p['label']} ({p['label']})"
            + (f" – {p['desc']}" if p["desc"] else "")
            + f"\n  очікуваний суб’єкт: {p['subject'] or 'не оголошено'}\n  очікуваний об’єкт: {p['object'] or 'не оголошено'}"
            + f"\n{side('Об’єкт', x['object'])}{loop}\n")


def make_cards() -> None:
    done = {r["id"] for r in table(mp.PILOT / "annotator_2_human.csv")}
    chosen = select()
    second = second_part(chosen, done)
    print("трипли:", len(chosen), dict(Counter(c["origin"] for c in chosen)), dict(Counter(c["kg"] for c in chosen)))
    print("припущення:", dict(Counter(c["suspected"] or "без припущення" for c in chosen)))
    print("друга людина: готово", len(done), "+ нових", len(second))
    seed_caches()
    todo = [c for c in chosen if c["id"] not in done]
    cards = mp.cards(todo)
    random.Random(104).shuffle(cards)
    CARDS.write_text(json.dumps(cards, ensure_ascii=False), encoding="utf-8")
    FULL.mkdir(parents=True, exist_ok=True)
    write(FULL / "selection.csv", [dict(id=c["id"], pilot_agreed="так" if c["id"] in done else "ні",
                                        second="так" if c["id"] in second | done else "ні")
                                   for c in sorted(chosen, key=lambda c: c["id"])])
    BATCHES.mkdir(exist_ok=True)
    for i in range(AI_BATCHES):
        (BATCHES / f"batch_{i + 1}.txt").write_text("\n".join(map(as_text, cards[i::AI_BATCHES])), encoding="utf-8")
    print("карток для ШІ й автора:", len(cards))


# ---------- форми ----------

def ai_labels(ids: set) -> dict[str, dict]:
    """Мітки ШІ з усіх порцій; кожна картка має бути рівно один раз."""
    rows = table(FULL / "ai_labels.csv")
    result = {r["id"]: r for r in rows}
    if len(rows) != len(result) or set(result) != ids:
        raise SystemExit(f"ai_labels.csv: рядків {len(rows)}, бракує {len(ids - set(result))}, зайвих {len(set(result) - ids)}")
    bad = [r["id"] for r in rows if r["q"] not in set("01234567") or r["sure"] not in ("так", "ні") or not r["reason"]]
    if bad:
        raise SystemExit("ai_labels.csv, хибні рядки: " + ", ".join(bad[:10]))
    return result


def save_form(name: str, items: list[dict], **settings) -> None:
    target = FULL / f"{name}.html"
    if target.exists():
        print("вже існує, не змінюю:", target.name)
        return
    payload = json.dumps(dict(tree=TREE, file=f"{name}.csv", key=f"kursach-full-{name}", items=items, **settings),
                         ensure_ascii=False).replace("</", "<\\/")
    target.write_text(mp.TEMPLATE.read_text(encoding="utf-8").replace("/*DATA*/null", payload), encoding="utf-8", newline="\n")
    print(target.name, len(items))


def make_forms() -> None:
    cards = json.loads(CARDS.read_text(encoding="utf-8"))
    ai = ai_labels({x["id"] for x in cards})
    names = ["норма"] + [label for _, label in TREE]

    def proposal(x: dict) -> dict:
        r = ai[x["id"]]
        q = int(r["q"])
        return dict(label=names[q], answer=[(q - 1) % (len(TREE) + 1), "так"], sure=r["sure"] == "так", reason=r["reason"])

    for i in range(CHECK_FORMS):
        items = [x | dict(ai=proposal(x)) for x in cards[i::CHECK_FORMS]]
        items.sort(key=lambda x: x["ai"]["sure"])  # картки, де ШІ не певен, – на початку
        save_form(f"check_{i + 1}", items, title=f"Перевірка, частина {i + 1} з {CHECK_FORMS}", check=True)
    second = {r["id"] for r in table(FULL / "selection.csv") if r["second"] == "так" and r["pilot_agreed"] == "ні"}
    items = [x for x in cards if x["id"] in second]
    random.Random(105).shuffle(items)
    save_form("second", items, title="Розмітка, друга людина")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:] == ["select"]:
        make_cards()
    elif sys.argv[1:] == ["forms"]:
        make_forms()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
