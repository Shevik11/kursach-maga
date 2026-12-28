"""Крок 8, метод 3: статистика типів, за ідеєю SDValidate (Paulheim, Bizer, 2014).

Схема не потрібна: рідкісне вважаємо підозрілим. Частоти пораховано на повних графах (data/context).
  тип об'єкта           у якій частці тверджень із цією властивістю об'єкт має такий тип → domain/range
  клас у P31, rdf:type  як часто програми домену мають цей клас → типи
  вид літерала          чи буває число там, де зазвичай стоїть сутність → типи
  рік і розмір файлу    як далеко значення у хвості розподілу → неправдоподібні
Типи суб'єкта теж пробували, але користі немає: у загальних властивостях, як-от дата публікації, програми
становлять мізерну частку, і метод позначав майже все підряд (на tune правильних 1 з 41 позначеного).
Оцінка score від 0 до 1: що рідкісніше, то ближче до 1, позначені трипли мають понад 0,5.
Кіл і суперечностей між двома фактами цей метод не бачить.

Пороги підібрано на data/split/tune.csv: uv run src/type_stats.py друкує таблицю підбору.
"""

import math
import sys
from bisect import bisect_left, bisect_right
from collections import defaultdict

import context as cx
from shacl_rules import DATES, types_of, year

THRESHOLD = {"object": 0.02, "class": 0.0002, "datatype": 0.05, "tail": 0.00005}
LABEL = {"object": "domain/range", "class": "типи", "datatype": "типи", "tail": "неправдоподібні"}
FLOOR = 1e-6  # частка, нижче якої вже не розрізняємо

counts: dict[tuple, dict[str, int]] = defaultdict(dict)
for row in cx.table(cx.CONTEXT / "type_counts.csv"):
    counts[row["kg"], row["property"], row["side"]][row["type"]] = int(row["count"])
values: dict[tuple, list[float]] = defaultdict(list)
for row in cx.table(cx.CONTEXT / "literal_counts.csv"):
    if row["value"] not in ("", "None"):
        values[row["kg"], row["property"]] += [float(row["value"])] * int(row["count"])
for found in values.values():
    found.sort()


def share(kg: str, prop: str, side: str, types: list[str]) -> float | None:
    """Найбільша частка серед типів сутності. Якщо тип не траплявся, дивимося на його безпосередні надкласи."""
    seen = counts.get((kg, prop, side), {})
    total = seen.get("", 0)
    if not types or not total:
        return None
    best = max(seen.get(t, 0) for t in types)
    if not best:
        best = max((seen.get(up, 0) for t in types for up in cx.parents.get(t, ())), default=0)
    return best / total


def tail(kg: str, prop: str, value: float) -> float | None:
    """Частка значень, не менш крайніх за це, з того боку розподілу, де їх менше."""
    known = values.get((kg, prop))
    if not known:
        return None
    return min(bisect_right(known, value), len(known) - bisect_left(known, value)) / len(known)


def signals(r: dict) -> dict[str, tuple[float, str]]:
    """Частка для кожної ознаки, яку можна порахувати для трипла."""
    kg, p, found = r["kg"], r["predicate"], {}
    if p in ("P31", "rdf:type"):
        if (x := share(kg, p, "object", [r["object"]])) is not None:
            found["class"] = (x, "клас рідкісний серед програм домену")
        return found
    if p == "P279":
        return found
    if not cx.is_literal(r):
        if (x := share(kg, p, "object", types_of(r, "object"))) is not None:
            found["object"] = (x, "тип об'єкта рідкісний для цієї властивості")
        return found
    if p in DATES:
        number = year(r["object"])
    else:
        try:
            number = float(r["object"].split()[0])
        except ValueError:
            number = None
    if number is not None and (x := tail(kg, p, number)) is not None:
        found["tail"] = (x, "значення на краю розподілу")
    seen = counts.get((kg, p, "value"), {})
    if number is not None and p not in DATES and seen.get(""):
        numeric = sum(n for t, n in seen.items() if t not in ("", "resource", "text", "xsd:string"))
        found["datatype"] = (numeric / seen[""], "число там, де зазвичай стоїть сутність або текст")
    return found


def suspicion(x: float, limit: float) -> float:
    """Частку переводимо в оцінку 0..1 на логарифмічній шкалі: на порозі рівно 0,5, рідкісніше – більше."""
    if x < limit:
        return 0.5 + 0.5 * math.log(limit / max(x, FLOOR)) / math.log(limit / FLOOR)
    return 0.5 * math.log(min(x, 1)) / math.log(limit)


def answer(r: dict) -> tuple[str, float, str]:
    found = signals(r)
    if not found:
        return cx.NORMAL, 0.0, "немає статистики"
    score = round(max(suspicion(x, THRESHOLD[k]) for k, (x, _) in found.items()), 4)
    suspicious = [k for k, (x, _) in found.items() if x < THRESHOLD[k]]
    if not suspicious:
        return cx.NORMAL, score, ""
    best = min(suspicious, key=lambda k: cx.ORDER.index(LABEL[k]))
    return LABEL[best], score, f"{found[best][1]}: {found[best][0]:.2g}"


def run(rows: list[dict]) -> dict[str, dict]:
    return {"type_stats": {r["id"]: answer(r) for r in rows}}


def main() -> int:
    """Підбір порогів: для кожної ознаки скільки триплів tune вона позначає і скільки з них аномалії."""
    sys.stdout.reconfigure(encoding="utf-8")
    labels = {r["id"]: r["label"] for r in cx.table(cx.FILES[0])}
    rows = cx.load("tune")
    for kind in THRESHOLD:
        found = {r["id"]: s[kind][0] for r in rows if kind in (s := signals(r))}
        print(f"\n{kind} → {LABEL[kind]}, пораховано для {len(found)} триплів, з них цього класу {sum(labels[i] == LABEL[kind] for i in found)}")
        for limit in (0.00005, 0.0002, 0.0005, 0.001, 0.003, 0.01, 0.02, 0.05):
            flagged = [i for i, x in found.items() if x < limit]
            print(f"  < {limit:<8} позначено {len(flagged):3}, цей клас {sum(labels[i] == LABEL[kind] for i in flagged):3},"
                  f" інша аномалія {sum(labels[i] in cx.ANOMALIES and labels[i] != LABEL[kind] for i in flagged):3}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
