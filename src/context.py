"""Спільні дані для базових методів кроку 8: рядки набору й таблиці з data/context.

Методи отримують те саме, що бачив анотатор: трипл, типи, описи й твердження про обидві сутності.
Колонку in_domain не читаємо: «ні» там буває лише в природних циклів, це підказка.
"""

import re
from collections import defaultdict

from collect_context import CONTEXT
from decision_tree import ANOMALIES
from make_full import table, write
from split import FILES

RESULTS = CONTEXT.parent.parent / "results" / "predictions"
RULES = CONTEXT.parent.parent / "rules"
NORMAL = "не аномалія"
# Порядок дерева рішень: якщо спрацювало кілька правил, беремо перше
ORDER = ["ієрархії", "типи", "domain/range", "неправдоподібні", "суперечності"]
assert set(ORDER) == set(ANOMALIES)
USED = ["id", "kg", "subject", "subject_label", "subject_desc", "subject_types", "predicate", "object", "object_label",
        "object_desc", "object_types"]
is_item = re.compile(r"Q\d+").fullmatch


def load(part: str) -> list[dict]:
    """part: tune або test. Мітки й походження сюди не потрапляють."""
    return [{k: r[k] for k in USED} for r in table(FILES[0] if part == "tune" else FILES[1])]


def is_literal(r: dict) -> bool:
    if r["kg"] == "Wikidata":
        return not is_item(r["object"])
    return bool(re.fullmatch(r"-?\d.*", r["object"])) and not r["object_types"] and not r["object_desc"]


def closure(starts, parents: dict[str, set]) -> set[str]:
    """Самі класи й усі їхні надкласи."""
    found, stack = set(starts), list(starts)
    while stack:
        for up in parents.get(stack.pop(), ()):
            if up not in found:
                found.add(up)
                stack.append(up)
    return found


facts: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
for row in table(CONTEXT / "facts.csv"):
    facts[row["entity"]][row["property"]].append(row["value"])
parents: dict[str, set[str]] = defaultdict(set)
for row in table(CONTEXT / "hierarchy.csv"):
    if row["property"] != "P361":
        parents[row["child"]].add(row["parent"])
schema = table(CONTEXT / "schema.csv")


def save(part: str, method: str, rows: list[dict], answers: dict[str, tuple[str, float, str]]) -> None:
    """Однаковий формат для всіх методів: id, prediction, score і пояснення."""
    (RESULTS / part).mkdir(parents=True, exist_ok=True)
    default = (NORMAL, 0.0, "")
    write(RESULTS / part / f"{method}.csv", [
        dict(zip(("id", "prediction", "score", "reason"), (r["id"], *answers.get(r["id"], default)))) for r in rows])
