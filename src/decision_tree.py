"""Крок 3: дерево рішень таксономії. Запуск: uv run src/decision_tree.py

Відповіді на запитання дає людина (taxonomy/examples.csv), скрипт лише веде їх
по дереву. Збіг з очікуваним класом перевіряє послідовність правил, а не те,
чи погодиться з ними інший анотатор: це покаже каппа в кроці 5.
"""

import csv
import sys
from itertools import product
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parent.parent / "taxonomy" / "examples.csv"

# (запитання, клас за відповіді «так»); порядок має значення
TREE = [
    ("q1_cycle", "ієрархії"),
    ("q2_wrong_type", "типи"),
    ("q3_schema_flaw", "недолік схеми"),
    ("q4_misfit", "domain/range"),
    ("q5_absurd", "неправдоподібні"),
    ("q6_conflict", "суперечності"),
    ("q7_false", "хибний факт"),
]
ANOMALIES = {"domain/range", "типи", "суперечності", "ієрархії", "неправдоподібні"}


def classify(answers: dict[str, str]) -> str:
    for question, label in TREE:
        answer = answers[question]
        if answer not in ("так", "ні", "?"):
            raise ValueError(f"{question}: очікується так, ні або ?, а не {answer!r}")
        if answer == "?":
            return "недостатньо даних"
        if answer == "так":
            return label
    return "норма"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    with EXAMPLES.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    questions = [q for q, _ in TREE]

    wrong = [r["id"] for r in rows if classify(r) != r["expected"]]
    several = [r["id"] for r in rows if [r[q] for q in questions].count("так") > 1]
    counts = {c: sum(r["expected"] == c for r in rows) for c in sorted(ANOMALIES)}
    near = {r["near_miss_of"] for r in rows if r["near_miss_of"]}
    reached = {classify(dict(zip(questions, a))) for a in product(("так", "ні", "?"), repeat=len(TREE))}

    print(f"прикладів: {len(rows)}, збігів з очікуваним: {len(rows) - len(wrong)}")
    print("аномалій за класами:", counts)
    print("мають кілька ознак, вирішує порядок запитань:", ", ".join(several))
    print("можливі мітки:", ", ".join(sorted(reached)))
    ok = not wrong and near == ANOMALIES and min(counts.values()) >= 3 and ANOMALIES <= reached
    if not ok:
        print("ПОМИЛКА: розбіжності", wrong, "| без схожого прикладу", ANOMALIES - near)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
