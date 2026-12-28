"""Крок 7: поділ набору на налаштування (20%) і тест (80%).

Запуск: uv run src/split.py
Перший запуск створює data/split, наступні лише перевіряють, що поділ не змінився.
  tune.csv         приклади з мітками, на них налаштовуємо правила й пороги
  test.csv         приклади без міток, лише їх отримують методи
  test_labels.csv  відповіді до test.csv, їх читає лише підрахунок метрик
  checksum.txt     контрольна сума складу й міток обох частин

Пов'язані трипли завжди в одній частині, інакше правило можна підігнати під тестову сутність.
"""

import hashlib
import re
import sys
import warnings
from collections import Counter, defaultdict

from sklearn.model_selection import StratifiedGroupKFold

from build_candidates import OUT
from build_dataset import DATASET
from decision_tree import ANOMALIES
from make_full import table, write

SPLIT = DATASET.parent / "split"
FILES = [SPLIT / name for name in ("tune.csv", "test.csv", "test_labels.csv")]
CHECKSUM = SPLIT / "checksum.txt"
SEED = 7
HIDDEN = ["label", "anomaly", "label_source", "origin"]  # origin теж підказка: синтетичні приклади майже всі є аномаліями
# У цих шаблонах заміну взято з короткого списку: Шекспір, Рим, «річка»
SHORT_LISTS = {"син_давній_розробник", "син_хибний_тип", "син_місце_замість_об'єкта"}


def category(r: dict) -> str:
    return r["label"] if r["label"] in ANOMALIES else "не аномалія"


def groups(rows: list[dict], candidates: dict) -> dict[str, str]:
    """id трипла → id групи. Групу утворюють спільний суб'єкт, посилання, однакова назва чи однакова заміна."""
    parent = {r["id"]: r["id"] for r in rows}

    def root(x: str) -> str:
        while parent[x] != x:
            x = parent[x]
        return x

    by_subject = defaultdict(list)
    for r in rows:
        by_subject[r["kg"], r["subject"]].append(r["id"])
    shared = defaultdict(list)
    for r in rows:
        c = candidates[r["id"]]
        # Сутності самого трипла й пов'язаних тверджень: решта кола або зворотний зв'язок
        mentioned = {r["subject"], r["object"], *re.findall(r"Q\d+", c["context"] + " " + c["original"])}
        if r["predicate"] in ("P31", "rdf:type") and c["suspected"] != "ієрархії":
            mentioned = {r["subject"]}  # спільний клас «software» не робить дві програми пов'язаними
        for entity in mentioned:
            for other in by_subject.get((r["kg"], entity), []):
                parent[root(r["id"])] = root(other)
        shared["назва", r["subject_label"].split(" (")[0].strip().lower()].append(r["id"])
        if c["rule"] in SHORT_LISTS:
            shared["заміна", r["object_label"].lower()].append(r["id"])
    for ids in shared.values():
        for i in ids[1:]:
            parent[root(i)] = root(ids[0])
    # Назва групи – найменший id: корінь залежить від порядку перебору множин, а він щоразу інший
    smallest = {}
    for i in sorted(parent):
        smallest.setdefault(root(i), i)
    return {i: smallest[root(i)] for i in parent}


def deviation(chosen: list[dict], rows: list[dict]) -> float:
    """Найбільше відхилення частки класу від 20%."""
    part, whole = Counter(map(category, chosen)), Counter(map(category, rows))
    return max(abs(part[k] / whole[k] - 0.2) for k in whole)


def checksum(parts: dict[str, list[dict]]) -> str:
    """Рахуємо зі змісту, а не з байтів файлу: git може змінити кінці рядків."""
    lines = sorted(f"{part}|{r['id']}|{r['label']}" for part, rows in parts.items() for r in rows)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def report(parts: dict[str, list[dict]]) -> None:
    tune, test = parts["tune"], parts["test"]
    print(f"налаштування {len(tune)}, тест {len(test)}, частка налаштування {len(tune) / (len(tune) + len(test)):.1%}\n")
    views = {
        "клас": category,
        "походження": lambda r: r["origin"],
        "граф": lambda r: r["kg"],
        "друга людина": lambda r: "ні" if r["label_source"] in ("мітка ШІ, прийнята автором", "автор змінив мітку ШІ") else "так",
    }
    for name, key in views.items():
        a, b = Counter(map(key, tune)), Counter(map(key, test))
        print(f"{name:32}{'налашт.':>8}{'тест':>8}{'частка':>9}")
        for k in sorted(a | b, key=lambda k: -(a[k] + b[k])):
            print(f"  {k:30}{a[k]:8}{b[k]:8}{a[k] / (a[k] + b[k]):9.0%}")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    rows = table(DATASET)
    if any(p.exists() for p in [*FILES, CHECKSUM]):
        missing = [p.name for p in [*FILES, CHECKSUM] if not p.exists()]
        if missing:
            raise SystemExit("Поділ пошкоджено, немає файлів: " + ", ".join(missing))
        labels = {r["id"]: r for r in table(FILES[2])}
        parts = {"tune": table(FILES[0]), "test": [r | labels[r["id"]] for r in table(FILES[1])]}
        if checksum(parts) != CHECKSUM.read_text(encoding="utf-8").strip():
            raise SystemExit("Склад або мітки частин змінилися після фіксації поділу")
        if {r["id"]: r["label"] for part in parts.values() for r in part} != {r["id"]: r["label"] for r in rows}:
            raise SystemExit("Мітки в data/dataset.csv відрізняються від зафіксованих у data/split")
        print("поділ уже зафіксовано, зміст не змінився")
        report(parts)
        return 0

    group = groups(rows, {c["id"]: c for c in table(OUT)})
    sizes = Counter(Counter(group.values()).values())
    print("розмір групи → кількість груп:", dict(sorted(sizes.items())))
    strata = [f"{r['label']}|{r['origin']}|{r['kg']}" for r in rows]
    warnings.filterwarnings("ignore", message="The least populated class")  # рідкісні поєднання ознак не розділити порівну
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(rows, strata, [group[r["id"]] for r in rows])
    # З п'яти п'ятих частин беремо ту, де пропорції класів найближчі до 20%. Результатів методів на цей момент немає.
    fifths = [{rows[n]["id"] for n in fold} for _, fold in folds]
    chosen = min(fifths, key=lambda ids: deviation([r for r in rows if r["id"] in ids], rows))
    parts = {"tune": [r for r in rows if r["id"] in chosen], "test": [r for r in rows if r["id"] not in chosen]}
    SPLIT.mkdir(exist_ok=True)
    write(FILES[0], parts["tune"])
    write(FILES[1], [{k: v for k, v in r.items() if k not in HIDDEN} for r in parts["test"]])
    write(FILES[2], [{k: r[k] for k in ["id", *HIDDEN]} for r in parts["test"]])
    CHECKSUM.write_text(checksum(parts) + "\n", encoding="utf-8")
    report(parts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
