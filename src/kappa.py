"""Крок 5б: узгодженість двох анотаторів на пілоті.

Запуск: uv run src/kappa.py [файл_1.csv файл_2.csv]
Без аргументів читає data/labeled/pilot/annotator_1.csv і annotator_2.csv.
Поруч зберігає disagreements.csv для обговорення розбіжностей.

Рішення ухвалено до розмітки: поріг 0,7 перевіряємо за κ Коена на 6 категоріях
(п'ять класів аномалій і «не аномалія»).
"""

import csv
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score

from decision_tree import ANOMALIES, TREE, classify

ROOT = Path(__file__).resolve().parent.parent
PILOT = ROOT / "data" / "labeled" / "pilot"
THRESHOLD = 0.7
OTHER = "не аномалія"
TRAINING = {"K0303"}  # розібрано з анотатором 1 як приклад, тому в κ не враховуємо
QUESTIONS = [q for q, _ in TREE]


def read(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = {r["id"]: r for r in csv.DictReader(f)}
    empty = [i for i, r in rows.items() if not r["label"]]
    if empty:
        raise SystemExit(f"{path.name}: без мітки {len(empty)} з {len(rows)}: {', '.join(empty[:10])}")
    for i, r in rows.items():
        if classify(r) != r["label"]:
            raise SystemExit(f"{path.name}, {i}: мітка «{r['label']}» не відповідає відповідям за деревом")
    return rows


def kappa(a, b) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # коли обидва поставили одну мітку на все, κ не визначена
        return float(cohen_kappa_score(a, b))


def interval(a, b, times: int = 2000) -> tuple[float, float]:
    """95% довірчий інтервал: перевибірка прикладів із поверненням."""
    a, b, rng = np.array(a), np.array(b), np.random.default_rng(42)
    values = [kappa(a[i], b[i]) for i in (rng.integers(0, len(a), len(a)) for _ in range(times))]
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return float(low), float(high)


def first_split(x: dict, y: dict) -> str:
    """Перше запитання дерева, на якому відповіді розійшлися."""
    return next(q for q in QUESTIONS if x[q] != y[q])


def main(files: list[Path] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    paths = files or [Path(p) for p in sys.argv[1:]] or [PILOT / "annotator_1.csv", PILOT / "annotator_2.csv"]
    missing = [str(p) for p in paths if not p.exists()]
    if len(paths) != 2 or missing:
        raise SystemExit("Потрібні файли обох анотаторів. Немає: " + (", ".join(missing) or "вкажіть рівно два файли"))
    first, second = map(read, paths)
    extra = second.keys() - first.keys()
    if extra:
        raise SystemExit(f"У другому файлі є трипли, яких немає в першому: {len(extra)}")
    ids = sorted(second.keys() - TRAINING)  # другий анотатор може розмічати лише частину
    full = [first[i]["label"] for i in ids], [second[i]["label"] for i in ids]
    six = [[x if x in ANOMALIES else OTHER for x in side] for side in full]
    two = [[x != OTHER for x in side] for side in six]

    print(f"триплів: {len(ids)}, навчальних вилучено: {len(second) - len(ids)}\n")
    print(f"{'':38}{'збіг':>6}{'κ':>7}   95% інтервал")
    for name, (a, b) in (("6 категорій (вирішальна)", six), ("9 міток", full), ("аномалія чи ні", two)):
        low, high = interval(a, b)
        same = np.mean([x == y for x, y in zip(a, b)])
        print(f"{name:38}{same:6.0%}{kappa(a, b):7.2f}   {low:.2f}–{high:.2f}")

    print("\nКожен клас проти решти:")
    for name in sorted(ANOMALIES) + [OTHER]:
        a, b = ([x == name for x in side] for side in six)
        print(f"  {name:20} анотатор 1: {sum(a):3}  анотатор 2: {sum(b):3}  обидва: {sum(x and y for x, y in zip(a, b)):3}  κ {kappa(a, b):.2f}")

    print("\nНе змогли відповісти («недостатньо даних»):", *(side.count("недостатньо даних") for side in full))

    differ = [i for i in ids if first[i]["label"] != second[i]["label"]]
    print(f"\nРозбіжностей у мітках: {len(differ)}")
    for q, n in Counter(first_split(first[i], second[i]) for i in differ).most_common():
        print(f"  {q:16} {n}")
    for pair, n in Counter((first[i]["label"], second[i]["label"]) for i in differ).most_common(10):
        print(f"  {n:3}  {pair[0]} / {pair[1]}")

    save(paths[0].with_name("disagreements.csv"), differ, first, second)
    result = kappa(*six)
    print(f"\nκ = {result:.2f}: " + ("поріг 0,7 досягнуто"
                                     if result >= THRESHOLD else "поріг 0,7 не досягнуто, уточніть таксономію (крок 3)"))
    low, high = interval(*six)
    if low < THRESHOLD <= high:
        print(f"Поріг 0,7 лежить усередині 95% інтервалу {low:.2f}–{high:.2f}, тож висновок на {len(ids)} триплах неостаточний")
    return 0


def save(path: Path, differ: list[str], first: dict, second: dict) -> None:
    with (ROOT / "data" / "candidates.csv").open(encoding="utf-8-sig", newline="") as f:
        triples = {r["id"]: r for r in csv.DictReader(f)}
    fields = ["id", "subject", "predicate", "object", "label_1", "label_2", "split_at", "note_1", "note_2",
              "agreed_label", "reason"]
    agreed = {}
    if path.exists():  # повторний запуск не стирає вже узгоджених міток
        with path.open(encoding="utf-8-sig", newline="") as f:
            agreed = {r["id"]: (r["agreed_label"], r["reason"]) for r in csv.DictReader(f)}
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(f, fields)
        out.writeheader()
        for i in differ:
            t, a, b = triples.get(i, {}), first[i], second[i]
            label, reason = agreed.get(i, ("", ""))
            out.writerow(dict(id=i, subject=t.get("subject_label"), predicate=t.get("predicate_label"),
                              object=t.get("object_label"), label_1=a["label"], label_2=b["label"],
                              split_at=first_split(a, b), note_1=a["note"], note_2=b["note"],
                              agreed_label=label, reason=reason))
    print("для обговорення:", path)


if __name__ == "__main__":
    sys.exit(main())
