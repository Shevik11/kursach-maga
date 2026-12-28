"""Крок 6б: κ на спільній частині та підсумковий набір.

Запуск: uv run src/build_dataset.py
Читає з data/labeled/full: check_1.csv … check_5.csv (рішення автора щодо міток ШІ) і second.csv (друга людина),
а також 50 карток пілоту, які розмітили обоє.
Пише data/labeled/full/disagreements.csv. Коли в ньому заповнено всі agreed_label, збирає data/dataset.csv.
"""

import sys
from collections import Counter
from datetime import datetime
from statistics import median

import kappa
import make_pilot as mp
from build_candidates import OUT
from decision_tree import ANOMALIES, TREE
from make_full import CHECK_FORMS, FULL, table, write

DATASET = mp.ROOT / "data" / "dataset.csv"
LABELS = {"норма", "недостатньо даних", *(label for _, label in TREE)}
COLUMNS = ["id", "kg", "subject", "subject_label", "subject_desc", "subject_types", "predicate", "predicate_label",
           "object", "object_label", "object_desc", "object_types", "in_domain", "origin"]


def pace(name: str, rows: dict) -> None:
    """Скільки часу пішло на картку: у роботі треба описати, як саме перевіряли."""
    times = sorted(datetime.fromisoformat(r["answered_at"].replace("Z", "+00:00")) for r in rows.values())
    gaps = [(b - a).total_seconds() for a, b in zip(times, times[1:])]
    print(f"  {name}: карток {len(rows)}, медіана {median(gaps):.0f} с, швидше 3 с: {sum(g < 3 for g in gaps)}")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    needed = [FULL / f"check_{i + 1}.csv" for i in range(CHECK_FORMS)] + [FULL / "second.csv"]
    missing = [p.name for p in needed if not p.exists()]
    if missing:
        raise SystemExit("Ще немає файлів: " + ", ".join(missing))
    selection = {r["id"]: r for r in table(FULL / "selection.csv")}
    pilot = {i for i, r in selection.items() if r["pilot_agreed"] == "так"}

    print("темп роботи:")
    author, second = {}, {}
    for path in needed:
        rows = kappa.read(path)
        pace(path.name, rows)
        (second if path.name == "second.csv" else author).update(rows)
    checked = {i for i in selection if i not in pilot}
    if set(author) != checked or set(second) != {i for i in checked if selection[i]["second"] == "так"}:
        raise SystemExit("Набір карток у файлах не збігається з selection.csv")
    changed = Counter((r["ai_label"], r["label"]) for r in author.values() if r["ai_label"] != r["label"])
    print(f"автор змінив міток ШІ: {sum(changed.values())} з {len(author)}")
    for (old, new), n in changed.most_common(10):
        print(f"  {n:3}  {old} → {new}")

    first_pilot, second_pilot = (kappa.read(mp.PILOT / f"annotator_{x}.csv") for x in ("1", "2_human"))
    fields = ["id", *kappa.QUESTIONS, "label", "note", "answered_at"]
    for name, rows in (("labels_first.csv", author | {i: first_pilot[i] for i in pilot}),
                       ("labels_second.csv", second | second_pilot)):
        write(FULL / name, [{k: rows[i][k] for k in fields} for i in sorted(rows)])
    print()
    kappa.main([FULL / "labels_first.csv", FULL / "labels_second.csv"])

    discussed = {r["id"]: r["agreed_label"] for r in table(mp.PILOT / "disagreements.csv")}  # узгоджено на кроці 5
    agreed = {r["id"]: r["agreed_label"] for r in table(FULL / "disagreements.csv")} | discussed
    empty = [i for i, label in agreed.items() if label not in LABELS]
    if empty:
        raise SystemExit(f"\nНабір ще не зібрано: заповніть agreed_label у disagreements.csv для {len(empty)} триплів: "
                         + ", ".join(empty[:10]))
    first = first_pilot | author  # мітка кроку 6 новіша за пілотну
    result = []
    for c in table(OUT):
        i = c["id"]
        if i not in selection:
            continue
        label = agreed.get(i) or first[i]["label"]
        how = "узгоджено після розбіжності" if i in discussed else \
            "розбіжність, вирішив автор" if i in agreed else \
            "дві розмітки збіглися" if i in second or i in pilot else \
            "мітка ШІ, прийнята автором" if author[i]["label"] == author[i]["ai_label"] else "автор змінив мітку ШІ"
        result.append({k: c[k] for k in COLUMNS} | dict(label=label, anomaly="так" if label in ANOMALIES else "ні", label_source=how))
    write(DATASET, result)
    print(f"\n{DATASET.name}: {len(result)}", dict(Counter(r["label"] for r in result)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
