"""Крок 8: запуск базових методів.

Запуск:
  uv run src/run_methods.py tune   налаштування: передбачення для tune.csv і звіт про них
  uv run src/run_methods.py test   передбачення для test.csv, без жодних метрик: їх рахує крок 9
Результат: results/predictions/<частина>/<метод>.csv з колонками id, prediction, score, reason.
"""

import sys
from collections import Counter

import context as cx


def report(name: str, answers: dict, labels: dict) -> None:
    """Лише для tune: precision і recall кожного класу, хибні спрацювання й пропуски."""
    predicted = {i: answers.get(i, (cx.NORMAL, 0, ""))[0] for i in labels}
    truth = {i: l if l in cx.ANOMALIES else cx.NORMAL for i, l in labels.items()}
    hit = sum(predicted[i] != cx.NORMAL and truth[i] != cx.NORMAL for i in labels)
    flagged, real = sum(p != cx.NORMAL for p in predicted.values()), sum(t != cx.NORMAL for t in truth.values())
    print(f"\n{name}: позначено {flagged}, з них аномалій {hit}, усього аномалій {real}")
    for c in cx.ORDER:
        both = sum(predicted[i] == c == truth[i] for i in labels)
        print(f"  {c:18} позначено {sum(p == c for p in predicted.values()):3}  правильно {both:3}  є {sum(t == c for t in truth.values()):3}")
    wrong = Counter((answers[i][2], truth[i]) for i in labels if i in answers and predicted[i] != truth[i])
    for (reason, t), n in wrong.most_common(12):
        print(f"    {n:2} × «{reason[:90]}», а насправді {t}")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    if part not in ("tune", "test"):
        raise SystemExit("Вкажіть частину: tune або test")
    import owl_reasoner
    import shacl_rules
    import type_stats
    rows = cx.load(part)
    methods = {}
    for module in (shacl_rules, owl_reasoner, type_stats):
        methods |= module.run(rows)
    for name, answers in methods.items():
        cx.save(part, name, rows, answers)
        print(f"{part}/{name}.csv: {len(rows)} рядків, позначено аномаліями {sum(a[0] != cx.NORMAL for a in answers.values())}")
    if part == "tune":
        labels = {r["id"]: r["label"] for r in cx.table(cx.FILES[0])}
        for name, answers in methods.items():
            report(name, answers, labels)
    return 0


if __name__ == "__main__":
    sys.exit(main())
