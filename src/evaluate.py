"""Крок 9: метрики базових методів на тестовій частині.

Запуск: uv run src/evaluate.py
Читає results/predictions/test і data/split/test_labels.csv, записує results/metrics:
  detection.csv  чи знайдено аномалію, байдуже якого класу: precision, recall, F1 з 95% інтервалами
  by_class.csv   чи правильно названо клас: precision, recall, F1 кожного класу і середнє за класами
  matrix.csv     матриця «метод × клас»: частка аномалій класу, які метод знайшов і правильно назвав
  confusion.csv  справжній клас × передбачений клас, кількість триплів
  false_alarms.csv  як часто метод позначає нормальні трипли, окремо природні кандидати й випадкова вибірка

Як читати поділ на природні й синтетичні. Синтетичні приклади майже всі є аномаліями, тож окремо від
справжніх нормальних триплів precision для них не має змісту. Тому обидві групи аномалій порівнюємо
з тими самими нормальними триплами: recall різний, а хибні спрацювання спільні.
"""

import sys

import numpy as np

import split
from build_candidates import OUT
from context import NORMAL, ORDER, RESULTS
from make_full import table, write

METRICS = RESULTS.parent / "metrics"
SECOND = split.DATASET.parent / "labeled" / "full" / "labels_second.csv"
METHODS = ["shacl_official", "shacl_own", "owl_official", "owl_own", "type_stats"]
TIMES = 2000


def load() -> dict[str, np.ndarray]:
    """Колонки тесту як масиви. Перед цим звіряємо, що поділ і відповіді методів цілі."""
    if split.main():
        raise SystemExit("Поділ змінився")
    test = [a | b for a, b in zip(table(split.FILES[1]), table(split.FILES[2]), strict=True)]
    ids = [r["id"] for r in test]
    group = split.groups(table(split.DATASET), {c["id"]: c for c in table(OUT)})
    second = {r["id"]: split.category(r) for r in table(SECOND)}
    data = dict(truth=[split.category(r) for r in test], origin=[r["origin"] for r in test], kg=[r["kg"] for r in test],
                second=[second.get(i, "") for i in ids], group=np.unique([group[i] for i in ids], return_inverse=True)[1])
    for m in METHODS:
        rows = table(RESULTS / "test" / f"{m}.csv")
        if [r["id"] for r in rows] != ids:
            raise SystemExit(f"{m}: склад або порядок триплів не такий, як у test.csv")
        data[m] = [r["prediction"] for r in rows]
    data["позначити все"] = [""] * len(ids)  # для порівняння: метод, який кожен трипл називає аномалією
    return {k: np.array(v) for k, v in data.items()}


def scores(tp, fp, fn) -> dict[str, np.ndarray]:
    """Якщо метод нічого не позначив, precision не визначена, а F1 дорівнює нулю."""
    tp, fp, fn = (np.asarray(x, dtype=float) for x in (tp, fp, fn))
    with np.errstate(invalid="ignore", divide="ignore"):
        return dict(precision=tp / (tp + fp), recall=tp / (tp + fn), f1=2 * tp / (2 * tp + fp + fn))


def measure(real: np.ndarray, flagged: np.ndarray, used: np.ndarray, weights: np.ndarray, group: np.ndarray) -> tuple[dict, dict]:
    """Кількості й метрики для вибраних триплів. Інтервал: 2000 перевибірок цілих груп пов'язаних триплів."""
    parts = [real & flagged & used, ~real & flagged & used, real & ~flagged & used]
    per_group = np.stack([np.bincount(group, x, weights.shape[1]) for x in parts])
    tp, fp, fn = per_group.sum(axis=1)
    result = {k: float(v) for k, v in scores(tp, fp, fn).items()}
    again = scores(*(per_group @ weights.T))
    line = dict(anomalies=int(tp + fn), flagged=int(tp + fp), correct=int(tp))
    for k, v in result.items():
        found = again[k][~np.isnan(again[k])]
        low, high = np.percentile(found, [2.5, 97.5]) if len(found) and not np.isnan(v) else (np.nan, np.nan)
        line |= {k: v, f"{k}_low": low, f"{k}_high": high}
    return line, again


def rounded(rows: list[dict]) -> list[dict]:
    return [{k: ("" if np.isnan(v) else f"{v:.4f}") if isinstance(v, float) else v for k, v in r.items()} for r in rows]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    d = load()
    truth, group = d["truth"], d["group"]
    real, synthetic, everything = truth != NORMAL, d["origin"] == "синтетичний", np.ones(len(truth), bool)
    count = group.max() + 1
    weights = np.random.default_rng(42).multinomial(count, np.full(count, 1 / count), TIMES)
    twice = d["second"] != ""
    # Нормальні трипли однакові для природних і синтетичних аномалій
    views = {"усі": (everything, truth), "природні": (~(real & synthetic), truth), "синтетичні": (~(real & ~synthetic), truth),
             "Wikidata": (d["kg"] == "Wikidata", truth), "DBpedia": (d["kg"] == "DBpedia", truth),
             "двічі розмічені": (twice, truth), "двічі розмічені, мітки другої людини": (twice, d["second"])}

    detection, by_class = [], []
    for view, (used, labels) in views.items():
        for m in [*METHODS, "позначити все"]:
            line, _ = measure(labels != NORMAL, d[m] != NORMAL, used, weights, group)
            detection.append(dict(subset=view, method=m, triples=int(used.sum())) | line)
        for m in METHODS:
            f1 = []
            for c in ORDER:
                line, again = measure(labels == c, d[m] == c, used, weights, group)
                found = (labels == c) & used
                line["found_any_class"] = float((d[m][found] != NORMAL).mean()) if found.any() else np.nan
                by_class.append({"subset": view, "method": m, "class": c} | line)
                if line["anomalies"]:  # класу, якого в групі немає, в середньому не враховуємо (у DBpedia немає кіл)
                    f1.append((line["f1"], again["f1"]))
            low, high = np.nanpercentile(np.nanmean([x for _, x in f1], axis=0), [2.5, 97.5])
            by_class.append({"subset": view, "method": m, "class": "середнє"} | dict.fromkeys(line, "")
                            | dict(f1=float(np.mean([x for x, _ in f1])), f1_low=float(low), f1_high=float(high)))

    matrix = []
    for view in ("усі", "природні", "синтетичні"):
        counts = {r["class"]: r["anomalies"] for r in by_class if r["subset"] == view and r["method"] == METHODS[0]}
        matrix.append({"subset": view, "method": "кількість аномалій"} | {c: counts[c] for c in ORDER} | {"macro_f1": ""})
        for m in METHODS:
            rows = {r["class"]: r for r in by_class if r["subset"] == view and r["method"] == m}
            matrix.append(dict(subset=view, method=m) | {c: rows[c]["recall"] for c in ORDER} | dict(macro_f1=rows["середнє"]["f1"]))
    confusion = [{"method": m, "truth": t} | {p: int(((truth == t) & (d[m] == p)).sum()) for p in [*ORDER, NORMAL]}
                 for m in METHODS for t in [*ORDER, NORMAL]]

    # Природних кандидатів відібрали правила, схожі на наші, а випадкові трипли – ні, тому рахуємо їх окремо
    alarms = []
    for m in METHODS:
        for origin in ("природний", "випадковий"):
            normal = ~real & (d["origin"] == origin)
            wrong = int((normal & (d[m] != NORMAL)).sum())
            alarms.append(dict(method=m, origin=origin, normal=int(normal.sum()), flagged=wrong, rate=wrong / int(normal.sum())))

    METRICS.mkdir(exist_ok=True)
    for name, rows in dict(false_alarms=alarms, detection=detection, by_class=by_class, matrix=matrix, confusion=confusion).items():
        write(METRICS / f"{name}.csv", rounded(rows))

    show = lambda r, k: "   –           " if np.isnan(r[k]) else f"{r[k]:.2f} ({r[k + '_low']:.2f}–{r[k + '_high']:.2f})"
    for view in views:
        print(f"\n{view}: чи знайдено аномалію\n  {'метод':16}{'триплів':>8}{'аном.':>7}{'познач.':>8}{'прав.':>7}   {'precision':17}{'recall':17}F1")
        for r in (r for r in detection if r["subset"] == view):
            print(f"  {r['method']:16}{r['triples']:8}{r['anomalies']:7}{r['flagged']:8}{r['correct']:7}   "
                  + "".join(f"{show(r, k):17}" for k in ("precision", "recall", "f1")))
    print(f"\nматриця «метод × клас», recall\n  {'':29}" + "".join(f"{c:>17}" for c in ORDER) + f"{'середнє F1':>13}")
    for r in matrix:
        cell = lambda k, width: f"{r[k]:{width}.2f}" if isinstance(r[k], float) else f"{r[k]:>{width}}"
        print(f"  {r['subset']:11}{r['method']:18}" + "".join(cell(c, 17) for c in ORDER) + cell("macro_f1", 13))
    print("\nхибні спрацювання на нормальних триплах")
    for r in alarms:
        print(f"  {r['method']:16}{r['origin']:12}{r['flagged']:4} з {r['normal']:4}  {r['rate']:.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
