"""Крок 10: причини всіх помилок найкращого методу (SHACL з власними правилами) на тесті.

Запуск: uv run src/error_analysis.py
Кожну причину перевіряємо так: у пам'яті змінюємо лише її і знову запускаємо ті самі правила.
Якщо відповідь змінилася, причину названо правильно. Файли даних, правил і відповідей не змінюються.
Результат: results/errors.csv, усі помилки з причинами. selected=1 – приклади, розібрані в notes.md.
"""

import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

from rdflib import Graph

import context as cx
import shacl_rules as rules
import split
from make_full import table, write

OUT = cx.RESULTS.parent / "errors.csv"
SOFTWARE, LANGUAGE, ORGANISATION, OS = "Q7397", "Q9143", "Q43229", "Q9135"

# Причина → (що змінюємо для перевірки, id помилок)
CAUSES = {
    # пропуски
    "класи надто близькі за змістом": ("замість класу поставлено явно чужий: місто", "K0053 K0070 K0132 K0309 K0395 K0785 K1185 K1187 K1195"),
    "DBpedia не забороняє таке поєднання класів": ("поставлено пару класів, яку DBpedia забороняє", "K0231 K0270 K0569 K0580 K0913"),
    "суб'єкт не записано як програму": ("суб'єкту додано тип «програма»", "K0650 K0855 K1083 K1331 K1442"),
    "значення можливе, але не для цієї програми": ("розмір збільшено в 1000 разів, до понад 1 ТБ", "K0465 K0596 K0991 K1088"),
    "у Wikidata країна й місто є організаціями": ("у місця прибрано клас «організація»", "K0110 K0179 K1408"),
    "у графі бракує даних про об'єкт": ("додано тип об'єкта або рік смерті", "K0578 K0664"),
    "такого правила немає": ("зв'язок зроблено взаємним, для цього правило є", "K0593"),
    # хибні спрацювання
    "у сутності бракує правильного типу": ("додано тип, якого бракує", "K0001 K0148 K0269 K0345 K0437 K0719 K1017 K1027 K1041 K1100 K1200 K1228 K1258 K1317 K1343 K1379 K1420"),
    "давня річ має ще й тип програми": ("прибрано типи програми", "K0184 K0190 K0273 K0851 K0863 K0916 K1119 K1439"),
    "кілька дат, і всі правильні": ("лишено одну дату", "K0523 K0576 K1183"),
    "коло є, але людина визнала трипл нормальним": ("прибрано зворотний зв'язок", "K1300"),
    # не той клас
    "в одному триплі дві помилки": ("одну з помилок прибрано", "K0662 K1146"),
}
SELECTED = set("K0395 K0231 K0855 K1088 K0110 K0578 K0593 K0719 K1343 K0190 K0523 K1300 K0662".split())


def change(case: str, cause: str, r: dict) -> None:
    """Змінює в пам'яті лише те, що названо причиною."""
    subject, obj = cx.facts[r["subject"]], cx.facts[r["object"]]
    under = lambda t, top: top in cx.closure([t], cx.parents)
    without = lambda types, top, spare: [t for t in types if not under(t, top)] or [spare]
    dbpedia = r["kg"] == "DBpedia"
    if cause.startswith("класи надто"):
        r["object"] = "Q515"
    elif cause.startswith("DBpedia"):
        r["object"], r["subject_types"] = "dbo:Place", r["subject_types"] + "; dbo:Agent"
    elif cause.startswith("суб'єкт не"):
        if dbpedia:
            r["subject_types"] += "; dbo:Software"
        else:
            subject["P31"].append(SOFTWARE)
    elif cause.startswith("значення"):
        r["object"] = str(float(r["object"]) * 1000)
    elif cause.startswith("у Wikidata"):
        obj["P31"] = without(obj["P31"], ORGANISATION, "Q34442")
    elif case == "K0578":
        obj["dbo:deathDate"] = ["1821-05-05"]
    elif case == "K0664":
        r["object_types"] = "dbo:Work"
    elif cause.startswith("такого"):
        obj["P144"].append(r["subject"])
    elif cause.startswith("у сутності"):
        if case == "K1317":
            r["subject_types"] += "; dbo:Software"
        elif case == "K1027":
            subject["P31"].append(ORGANISATION)
        elif dbpedia:
            r["object_types"] += "; dbo:Company; dbo:Agent"
        else:
            obj["P31"].append({"P277": LANGUAGE, "P178": ORGANISATION, "P306": OS}[r["predicate"]])
    elif cause.startswith("давня"):
        subject["P31"] = without(subject["P31"], SOFTWARE, "Q11032")
    elif cause.startswith("кілька"):
        subject["P571"] = [r["object"]]
        if r["predicate"] == "P571":
            subject["P577"] = []
    elif case == "K0662":
        subject["P31"] = ["Q5"]
    elif case == "K1146":
        r["subject_types"] += "; dbo:Software"


def own_answers(rows: list[dict], cut: tuple = ()) -> dict[str, str]:
    """Відповіді готових правил в одному процесі: зміни в пам'яті інші процеси не бачать.

    cut – трипли з колом, у яких прибираємо зворотний зв'язок «підклас».
    """
    data = rules.data_graph(rows)
    for r in cut:
        data.remove((rules.node("Wikidata", r["object"]), rules.F["P279"], rules.node("Wikidata", r["subject"])))
    found = {name: rules.check(rows, Graph().parse(cx.RULES / name), data) for name in ("official.ttl", "own.ttl")}
    both, typed = defaultdict(list), {r["id"]: r for r in rows}
    for case, results in found["official.ttl"].items():  # ті самі умови, що й у shacl_rules.run
        r = typed[case]
        for label, message in results:
            side = "object" if "тип значення" in message or "об'єкт має" in message else "subject"
            known = side == "object" and cx.is_literal(r) or rules.types_of(r, side)
            if not message.startswith(rules.REPLACED) and (label != "domain/range" or known):
                both[case].append((label, message))
    for case, results in found["own.ttl"].items():
        both[case] += results
    return {case: label for case, (label, *_) in rules.answer(both).items()}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    truth = {r["id"]: r for r in table(split.FILES[2])}
    given = {r["id"]: r for r in table(cx.RESULTS / "test" / "shacl_own.csv")}
    statistics = {r["id"]: r["prediction"] for r in table(cx.RESULTS / "test" / "type_stats.csv")}
    wrong = {i for i in truth if split.category(truth[i]) != given[i]["prediction"]}
    cause_of = {i: cause for cause, (_, ids) in CAUSES.items() for i in ids.split()}
    if set(cause_of) != wrong:
        raise SystemExit(f"Список причин не збігається з помилками: {sorted(set(cause_of) ^ wrong)}")
    rows = {r["id"]: r for r in cx.load("test") if r["id"] in wrong}
    original = {i: dict(r) for i, r in rows.items()}
    with ProcessPoolExecutor(1) as pool:  # перевірка без змін іде паралельно
        unchanged = pool.submit(own_answers, list(original.values()))
        for i, r in rows.items():
            change(i, cause_of[i], r)
        after = own_answers(list(rows.values()), tuple(rows[i] for i in wrong if cause_of[i].startswith("коло")))
        before = unchanged.result()
    if bad := [i for i in wrong if before.get(i, cx.NORMAL) != given[i]["prediction"]]:
        raise SystemExit(f"Без змін правила відповідають не так, як на кроці 8: {bad}")

    out = []
    for i in sorted(wrong, key=lambda i: (list(CAUSES).index(cause_of[i]), i)):
        r, real, said = original[i], split.category(truth[i]), given[i]["prediction"]
        kind = "пропуск" if said == cx.NORMAL else "хибне спрацювання" if real == cx.NORMAL else "не той клас"
        out.append(dict(id=i, kind=kind, kg=r["kg"], origin=truth[i]["origin"], subject=r["subject_label"], predicate=r["predicate"],
                        object=r["object_label"] or r["object"], label=truth[i]["label"], prediction=said, reason=given[i]["reason"],
                        type_stats=statistics[i], cause=cause_of[i], check=CAUSES[cause_of[i]][0],
                        after_check=after.get(i, cx.NORMAL), confirmed=int(after.get(i, cx.NORMAL) != said), selected=int(i in SELECTED)))
    write(OUT, out)
    for (kind, cause), n in Counter((r["kind"], r["cause"]) for r in out).items():
        print(f"{kind:18} {n:3}  {cause}")
    print(f"помилок {len(out)}, причину підтверджено для {sum(r['confirmed'] for r in out)}")
    if left := [(r["id"], r["after_check"]) for r in out if not r["confirmed"]]:
        print("не підтверджено:", left)
    return 0


if __name__ == "__main__":
    sys.exit(main())
