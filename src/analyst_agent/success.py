"""Did the answer help? Measured from what people do next, not from a benchmark.

The goal in one sentence: **a correct, easy-to-read answer, without having to ask again.** For every
answer this module decides, from facts that are already there, which of these happened:

    success               the person said so, or built the next question on the answer
    correctness_failure   no answer, "wrong", or they asked again and the new result is different
    trust_failure         "not clear", or they asked again and got the same result: the number was
                          right the first time, the way it was shown was not
    unknown               silence. Not counted as a success
    open                  too early to say

Three steps, each a plain function with tests and no model call:

1. ``Signature``       what a query asks for, whatever its spelling
2. ``follow_up``       is the new question the old one again, a correction, a drill-down or new?
3. ``compare_results`` same numbers, same numbers in another shape, or different?

The rules and their reasons are in docs/success-metric.md. They are rules, not truth: until about
200 real conversations are labelled by hand and agree (``agreement``), the numbers are a signal.

    python -m analyst_agent.success report                  # the last 30 days
    python -m analyst_agent.success sample labels.csv       # answers to label by hand
    python -m analyst_agent.success agreement labels.csv    # can the automatic labels be trusted?
"""

from __future__ import annotations

import csv
import json
import math
import random
import re
import sys
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from difflib import SequenceMatcher
from pathlib import Path

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

WINDOW_TURNS = 3  # a question is compared with the last 3 of the same person
WINDOW = timedelta(minutes=15)  # and not with older ones
DOUBLE_CLICK = timedelta(seconds=5)  # the same text again this fast is one question sent twice
SIMILAR_TEXT = 0.85
HELPFUL, WRONG, UNCLEAR = "helpful", "wrong", "unclear"
LABELS = ("success", "correctness_failure", "trust_failure", "unknown", "open")

_CORRECTION = re.compile(
    r"^\s*(no|nope|non)\b[\s,.!:]|\bi mean(t)?\b|\bnot what i asked\b|\b(that|this|it)('s| is) "
    r"(wrong|incorrect|not right)\b|\bare you sure\b|\bje (veux|voulais) dire\b|\bc'est faux\b"
    r"|\bce n'est pas (ça|cela|correct|juste)\b|\b(t'es|tu es|vous êtes) sûre?\b",
    re.IGNORECASE,
)

# ------------------------------------------------------------------------- 1. signature


@dataclass(frozen=True)
class Signature:
    """What a query asks for. Two spellings of one question have the same signature."""

    tables: frozenset[str] = frozenset()
    measures: frozenset[str] = frozenset()  # what is computed: sum(quantity * unit_price)
    filters: frozenset[str] = frozenset()  # with their values
    groups: frozenset[str] = frozenset()  # with the time grain: month(order_date)
    limit: str = ""  # top 5 is another question than top 10
    values: frozenset[str] = frozenset()  # every literal of the filters

    def to_dict(self) -> dict:
        return {k: sorted(v) if isinstance(v, frozenset) else v for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, data: dict) -> Signature:
        return cls(**{k: frozenset(v) if isinstance(v, list) else v for k, v in data.items()})


_GRAINS = {"%Y": "year", "%Y-%m": "month", "%m": "month_of_year", "%Y-%m-%d": "day",
           "YYYY": "year", "YYYY-MM": "month", "YYYY-MM-DD": "day"}


def signature(sql: str, dialect: str = "sqlite") -> Signature | None:
    """None for an empty or unreadable query."""
    if not (sql or "").strip():
        return None
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except SqlglotError:
        return None
    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    tables = {t.name.lower() for t in tree.find_all(exp.Table)} - ctes
    names = {}  # output names of subqueries and their meaning, innermost first
    for select in reversed(list(tree.find_all(exp.Select))):
        for item in select.selects:
            if isinstance(item, exp.Alias) and not isinstance(item.this, exp.Column):
                names.setdefault(item.alias.lower(), _text(item.this, {}))
    measures, filters, groups, values = set(), set(), set(), set()
    for select in tree.find_all(exp.Select):
        aliases = {i.alias.lower(): i.this for i in select.selects if isinstance(i, exp.Alias)}
        for item in select.selects:
            if item.find(exp.AggFunc):
                measures.add(_text(item.unalias(), names))
        where, having = select.args.get("where"), select.args.get("having")
        tests = [c for part in (where, having) if part is not None for c in _conjuncts(part.this)]
        for join in select.args.get("joins") or []:
            if join.args.get("on") is not None:
                tests += [t for t in _conjuncts(join.args["on"]) if not _joins_columns(t)]
        for test in tests:
            filters.add(_text(test, names))
            values |= {v.this.lower() for v in test.find_all(exp.Literal)}
        group = select.args.get("group")
        for key in group.expressions if group is not None else []:
            if isinstance(key, exp.Literal) and not key.is_string:
                position = int(key.this) - 1
                key = select.selects[position].unalias() if position < len(select.selects) else key
            elif isinstance(key, exp.Column) and not key.table:
                key = aliases.get(key.name.lower(), key)
            groups.add(_text(key, names))
    outer = tree.find(exp.Select)
    if not measures and outer is not None:  # a list: what is listed is what was asked
        measures = {_text(i.unalias(), names) for i in outer.selects}
    limit = tree.args.get("limit")
    return Signature(frozenset(tables), frozenset(measures), frozenset(filters), frozenset(groups),
                     limit.expression.sql() if limit is not None and limit.expression else "",
                     frozenset(values))


def _conjuncts(node: exp.Expression) -> list[exp.Expression]:
    node = node.unnest()
    return [t.unnest() for t in node.flatten()] if isinstance(node, exp.And) else [node]


def _joins_columns(test: exp.Expression) -> bool:
    return isinstance(test, exp.EQ) and all(
        isinstance(side, exp.Column) for side in (test.left, test.right))


def _text(node: exp.Expression, names: dict[str, str]) -> str:
    """One spelling for an expression: no aliases, no table names, operands in a fixed order."""
    grain = _time_grain(node, names)
    if grain:
        return grain
    if isinstance(node, exp.Paren | exp.Round | exp.Cast | exp.Alias):  # how it is shown
        return _text(node.this, names)
    if isinstance(node, exp.Column):
        return names.get(node.name.lower(), node.name.lower())
    if isinstance(node, exp.Literal):
        return node.this.lower()
    if isinstance(node, exp.Star):
        return "*"
    if isinstance(node, exp.In) and len(node.expressions) == 1:
        node = exp.EQ(this=node.this.copy(), expression=node.expressions[0].copy())
    flipped = {exp.GT: exp.LT, exp.GTE: exp.LTE}
    if type(node) in flipped:
        node = flipped[type(node)](this=node.expression.copy(), expression=node.this.copy())
    children = [_text(c, names) for c in node.iter_expressions()]
    if isinstance(node, exp.Mul | exp.Add | exp.EQ | exp.NEQ | exp.And | exp.Or):
        children.sort()
    if isinstance(node, exp.Mul):
        children = [c for c in children if c not in ("1", "1.0", "100", "100.0")] or children
        if len(children) == 1:
            return children[0]
    name = node.name.lower() if isinstance(node, exp.Anonymous) else type(node).__name__.lower()
    return f"{name}({', '.join(children)})"


def _time_grain(node: exp.Expression, names: dict[str, str]) -> str | None:
    """strftime('%Y-%m', d), date_trunc('month', d), to_char(d, 'YYYY-MM') -> month(d)."""
    unit = None
    if isinstance(node, exp.TimeToStr | exp.ToChar):
        unit = _GRAINS.get(str(node.args["format"].name)) if node.args.get("format") else None
    elif isinstance(node, exp.DateTrunc | exp.TimestampTrunc):
        unit = node.args["unit"].name.lower()
    elif isinstance(node, exp.Extract):
        unit = node.name.lower()
    elif isinstance(node, exp.Year):
        unit = "year"
    if unit is None:
        return None
    column = next(node.find_all(exp.Column), None)
    return f"{unit}({_text(column, names)})" if column is not None else None


# ------------------------------------------------------------------------- 2. follow-ups


@dataclass
class Turn:
    """One question and what came out. `result` is kept only while it can still be compared."""

    id: str
    at: datetime
    actor: str
    question: str
    status: str = "ok"
    sql: str = ""
    dialect: str = "sqlite"
    signature: Signature | None = None
    result: dict | None = None  # {"columns", "rows", "truncated"}
    kind: str = "new"  # new | duplicate | correction | rephrase | drill_down
    follows: str | None = None  # the earlier turn this one comes back to
    comparison: str | None = None  # same | same_other_shape | different | unknown
    feedback: str | None = None  # helpful | wrong | unclear

    def __post_init__(self):
        if self.signature is None:
            self.signature = signature(self.sql, self.dialect)


def similar(one: str, other: str) -> float:
    """0 to 1, for the same words in another order too."""
    a, b = (" ".join(re.findall(r"\w+", t.lower())) for t in (one, other))
    in_order = SequenceMatcher(None, a, b).ratio()
    return max(in_order, SequenceMatcher(None, *(" ".join(sorted(t.split())) for t in (a, b)))
               .ratio())


def follow_up(new: Turn, earlier: list[Turn]) -> tuple[str, Turn | None]:
    """(kind, the turn it comes back to). `earlier`: the same person's turns, newest last."""
    recent = [t for t in earlier if new.at - t.at <= WINDOW and t.kind != "duplicate"]
    recent = recent[-WINDOW_TURNS:]
    if not recent:
        return "new", None
    last = recent[-1]
    if new.at - last.at <= DOUBLE_CLICK and new.question.strip() == last.question.strip():
        return "duplicate", last
    if _CORRECTION.search(new.question):
        return "correction", last
    for turn in reversed(recent):
        if _asks_the_same(new, turn):
            return "rephrase", turn
    for turn in reversed(recent):
        if _drills_down(new.signature, turn.signature):
            return "drill_down", turn
    return "new", None


def _asks_the_same(new: Turn, old: Turn) -> bool:
    """The same signature. Or nearly the same words with the same values: when the first query was
    wrong, the second one looks different although the question did not change."""
    if new.signature is None or old.signature is None:
        return similar(new.question, old.question) >= SIMILAR_TEXT and (
            _numbers(new.question) == _numbers(old.question))
    if new.signature == old.signature:
        return True
    return (similar(new.question, old.question) >= SIMILAR_TEXT
            and _names(new.question) == _names(old.question)
            and new.signature.limit == old.signature.limit)


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+", text))


def _names(text: str) -> set[str]:
    """Numbers and capitalised words after the first: 2024, France. Changing one is a new
    question, however similar the sentence looks."""
    words = re.findall(r"\w+", text)
    return _numbers(text) | {w.lower() for w in words[1:] if w[0].isupper() and w != "I"}


def _drills_down(new: Signature | None, old: Signature | None) -> bool:
    """Same subject, with a filter or a grouping added: the answer was good enough to go on."""
    if new is None or old is None or not (
        old.measures <= new.measures and old.tables <= new.tables
    ):
        return False
    more = new.filters > old.filters or new.groups > old.groups
    return more and new.filters >= old.filters and new.groups >= old.groups


# ------------------------------------------------------------------- 3. the same result?


def compare_results(old: dict | None, new: dict | None, old_sql: str = "", new_sql: str = "",
                    dialect: str = "sqlite") -> str:
    """'same', 'same_other_shape', 'different', or 'unknown' when there is nothing to compare.

    Rows are matched on their keys (what the query groups by), never on their position. Numbers
    are compared at the precision of the less precise side, and 0.12 equals 12 (%)."""
    if not old or not new or old.get("truncated") or new.get("truncated"):
        return "unknown"
    a, b = _split(old, old_sql, dialect), _split(new, new_sql, dialect)
    if not a[2] and not b[2]:
        return "same"
    found = _same_rows(a, b) or _same_numbers(a, b)
    return found or "different"


def _split(result: dict, sql: str, dialect: str) -> tuple[list[int], list[int], list[list]]:
    """(key columns, measure columns, rows). With a readable query, a column is a measure when
    it is aggregated. Otherwise: numbers are measures, except ids and years."""
    rows = [[_cell(v) for v in row] for row in result.get("rows", [])]
    columns = [str(c).lower() for c in result.get("columns", [])]
    measures = None
    if sql:
        try:
            select = sqlglot.parse_one(sql, read=dialect).find(exp.Select)
            items = select.selects if select is not None else []
            if len(items) == len(columns) and any(i.find(exp.AggFunc) for i in items):
                measures = [i for i, item in enumerate(items) if item.find(exp.AggFunc)]
        except SqlglotError:
            pass
    if measures is None:
        measures = [
            i for i, name in enumerate(columns)
            if not re.search(r"(^|_)(id|year|month|day)$", name)
            and any(isinstance(r[i], float) for r in rows)
            and all(r[i] is None or isinstance(r[i], float) for r in rows)
        ]
    return [i for i in range(len(columns)) if i not in measures], measures, rows


def _cell(value):
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int | float):
        return float(value)
    text = str(value).strip().casefold()
    return re.sub(r"[t ]00:00:00(\.0+)?(\+00:00)?$", "", text)


def close(one, other) -> bool:
    """Equal at the precision of the side that shows less."""
    if not isinstance(one, float) or not isinstance(other, float):
        return one == other
    if one == other:
        return True
    shown = min(_decimals(one), _decimals(other))
    if round(one, shown) != round(other, shown) and abs(one - other) > 0.5 * 10**-shown + 1e-9:
        return False
    # whole numbers: 1234 may be 1234.4, but 1 is not 1.4
    return shown > 0 or abs(one - other) <= 0.005 * max(abs(one), abs(other))


def _decimals(value: float) -> int:
    text = f"{value:.6f}".rstrip("0")
    return len(text) - text.index(".") - 1


def _same_rows(a, b) -> str | None:
    (a_keys, a_measures, a_rows), (b_keys, b_measures, b_rows) = a, b
    if len(a_rows) != len(b_rows):
        return None
    if len(a_keys) > len(b_keys):
        (a_keys, a_measures, a_rows), (b_keys, b_measures, b_rows) = b, a
    pairs, free = [], list(b_keys)  # which key column of the other side is this one?
    for i in a_keys:
        wanted = sorted(map(repr, (r[i] for r in a_rows)))
        match = next((j for j in free if sorted(map(repr, (r[j] for r in b_rows))) == wanted), None)
        if match is None:
            return None
        pairs.append((i, match))
        free.remove(match)
    by_key = {tuple(r[j] for _, j in pairs): r for r in b_rows}
    if len(by_key) != len(b_rows):  # no column tells the rows apart: compare them in order
        joined = list(zip(a_rows, b_rows, strict=True))
        if any(x[i] != y[j] for x, y in joined for i, j in pairs):
            return None
    else:
        joined = [(r, by_key.get(tuple(r[i] for i, _ in pairs))) for r in a_rows]
        if any(other is None for _, other in joined):
            return None
    scaled, unused = False, list(b_measures)
    small, large, flip = (a_measures, b_measures, False)
    if len(a_measures) > len(b_measures):
        small, large, flip, unused = b_measures, a_measures, True, list(a_measures)
    if not small and large:
        return None
    for i in small:
        for factor in (1.0, 100.0, 0.01):
            match = next((j for j in unused if all(
                _scaled_close((y if flip else x)[i], (x if flip else y)[j], factor)
                for x, y in joined)), None)
            if match is not None:
                unused.remove(match)
                scaled = scaled or factor != 1.0
                break
        else:
            return None
    in_order = all(x is not None and y is b_rows[n] for n, (x, y) in enumerate(joined))
    plain = not scaled and not unused and not free and in_order
    return "same" if plain else "same_other_shape"


def _scaled_close(one, other, factor: float) -> bool:
    if factor != 1.0 and isinstance(one, float) and isinstance(other, float):
        if min(abs(one), abs(other)) > 1.0:  # a share and its percentage, not 3 and 300
            return False
        return close(one * factor, other) or close(one, other / factor)
    return close(one, other)


def _same_numbers(a, b) -> str | None:
    """One wide row against several rows: the same numbers, turned on their side."""
    numbers = [sorted(r[i] for r in rows for i in measures if r[i] is not None)
               for _, measures, rows in (a, b)]
    shapes = {len(a[2]), len(b[2])}
    if 1 in shapes and len(shapes) == 2 and len(numbers[0]) == len(numbers[1]) > 1 and all(
        close(x, y) for x, y in zip(*numbers, strict=True)
    ):
        return "same_other_shape"
    return None


# ----------------------------------------------------------------------------- labels


def add_turn(new: Turn, earlier: list[Turn]) -> Turn:
    """Fill in how the new turn relates to the earlier ones."""
    new.kind, old = follow_up(new, earlier)
    if old is not None:
        new.follows = old.id
        if new.kind in ("rephrase", "correction"):
            new.comparison = compare_results(old.result, new.result, old.sql, new.sql, new.dialect)
    return new


def label(turn: Turn, later: list[Turn], now: datetime) -> str:
    """What became of an answer. `later`: the same person's next turns, oldest first."""
    if turn.status != "ok":
        return "correctness_failure"  # the person has no answer
    if turn.feedback in (WRONG, UNCLEAR, HELPFUL):  # what people say beats what we guess
        return {WRONG: "correctness_failure", UNCLEAR: "trust_failure",
                HELPFUL: "success"}[turn.feedback]
    for after in later:
        if after.follows != turn.id:
            continue
        if after.kind in ("rephrase", "correction"):
            if after.comparison in ("same", "same_other_shape"):
                return "trust_failure"
            return "correctness_failure" if after.comparison == "different" else "unknown"
        if after.kind == "drill_down":
            return "success"
    passed = sum(1 for t in later if t.kind != "duplicate") >= WINDOW_TURNS
    return "unknown" if passed or now - turn.at > WINDOW else "open"


def interval(hits: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 95% interval of a share."""
    if not total:
        return 0.0, 1.0
    p = hits / total
    middle = p + z * z / (2 * total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    scale = 1 + z * z / total
    return max((middle - half) / scale, 0.0), min((middle + half) / scale, 1.0)


def labelled(turns: list[Turn], now: datetime | None = None) -> list[tuple[Turn, str]]:
    """Every answer with its label. Questions sent twice by accident are left out."""
    now = now or datetime.now(UTC)
    people: dict[str, list[Turn]] = {}
    for turn in sorted(turns, key=lambda t: t.at):
        people.setdefault(turn.actor, []).append(turn)
    return [(turn, label(turn, own[i + 1:], now)) for own in people.values()
            for i, turn in enumerate(own) if turn.kind != "duplicate"]


def report(turns: list[Turn], now: datetime | None = None) -> dict:
    """The numbers for one page. `without_asking_again` is the headline: of the answers that had
    their chance to fail, the share nobody had to ask again. It is an upper limit, because the
    silent ones are in it; `confirmed` only counts the answers somebody used or praised."""
    counts = dict.fromkeys(LABELS, 0)
    for _, name in labelled(turns, now):
        counts[name] += 1
    closed = sum(counts.values()) - counts["open"]
    failed = counts["correctness_failure"] + counts["trust_failure"]

    def share(hits: int) -> dict:
        low, high = interval(hits, closed)
        return {"count": hits, "of": closed, "share": round(hits / closed, 3) if closed else None,
                "interval": [round(low, 3), round(high, 3)]}

    return {
        "answers": sum(counts.values()),
        "labels": counts,
        "without_asking_again": share(closed - failed),
        "confirmed": share(counts["success"]),
        "validated": False,
        "note": "Automatic labels. They have not been checked against conversations labelled by "
                "hand yet, so read them as a signal (docs/success-metric.md).",
    }


# ------------------------------------------------------------- can the labels be trusted?


@dataclass
class Agreement:
    conversations: int
    trust_precision: tuple[int, int] = (0, 0)  # right, out of what the program called trust
    failure_recall: tuple[int, int] = (0, 0)  # found, out of the correctness failures by hand
    failure_rates: tuple[float, float] = (0.0, 0.0)  # by the program, by hand
    problems: list[str] = field(default_factory=list)

    @property
    def trusted(self) -> bool:
        return not self.problems


def agreement(pairs: list[tuple[str, str]]) -> Agreement:
    """`pairs`: (automatic label, label by hand). The automatic ones may stand in for the hand
    when all four hold:

    * at least 200 answers were labelled by hand;
    * of the answers called a trust failure, 90% are (lower end of the interval): calling a wrong
      number "only badly shown" is the most dangerous mistake here;
    * 90% of the real correctness failures are found;
    * the failure rate is within 2 points of the one by hand."""
    trust = [hand for auto, hand in pairs if auto == "trust_failure"]
    wrong = [auto for auto, hand in pairs if hand == "correctness_failure"]
    failures = {"trust_failure", "correctness_failure"}
    n = len(pairs)
    rates = tuple(sum(p[i] in failures for p in pairs) / n if n else 0.0 for i in (0, 1))
    out = Agreement(n, (trust.count("trust_failure"), len(trust)),
                    (wrong.count("correctness_failure"), len(wrong)), rates)
    if n < 200:
        out.problems.append(f"{n} answers labelled by hand, 200 needed")
    if interval(*out.trust_precision)[0] < 0.9:
        out.problems.append("trust failures: precision is not surely above 90%")
    if not wrong or len(wrong) * 0.9 > out.failure_recall[0]:
        out.problems.append("correctness failures: fewer than 90% found")
    if abs(rates[0] - rates[1]) > 0.02:
        out.problems.append("the failure rate is more than 2 points off")
    return out


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not (argv == ["report"] or (len(argv) == 2 and argv[0] in ("sample", "agreement"))):
        print("usage: python -m analyst_agent.success report | sample FILE | agreement FILE",
              file=sys.stderr)
        return 2
    if argv[0] == "agreement":
        with Path(argv[1]).open(encoding="utf-8", newline="") as file:
            rows = [r for r in csv.DictReader(file) if r["by_hand"].strip()]
        unknown = {r["by_hand"].strip() for r in rows} - set(LABELS)
        if unknown:
            print(f"Unknown labels: {sorted(unknown)}. Use {', '.join(LABELS[:4])}.",
                  file=sys.stderr)
            return 2
        result = agreement([(r["automatic"], r["by_hand"].strip()) for r in rows])
        print(json.dumps(asdict(result) | {"trusted": result.trusted}, indent=2))
        return 0 if result.trusted else 1

    from dotenv import load_dotenv

    from analyst_agent.store import ROOT, AppStore

    load_dotenv(ROOT / ".env")
    store = AppStore.from_env()
    try:
        turns = store.turns()
    finally:
        store.close()
    if argv[0] == "report":
        print(json.dumps(report(turns), indent=2))
        return 0
    answers = [(t, name) for t, name in labelled(turns) if name != "open"]
    random.Random(0).shuffle(answers)
    with Path(argv[1]).open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "at", "question", "sql", "automatic", "by_hand"])
        for turn, name in answers[:200]:
            writer.writerow([turn.id, turn.at.isoformat(), turn.question, turn.sql, name, ""])
    print(f"{min(len(answers), 200)} answers written to {argv[1]}. Fill in by_hand.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
