"""Minimum group size: totals about people, never about a handful of them.

For a role with ``min_group_size: 5`` every number has to describe at least five different people.
"Revenue by city" is fine until a city has one customer: then it is that customer's spending.

``protect`` rewrites the query before it runs. Each place where rows about people are turned into a
total gets ``HAVING COUNT(DISTINCT customer_id) >= 5``, so the database never returns a small group.
What cannot be protected that way is refused, with a reason the SQL writer can act on:

* rows about single people in the answer;
* MIN, MAX and lists, which hand out one person's value;
* picking a person or an order by its id, directly or through a made-up id column;
* arithmetic that can switch single people on and off inside a SUM (rounding, division, CASE with
  several branches). A simple SUM(CASE WHEN ... ELSE 0 END) works, with its own count.

It is an allow-list: a construct that is not understood is refused.

What it does not stop: a patient user who subtracts two allowed totals ("all of March" minus "March
without the 3rd"). No rule on single queries can, see docs/security.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from analyst_agent.access import Link

SAFE_AGGREGATES = (exp.Count, exp.Sum, exp.Avg)
PER_PERSON_AGGREGATES = (*SAFE_AGGREGATES, exp.Min, exp.Max)
# Casts that do not round, so they cannot be used as a threshold.
EXACT_TYPES = {exp.DataType.Type.DECIMAL, exp.DataType.Type.DOUBLE, exp.DataType.Type.FLOAT}


class GroupSizeError(ValueError):
    """The query could show data about too few people. The message is for the SQL writer."""


@dataclass
class Relation:
    """What one table or subquery holds. `people` False: nothing in it is about one person."""

    people: bool = False
    subjects: set[str] = field(default_factory=set)  # columns that hold the person's own id
    ids: set[str] = field(default_factory=set)  # other id columns, unchanged from their table
    marked: set[str] = field(default_factory=set)  # columns computed in a way that is not plain
    link: str | None = None  # a table that only reaches the person through this column


def protect(sql: str, dialect: str, size: int, people: dict[str, Link],
            identifiers: frozenset[str]) -> str:
    """The query with its groups held to `size` people. Raises GroupSizeError."""
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except SqlglotError:
        raise GroupSizeError("The query could not be checked.") from None
    if not any(t.name.lower() in people for t in tree.find_all(exp.Table)):
        return sql
    _Protector(size, people, identifiers, tree).query(tree, {})
    return tree.sql(dialect=dialect)


class _Protector:
    def __init__(self, size: int, people: dict[str, Link], identifiers: frozenset[str],
                 top: exp.Expression):
        self.size, self.people, self.identifiers = size, people, identifiers
        self.top = top.unnest()  # the part whose rows are the answer

    # ------------------------------------------------------------------ relations
    def query(self, node: exp.Expression, known: dict[str, Relation]) -> Relation:
        while isinstance(node, exp.Subquery) and not node.args.get("with_"):
            node = node.this
        with_ = node.args.get("with_")
        if with_ is not None:
            known = dict(known)
            for cte in with_.expressions:
                if with_.args.get("recursive") or cte.args["alias"].args.get("columns"):
                    raise GroupSizeError("Use a plain WITH name AS (SELECT ...), not recursive and "
                                         "without a column list.")
                known[cte.alias.lower()] = self.query(cte.this, known)
        if isinstance(node, exp.SetOperation):
            if any(self.query(side, known).people for side in (node.left, node.right)):
                raise GroupSizeError("Aggregate each part of a UNION, INTERSECT or EXCEPT.")
            return Relation()
        if not isinstance(node, exp.Select):
            raise GroupSizeError("Write the query as a plain SELECT.")
        return self.select(node, known)

    def source(self, node: exp.Expression, known: dict[str, Relation]) -> Relation:
        """What one item of FROM holds."""
        alias = node.args.get("alias")
        if alias is not None and alias.args.get("columns"):
            raise GroupSizeError("Do not rename the columns of a table in FROM.")
        if node.args.get("joins") or node.args.get("laterals") or node.args.get("sample"):
            raise GroupSizeError("Write plain joins, without parentheses or sampling.")
        if isinstance(node, exp.Subquery):
            return self.query(node.this, known)
        if not (isinstance(node, exp.Table) and isinstance(node.this, exp.Identifier)):
            raise GroupSizeError("Only tables and subqueries can be used in FROM.")
        name = node.name.lower()
        if name in known and not node.args.get("db"):
            return known[name]
        rule = self.people.get(name)
        if rule is None:
            return Relation()
        subjects = set() if rule.table else {rule.column}
        return Relation(True, subjects, set(self.identifiers) - subjects,
                        link=rule.column if rule.table else None)

    def select(self, node: exp.Select, known: dict[str, Relation]) -> Relation:
        joins = node.args.get("joins") or []
        from_ = node.args.get("from_")
        if node.args.get("laterals"):
            raise GroupSizeError("LATERAL is not available for this role.")
        sources: dict[str, Relation] = {}
        for item in ([from_.this] if from_ is not None else []) + [j.this for j in joins]:
            name = item.alias_or_name.lower()
            if name in sources:
                raise GroupSizeError("Give every table in FROM its own alias.")
            sources[name] = self.source(item, known)
        self.subqueries(node, sources, known)
        if not any(s.people for s in sources.values()):
            return Relation()

        for join in joins:
            if join.side not in ("", "LEFT") or join.method or join.kind not in (
                "", "INNER", "CROSS", "OUTER"
            ):
                raise GroupSizeError("Use JOIN or LEFT JOIN for this role.")
        for key in ("windows", "qualify", "connect", "match", "pivots", "sample"):
            if node.args.get(key):
                raise GroupSizeError(f"{key.upper()} is not available for this role.")
        distinct = node.args.get("distinct")
        if distinct is not None and distinct.args.get("on"):
            raise GroupSizeError("DISTINCT ON is not available for this role.")

        self.write_out_names(node)
        self.id_uses(node, sources)
        group = node.args.get("group")
        keys = list(group.expressions) if group is not None else []
        grouped = group is not None or any(
            self.own(a, node) for p in self.parts(node) for a in _aggregates(p)
        )
        if not grouped or any(self.is_subject(k, sources) for k in keys):
            return self.per_person(node, sources, grouped)
        counts = self.people_to_count(node, joins, sources)
        self.totals(node, keys, {c for s in sources.values() for c in s.marked}, counts)
        for who, present in counts:
            node.having(self.enough(who, present), copy=False)
        return Relation()

    def enough(self, who: exp.Column, condition: exp.Expression | None) -> exp.Expression:
        """COUNT(DISTINCT person) >= size, over the rows where the condition holds."""
        person = who.copy()
        if condition is not None:
            person = exp.Case(ifs=[exp.If(this=condition.copy(), true=person)])
        return exp.GTE(this=exp.Count(this=exp.Distinct(expressions=[person])),
                       expression=exp.Literal.number(self.size))

    # ------------------------------------------------------------ one row per person
    def per_person(self, node: exp.Select, sources: dict[str, Relation],
                   grouped: bool) -> Relation:
        """Fine inside a query, for example each customer's revenue before they are counted.
        Remembers which columns are ids and which were not computed in a plain way."""
        if node is self.top:
            raise GroupSizeError(
                f"This role only gets totals about at least {self.size} people. Aggregate the "
                "rows (COUNT, SUM, AVG with GROUP BY) instead of listing single people or orders."
            )
        if any(node.args.get(k) for k in ("limit", "offset", "fetch")):
            raise GroupSizeError("LIMIT only works on totals for this role.")
        if any(self.own(w, node) for w in node.find_all(exp.Window)):
            raise GroupSizeError("Window functions only work on totals for this role.")
        marked = {c for s in sources.values() for c in s.marked}
        out = Relation(True)
        for item in node.selects:
            inner, name = item.unalias(), item.alias_or_name.lower()
            if item.is_star:
                if grouped or len(sources) > 1:
                    raise GroupSizeError("Name the columns you need instead of SELECT *.")
                only = next(iter(sources.values()))
                out.subjects |= only.subjects
                out.ids |= only.ids
                out.marked |= only.marked
            elif self.is_subject(inner, sources):
                out.subjects.add(name)
            elif isinstance(inner, exp.Column) and name == inner.name.lower() and (
                self.is_id(inner, sources)
            ):
                out.ids.add(name)
            elif not _plain(inner, marked):
                out.marked.add(name)
        if not out.subjects:
            wanted = sorted({c for s in sources.values() for c in s.subjects})
            raise GroupSizeError(
                "Keep the id of the person in the inner query (in SELECT, and in GROUP BY when "
                f"it has one): {', '.join(wanted) or 'join the table that has it'}. "
                "To keep or drop people, write customer_id IN (SELECT customer_id ...)."
            )
        return out

    # ------------------------------------------------------------------- totals
    def totals(self, node, keys, marked, counts) -> None:
        for part in self.parts(node):
            for agg in _aggregates(part):
                if self.own(agg, node):
                    self.total(agg, marked, counts)
        names = {i.alias.lower() for i in node.selects if isinstance(i, exp.Alias)}
        for part in self.parts(node):  # SQLite would pick one person's value for a loose column
            for column in part.find_all(exp.Column, exp.Star):
                if (not self.own(column, node) or isinstance(column.parent, exp.Column)
                        or _inside_aggregate(column, node)):
                    continue
                by_name = (isinstance(part, exp.Order) and isinstance(column, exp.Column)
                           and not column.table and column.name.lower() in names)
                if not by_name and not _covered(column, node, keys):
                    raise GroupSizeError(f"{column.sql()!r} has to be in GROUP BY or aggregated.")

    def total(self, agg: exp.AggFunc, marked: set[str], counts: list) -> None:
        """Check one aggregate. A conditional one is shown only if the condition holds for
        enough people: SUM(CASE WHEN status = 'cancelled' ...) describes the cancellers."""
        if not isinstance(agg, SAFE_AGGREGATES):
            raise GroupSizeError("Use COUNT, SUM or AVG. MIN, MAX and lists show the value of one "
                                 "person.")
        argument, holder, condition = agg.this, agg, None
        if isinstance(agg.parent, exp.Filter):
            holder, condition = agg.parent, agg.parent.expression.this
        if isinstance(argument, exp.Distinct):
            if not isinstance(agg, exp.Count) or len(argument.expressions) != 1:
                raise GroupSizeError("DISTINCT only works as COUNT(DISTINCT column).")
            argument = argument.expressions[0]
        if isinstance(argument, exp.Case):
            branches, default = argument.args["ifs"], argument.args.get("default")
            zero = isinstance(default, exp.Literal) and not default.is_string and not float(
                default.this) and not isinstance(agg, exp.Count)
            if condition is not None or argument.this is not None or len(branches) != 1 or not (
                default is None or isinstance(default, exp.Null) or zero
            ):
                raise GroupSizeError("Use one WHEN with ELSE 0 inside an aggregate, or GROUP BY.")
            condition, argument = branches[0].this, branches[0].args["true"]
        if argument is not None and not isinstance(argument, exp.Star) and not (
            _plain(argument, marked)
        ):
            raise GroupSizeError("Only columns with +, - and * can be aggregated. Use WHERE or "
                                 "GROUP BY for conditions, and ROUND outside the aggregate.")
        if condition is not None:
            tests = [self.enough(who, condition if present is None else exp.and_(
                condition.copy(), present.copy())) for who, present in counts]
            holder.replace(exp.Case(ifs=[exp.If(this=exp.and_(*tests), true=holder.copy())]))

    # ------------------------------------------------------------- ids and subqueries
    def is_subject(self, node: exp.Expression, sources: dict[str, Relation]) -> bool:
        return self._from(node, sources, lambda s: s.subjects)

    def is_id(self, node: exp.Expression, sources: dict[str, Relation]) -> bool:
        """A real id column, not one that a subquery made up under the same name."""
        return self._from(node, sources, lambda s: s.subjects | s.ids)

    @staticmethod
    def _from(node, sources, columns) -> bool:
        if not isinstance(node, exp.Column):
            return False
        name, table = node.name.lower(), node.table.lower()
        if table:
            return table in sources and name in columns(sources[table])
        # Without a table: a second source with this name would be an ambiguous column
        return any(name in columns(s) for s in sources.values())

    def id_uses(self, node: exp.Select, sources: dict[str, Relation]) -> None:
        """An id may be listed, counted, grouped by, joined to another id or tested for NULL."""
        for column in node.find_all(exp.Column):
            if column.name.lower() not in self.identifiers or not self.own(column, node):
                continue
            parent = column.parent
            while isinstance(parent, exp.Paren | exp.Distinct | exp.Ordered):
                parent = parent.parent
            if isinstance(parent, exp.Count | exp.Group | exp.Order | exp.Select | exp.Is) or (
                isinstance(parent, exp.Alias) and isinstance(parent.parent, exp.Select)
            ):
                continue
            if isinstance(parent, exp.EQ) and all(
                self.is_id(side.unnest(), sources) for side in (parent.left, parent.right)
            ):
                continue
            if isinstance(parent, exp.In) and parent.args.get("query") is not None:
                continue  # checked in subqueries()
            raise GroupSizeError(f"{column.name!r} can be joined, counted or grouped by, but not "
                                 "compared with a value: that would pick out single people.")
        names = list(sources)
        for i, join in enumerate(node.args.get("joins") or [], start=1):
            for used in join.args.get("using") or []:
                name = used.name.lower()
                if name in self.identifiers and not (
                    self.is_id(exp.column(name, names[i]), sources)
                    and any(self.is_id(exp.column(name, n), sources) for n in names[:i])
                ):
                    raise GroupSizeError(f"Join {name!r} to the same id of another table.")

    def subqueries(self, node, sources, known) -> None:
        """Subqueries outside FROM: a total is fine, rows about people only as `id IN (...)`."""
        where = node.args.get("where")
        for query in list(node.find_all(exp.Select, exp.SetOperation)):
            if query is node or not self.own(query, node) or self._in_from(query, node):
                continue
            inside = {t.alias_or_name.lower() for t in query.find_all(exp.Table, exp.Subquery)}
            if any(s.people for s in sources.values()) and any(
                c.table and c.table.lower() in sources and c.table.lower() not in inside
                for c in query.find_all(exp.Column)
            ):
                raise GroupSizeError("Use customer_id IN (SELECT customer_id ...) or a JOIN "
                                     "instead of a subquery that looks at the outer row.")
            relation = self.query(query, known)
            holder = query.parent
            while isinstance(holder, exp.Subquery | exp.Paren):
                holder = holder.parent
            column = holder.this.unnest() if isinstance(holder, exp.In) else None
            is_id = isinstance(column, exp.Column) and column.name.lower() in self.identifiers
            if not relation.people:
                if is_id:  # customer_id IN (SELECT product_id ...) would pick people by number
                    raise GroupSizeError(f"Compare {column.name!r} with the same id of a table "
                                         "about people.")
                continue
            outputs = [s.alias_or_name.lower() for s in query.selects]
            if not (
                self.is_subject(column, sources) and len(outputs) == 1
                and outputs[0] in relation.subjects
                and holder.find_ancestor(exp.Where, exp.Select) is where
            ):
                raise GroupSizeError("A subquery about single people only works in WHERE, as "
                                     "customer_id IN (SELECT customer_id ...).")

    def people_to_count(self, node, joins, sources) -> list[tuple[exp.Column, exp.Expression]]:
        """(person, condition) pairs that all need enough people.

        Tables joined on the person's id are about the same person and count once; unrelated
        ones count each. The table behind a LEFT JOIN counts again, over the rows it matched:
        its columns may come from one person in a group of many."""
        names = list(sources)
        leader = {alias: alias for alias in sources}

        def root(alias):
            while leader[alias] != alias:
                alias = leader[alias]
            return alias

        pairs = list(self.equalities(node, joins, names))
        for (a, a_column), (b, b_column) in pairs:
            same = a_column in sources[a].subjects and b_column in sources[b].subjects
            linked = a_column == b_column and (
                (sources[a].link == a_column and b_column in sources[b].ids)
                or (sources[b].link == b_column and a_column in sources[a].ids)
            )
            if same or linked:
                low, high = sorted((root(a), root(b)), key=names.index)
                leader[high] = low

        person = {}  # the column that names the person, for each group of joined tables
        for alias in names:
            if sources[alias].subjects and root(alias) not in person:
                person[root(alias)] = exp.column(sorted(sources[alias].subjects)[0], alias)
        for alias in names:
            if sources[alias].people and root(alias) not in person:
                raise GroupSizeError(
                    f"Join {alias!r} to the table that says which person a row is about "
                    f"(on {sources[alias].link or 'its id'}).")
        counts = [(who, None) for who in person.values()]
        for i, join in enumerate(joins, start=1):
            if join.side != "LEFT":
                continue
            matched = next((side for pair in self.equalities(None, [join], names, i)
                            for side in pair if side[0] == names[i]), None)
            if matched is None:
                raise GroupSizeError("A LEFT JOIN needs ON with column = column.")
            present = exp.Not(this=exp.Is(this=exp.column(matched[1], matched[0]),
                                          expression=exp.Null()))
            counts += [(who, present) for who in person.values()]
        return counts

    @staticmethod
    def equalities(node, joins, names, first=1):
        """((alias, column), (alias, column)) for the equalities that hold for every row.
        `first`: the position in `names` of the first join."""
        where = node.args.get("where") if node is not None else None
        for condition in [where.this if where else None, *(j.args.get("on") for j in joins)]:
            if condition is None:
                continue
            condition = condition.unnest()
            tests = condition.flatten() if isinstance(condition, exp.And) else [condition]
            for test in (t.unnest() for t in tests):
                if not isinstance(test, exp.EQ):
                    continue
                sides = [s.unnest() for s in (test.left, test.right)]
                if all(isinstance(s, exp.Column) and s.table.lower() in names for s in sides):
                    left, right = ((s.table.lower(), s.name.lower()) for s in sides)
                    if left[0] != right[0]:
                        yield left, right
        for i, join in enumerate(joins, start=first):
            for column in join.args.get("using") or []:
                for left in names[:i]:
                    yield (left, column.name.lower()), (names[i], column.name.lower())

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def own(node: exp.Expression, select: exp.Select) -> bool:
        return node.find_ancestor(exp.Select) is select

    @staticmethod
    def parts(node: exp.Select) -> list[exp.Expression]:
        """What is computed from the rows after the filters."""
        return [*node.selects, *(p for k in ("having", "order") if (p := node.args.get(k)))]

    @staticmethod
    def _in_from(query: exp.Expression, node: exp.Select) -> bool:
        """True for a subquery of FROM or WITH, which source() and query() look at."""
        child, parent = query, query.parent
        while parent is not node:
            if isinstance(parent, exp.From | exp.With) or (
                isinstance(parent, exp.Join) and child is parent.this
            ):
                return True
            child, parent = parent, parent.parent
        return False

    @staticmethod
    def write_out_names(node: exp.Select) -> None:
        """Replace positions and output names in GROUP BY and HAVING by what they stand for, so
        that the check and the database read the same thing."""
        named = {i.alias.lower(): i.this for i in node.selects if isinstance(i, exp.Alias)}
        group = node.args.get("group")
        if group is not None:
            if any(group.args.get(k) for k in ("cube", "rollup", "grouping_sets", "all",
                                               "totals")):
                raise GroupSizeError("ROLLUP, CUBE and GROUPING SETS are not available.")
            for key in list(group.expressions):
                if isinstance(key, exp.Literal) and not key.is_string:
                    position = int(key.this) - 1
                    if not 0 <= position < len(node.selects):
                        raise GroupSizeError("GROUP BY has a position that does not exist.")
                    key.replace(node.selects[position].unalias().copy())
                elif isinstance(key, exp.Column) and not key.table and key.name.lower() in named:
                    key.replace(named[key.name.lower()].copy())
        having = node.args.get("having")
        for column in list(having.find_all(exp.Column)) if having is not None else []:
            if not column.table and column.name.lower() in named and (
                column.find_ancestor(exp.AggFunc, exp.Select) is node
            ):
                column.replace(exp.paren(named[column.name.lower()].copy()))


def _is_aggregate(node: exp.Expression) -> bool:
    """SUM(x), but not SUM(x) OVER (...): a window function keeps the rows apart."""
    if not isinstance(node, exp.AggFunc):
        return False
    parent = node.parent
    while isinstance(parent, exp.Filter | exp.IgnoreNulls | exp.RespectNulls | exp.WithinGroup):
        parent = parent.parent
    return not isinstance(parent, exp.Window)


def _aggregates(part: exp.Expression) -> list[exp.AggFunc]:
    return [a for a in part.find_all(exp.AggFunc) if _is_aggregate(a)]


def _inside_aggregate(node: exp.Expression, select: exp.Select) -> bool:
    current = node.parent
    while current is not None and current is not select:
        if _is_aggregate(current.this if isinstance(current, exp.Filter) else current):
            return True
        current = current.parent
    return False


def _covered(column: exp.Expression, select: exp.Select, keys: list[exp.Expression]) -> bool:
    """True when the column is, or sits inside, one of the GROUP BY expressions."""
    current = column
    while current is not None and current is not select:
        if any(_same(current, key) for key in keys):
            return True
        current = current.parent
    return False


def _plain(node: exp.Expression, marked: set[str]) -> bool:
    """Columns and numbers with + - *: nothing that can switch single people on or off."""
    for part in node.walk():
        if isinstance(part, exp.Distinct | exp.Star) and isinstance(part.parent, exp.Count):
            continue
        if isinstance(part, exp.Cast):
            if part.to.this not in EXACT_TYPES or part.to.expressions:
                return False
        elif isinstance(part, exp.Column):
            if part.name.lower() in marked:
                return False
        elif not isinstance(part, exp.Identifier | exp.Literal | exp.Add | exp.Sub | exp.Mul
                            | exp.Paren | exp.Neg | exp.DataType | exp.Coalesce):
            if not isinstance(part, PER_PERSON_AGGREGATES) or not _is_aggregate(part):
                return False
    return True


def _same(one: exp.Expression, other: exp.Expression) -> bool:
    if isinstance(one, exp.Column) and isinstance(other, exp.Column):
        tables = {one.table.lower(), other.table.lower()} - {""}
        return one.name.lower() == other.name.lower() and len(tables) <= 1
    return type(one) is type(other) and one.sql().lower() == other.sql().lower()
