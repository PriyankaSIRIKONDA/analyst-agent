"""Who may do what: roles, table permissions, personal data and human approval.

The database role already guarantees that nothing can be written. This module decides what one
person may *read* through the agent, whatever the model writes:

* which tools (queries, documents) and which tables a role can use,
* whether personal data is masked for it,
* which rows of those tables (access.py: Postgres enforces it), and how many people an answer has to
  be about at least (small_groups.py),
* which queries wait for a human before they run.

It checks the parsed SQL, not the prompt, so a model that was talked into something still cannot
step outside the role. Masking alone would not be enough: ``replace(email, '@', '#')`` no longer
looks like an address. So a role without personal data may *list* a personal column (it comes out
as ``[hidden]``) or *count* it, and any other use of it is refused: filters, joins, sorting,
functions, subqueries, whole-row references.

The model never sees personal data, whatever the role: rows are masked before they reach it. A
role that may see personal data gets the real values in the rows of the answer.

Built-in roles (ROLES_PATH points to a JSON file that adds or replaces some):

    demo      public visitors: every table, personal data masked
    analyst   the default: the same, for people with a key
    manager   sees personal data, after an approval
    admin     sees personal data, approves queries and corrections, reads the audit log
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from analyst_agent.access import AccessError, Rules, Scope, make_scope
from analyst_agent.pii import DEFAULT_PII_COLUMNS, has_pii, mask_rows
from analyst_agent.small_groups import GroupSizeError, protect

DEFAULT_ROLE = "analyst"
ALL = "*"


class PolicyError(ValueError):
    """The query is outside the role. The message goes back to the model and to the user."""


@dataclass(frozen=True)
class Role:
    name: str
    tables: tuple[str, ...] = (ALL,)  # table names, or "*" for all of them
    documents: bool = True  # may search the company documents
    see_personal_data: bool = False
    approve: bool = False  # may approve other people's queries
    admin: bool = False  # may review corrections and read the audit log
    # When a query waits for a human:
    approval_for_personal_data: bool = True  # it returns personal data (see_personal_data only)
    approval_tables: tuple[str, ...] = ()  # it reads one of these tables
    approval_cost: float | None = 100_000.0  # Postgres planner cost above this; None: never
    # Which rows, and how few people an answer may be about (access.py, small_groups.py):
    rows: Scope = field(default_factory=dict)  # {"country": ("France",)}; empty: every row
    min_group_size: int = 0  # 5: only totals about at least five people

    def allows_table(self, table: str) -> bool:
        return ALL in self.tables or table.lower() in {t.lower() for t in self.tables}


BUILT_IN = {
    r.name: r
    for r in (
        Role("demo"),
        Role("analyst"),
        Role("manager", see_personal_data=True),
        Role("admin", see_personal_data=True, approve=True, admin=True,
             approval_for_personal_data=False, approval_cost=None),
    )
}


@dataclass(frozen=True)
class Catalog:
    """What the policy knows about the database: every table, and where personal data is."""

    tables: frozenset[str]  # every table, also the ones the role may not read
    personal: dict[str, frozenset[str]]  # described table -> its personal columns, lowercase

    def may_hold_personal_data(self, table: str) -> bool:
        """True for a table that was not described: unknown counts as sensitive."""
        return bool(self.personal.get(table.lower(), {"?"}))


@dataclass(frozen=True)
class Verdict:
    """What an allowed query returns and touches."""

    tables: tuple[str, ...]
    hidden_columns: frozenset[int]  # output positions that hold personal data
    hidden_names: frozenset[str]  # output names that do (for SELECT *)
    hide_all: bool = False  # personal data is transformed, so any column may hold it
    sql: str = ""  # the query to run: the one checked, with its small groups left out

    @property
    def personal(self) -> bool:
        return bool(self.hidden_columns or self.hidden_names or self.hide_all)


@dataclass(frozen=True)
class Policy:
    roles: dict[str, Role] = field(default_factory=lambda: dict(BUILT_IN))
    pii_columns: frozenset[str] = DEFAULT_PII_COLUMNS
    rules: Rules = field(default_factory=Rules)  # how tables are tied to rows and people

    def __post_init__(self):
        for role in self.roles.values():  # a limit that cannot be applied stops the start
            unknown = set(role.rows) - set(self.rules.rows)
            if unknown:
                raise AccessError(f"Role {role.name!r} is limited by {sorted(unknown)}, which the "
                                  "access rules (ACCESS_RULES_PATH) do not define.")
            if role.min_group_size and not self.rules.people:
                raise AccessError(f"Role {role.name!r} has a min_group_size, but the access rules "
                                  "do not say which tables hold people.")

    @classmethod
    def from_env(cls, root: Path | None = None) -> Policy:
        """ROLES_PATH: JSON ``{"role": {field: value}}``. PII_COLUMNS: extra names, comma-separated.

        A role in the file starts from the built-in one of that name, else from `analyst`."""
        roles = dict(BUILT_IN)
        path = os.getenv("ROLES_PATH")
        if path:
            target = Path(path) if Path(path).is_absolute() or root is None else root / path
            for name, settings in json.loads(target.read_text("utf-8")).items():
                roles[name] = make_role(name, settings, roles.get(name, BUILT_IN[DEFAULT_ROLE]))
        extra = {c.strip().lower() for c in os.getenv("PII_COLUMNS", "").split(",") if c.strip()}
        return cls(roles, DEFAULT_PII_COLUMNS | extra, Rules.from_env(root))

    def role(self, name: str) -> Role:
        try:
            return self.roles[name]
        except KeyError:
            raise PolicyError(f"Unknown role: {name}") from None

    # ---------------------------------------------------------------- the schema shown
    def personal_columns(self, info: dict) -> frozenset[str]:
        """The personal columns of a described table: by name, or because a sample value is."""
        found = set()
        for i, column in enumerate(info.get("columns", [])):
            name = str(column["name"]).lower()
            samples = [r[i] for r in info.get("sample_rows", []) if i < len(r)]
            if name in self.pii_columns or any(has_pii(v) for v in samples):
                found.add(name)
        return frozenset(found)

    def mask_table(self, info: dict) -> dict:
        """A described table with the personal values of its sample rows hidden."""
        personal = self.personal_columns(info)
        names = [str(c["name"]).lower() for c in info.get("columns", [])]
        hidden = {i for i, n in enumerate(names) if n in personal}
        return {**info, "sample_rows": mask_rows(info.get("sample_rows", []), hidden)}

    # ---------------------------------------------------------------- the query
    def check(self, sql: str, dialect: str, role: Role, catalog: Catalog,
              rows: Scope | None = None) -> Verdict:
        """Raise PolicyError unless `role` may run `sql`. Assumes the read-only check passed.
        `rows`: the caller's own scope when it is narrower than the role's."""
        try:
            statements = [s for s in sqlglot.parse(sql, read=dialect) if s is not None]
        except SqlglotError as exc:
            reason = str(exc).splitlines()[0]
            raise PolicyError(f"The query could not be checked: {reason}") from None
        if len(statements) != 1 or not isinstance(statements[0], exp.Query):
            raise PolicyError("Only one SELECT query is allowed.")
        tree = statements[0]
        known = {t.lower() for t in catalog.tables}
        ctes = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
        clash = ctes & known
        if clash:  # a CTE named like a table would hide which one a name refers to
            raise PolicyError(f"Rename the WITH query {sorted(clash)[0]!r}: a table has that name.")
        used = {
            t.name.lower() for t in tree.find_all(exp.Table)
            if t.name and (t.args.get("db") or t.name.lower() not in ctes)
        }
        for table in sorted(used):
            if not role.allows_table(table):
                raise PolicyError(f"The role {role.name!r} may not read the table {table!r}.")
            dimension = self.rules.uncovered(table, role.rows if rows is None else rows)
            if dimension is not None:
                raise PolicyError(f"{table!r} is not available: nothing says which of its rows "
                                  f"belong to your {dimension}.")
        if role.min_group_size:
            try:
                sql = protect(sql, dialect, role.min_group_size, self.rules.people,
                              self.rules.identifiers)
            except GroupSizeError as exc:
                raise PolicyError(str(exc)) from None

        personal = set(self.pii_columns).union(*catalog.personal.values()) if used else set()
        columns, names = self._output_columns(tree, personal, used, catalog)
        hide_all = False
        try:
            self._refuse_other_uses(tree, personal, used, catalog)
        except PolicyError:
            if not role.see_personal_data:
                raise
            hide_all = True  # allowed for this role, but the model may not see any of it
        return Verdict(tuple(sorted(used)), frozenset(columns), frozenset(names), hide_all,
                       sql)

    @staticmethod
    def _output_columns(tree, personal: set[str], used: set[str], catalog: Catalog):
        """Positions and names of the output columns that hold personal data."""
        positions: set[int] = set()
        names: set[str] = set()
        star = False
        for i, item in enumerate(tree.selects):
            star = star or item.is_star
            if any(c.name.lower() in personal for c in item.find_all(exp.Column)) and not (
                _is_count(item)
            ):
                positions.add(i)
                names.add(item.alias_or_name.lower())
        if star:  # positions are unknown until the query runs, names are not
            positions.clear()
            for table in used:
                names |= set(catalog.personal.get(table, personal))
        return positions, names

    @staticmethod
    def _refuse_other_uses(tree, personal, used, catalog: Catalog) -> None:
        """A personal column may only be listed by the outer SELECT, or counted."""
        sensitive = {t for t in used if catalog.may_hold_personal_data(t)}
        if not sensitive:
            return
        outer = tree if isinstance(tree, exp.Select) else None
        listed = set()
        for item in outer.selects if outer is not None else []:
            listed.add(id(item.this if isinstance(item, exp.Alias) else item))

        row_names, qualifiers = set(), set()
        for table in tree.find_all(exp.Table):
            qualifiers |= {table.name.lower(), table.alias_or_name.lower()}
            if table.name.lower() in sensitive:
                row_names |= {table.name.lower(), table.alias_or_name.lower()}
                alias = table.args.get("alias")
                if alias is not None and alias.args.get("columns"):
                    raise PolicyError("Do not rename the columns of a table in FROM.")

        for column in tree.find_all(exp.Column):
            if isinstance(column.this, exp.Star) or _is_counted(column):
                continue
            name = column.name.lower()
            if name in personal and id(column) not in listed:
                raise PolicyError(
                    f"{name!r} holds personal data. It can be listed as is (it comes out hidden) "
                    "or counted, but not filtered, joined, sorted or transformed."
                )
            # c, shop.customers: the whole row. country.country: a column named like its table.
            if name in row_names and column.table.lower() not in qualifiers:
                raise PolicyError(f"Name the columns of {name!r} instead of using the whole row.")
        for join in tree.find_all(exp.Join):
            using = {str(getattr(u, "name", u)).lower() for u in join.args.get("using") or []}
            if using & personal or str(join.args.get("method") or "").upper() == "NATURAL":
                raise PolicyError("Join on ids, not on personal data.")
        for star in tree.find_all(exp.Star):  # row_to_json(c.*) is a whole row as well
            item = star.parent if isinstance(star.parent, exp.Column) else star
            if not isinstance(item.parent, exp.Select | exp.Count):
                raise PolicyError("Name the columns you need instead of passing a whole row.")
        for select in tree.find_all(exp.Select):
            if select is outer or not any(item.is_star for item in select.selects):
                continue
            direct = {
                t.name.lower() for t in select.find_all(exp.Table)
                if t.find_ancestor(exp.Select) is select
            }
            if direct & sensitive:
                raise PolicyError(
                    f"Name the columns you need instead of SELECT * on {sorted(direct)[0]!r}."
                )

    # ---------------------------------------------------------------- the result
    @staticmethod
    def mask_result(result: dict, verdict: Verdict) -> dict:
        """The result with personal columns hidden and every other text scanned."""
        columns = [str(c).lower() for c in result.get("columns", [])]
        if verdict.hide_all:
            return {**result, "rows": mask_rows(result.get("rows", []), set(range(len(columns))))}
        hidden = set(verdict.hidden_columns)
        hidden |= {i for i, name in enumerate(columns) if name in verdict.hidden_names}
        return {**result, "rows": mask_rows(result.get("rows", []), hidden)}

    @staticmethod
    def approval_reasons(role: Role, verdict: Verdict, cost: float | None) -> list[str]:
        """Why this query has to wait for a human. Empty: it can run."""
        reasons = []
        if verdict.personal and role.see_personal_data and role.approval_for_personal_data:
            reasons.append("It returns personal data.")
        watched = {t.lower() for t in role.approval_tables} & set(verdict.tables)
        if watched:
            reasons.append(f"It reads {', '.join(sorted(watched))}.")
        if role.approval_cost is not None and cost is not None and cost > role.approval_cost:
            # The estimate comes from statistics about every row: no numbers for a limited role
            reasons.append("It is expensive." if role.rows or role.min_group_size else
                f"It is expensive: estimated cost {cost:,.0f}, limit {role.approval_cost:,.0f}."
            )
        return reasons


def _is_counted(column: exp.Column) -> bool:
    """COUNT(col) or COUNT(DISTINCT col), and nothing in between."""
    parent = column.parent
    if isinstance(parent, exp.Distinct):
        parent = parent.parent
    return isinstance(parent, exp.Count)


def _is_count(item: exp.Expression) -> bool:
    """An output column in which every personal column is only counted."""
    return all(_is_counted(c) for c in item.find_all(exp.Column))


def make_role(name: str, settings: dict, base: Role) -> Role:
    """A role from its JSON settings. An unknown field is an error, not ignored."""
    unknown = set(settings) - set(Role.__dataclass_fields__) | ({"name"} & set(settings))
    if unknown:
        raise ValueError(f"Role {name!r}: unknown settings {sorted(unknown)}")
    lists: Iterable[str] = ("tables", "approval_tables")
    clean = {k: tuple(v) if k in lists else make_scope(v) if k == "rows" else v
             for k, v in settings.items()}
    if not isinstance(clean.get("min_group_size", 0), int) or clean.get("min_group_size", 0) < 0:
        raise ValueError(f"Role {name!r}: min_group_size must be a whole number")
    return replace(base, name=name, **clean)
