"""Who may do what at the MCP server, the one door to the data.

Every tool call belongs to somebody:

* A call from the API carries a short-lived **signed caller** (access.py) in the request's metadata,
  not in the tool's arguments, so no model sees it or can write one. The graph has already checked
  the query against the role and masks the rows itself; what is left for this side is which rows
  exist for the caller and how small a group may be.
* Any other MCP client (a desktop assistant, an IDE) gets the server's own role, `analyst` unless
  ``--role`` says otherwise, with everything a role means: tables, personal data, rows, small
  groups. A query that would need an approval is refused, since nobody can give one here.
"""

from __future__ import annotations

import re

from analyst_agent.access import AccessError, Caller
from analyst_agent.db import SqlRejected, check_read_only_sql
from analyst_agent.pii import mask_text
from analyst_agent.policy import Catalog, Policy, PolicyError, Role
from analyst_agent.small_groups import GroupSizeError, protect
from analyst_agent.tools import ToolBox

# 'invalid input syntax for type integer: "Anna"': the value of one row, in an error message
_VALUE_IN_ERROR = re.compile(r':\s*".*"', re.DOTALL)


def small_group_note(size: int) -> str:
    return f"Groups of fewer than {size} people are left out."


class Gate:
    """Runs the tools of a ToolBox for one caller at a time. Failures are ``{"ok": False}``."""

    def __init__(self, toolbox: ToolBox, policy: Policy, role: str | None = None,
                 key: str | None = None):
        """`role`: who an unsigned call is. None: whoever runs this process, without limits, for
        the evals and tests that build the server in their own process."""
        self.toolbox, self.db = toolbox, toolbox.db
        self.policy, self.key = policy, key
        self.role = policy.role(role) if role is not None else None
        self._personal: dict[str, frozenset[str]] = {}
        if hasattr(self.db, "shared_tables"):
            self.db.shared_tables = policy.rules.shared

    def call(self, name: str, arguments: dict, token: str | None) -> dict:
        try:
            if token is not None:
                if not self.key:
                    raise AccessError("This server has no MCP_CALLER_KEY to check callers with.")
                return self._signed(name, arguments, Caller.verify(token, self.key))
            if self.role is None:
                return self._run(name, arguments, {})
            return self._own_role(name, arguments, self.role)
        except (AccessError, PolicyError, GroupSizeError, SqlRejected) as exc:
            return {"ok": False, "error": str(exc)}

    def _run(self, name: str, arguments: dict, scope: dict) -> dict:
        if name == "estimate_sql":
            return self.db.estimate(arguments["sql"], scope)
        return self.toolbox.call(name, arguments, scope)

    # ------------------------------------------------------------ the two kinds of caller
    def _signed(self, name: str, arguments: dict, caller: Caller) -> dict:
        size, rules = caller.min_group_size, self.policy.rules
        if name in ("run_sql", "estimate_sql") and size:
            if not rules.people:
                raise AccessError("This server has no access rules (ACCESS_RULES_PATH).")
            sql = protect(arguments["sql"], self._dialect, size, rules.people, rules.identifiers)
            return self._tidy(self._run(name, {"sql": sql}, caller.rows), size,
                              changed=sql != arguments["sql"])
        result = self._run(name, arguments, caller.rows)
        return self._without_people(result, size) if name == "describe_table" else result

    def _own_role(self, name: str, arguments: dict, role: Role) -> dict:
        if name == "list_tables":
            listed = self._run(name, arguments, role.rows)
            return {**listed, "tables": [t for t in listed["tables"] if role.allows_table(t)]}
        if name == "search_docs":
            if not role.documents:
                raise PolicyError(f"The role {role.name!r} may not search the documents.")
            found = self._run(name, arguments, {})
            return {**found, "results": [{**r, "text": mask_text(r["text"])}
                                         for r in found.get("results", [])]}
        if name == "describe_table":
            if not role.allows_table(arguments["table"]):
                raise PolicyError(f"The role {role.name!r} may not read this table.")
            info = self._run(name, arguments, role.rows)
            if not info["ok"]:
                return info
            return self._without_people(self.policy.mask_table(info), role.min_group_size)
        # run_sql and estimate_sql
        check_read_only_sql(arguments["sql"])
        verdict = self.policy.check(arguments["sql"], self._dialect, role, self._catalog(
            arguments["sql"]))
        cost = None
        if hasattr(self.db, "estimate") and (name == "estimate_sql" or role.approval_cost):
            plan = self.db.estimate(verdict.sql, role.rows)
            if name == "estimate_sql":
                if role.rows or role.min_group_size:  # made from statistics about every row
                    raise PolicyError("Estimates are not available for this role.")
                return plan
            cost = plan.get("cost")
        reasons = self.policy.approval_reasons(role, verdict, cost)
        if reasons:
            raise PolicyError("This query needs an approval, ask it in the app. "
                              + " ".join(reasons))
        result = self._tidy(self._run(name, {"sql": verdict.sql}, role.rows), role.min_group_size,
                            changed=verdict.sql != arguments["sql"])
        if not result["ok"]:
            return {**result, "error": mask_text(result["error"])}
        return result if role.see_personal_data else self.policy.mask_result(result, verdict)

    # ------------------------------------------------------------------ helpers
    @property
    def _dialect(self) -> str:
        return getattr(self.db, "dialect", "sqlite")

    def _without_people(self, info: dict, size: int) -> dict:
        """Sample rows are rows about single people, so they go when a group size applies."""
        if size and info.get("ok") and info["table"].lower() in self.policy.rules.people:
            return {**info, "sample_rows": []}
        return info

    @staticmethod
    def _tidy(result: dict, size: int, changed: bool) -> dict:
        if not size:
            return result
        if not result["ok"]:
            return {**result, "error": _VALUE_IN_ERROR.sub(": [hidden]", result["error"])}
        return {**result, "note": small_group_note(size)} if changed else result

    def _catalog(self, sql: str) -> Catalog:
        """Where the personal data is, for the tables this query names. Looked up once each."""
        tables = self.db.list_tables()
        for table in tables:
            if table.lower() in sql.lower() and table.lower() not in self._personal:
                info = self.db.describe_table(table)
                if info["ok"]:
                    self._personal[table.lower()] = self.policy.personal_columns(info)
        return Catalog(frozenset(t.lower() for t in tables), dict(self._personal))
