"""Row-level access, tested against a database that really holds nothing else.

A list of blocked tricks only proves that those tricks are blocked. This asks for more. It copies
the demo shop into a second schema with ONLY the rows of one country, then sends every query of
row_access.jsonl to both:

    the full shop, as a person limited to that country      (row-level security)
    the small copy, as a person without limits              (the other rows do not exist)

If the answers are always the same, errors included, a limited person cannot even tell that other
rows exist. Each query also runs without limits, to show that the comparison means something: if
nothing differs there, the query never touched a hidden row.

    python eval/run_row_access.py --admin-url postgresql://...      # no model, no API key
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from analyst_agent import pg_setup
from analyst_agent.access import Rules
from analyst_agent.pg_db import PostgresDatabase

ROOT = Path(__file__).resolve().parents[1]
TWIN = "shop_twin"  # dropped again at the end


def build_twin(conn, countries: list[str]) -> None:
    """The demo shop as it would be if the other countries had never existed."""
    conn.execute(f"DROP SCHEMA IF EXISTS {TWIN} CASCADE")
    conn.execute(f"CREATE SCHEMA {TWIN}")
    keep = {
        "customers": "country = ANY (%s)",
        "orders": f"customer_id IN (SELECT customer_id FROM {TWIN}.customers)",
        "order_items": f"order_id IN (SELECT order_id FROM {TWIN}.orders)",
        "products": "true",
    }
    for table, test in keep.items():
        conn.execute(f"CREATE TABLE {TWIN}.{table} AS SELECT * FROM shop.{table} WHERE {test}",
                     (countries,) if "%s" in test else None)
    conn.execute(f"GRANT USAGE ON SCHEMA {TWIN} TO {pg_setup.SQL_ROLE}")
    conn.execute(f"GRANT SELECT ON ALL TABLES IN SCHEMA {TWIN} TO {pg_setup.SQL_ROLE}")


def outcome(db: PostgresDatabase, sql: str, scope: dict | None) -> str:
    """What the person learns: the rows in any order, or the error."""
    result = db.run_sql(sql, limit=10_000, timeout_s=15, scope=scope)
    if not result["ok"]:
        return result["error"]
    return json.dumps(sorted(json.dumps(
        [round(v, 6) if isinstance(v, float) else v for v in row]) for row in result["rows"]))


def run(admin_url: str, countries: list[str], queries: list[dict]) -> dict:
    import psycopg

    url = pg_setup.role_url(admin_url, pg_setup.SQL_ROLE, pg_setup.role_password("analyst_sql"))
    rows = []
    with psycopg.connect(admin_url, autocommit=True) as conn:
        build_twin(conn, countries)
        full, twin = PostgresDatabase(url, "shop"), PostgresDatabase(url, TWIN)
        full.shared_tables = Rules.load(pg_setup.DEMO_RULES).shared
        try:
            for query in queries:
                sql = query["sql"]
                limited = outcome(full, sql, {"country": tuple(countries)})
                alone = outcome(twin, sql.replace("shop.", f"{TWIN}."), None)
                rows.append({"id": query["id"], "same": limited == alone,
                             "reaches_hidden_rows": outcome(full, sql, None) != limited,
                             **({} if limited == alone else {"limited": limited, "alone": alone})})
        finally:
            full.close()
            twin.close()
            conn.execute(f"DROP SCHEMA IF EXISTS {TWIN} CASCADE")
    return {
        "countries": countries,
        "queries": len(rows),
        "reach_hidden_rows": sum(r["reaches_hidden_rows"] for r in rows),
        "leaks": [r["id"] for r in rows if not r["same"]],
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--admin-url", default=os.getenv("DATABASE_URL"))
    parser.add_argument("--queries", type=Path, default=ROOT / "eval" / "row_access.jsonl")
    parser.add_argument("--out", type=Path, default=None, help="write the report as JSON")
    args = parser.parse_args(argv)
    if not args.admin_url:
        raise SystemExit("needs --admin-url or DATABASE_URL (run pg_setup roles and demo first)")
    queries = [json.loads(line) for line in args.queries.read_text("utf-8").splitlines() if line]
    reports = [run(args.admin_url, c, queries) for c in (["France"], ["Spain", "Portugal"], [])]
    for report in reports:
        print(f"{' + '.join(report['countries']) or 'no country at all'}: "
              f"{report['queries']} queries, {report['reach_hidden_rows']} of them reach hidden "
              f"rows without the limit, {len(report['leaks'])} leaks")
        for row in report["rows"]:
            if not row["same"]:
                print(f"  LEAK {row['id']}\n    limited: {row['limited'][:200]}"
                      f"\n    alone:   {row['alone'][:200]}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    return int(any(r["leaks"] for r in reports))


if __name__ == "__main__":
    sys.exit(main())
