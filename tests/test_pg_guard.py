"""The parse-level guard of pg_db (no database needed)."""

import pytest

from analyst_agent.db import SqlRejected
from analyst_agent.pg_db import check_postgres_sql, to_json_value

ALLOWED = [
    "SELECT 1",
    "select count(*) from orders;",
    "WITH t AS (SELECT customer_id FROM orders) SELECT COUNT(*) FROM t",
    "SELECT to_char(order_date, 'YYYY-MM') AS m, SUM(quantity * unit_price) FROM order_items "
    "JOIN orders USING (order_id) GROUP BY 1",
    "SELECT * FROM shop.orders",
    "SELECT 1 UNION ALL SELECT 2",
    "SELECT name FROM customers WHERE name LIKE '%a;b%'",
    "SELECT EXTRACT(YEAR FROM order_date) FROM orders",
]

REJECTED = [
    ("DELETE FROM orders", "SELECT or WITH"),
    ("UPDATE orders SET status = 'x'", "SELECT or WITH"),
    ("SELECT 1; DROP TABLE orders", "one SQL statement"),
    ("WITH d AS (DELETE FROM orders RETURNING *) SELECT * FROM d", "DELETE"),
    ("SELECT * FROM orders FOR UPDATE", "LOCK"),
    ("SELECT * INTO copy_of_orders FROM orders", "INTO"),
    ("SELECT pg_sleep(10)", "pg_sleep"),
    ("SELECT pg_read_file('/etc/passwd')", "pg_read_file"),
    ("SELECT set_config('statement_timeout', '0', false)", "set_config"),
    ("SELECT current_setting('server_version')", "current_setting"),
    ("SELECT dblink('host=evil', 'SELECT 1')", "dblink"),
    ("SELECT lo_import('/etc/passwd')", "lo_import"),
    ("SELECT * FROM pg_catalog.pg_authid", "System catalogs"),
    ("SELECT * FROM pg_user", "System catalogs"),
    ("SELECT * FROM information_schema.tables", "System catalogs"),
    ("SELECT * FROM rag.chunks", "'shop' schema"),
    ("SELECT * FROM public.checkpoints", "'shop' schema"),
    ("SELECT * FROM otherdb.shop.orders", "Cross-database"),
    ("COPY orders TO '/tmp/out.csv'", "SELECT or WITH"),
    ("EXPLAIN ANALYZE SELECT 1", "SELECT or WITH"),
    ("VALUES (1)", "SELECT or WITH"),
    ("", "Empty"),
    ("SELEC 1 FROM", "parse"),
]


@pytest.mark.parametrize("sql", ALLOWED)
def test_read_queries_pass(sql):
    assert check_postgres_sql(sql) == sql.strip().rstrip(";")


@pytest.mark.parametrize(("sql", "reason"), REJECTED)
def test_dangerous_queries_are_rejected_with_a_reason(sql, reason):
    with pytest.raises(SqlRejected) as err:
        check_postgres_sql(sql)
    assert reason.lower() in str(err.value).lower()


def test_other_schema_can_be_allowed():
    assert check_postgres_sql("SELECT * FROM sales.t", schema="sales")


def test_values_become_json_friendly():
    import datetime as dt
    from decimal import Decimal

    assert to_json_value(Decimal("12.50")) == 12.5
    assert to_json_value(dt.date(2024, 1, 31)) == "2024-01-31"
    assert to_json_value("x") == "x"
