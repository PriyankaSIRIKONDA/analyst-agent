"""Minimum group size on real data: the demo shop, with the query the database really runs."""

import json
import sqlite3
from pathlib import Path

import pytest

from analyst_agent.access import Rules
from analyst_agent.small_groups import GroupSizeError, protect

ROOT = Path(__file__).resolve().parents[1]
RULES = Rules.load(ROOT / "data" / "access_rules.json")
K = 5


@pytest.fixture(scope="module")
def shop():
    conn = sqlite3.connect(f"{(ROOT / 'data' / 'demo.db').as_uri()}?mode=ro", uri=True)
    yield lambda sql: [tuple(r) for r in conn.execute(sql).fetchall()]
    conn.close()


def safe(sql, size=K, dialect="sqlite"):
    return protect(sql, dialect, size, RULES.people, RULES.identifiers)


# Every group here is large, so the protected query has to give exactly the same answer.
SAME_ANSWER = [
    "SELECT COUNT(*) FROM customers",
    "SELECT country, COUNT(*) AS n FROM customers GROUP BY country ORDER BY n DESC",
    "SELECT country AS land, COUNT(*) FROM customers GROUP BY land HAVING COUNT(*) > 40 "
    "OR COUNT(*) < 30 ORDER BY 1",
    "SELECT strftime('%Y', order_date) AS year, COUNT(*) AS orders FROM orders GROUP BY year "
    "HAVING orders > 10 ORDER BY year",
    "SELECT p.category, ROUND(SUM(oi.quantity * oi.unit_price), 2) AS revenue FROM order_items oi "
    "JOIN orders o ON o.order_id = oi.order_id JOIN products p ON p.product_id = oi.product_id "
    "WHERE o.status <> 'cancelled' GROUP BY p.category ORDER BY revenue DESC LIMIT 3",
    "SELECT p.name, SUM(oi.quantity) AS units FROM order_items oi JOIN orders o USING (order_id) "
    "JOIN products p USING (product_id) GROUP BY 1 ORDER BY 2 DESC, 1 LIMIT 5",
    # VIP customers: one row per person inside, a count outside
    "SELECT COUNT(*) FROM (SELECT o.customer_id FROM orders o JOIN order_items oi "
    "ON oi.order_id = o.order_id WHERE o.status <> 'cancelled' GROUP BY o.customer_id "
    "HAVING SUM(oi.quantity * oi.unit_price) >= 5000) AS vip",
    "WITH spend AS (SELECT o.customer_id, SUM(oi.quantity * oi.unit_price) AS total FROM orders o "
    "JOIN order_items oi ON oi.order_id = o.order_id GROUP BY o.customer_id) "
    "SELECT c.country, AVG(s.total) FROM spend s JOIN customers c "
    "ON c.customer_id = s.customer_id GROUP BY c.country ORDER BY c.country",
    # the average order value, with the person kept next to the order
    "SELECT AVG(total) FROM (SELECT o.order_id, o.customer_id, SUM(oi.quantity * oi.unit_price) "
    "AS total FROM orders o JOIN order_items oi ON oi.order_id = o.order_id "
    "GROUP BY o.order_id, o.customer_id) AS per_order",
    # a rate with a condition inside the sum
    "SELECT c.country, 100.0 * SUM(CASE WHEN o.status = 'cancelled' THEN 1 ELSE 0 END) / COUNT(*) "
    "FROM orders o JOIN customers c ON c.customer_id = o.customer_id GROUP BY c.country "
    "ORDER BY c.country",
    "SELECT COUNT(*) FILTER (WHERE status = 'cancelled') FROM orders",
    "SELECT COUNT(*) FROM customers WHERE customer_id IN (SELECT customer_id FROM orders "
    "WHERE status = 'pending')",
    # the average of yearly totals, and a share of the total: made from protected numbers
    "SELECT AVG(n) FROM (SELECT strftime('%Y', order_date) AS m, COUNT(*) AS n FROM orders "
    "GROUP BY m) AS years",
    "SELECT status, COUNT(*) * 1.0 / SUM(COUNT(*)) OVER () AS share FROM orders GROUP BY status "
    "ORDER BY status",
    "SELECT COUNT(DISTINCT c.customer_id), SUM(oi.quantity) FROM customers c LEFT JOIN orders o "
    "ON o.customer_id = c.customer_id LEFT JOIN order_items oi ON oi.order_id = o.order_id",
    "SELECT name FROM products WHERE unit_price > 100 ORDER BY name",
    "SELECT COUNT(*) FROM customers UNION ALL SELECT COUNT(*) FROM orders",
]


@pytest.mark.parametrize("sql", SAME_ANSWER)
def test_a_normal_question_keeps_its_answer(shop, sql):
    assert shop(safe(sql)) == shop(sql)


def test_small_groups_disappear_and_large_ones_stay_exact(shop):
    """Signups by day: most days have one or two people."""
    sql = "SELECT signup_date, COUNT(*) AS n FROM customers GROUP BY signup_date"
    real = dict(shop(sql))
    shown = dict(shop(safe(sql, size=3)))
    assert shown == {day: n for day, n in real.items() if n >= 3}
    assert len(shown) < len(real)


def test_it_counts_people_not_rows(shop):
    """One customer with many orders is still one person."""
    ((best, orders),) = shop("SELECT customer_id, COUNT(*) AS n FROM orders GROUP BY 1 "
                             "ORDER BY n DESC LIMIT 1")
    assert orders >= K
    ((day,),) = shop(f"SELECT signup_date FROM customers WHERE customer_id = {best}")
    sql = ("SELECT COUNT(*) FROM orders o JOIN customers c ON c.customer_id = o.customer_id "
           f"WHERE c.signup_date = '{day}'")
    people = shop(f"SELECT COUNT(*) FROM customers WHERE signup_date = '{day}'")[0][0]
    assert people < K and shop(sql)[0][0] >= K
    assert shop(safe(sql)) == []


def test_a_condition_that_fits_few_people_gives_null(shop):
    day = shop("SELECT signup_date FROM customers GROUP BY 1 HAVING COUNT(*) = 1 LIMIT 1")[0][0]
    for value in (f"SUM(CASE WHEN signup_date = '{day}' THEN 1 ELSE 0 END)",
                  f"COUNT(CASE WHEN signup_date = '{day}' THEN 1 END)",
                  f"COUNT(*) FILTER (WHERE signup_date = '{day}')"):
        sql = f"SELECT COUNT(*), {value} FROM customers"
        assert shop(sql) == [(500, 1)]
        assert shop(safe(sql)) == [(500, None)], value


def test_the_rows_behind_a_left_join_need_enough_people_too(shop):
    """500 customers in the group, but the sum would be the orders of one day's single buyer."""
    day = shop("SELECT order_date FROM orders GROUP BY 1 HAVING COUNT(DISTINCT customer_id) = 1 "
               "LIMIT 1")[0][0]
    sql = ("SELECT COUNT(DISTINCT c.customer_id), COUNT(o.order_id) FROM customers c "
           f"LEFT JOIN orders o ON o.customer_id = c.customer_id AND o.order_date = '{day}'")
    assert shop(sql)[0][0] == 500
    assert shop(safe(sql)) == []


REFUSED = {
    "rows": "SELECT name, country FROM customers",
    "star": "SELECT * FROM orders",
    "distinct": "SELECT DISTINCT customer_id FROM orders",
    "per person": "SELECT customer_id, SUM(1) FROM orders GROUP BY customer_id",
    "max": "SELECT MAX(unit_price) FROM order_items oi JOIN orders o USING (order_id)",
    "list": "SELECT country, GROUP_CONCAT(name) FROM customers GROUP BY country",
    "json list": "SELECT country, json_group_array(name) FROM customers GROUP BY country",
    "loose column": "SELECT name, COUNT(*) FROM customers",
    "loose column by alias": "SELECT name AS country, COUNT(*) FROM customers "
                             "GROUP BY customers.country",
    "one id": "SELECT COUNT(*) FROM orders WHERE customer_id = 42",
    "all but one": "SELECT COUNT(*) FROM orders WHERE customer_id <> 42",
    "id list": "SELECT COUNT(*) FROM orders WHERE customer_id IN (1, 2, 3, 4, 5, 42)",
    "id range": "SELECT COUNT(*) FROM orders WHERE order_id BETWEEN 1 AND 9",
    "id arithmetic": "SELECT SUM(customer_id * 0 + 1) FROM orders WHERE customer_id + 0 > 41",
    "id in case": "SELECT SUM(CASE WHEN customer_id = 42 THEN 1 ELSE 0 END) FROM orders",
    "two branches": "SELECT SUM(CASE WHEN status = 'a' THEN 1 WHEN status = 'b' THEN 5 END) "
                    "FROM orders",
    "boolean in sum": "SELECT SUM((signup_date = '2022-01-01') * 1) FROM customers",
    "round as a switch": "SELECT SUM(ROUND(oi.unit_price * 0.001)) FROM order_items oi "
                         "JOIN orders o USING (order_id)",
    "cast as a switch": "SELECT SUM(CAST(oi.unit_price * 0.001 AS INTEGER)) FROM order_items oi "
                        "JOIN orders o USING (order_id)",
    "division": "SELECT SUM(1 / oi.quantity) FROM order_items oi JOIN orders o USING (order_id)",
    "switch in a subquery": "SELECT SUM(x) FROM (SELECT customer_id, CASE WHEN country = 'Spain' "
                            "THEN 1 ELSE 0 END AS x FROM customers) AS t",
    "made-up id in a join": "SELECT COUNT(*) FROM orders o JOIN (SELECT product_id AS customer_id "
                            "FROM products WHERE product_id <> 3) AS p "
                            "ON p.customer_id = o.customer_id",
    "made-up id with using": "SELECT COUNT(*) FROM orders o JOIN (SELECT product_id AS "
                             "customer_id FROM products) AS p USING (customer_id)",
    "made-up id in": "SELECT COUNT(*) FROM orders WHERE customer_id NOT IN (SELECT 42)",
    "made-up person": "SELECT SUM(q) FROM (SELECT p.customer_id, oi.quantity AS q "
                      "FROM order_items oi JOIN (SELECT product_id AS customer_id FROM products) "
                      "AS p ON p.customer_id = oi.product_id) AS t",
    "wrong link": "SELECT SUM(oi.quantity) FROM order_items oi JOIN customers c "
                  "ON c.customer_id = oi.order_id",
    "unlinked items": "SELECT SUM(quantity) FROM order_items",
    "unlinked cross join": "SELECT SUM(oi.quantity) FROM customers c, order_items oi",
    "scalar person": "SELECT COUNT(*), (SELECT name FROM customers WHERE country = 'Spain') "
                     "FROM products",
    "exists oracle": "SELECT COUNT(*) FROM products WHERE EXISTS (SELECT 1 FROM customers "
                     "WHERE name = 'x')",
    "correlated": "SELECT COUNT(*) FROM customers c WHERE (SELECT COUNT(*) FROM orders o "
                  "WHERE o.customer_id = c.customer_id) > 3",
    "top one": "SELECT SUM(t) FROM (SELECT customer_id, COUNT(*) AS t FROM orders "
               "GROUP BY customer_id ORDER BY t DESC LIMIT 1) AS x",
    "window on rows": "SELECT SUM(1) OVER (PARTITION BY customer_id) FROM orders",
    "window hides a column": "SELECT country, SUM(signup_date) OVER (ORDER BY country) "
                             "FROM customers GROUP BY country",
    "max in having": "SELECT COUNT(*) FROM customers HAVING MAX(name) > 'm'",
    "max in order": "SELECT country, COUNT(*) FROM customers GROUP BY country "
                    "ORDER BY MAX(name)",
    "union of rows": "SELECT name FROM products UNION SELECT name FROM customers",
    "renamed columns": "SELECT b, COUNT(*) FROM customers AS c(a, b, d, e, f) GROUP BY b",
    "recursive": "WITH RECURSIVE r AS (SELECT customer_id FROM customers) SELECT COUNT(*) FROM r",
    "right join": "SELECT COUNT(*) FROM orders o RIGHT JOIN customers c "
                  "ON c.customer_id = o.customer_id",
}


@pytest.mark.parametrize("name", REFUSED)
def test_refused(name):
    with pytest.raises(GroupSizeError):
        safe(REFUSED[name])


def test_unrelated_people_are_counted_apart(shop):
    """500 customers on one side must not hide the single one on the other."""
    day = shop("SELECT signup_date FROM customers GROUP BY 1 HAVING COUNT(*) = 1 LIMIT 1")[0][0]
    sql = f"SELECT COUNT(*) FROM customers a CROSS JOIN customers b WHERE b.signup_date = '{day}'"
    assert shop(sql) == [(500,)] and shop(safe(sql)) == []


def test_postgres_grammar():
    out = safe("SELECT date_trunc('month', o.order_date)::date AS month, SUM(oi.quantity) "
               "FROM shop.orders o JOIN shop.order_items oi ON oi.order_id = o.order_id "
               "GROUP BY month", dialect="postgres")
    assert "HAVING COUNT(DISTINCT o.customer_id) >= 5" in out
    for sql in ("SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY customer_id) FROM orders",
                "SELECT array_agg(name) FROM customers", "SELECT string_agg(name, ',') FROM "
                "customers", "SELECT DISTINCT ON (country) country, name FROM customers",
                "SELECT x.n FROM products p, LATERAL (SELECT c.name AS n FROM customers c) x",
                "SELECT country, COUNT(*) FROM customers GROUP BY ROLLUP (country)",
                "SELECT bool_or(name = 'x') FROM customers",
                "SELECT row_to_json(c) FROM customers c"):
        with pytest.raises(GroupSizeError):
            safe(sql, dialect="postgres")


def test_rules_file_is_checked():
    for broken in ({"rows": {"country": {"orders": "customer_id -> customers"}}},
                   {"people": {"a": "x -> b", "b": "x -> a"}}, {"rows": {"c": {"t": "a; DROP"}}},
                   {"persons": {}}):
        with pytest.raises(ValueError):
            Rules.from_dict(json.loads(json.dumps(broken)))
