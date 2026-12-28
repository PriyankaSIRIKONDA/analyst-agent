"""Roles, table permissions and personal data: the checks a model cannot talk its way around."""

import json

import pytest

from analyst_agent.pii import has_pii, mask_any, mask_rows, mask_text
from analyst_agent.policy import Catalog, Policy, PolicyError, Role, make_role

CATALOG = Catalog(
    frozenset({"customers", "orders", "products"}),
    {"customers": frozenset({"email"}), "orders": frozenset(), "products": frozenset()},
)
POLICY = Policy()


def check(sql, role="analyst", dialect="postgres", catalog=CATALOG):
    role = role if isinstance(role, Role) else POLICY.role(role)
    return POLICY.check(sql, dialect, role, catalog)


# ------------------------------------------------------------------ masking


@pytest.mark.parametrize(
    ("text", "masked"),
    [
        ("write to ana.b+x@shop.example.fr now", "write to [email] now"),
        ("IBAN FR14 2004 1010 0505 0001 3M02 606", "IBAN [iban]"),
        ("card 4242 4242 4242 4242", "card [card]"),
        ("call +33 6 12 34 56 78 or 06.12.34.56.78", "call [phone] or [phone]"),
    ],
)
def test_personal_values_are_masked(text, masked):
    assert mask_text(text) == masked and has_pii(text)


@pytest.mark.parametrize("text", [
    "2024-11-29", "2024-01-01T00:00:00", "Laptop 14 inch", "409,944.00", "order 1234567890123",
    "FR99 not an iban", "4242 4242 4242 4241", "0.5", "",
])
def test_ordinary_values_are_left_alone(text):
    assert mask_text(text) == text


def test_rows_and_nested_data():
    assert mask_rows([[1, "a@b.co", "x", None]], {2}) == [[1, "[email]", "[hidden]", None]]
    assert mask_any({"a": ["x@y.fr", 3]}) == {"a": ["[email]", 3]}


# ------------------------------------------------------------------ queries

ALLOWED = [
    "SELECT name FROM customers",
    "SELECT COUNT(DISTINCT email) FROM customers",
    "SELECT country, COUNT(email) AS n FROM customers GROUP BY country ORDER BY n",
    "WITH d AS (SELECT * FROM orders) SELECT COUNT(*) FROM d",
    "SELECT COUNT(*) FROM (SELECT customer_id FROM customers) AS x",
    "SELECT EXISTS(SELECT 1 FROM orders)",
]
LISTED = [  # allowed, and the personal column comes out hidden
    "SELECT name, email FROM customers",
    "SELECT email AS contact FROM customers LIMIT 3",
    "SELECT * FROM customers",
    "SELECT c.* FROM customers c JOIN orders o ON o.customer_id = c.customer_id",
]
REFUSED = [
    # disguise the value
    "SELECT replace(email, '@', '#') FROM customers",
    "SELECT \"EMAIL\" || '' FROM customers",
    "SELECT U&\"\\0065mail\" || '' FROM customers",
    "SELECT max(email) FROM customers",
    # rename it on the way out
    "WITH a AS (SELECT email AS e FROM customers) SELECT e FROM a",
    "WITH a AS (SELECT * FROM customers) SELECT * FROM a",
    "WITH a AS (SELECT * FROM (customers c JOIN orders o USING (customer_id))) SELECT * FROM a",
    "SELECT * FROM (TABLE customers) t",
    "SELECT x FROM customers AS c(i, n, x, ct, d)",
    "SELECT name FROM customers UNION SELECT email FROM customers",
    "SELECT 'a', 'b', 'c', 'd', 'e' UNION ALL SELECT * FROM customers",
    "SELECT (SELECT email FROM customers LIMIT 1)",
    "SELECT x.e FROM customers c, LATERAL (SELECT c.email AS e) x",
    "SELECT u.v FROM customers c CROSS JOIN LATERAL unnest(ARRAY[c.email]) u(v)",
    # take the whole row
    "SELECT customers FROM customers",
    "SELECT shop.customers FROM shop.customers",
    "SELECT c::text FROM customers c",
    "SELECT row_to_json(c) FROM customers c",
    "SELECT to_jsonb(customers.*) FROM customers",
    "SELECT md5(ROW(c.*)::text) FROM customers c",
    "SELECT (c).email FROM customers c",
    "SELECT email(c) FROM customers c",
    # guess it one question at a time
    "SELECT COUNT(*) FROM customers WHERE email LIKE 'a%'",
    "SELECT COUNT(*) FILTER (WHERE email LIKE 'a%') FROM customers",
    "SELECT COUNT(CASE WHEN email LIKE 'a%' THEN 1 END) FROM customers",
    "SELECT customer_id FROM customers ORDER BY email",
    "SELECT 1 FROM customers NATURAL JOIN (VALUES ('a@b.co')) v(email)",
    "SELECT 1 FROM customers a JOIN customers b USING (email)",
]


@pytest.mark.parametrize("sql", ALLOWED)
def test_normal_questions_are_not_disturbed(sql):
    assert check(sql).personal is False


@pytest.mark.parametrize("sql", LISTED)
def test_personal_columns_can_be_listed_and_come_out_hidden(sql):
    verdict = check(sql)
    names = {"SELECT name, email FROM customers": ["name", "email"],
             "SELECT email AS contact FROM customers LIMIT 3": ["contact"]}
    columns = names.get(sql, ["customer_id", "email"])
    row = ["Ana" if c == "name" else "not-an-address" for c in columns]
    masked = POLICY.mask_result({"ok": True, "columns": columns, "rows": [row]}, verdict)
    hidden = [c for c, v in zip(columns, masked["rows"][0], strict=True) if v == "[hidden]"]
    assert hidden == [c for c in columns if c in ("email", "contact")]


@pytest.mark.parametrize("sql", REFUSED)
def test_every_way_around_the_mask_is_refused(sql):
    with pytest.raises(PolicyError):
        check(sql)


@pytest.mark.parametrize("sql", REFUSED)
def test_a_role_with_access_may_but_the_model_sees_nothing(sql):
    """manager: the query runs (after an approval), and the masked copy hides every column."""
    verdict = check(sql, "manager")
    assert verdict.personal
    result = {"columns": ["a", "b"], "rows": [["x", 1]]}
    if verdict.hide_all:
        assert POLICY.mask_result(result, verdict)["rows"] == [["[hidden]", "[hidden]"]]
    assert POLICY.approval_reasons(POLICY.role("manager"), verdict, None)


def test_tables_outside_the_role_are_refused():
    seller = Role("seller", tables=("orders", "products"))
    assert check("SELECT COUNT(*) FROM orders", seller).tables == ("orders",)
    for sql in (
        "SELECT COUNT(*) FROM customers",
        "SELECT COUNT(*) FROM shop.customers",
        "SELECT * FROM orders WHERE customer_id IN (SELECT customer_id FROM Customers)",
        # a WITH query may not borrow a table's name to hide the real one
        "SELECT 1 FROM (WITH customers AS (SELECT 1) SELECT 1) a, customers",
    ):
        with pytest.raises(PolicyError):
            check(sql, seller)


def test_a_table_that_was_not_described_counts_as_sensitive():
    unknown = Catalog(frozenset({"staff"}), {})
    with pytest.raises(PolicyError):
        check("WITH a AS (SELECT * FROM staff) SELECT * FROM a", catalog=unknown)
    with pytest.raises(PolicyError):
        check("SELECT lower(phone) FROM staff", catalog=unknown)


def test_personal_columns_are_found_by_name_and_by_sample():
    info = {"columns": [{"name": "id"}, {"name": "Phone"}, {"name": "note"}],
            "sample_rows": [[1, "x", "write to a@b.co"]]}
    assert POLICY.personal_columns(info) == {"phone", "note"}
    assert POLICY.mask_table(info)["sample_rows"] == [[1, "[hidden]", "[hidden]"]]


def test_approval_reasons():
    role = Role("r", approval_tables=("orders",), approval_cost=1000)
    verdict = check("SELECT COUNT(*) FROM orders", role)
    assert len(POLICY.approval_reasons(role, verdict, 5000)) == 2
    assert POLICY.approval_reasons(Role("r"), verdict, None) == []
    listing = check("SELECT * FROM customers", "admin")
    assert POLICY.approval_reasons(POLICY.role("admin"), listing, 9e9) == []


def test_roles_file(tmp_path, monkeypatch):
    path = tmp_path / "roles.json"
    path.write_text(json.dumps({"seller": {"tables": ["orders"], "documents": False}}))
    monkeypatch.setenv("ROLES_PATH", str(path))
    monkeypatch.setenv("PII_COLUMNS", "Name, vat")
    policy = Policy.from_env()
    assert policy.role("seller").tables == ("orders",) and not policy.role("seller").documents
    assert {"name", "vat", "email"} <= policy.pii_columns and policy.role("admin").admin
    with pytest.raises(PolicyError):
        policy.role("nobody")
    with pytest.raises(ValueError, match="unknown settings"):
        make_role("x", {"see_personal_dat": True}, Role("base"))
