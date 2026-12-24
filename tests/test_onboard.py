"""Loading a business's own files: types, keys, warnings, and what is refused."""

import asyncio
import os
import sqlite3

import pytest

from analyst_agent import onboard
from analyst_agent.graph import GraphAgent
from analyst_agent.llm import FakeLLM, tool_turn
from analyst_agent.mcp_tools import MCPTools
from analyst_agent.onboard import OnboardError, clean_name, convert, read_table, sheet_export_url

CLIENTS = (
    "\ufeffID client;Nom;E-mail;Code postal;Créé le\r\n"
    "1;Léa;lea@x.fr;01000;03/02/2024\r\n2;Paul;paul@x.fr;75011;25/12/2024\r\n"
)
SALES = (
    "id;id_client;Montant (€);Payé\r\n"
    "10;1;1 234,50 €;oui\r\n11;2;12,00 €;non\r\n12;2;;oui\r\n"
)


@pytest.fixture
def exports(tmp_path):
    (tmp_path / "Clients.csv").write_bytes(CLIENTS.encode())
    (tmp_path / "Ventes 2024.csv").write_bytes(SALES.encode("cp1252"))
    return tmp_path


def load(folder, *extra):
    files = [str(folder / "Clients.csv"), str(folder / "Ventes 2024.csv")]
    return onboard.main(["files", *files, "--out", str(folder / "acme"), *extra])


@pytest.mark.parametrize(("text", "name"), [
    ("Chiffre d'affaires (€)", "chiffre_d_affaires"), ("2024 sales", "c_2024_sales"),
    ("  Order-ID ", "order_id"), ("€", ""),
])
def test_names(text, name):
    assert clean_name(text) == name


@pytest.mark.parametrize(("values", "delimiter", "expected", "kind"), [
    (["1", "2", ""], ",", [1, 2, None], "INTEGER"),
    (["1.5", "-2"], ",", [1.5, -2.0], "REAL"),
    (["1,234.50", "12"], ",", [1234.5, 12.0], "REAL"),
    (["1.234,50", "12"], ";", [1234.5, 12.0], "REAL"),
    (["1\u202f234,50 €", "-7,1 €"], ";", [1234.5, -7.1], "REAL"),
    (["01000", "75011"], ",", ["01000", "75011"], "TEXT"),  # postcodes
    (["4242424242424242"], ",", ["4242424242424242"], "TEXT"),
    (["1e5", "nan", "inf"], ",", ["1e5", "nan", "inf"], "TEXT"),
    (["2024-01-31", "N/A"], ",", ["2024-01-31", None], "DATE"),
    (["31/01/2024", "01/02/2024"], ",", ["2024-01-31", "2024-02-01"], "DATE"),
    (["01/31/2024", "02/01/2024"], ",", ["2024-01-31", "2024-02-01"], "DATE"),
    (["2024-01-31T9:05:00Z", "2024-01-31"], ",", ["2024-01-31 09:05:00", "2024-01-31 00:00:00"],
     "DATETIME"),
    (["31/02/2024"], ",", ["31/02/2024"], "TEXT"),  # no such day
])
def test_types(values, delimiter, expected, kind):
    assert convert(values, delimiter)[:2] == (expected, kind)


def test_what_can_be_read_two_ways_is_reported():
    assert convert(["1,234", "5,678"], ",")[0] == [1234, 5678]
    assert "'1,234' was read as 1234" in convert(["1,234", "5,678"], ",")[2]
    assert convert(["1,234"], ";")[0] == [1.234]
    assert "read day first" in convert(["01/02/2024"], ",")[2]
    assert convert(["12.50", "3"], ";")[2] is None  # only one reading is possible
    values = [str(i) for i in range(30)] + ["soon"]
    assert "1 of 31 values are not numbers" in convert(values, ",")[2]


def test_files_become_a_database_that_answers(exports, capsys):
    policies = exports / "terms.txt"
    policies.write_text("# Returns\nWithin 30 days.")
    assert load(exports, "--docs", str(policies)) == 0
    out = capsys.readouterr().out
    assert "e_mail                       TEXT  personal, hidden by default" in out
    assert "id_client                    INTEGER -> clients.id_client" in out
    acme = exports / "acme"
    assert sorted(p.name for p in (acme / "docs").iterdir()) == ["about_this_data.md", "terms.md"]
    rows = sqlite3.connect(acme / "data.db").execute(
        "SELECT nom, code_postal, cree_le, SUM(montant) FROM clients JOIN ventes_2024 "
        "USING (id_client) GROUP BY 1 ORDER BY 1").fetchall()
    assert rows == [("Léa", "01000", "2024-02-03", 1234.5), ("Paul", "75011", "2024-12-25", 12.0)]

    llms = {
        "router": FakeLLM([tool_turn(("route", {"route": "sql"}))]),
        "sql_writer": FakeLLM([tool_turn(("write_sql", {
            "sql": "SELECT SUM(montant) FROM ventes_2024", "tables_used": ["ventes_2024"]}))]),
        "explainer": FakeLLM([tool_turn(("final_answer", {"answer": "1246.5 euros."}))]),
    }

    async def go():
        async with MCPTools.in_process(acme / "data.db", acme / "docs") as tools:
            return await GraphAgent(llms, tools).arun("Total des ventes ?")

    assert asyncio.run(go()).rows == [[1246.5]]


def test_an_existing_install_is_kept(exports):
    assert load(exports) == 0
    about = exports / "acme" / "docs" / "about_this_data.md"
    about.write_text("mine")
    assert load(exports) == 2  # needs --replace
    (exports / "Clients.csv").write_text("id;nom\n1;a;b\n")
    before = (exports / "acme" / "data.db").read_bytes()
    assert load(exports, "--replace") == 2
    assert (exports / "acme" / "data.db").read_bytes() == before
    (exports / "Clients.csv").write_text("id_client;nom\n1;a\n")
    assert load(exports, "--replace") == 0
    assert about.read_text() == "mine"
    assert not list((exports / "acme").glob("*.tmp"))


def test_broken_links_between_tables_are_reported():
    tables = [read_table(b"customer_id,name\n1,a\n2,b\n", "customers"),
              read_table(b"id,customer_id\n1,1\n2,9\n2,1\n", "orders")]
    onboard.link(tables)
    assert tables[0].primary_key == "customer_id" and tables[1].primary_key is None
    assert tables[1].foreign_keys == []
    assert any("1 of 3 values do not exist in customers" in w for w in tables[1].warnings)
    assert any("empty or repeated" in w for w in tables[1].warnings)


def test_names_in_files_cannot_inject_sql(tmp_path):
    raw = b'a") DROP TABLE x--,a") DROP TABLE x--\n1,2\n'
    table = read_table(raw, 'x"; DROP TABLE y')
    onboard.write_database([table], tmp_path / "d.db")
    assert table.name == "x_drop_table_y" and table.columns == ["a_drop_table_x",
                                                                "a_drop_table_x_2"]


@pytest.mark.parametrize(("raw", "name"), [(b"", "a"), (b"a,b\n", "a"), (b"a\n1\n", "€")])
def test_unusable_files(raw, name):
    with pytest.raises(OnboardError):
        read_table(raw, name)


SHEET = "https://docs.google.com/spreadsheets/d/1AbCdEfGhIjKlMnOpQrStUvWxYz"


def test_only_google_sheets_links_are_fetched():
    assert sheet_export_url(f"{SHEET}/edit?gid=7#gid=7").endswith("/export?format=csv&gid=7")
    assert sheet_export_url(SHEET).endswith("&gid=0")
    for bad in ("http://docs.google.com/spreadsheets/d/1AbCdEfGhIjKlMnOpQrStUvWxYz",
                "https://docs.google.com.evil.example/spreadsheets/d/1AbCdEfGhIjKlMnOpQrStUvWxYz",
                "https://docs.google.com@127.0.0.1/spreadsheets/d/1AbCdEfGhIjKlMnOpQrStUvWxYz",
                "https://169.254.169.254/latest/meta-data", "file:///etc/passwd"):
        with pytest.raises(OnboardError):
            sheet_export_url(bad)
    follow = onboard._GoogleOnly().redirect_request
    for target in ("https://accounts.google.com/login", "http://127.0.0.1/", "https://evil.example/"):
        with pytest.raises(OnboardError):
            follow(None, None, 302, "", {}, target)


@pytest.mark.skipif(not os.getenv("TEST_DATABASE_URL"), reason="needs TEST_DATABASE_URL")
def test_postgres_check(capsys):
    import psycopg

    from analyst_agent import pg_setup

    admin = os.environ["TEST_DATABASE_URL"]
    with psycopg.connect(admin, autocommit=True) as conn:
        pg_setup.setup_roles(conn)
        pg_setup.load_demo(conn, onboard.ROOT / "data" / "demo.db")
        pg_setup.grant_readers(conn)
    reader = pg_setup.role_url(admin, pg_setup.SQL_ROLE, pg_setup.role_password("analyst_sql"))
    assert onboard.check_postgres(reader, "shop") == 0
    assert "personal, hidden by default: email" in capsys.readouterr().out
    assert onboard.check_postgres(admin, "shop") == 1
    assert "can write to customers" in capsys.readouterr().out
    with pytest.raises(OnboardError, match="no schema"):
        onboard.check_postgres(reader, "nowhere")
    with pytest.raises(OnboardError) as failed:
        onboard.check_postgres("postgresql://x:s3cret@localhost:1/none", "shop")
    assert "s3cret" not in str(failed.value)
