"""Bring your own data: from a business's files or database to a working install.

    python -m analyst_agent.onboard files exports/*.csv --out data/acme --docs policies/
    python -m analyst_agent.onboard sheet "orders=https://docs.google.com/..." --out data/acme
    python -m analyst_agent.onboard check-postgres        # reads SQL_DATABASE_URL and SQL_SCHEMA

``files`` and ``sheet`` build ``<out>/data.db`` (SQLite) and ``<out>/docs/``, then print the lines
to put in ``.env``. Column types, dates and decimal commas are worked out from the values. What
could be read two ways, or was not clean, is printed as a warning instead of being decided in
silence, because a misread amount gives a wrong answer with a correct query.

One install serves one business. Two clients get two folders and two processes, so no bug in a
query check can show one client's data to the other.
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import re
import sqlite3
import sys
import tempfile
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

from analyst_agent.db import Database
from analyst_agent.policy import Policy

ROOT = Path(__file__).resolve().parents[2]
MAX_BYTES = 200 * 1024 * 1024
DOC_SUFFIXES = (".md", ".txt")
EMPTY = {"", "null", "none", "n/a", "na", "#n/a", "-"}
CURRENCY = re.compile(r"^(?:€|\$|£|EUR|USD|GBP)\s*|\s*(?:€|\$|£|EUR|USD|GBP)$", re.IGNORECASE)


class OnboardError(ValueError):
    """The input cannot be loaded. The message is for the person running the command."""


@dataclass
class Table:
    name: str
    columns: list[str]
    types: list[str]  # INTEGER, REAL, DATE, DATETIME or TEXT
    rows: list[list]
    primary_key: str | None = None
    foreign_keys: list[tuple[str, str, str]] = field(default_factory=list)  # column, table, key
    warnings: list[str] = field(default_factory=list)


# ------------------------------------------------------------------ reading


def clean_name(text: str) -> str:
    """A name that needs no quoting in SQL: ``Chiffre d'affaires (€)`` -> chiffre_d_affaires."""
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    name = re.sub(r"[^a-z0-9]+", "_", plain.lower()).strip("_")
    return f"c_{name}" if name[:1].isdigit() else name


def decode(raw: bytes) -> str:
    """UTF-8 (with or without BOM), UTF-16 as Excel writes it, else Windows-1252."""
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def split_rows(text: str) -> tuple[list[list[str]], str]:
    """The non-empty rows and the delimiter: the one that cuts the first line into most fields."""
    first = text.lstrip("\r\n").split("\n", 1)[0]
    delimiter = max(",;\t|", key=lambda d: len(next(csv.reader([first], delimiter=d), [])))
    rows = [r for r in csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
            if any(cell.strip() for cell in r)]
    return rows, delimiter


# ------------------------------------------------------------------ types


def _number(text: str, thousands: str, decimal: str) -> float | None:
    sign = -1 if text.startswith("-") else 1
    body = text.lstrip("+-")
    group = f"[{re.escape(thousands)}]"
    if not re.fullmatch(rf"(?:\d+|\d{{1,3}}(?:{group}\d{{3}})+)(?:{re.escape(decimal)}\d+)?", body):
        return None
    return sign * float(re.sub(group, "", body).replace(decimal, "."))


SPACES = " \u00a0\u202f"
STYLES: dict[str, Callable[[str], float | None]] = {
    "1234.56": lambda t: _number(t, SPACES, "."),
    "1,234.56": lambda t: _number(t, ",", "."),
    "1.234,56": lambda t: _number(t, ".", ","),
    "1 234,56": lambda t: _number(t, SPACES, ","),
}


def read_numbers(values: list[str], delimiter: str) -> tuple[list | None, str | None]:
    """(numbers, warning), or (None, None) when the column is not numeric."""
    bare = [CURRENCY.sub("", v).strip() for v in values]
    # 00123 is a code or a postcode, not the number 123
    if any(re.fullmatch(r"[+-]?0\d+", v) for v in bare):
        return None, None
    if any(re.fullmatch(r"\+?\d{16,}", v) for v in bare):  # card and barcode numbers
        return None, None
    fits = {}
    for style, parse in STYLES.items():
        numbers = [parse(v) for v in bare]
        if all(n is not None for n in numbers):
            fits[style] = numbers
    if not fits:
        return None, None
    # A semicolon file comes from a system that writes decimal commas.
    order = list(STYLES) if delimiter != ";" else ["1 234,56", "1.234,56", "1234.56", "1,234.56"]
    style = next(s for s in order if s in fits)
    different = [s for s in fits if fits[s] != fits[style]]
    warning = None
    if different:
        example = next(v for i, v in enumerate(values) if fits[different[0]][i] != fits[style][i])
        chosen = fits[style][values.index(example)]
        warning = f"{example!r} was read as {chosen:g}; it could also be in {different[0]} style"
    return fits[style], warning


DATE_FORMS = {
    "year first": ("%Y-%m-%d", "%Y/%m/%d"),
    "day first": ("%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y"),
    "month first": ("%m/%d/%Y", "%m-%d-%Y"),
}
TIME = re.compile(r"[T ](\d{1,2}:\d{2}(?::\d{2})?)(?:\.\d+)?Z?$")


def _date(text: str, form: str) -> tuple[date, str | None] | None:
    found = TIME.search(text)
    day, clock = (text[:found.start()], found[1]) if found else (text, None)
    if clock:
        clock = clock.zfill(8) if clock.count(":") == 2 else clock.zfill(5) + ":00"
    for pattern in DATE_FORMS[form]:
        try:
            return datetime.strptime(day, pattern).date(), clock
        except ValueError:
            continue
    return None


def read_dates(values: list[str]) -> tuple[list[str] | None, str, str | None]:
    """(ISO strings, DATE or DATETIME, warning), or (None, "", None)."""
    fits = {}
    for form in DATE_FORMS:
        parsed = [_date(v, form) for v in values]
        if all(parsed):
            fits[form] = parsed
    if not fits:
        return None, "", None
    form = next(iter(fits))
    parsed = fits[form]
    warning = None
    if len(fits) > 1 and fits[form] != list(fits.values())[1]:
        example = values[0]
        warning = f"dates like {example!r} were read day first; no value proves it"
    if any(clock for _, clock in parsed):
        return ([f"{d.isoformat()} {clock or '00:00:00'}" for d, clock in parsed], "DATETIME",
                warning)
    return [d.isoformat() for d, _ in parsed], "DATE", warning


def convert(values: list[str], delimiter: str) -> tuple[list, str, str | None]:
    """One column: (values with None for empty, SQL type, warning)."""
    cells = [v.strip() for v in values]
    full = [c for c in cells if c.lower() not in EMPTY]
    if not full:
        return [None] * len(cells), "TEXT", "it is empty"
    numbers, warning = read_numbers(full, delimiter)
    if numbers is not None:
        whole = all(n == int(n) and abs(n) < 2**53 for n in numbers)
        done, kind = ([int(n) for n in numbers] if whole else numbers), "INTEGER"
        kind = "INTEGER" if whole else "REAL"
    else:
        done, kind, warning = read_dates(full)
        if done is None:
            done, kind, warning = full, "TEXT", mixed(full, delimiter)
    filled = iter(done)
    return [None if c.lower() in EMPTY else next(filled) for c in cells], kind, warning


def mixed(values: list[str], delimiter: str) -> str | None:
    """A column that is almost numbers or dates: a few bad cells turned it into text."""
    for what, test in (("numbers", lambda v: read_numbers([v], delimiter)[0]),
                       ("dates", lambda v: read_dates([v])[0])):
        bad = [v for v in values if test(v) is None]
        if len(values) >= 10 and 0 < len(bad) <= len(values) * 0.05:
            return f"it is kept as text: {len(bad)} of {len(values)} values are not {what} " \
                   f"(for example {bad[0]!r})"
    return None


# ------------------------------------------------------------------ tables


def read_table(raw: bytes, name: str) -> Table:
    table_name = clean_name(name)
    if not table_name:
        raise OnboardError(f"{name}: the file name has no letters to name the table after.")
    if table_name.startswith("sqlite_"):
        table_name = f"t_{table_name}"
    rows, delimiter = split_rows(decode(raw))
    if len(rows) < 2:
        raise OnboardError(f"{name}: needs a header line and at least one row.")
    header, body = rows[0], rows[1:]
    width, warnings = len(header), []
    columns: list[str] = []
    for i, title in enumerate(header):
        base = column = clean_name(title) or f"column_{i + 1}"
        n = 2
        while column in columns:
            column, n = f"{base}_{n}", n + 1
        columns.append(column)
    uneven = [r for r in body if len(r) != width]
    longer = [r for r in uneven if any(c.strip() for c in r[width:])]
    if longer:
        raise OnboardError(
            f"{name}: {len(longer)} rows have more cells than the header has columns, for example "
            f"{delimiter.join(longer[0])[:80]!r}. Put quotes around text that holds {delimiter!r}."
        )
    if uneven:
        warnings.append(f"{len(uneven)} rows are shorter than the header; missing cells are empty")
    body = [(r + [""] * width)[:width] for r in body]
    types, converted = [], []
    for i, column in enumerate(columns):
        values, kind, warning = convert([r[i] for r in body], delimiter)
        types.append(kind)
        converted.append(values)
        if warning:
            warnings.append(f"{column}: {warning}")
    data = [list(r) for r in zip(*converted, strict=True)]
    repeated = sum(n - 1 for n in Counter(map(tuple, data)).values())
    if repeated:
        warnings.append(f"{repeated} rows are exact copies of another row; they are kept")
    return Table(table_name, columns, types, data, warnings=warnings)


def link(tables: list[Table]) -> None:
    """Find the primary keys, and the foreign keys whose values all exist in the other table."""
    keys: dict[str, Table] = {}
    for table in tables:
        single = table.name.removesuffix("s")
        for i, column in enumerate(table.columns):
            if column not in ("id", f"{single}_id", f"{table.name}_id", f"id_{single}"):
                continue
            values = [r[i] for r in table.rows]
            if None in values or len(set(values)) != len(values):
                table.warnings.append(f"{column}: looks like the key, but has empty or repeated "
                                      "values")
                continue
            table.primary_key = column
            for alias in {column, f"{single}_id", f"id_{single}"} - {"id"}:
                keys[alias] = table
            break
    for table in tables:
        for i, column in enumerate(table.columns):
            target = keys.get(column)
            if target is None or target is table or column == table.primary_key:
                continue
            known = {r[target.columns.index(target.primary_key)] for r in target.rows}
            values = [r[i] for r in table.rows if r[i] is not None]
            orphans = sum(v not in known for v in values)
            if orphans:
                table.warnings.append(f"{column}: {orphans} of {len(values)} values do not "
                                      f"exist in {target.name}; joins drop those rows")
            else:
                table.foreign_keys.append((column, target.name, target.primary_key))


def write_database(tables: list[Table], path: Path) -> None:
    """Build next to the target, then swap: a failed load leaves the old file untouched."""
    handle, name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(handle)
    try:
        conn = sqlite3.connect(name)
        with conn:
            for table in tables:
                parts = [
                    f'"{c}" {t}' + (" PRIMARY KEY" if c == table.primary_key else "")
                    for c, t in zip(table.columns, table.types, strict=True)
                ] + [f'FOREIGN KEY ("{c}") REFERENCES "{t}"("{k}")'
                     for c, t, k in table.foreign_keys]
                conn.execute(f'CREATE TABLE "{table.name}" ({", ".join(parts)})')
                marks = ", ".join("?" * len(table.columns))
                conn.executemany(f'INSERT INTO "{table.name}" VALUES ({marks})', table.rows)
        conn.close()
        os.chmod(name, 0o644)  # mkstemp gives 600, which a container's user cannot read
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


# ------------------------------------------------------------------ Google Sheets


SHEET = re.compile(r"^/spreadsheets/d/([A-Za-z0-9_-]{20,})(?:/|$)")


def sheet_export_url(link: str) -> str:
    """The CSV export of one tab. Only docs.google.com links: this command fetches nothing else."""
    parts = urllib.parse.urlsplit(link.strip())
    found = SHEET.match(parts.path)
    if parts.scheme != "https" or parts.netloc != "docs.google.com" or not found:
        raise OnboardError("Give the link of a Google Sheet: https://docs.google.com/spreadsheets/d/…")
    gid = re.search(r"\bgid=(\d+)", f"{parts.query}&{parts.fragment}")
    return (f"https://docs.google.com/spreadsheets/d/{found[1]}/export?format=csv"
            f"&gid={gid[1] if gid else 0}")


class _GoogleOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parts = urllib.parse.urlsplit(newurl)
        if parts.netloc == "accounts.google.com":
            raise OnboardError("This sheet is private. Share it as 'Anyone with the link: Viewer', "
                               "or download it as CSV and use the files command.")
        if parts.scheme != "https" or not parts.netloc.endswith(".googleusercontent.com"):
            raise OnboardError(f"Unexpected redirect to {parts.netloc}.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch_sheet(link: str) -> bytes:
    url = sheet_export_url(link)
    try:
        with urllib.request.build_opener(_GoogleOnly).open(url, timeout=30) as response:
            raw = response.read(MAX_BYTES + 1)
            kind = response.headers.get_content_type()
    except urllib.error.URLError as exc:
        raise OnboardError(f"The sheet could not be read: {exc}") from exc
    if kind != "text/csv":
        raise OnboardError("Google did not return a table. Check the link and that it is shared.")
    return raw


# ------------------------------------------------------------------ the install folder


GLOSSARY = """# About this data

The assistant reads this file before it writes a query. Say here what a new colleague would have to
ask you. Short sentences with exact values work best.

## Business words

- **Revenue**: (which amounts count? are cancelled orders, tax or shipping included?)
- **Active customer**: (bought something in the last how many months?)

## Tables

"""


def write_docs(tables: list[Table], out: Path, sources: list[Path]) -> list[str]:
    """Copy the documents, and start a glossary when there is none. Never overwrites a file."""
    docs = out / "docs"
    docs.mkdir(exist_ok=True)
    copied = []
    for source in sources:
        if source.is_dir():
            files = sorted(p for p in source.rglob("*") if p.is_file())
        else:
            files = [source]
        for path in files:
            if path.suffix.lower() not in DOC_SUFFIXES:
                print(f"  skipped {path.name}: only .md and .txt documents are read")
                continue
            target = docs / f"{path.stem}.md"
            if target.exists():
                print(f"  kept {target.name}: it is already there")
                continue
            target.write_text(decode(path.read_bytes()), "utf-8")
            copied.append(target.name)
    glossary = docs / "about_this_data.md"
    if not glossary.exists():
        lines = [f"- `{t.name}`: (what is one row?) Columns: {', '.join(t.columns)}."
                 for t in tables]
        glossary.write_text(GLOSSARY + "\n".join(lines) + "\n", "utf-8")
        copied.append(glossary.name)
    return copied


def build(tables: list[Table], out: Path, documents: list[Path], replace: bool) -> int:
    names = Counter(t.name for t in tables)
    if doubles := [n for n, c in names.items() if c > 1]:
        raise OnboardError(f"Two files give the same table name: {', '.join(doubles)}.")
    target = out / "data.db"
    if target.exists() and not replace:
        raise OnboardError(f"{target} exists. Add --replace to rebuild it from these files.")
    if out.resolve() == ROOT / "data":
        raise OnboardError("Use a folder of its own, for example data/acme.")
    out.mkdir(parents=True, exist_ok=True)
    link(tables)
    write_database(tables, target)
    policy, db = Policy.from_env(ROOT), Database(target)
    for table in tables:
        print(f"\n{table.name}: {len(table.rows)} rows")
        info = db.describe_table(table.name)
        personal = policy.personal_columns(info)
        links = {c: f" -> {t}.{k}" for c, t, k in table.foreign_keys}
        for column, kind in zip(table.columns, table.types, strict=True):
            notes = " key" if column == table.primary_key else links.get(column, "")
            print(f"  {column:<28} {kind}{notes}"
                  + ("  personal, hidden by default" if column in personal else ""))
        for warning in table.warnings:
            print(f"  ! {warning}")
    copied = write_docs(tables, out, documents)
    print(f"\nDocuments in {out / 'docs'}: {', '.join(copied) or 'unchanged'}")
    total = sum(len(t.warnings) for t in tables)
    home = out.resolve()  # .env paths are relative to the project
    home = home.relative_to(ROOT) if home.is_relative_to(ROOT) else home
    print(f"""
{total} warnings. Next:
1. Check the types and the warnings above. Fix the export and run this again if one is wrong.
2. Fill in {out / 'docs' / 'about_this_data.md'}.
3. Put these lines in .env and start the API:

DB_PATH={home / 'data.db'}
DOCS_PATH={home / 'docs'}
KNOWLEDGE_PATH={home / 'knowledge.db'}
APP_DB_PATH={home / 'app.db'}

4. Write 30 questions you know the answer to, and measure it: docs/onboarding.md, step 4.""")
    return 0


# ------------------------------------------------------------------ Postgres


def check_postgres(url: str, schema: str) -> int:
    """Is this a safe and useful connection? Reads the catalog only. Exit code 1 if not safe."""
    import psycopg

    from analyst_agent.pg_db import PostgresDatabase

    try:
        with psycopg.connect(url, connect_timeout=10) as conn:
            conn.read_only = True
            role, superuser = conn.execute(
                "SELECT current_user, rolsuper OR rolcreaterole OR rolbypassrls "
                "FROM pg_roles WHERE rolname = current_user").fetchone()
            tables = conn.execute(
                "SELECT c.relname, has_table_privilege(c.oid, 'SELECT'), "
                "has_table_privilege(c.oid, 'INSERT') OR has_table_privilege(c.oid, 'UPDATE') "
                "OR has_table_privilege(c.oid, 'DELETE') OR has_table_privilege(c.oid, 'TRUNCATE') "
                "FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
                "WHERE n.nspname = %s AND c.relkind IN ('r', 'p', 'v', 'm') ORDER BY 1", (schema,),
            ).fetchall()
            creates = conn.execute(
                "SELECT has_schema_privilege(oid, 'CREATE') FROM pg_namespace WHERE nspname = %s",
                (schema,)).fetchone()
    except psycopg.Error as exc:
        # The first line only, and never the URL: it holds the password.
        reason = str(exc).splitlines()[0]
        raise OnboardError(f"Cannot connect: {reason}") from None
    if creates is None:
        raise OnboardError(f"There is no schema {schema!r}. Set SQL_SCHEMA.")
    problems = []
    if superuser:
        problems.append(f"{role} has administrator rights")
    if creates[0]:
        problems.append(f"{role} can create tables in {schema}")
    if writable := [name for name, _, write in tables if write]:
        problems.append(f"{role} can write to {', '.join(writable[:5])}"
                        + (" and others" if len(writable) > 5 else ""))
    readable = [name for name, read, _ in tables if read]
    print(f"{len(readable)} of {len(tables)} tables in {schema} can be read by {role}.")
    if readable:
        policy, db = Policy.from_env(ROOT), PostgresDatabase(url, schema)
        try:
            for name in db.list_tables():
                info = db.describe_table(name)
                if not info.get("ok"):
                    continue
                personal = sorted(policy.personal_columns(info))
                note = f"; personal, hidden by default: {', '.join(personal)}" if personal else ""
                print(f"  {name}: {len(info['columns'])} columns{note}")
        finally:
            db.close()
    else:
        problems.append("no table can be read")
    if not problems:
        print("OK: the connection is read-only.")
        return 0
    for problem in problems:
        print(f"! {problem}")
    print(f"""
Make a login that can only read, as an administrator of the database:

CREATE ROLE analyst_reader LOGIN PASSWORD '<a new password>';
GRANT USAGE ON SCHEMA {schema} TO analyst_reader;
GRANT SELECT ON ALL TABLES IN SCHEMA {schema} TO analyst_reader;""")
    return 1


# ------------------------------------------------------------------ command line


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m analyst_agent.onboard",
                                     description="Load a business's own data.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("files", "CSV files, one per table"), ("sheet", "tabs of a Google Sheet")):
        command = commands.add_parser(name, help=text)
        if name == "files":
            command.add_argument("sources", nargs="+", type=Path, metavar="file.csv")
        else:
            command.add_argument("sources", nargs="+", metavar="name=link",
                                 help="the table name and the link of the tab")
        command.add_argument("--out", type=Path, required=True, help="folder of this business")
        command.add_argument("--docs", type=Path, nargs="*", default=[],
                             help="documents to search: .md or .txt files, or folders")
        command.add_argument("--replace", action="store_true", help="rebuild an existing database")
    commands.add_parser("check-postgres", help="test SQL_DATABASE_URL")
    args = parser.parse_args(argv)
    try:
        if args.command == "check-postgres":
            from dotenv import load_dotenv

            load_dotenv(ROOT / ".env")
            url = os.getenv("SQL_DATABASE_URL")
            if not url:
                raise OnboardError("Set SQL_DATABASE_URL in .env first.")
            return check_postgres(url, os.getenv("SQL_SCHEMA") or "shop")
        for path in args.docs:
            if not path.exists():
                raise OnboardError(f"{path} does not exist.")
        tables = []
        for source in args.sources:
            if args.command == "files":
                if source.suffix.lower() not in (".csv", ".tsv", ".txt"):
                    raise OnboardError(f"{source.name}: save it as CSV first (one file per sheet).")
                if not source.is_file():
                    raise OnboardError(f"{source} does not exist.")
                if source.stat().st_size > MAX_BYTES:
                    raise OnboardError(f"{source.name}: over 200 MB. Load it into Postgres.")
                raw, name = source.read_bytes(), source.stem
            else:
                name, _, address = source.partition("=")
                if not address.startswith("https://"):
                    raise OnboardError(f"Write name=link, for example orders={source[:40]}…")
                raw = fetch_sheet(address)
                if len(raw) > MAX_BYTES:
                    raise OnboardError(f"{name}: over 200 MB. Load it into Postgres.")
            tables.append(read_table(raw, name))
        return build(tables, args.out, args.docs, args.replace)
    except (OnboardError, csv.Error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
