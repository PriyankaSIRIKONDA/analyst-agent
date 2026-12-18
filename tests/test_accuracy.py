"""The accuracy add-ons: value search, candidates with a vote, the result check and worked
examples. Unit tests for accuracy.py, then the graph with scripted models (FakeLLM)."""

import asyncio
import json

import pytest

from analyst_agent.accuracy import (
    CANDIDATE_STRATEGIES,
    Example,
    ExampleStore,
    check_feedback,
    format_examples,
    format_values,
    matching_values,
    result_key,
    search_terms,
    text_columns,
    value_query,
    vote,
)
from analyst_agent.graph import GraphAgent, GraphLimits
from analyst_agent.llm import FakeLLM, tool_turn
from analyst_agent.mcp_tools import MCPTools
from make_examples import build_examples
from run_eval import graph_limits, oracle_graph_llms, parse_args, run_all

# ------------------------------------------------------------------ value search


def test_search_terms_puts_quoted_and_capitalised_values_first():
    terms = search_terms("How many cards are in the 'Ice Age' block by Wizards of the Coast?")
    assert terms[0] == "Ice Age"
    assert "Wizards" in terms[1] and "Coast" in terms[1]
    assert "cards" in terms and "block" in terms
    assert "How" not in terms and "many" not in terms


def test_search_terms_has_no_duplicates_and_a_limit():
    terms = search_terms("Paris paris PARIS london berlin madrid rome vienna oslo", limit=4)
    assert len(terms) == 4
    assert [t.lower() for t in terms].count("paris") == 1


def test_text_columns_keeps_text_and_untyped_columns():
    info = {"columns": [{"name": "id", "type": "INTEGER"}, {"name": "name", "type": "TEXT"},
                        {"name": "code", "type": "varchar(10)"}, {"name": "x", "type": ""},
                        {"name": "price", "type": "REAL"}]}
    assert text_columns(info) == ["name", "code", "x"]


def test_value_query_escapes_quotes_and_uses_ilike_on_postgres():
    sql = value_query('my "t"', "name", ["O'Brien"], "sqlite")
    assert sql == ('SELECT DISTINCT "name" FROM "my ""t""" WHERE "name" LIKE \'%O\'\'Brien%\' '
                   "LIMIT 5")
    assert " ILIKE " in value_query("t", "c", ["a", "b"], "postgres")
    assert value_query("t", "c", ["a", "b"], "sqlite").count(" LIKE ") == 2


def test_matching_values_and_format():
    kept = matching_values([["Ice Age"], ["ice age remastered"], [None], ["Other"]], ["ice age"])
    assert kept == ["Ice Age", "ice age remastered"]
    block = format_values({"sets.block": kept})
    assert "sets.block: 'Ice Age', 'ice age remastered'" in block
    assert format_values({}) == ""


# ------------------------------------------------------------------------- vote


def ok(rows):
    return {"ok": True, "columns": ["a"], "rows": rows}


def test_vote_picks_the_result_most_candidates_share():
    winner, votes = vote([ok([[1]]), ok([[2]]), ok([[2]]), None, {"ok": False, "error": "x"}])
    assert (winner, votes) == (1, 2)


def test_vote_ignores_row_order_duplicates_and_float_noise():
    a = ok([[1, 0.333333333], [2, 1.0]])
    b = ok([[2, 1.0], [1, 0.33333334], [2, 1.0]])
    assert result_key(a["rows"]) == result_key(b["rows"])
    assert vote([ok([[9]]), a, b]) == (1, 2)


def test_vote_ties_go_to_the_earlier_candidate_and_empty_results_lose():
    assert vote([ok([[1]]), ok([[2]])]) == (0, 1)
    assert vote([ok([]), ok([[2]])]) == (1, 1)
    assert vote([None, {"ok": False}]) == (None, 0)


def test_there_is_one_plain_prompt_and_distinct_strategies():
    assert CANDIDATE_STRATEGIES[0] == ""
    assert len(set(CANDIDATE_STRATEGIES)) == len(CANDIDATE_STRATEGIES)


def test_check_feedback_names_the_problem_and_the_rows():
    text = check_feedback("Duplicate rows.", ok([[1], [1]]))
    assert "Duplicate rows." in text and "2 row(s)" in text and "[[1], [1]]" in text


# --------------------------------------------------------------------- examples


def test_example_store_finds_similar_questions(tmp_path):
    path = tmp_path / "ex.jsonl"
    rows = [
        {"question": "How many schools are in Alameda county?", "evidence": "",
         "sql": "SELECT COUNT(*) FROM schools WHERE County = 'Alameda'", "db_id": "schools"},
        {"question": "Which driver won the race in 2009?", "evidence": "won means position 1",
         "sql": "SELECT d.name FROM drivers d", "db_id": "f1"},
        {"question": "", "sql": "SELECT 1"},  # incomplete rows are skipped
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    store = ExampleStore.from_file(path)
    assert len(store) == 2
    best = store.search("How many schools are in the county of Fresno?", k=1)
    assert best[0].db_id == "schools"
    assert store.search("How many schools are in Fresno?", k=3, exclude_db="schools") == []
    assert store.search("unrelated words entirely", k=3) == []


def test_format_examples():
    text = format_examples([Example("Q one?", "SELECT 1", "hint here")])
    assert "Q: Q one?\nHint: hint here\nSQL: SELECT 1" in text
    assert format_examples([]) == ""


def test_make_examples_drops_test_databases_and_questions():
    records = [
        {"db_id": "f1", "question": "A?", "evidence": "", "SQL": "SELECT  1"},
        {"db_id": "schools", "question": "B?", "SQL": "SELECT 2"},  # a test database
        {"db_id": "f1", "question": "Test question?", "SQL": "SELECT 3"},  # a test question
        {"db_id": "f1", "question": "A?", "SQL": "SELECT 1"},  # duplicate
        {"db_id": "f1", "question": "C?"},  # no SQL
    ]
    gold = [{"db_id": "schools", "question": "test question?"}]
    kept, dropped = build_examples(records, gold)
    assert kept == [{"question": "A?", "evidence": "", "sql": "SELECT 1", "db_id": "f1"}]
    assert dropped == {"same_database": 1, "same_question": 1, "incomplete": 1, "duplicate": 1}


# ------------------------------------------------------------------- the graph


def route():
    return tool_turn(("route", {"route": "sql"}))


def write(sql):
    return tool_turn(("write_sql", {"sql": sql, "tables_used": ["items"]}))


def answer(text="done"):
    return tool_turn(("final_answer", {"answer": text}))


def check(verdict="ok", problem=""):
    return tool_turn(("check_result", {"verdict": verdict, "problem": problem}))


def fake(writer, checker=(), explainer=None):
    explainer = explainer if explainer is not None else [answer()]
    return {
        "router": FakeLLM([route()]),
        "sql_writer": FakeLLM(list(writer)),
        "checker": FakeLLM(list(checker)),
        "explainer": FakeLLM(list(explainer)),
        "rewriter": FakeLLM([tool_turn(("search_query", {"query": "items"}))] * 5),
    }


def ask(db, docs, llms, question, limits, examples=None):
    async def go():
        async with MCPTools.in_process(db.path, docs) as tools:
            agent = GraphAgent(llms, tools, limits=limits, examples=examples)
            return await agent.arun(question)

    return asyncio.run(go())


COUNT = "SELECT COUNT(*) FROM items"


def test_defaults_change_nothing(db, docs_file):
    llms = fake([write(COUNT)])
    result = ask(db, docs_file, llms, "How many items?", GraphLimits())
    assert result.status == "ok" and result.steps == 3
    assert result.vote == {} and result.checks_used == 0
    assert llms["checker"].calls == []
    assert "value_search" not in [c["name"] for c in result.tool_calls]


def test_value_search_shows_stored_values_to_the_writer(db, docs_file):
    llms = fake([write("SELECT price FROM items WHERE name = 'item7'")])
    result = ask(db, docs_file, llms, "What is the price of item7?",
                 GraphLimits(value_search=True))
    assert result.status == "ok"
    prompt = llms["sql_writer"].calls[0][1]["content"]
    assert "items.name: 'item7'" in prompt
    record = next(c for c in result.tool_calls if c["name"] == "value_search")
    assert record["result"]["matches"] == 1 and "item7" in record["arguments"]["terms"]


def test_value_search_with_no_match_adds_nothing(db, docs_file):
    llms = fake([write(COUNT)])
    ask(db, docs_file, llms, "How many zebras?", GraphLimits(value_search=True))
    assert "Stored values" not in llms["sql_writer"].calls[0][1]["content"]


def test_the_vote_keeps_the_answer_most_candidates_share(db, docs_file):
    majority = "SELECT COUNT(*) AS n FROM items"
    llms = fake([write("SELECT COUNT(*) FROM items WHERE id > 5"), write(majority),
                 write(COUNT), write("SELECT nope FROM items")])
    result = ask(db, docs_file, llms, "How many items?", GraphLimits(candidates=4))
    assert result.status == "ok"
    assert result.answer.sql == majority  # the first of the two that returned 20
    assert result.vote == {"candidates": 4, "ran": 3, "votes": 2}
    assert result.steps == 6  # router, 4 drafts, explainer
    assert result.answer.tables_used == ["items"]
    # each draft after the first got its own approach in the system prompt
    systems = [call[0]["content"] for call in llms["sql_writer"].calls]
    assert CANDIDATE_STRATEGIES[1] in systems[1] and CANDIDATE_STRATEGIES[1] not in systems[0]


def test_when_no_candidate_runs_one_repaired_query_follows(db, docs_file):
    llms = fake([write("SELECT nope FROM items"), write("DELETE FROM items"), write(COUNT)])
    result = ask(db, docs_file, llms, "How many items?", GraphLimits(candidates=2))
    assert result.status == "ok" and result.repairs_used == 1
    assert result.answer.sql == COUNT
    assert len(llms["sql_writer"].calls) == 3  # two drafts, then one repair
    assert "no such column" in llms["sql_writer"].calls[2][1]["content"]
    assert db.run_sql(COUNT)["rows"] == [[20]]


def test_the_check_sends_a_wrong_result_back_once(db, docs_file):
    llms = fake([write("SELECT name FROM items WHERE id = 99"), write("SELECT name FROM items "
                                                                       "WHERE id = 9")],
                checker=[check("wrong", "No rows: id 99 does not exist.")])
    result = ask(db, docs_file, llms, "Name of item 9?", GraphLimits(result_check=True))
    assert result.status == "ok" and result.checks_used == 1
    assert result.answer.sql.endswith("id = 9")
    assert '"row_count": 0' in llms["checker"].calls[0][1]["content"]
    retry = llms["sql_writer"].calls[1][1]["content"]
    assert "id 99 does not exist" in retry
    assert llms["checker"].tool_choices[0]["function"]["name"] == "check_result"


def test_an_ok_check_goes_straight_to_the_answer(db, docs_file):
    llms = fake([write(COUNT)], checker=[check("ok")])
    result = ask(db, docs_file, llms, "How many?", GraphLimits(result_check=True))
    assert result.status == "ok" and result.checks_used == 1
    assert len(llms["sql_writer"].calls) == 1


def test_a_failed_fix_keeps_the_checked_result(db, docs_file):
    llms = fake([write(COUNT), write("SELECT nope FROM items")],
                checker=[check("wrong", "Maybe wrong.")])
    result = ask(db, docs_file, llms, "How many?",
                 GraphLimits(result_check=True, max_repairs=0))
    assert result.status == "ok"
    assert result.answer.sql == COUNT
    assert "[[20]]" in llms["explainer"].calls[0][1]["content"]


def test_unanimous_candidates_skip_the_check(db, docs_file):
    llms = fake([write(COUNT)] * 3)
    result = ask(db, docs_file, llms, "How many?",
                 GraphLimits(candidates=3, result_check=True))
    assert result.vote["votes"] == 3 and result.checks_used == 0
    assert llms["checker"].calls == []


def test_a_split_vote_is_checked(db, docs_file):
    llms = fake([write(COUNT), write("SELECT 1")], checker=[check("ok")])
    result = ask(db, docs_file, llms, "How many?",
                 GraphLimits(candidates=2, result_check=True))
    assert result.checks_used == 1 and result.answer.sql == COUNT


def test_the_writer_sees_worked_examples(db, docs_file):
    store = ExampleStore([Example("What is the most expensive product?",
                                  "SELECT name FROM products ORDER BY price DESC LIMIT 1")])
    llms = fake([write("SELECT name FROM items ORDER BY price DESC LIMIT 1")])
    ask(db, docs_file, llms, "Which item is the most expensive?", GraphLimits(), examples=store)
    prompt = llms["sql_writer"].calls[0][1]["content"]
    assert "Worked examples" in prompt and "FROM products ORDER BY price DESC" in prompt


def test_accuracy_settings():
    limits = GraphLimits.accuracy()
    assert (limits.candidates, limits.value_search, limits.result_check) == (5, True, True)
    assert limits.max_steps == 20
    assert GraphLimits.accuracy(candidates=3).candidates == 3


def test_full_accuracy_flow_fits_the_step_budget(db, docs_file):
    llms = fake([write(COUNT), write("SELECT 1"), write("SELECT 2"), write("SELECT 3"),
                 write("SELECT 4"), write("SELECT COUNT(*) AS n FROM items")],
                checker=[check("wrong", "Check it again.")])
    result = ask(db, docs_file, llms, "How many items?", GraphLimits.accuracy())
    assert result.status == "ok" and result.checks_used == 1
    assert result.answer.sql == "SELECT COUNT(*) AS n FROM items"


# --------------------------------------------------------------------- run_eval


def test_run_eval_accuracy_flags():
    limits = graph_limits(parse_args(["--engine", "graph", "--accuracy"]))
    assert (limits.candidates, limits.value_search, limits.result_check) == (5, True, True)
    limits = graph_limits(parse_args(["--engine", "graph", "--accuracy", "--candidates", "3",
                                      "--no-repair"]))
    assert limits.candidates == 3 and limits.max_repairs == 0
    limits = graph_limits(parse_args(["--engine", "graph", "--value-search"]))
    assert limits.value_search and not limits.result_check and limits.candidates == 1
    assert len(oracle_graph_llms("SELECT 1", 4)["sql_writer"].script) == 4


def test_oracle_accuracy_run_scores_every_question(tmp_path):
    out = tmp_path / "run.jsonl"
    run_all(parse_args(["--engine", "graph", "--oracle", "--accuracy", "--out", str(out),
                        "--limit", "4"]))
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 4 and all(r["correct"] for r in rows)
    assert rows[0]["config"]["candidates"] == 5 and rows[0]["config"]["value_search"]
    assert rows[0]["vote"]["votes"] == 5


def test_accuracy_flags_need_the_graph_engine(tmp_path):
    with pytest.raises(SystemExit):
        run_all(parse_args(["--oracle", "--accuracy", "--out", str(tmp_path / "r.jsonl")]))


def test_examples_that_hold_a_test_question_are_refused(tmp_path):
    gold = tmp_path / "gold.jsonl"
    gold.write_text(json.dumps({"id": "q1", "question": "How many items?",
                                "gold_sql": COUNT}) + "\n", encoding="utf-8")
    examples = tmp_path / "ex.jsonl"
    examples.write_text(json.dumps({"question": "how many items?", "sql": COUNT}) + "\n",
                        encoding="utf-8")
    with pytest.raises(SystemExit, match="test question"):
        run_all(parse_args(["--engine", "graph", "--oracle", "--gold", str(gold),
                            "--examples", str(examples), "--out", str(tmp_path / "r.jsonl")]))


def test_resume_refuses_a_run_with_other_accuracy_settings(tmp_path):
    out = tmp_path / "run.jsonl"
    run_all(parse_args(["--engine", "graph", "--oracle", "--out", str(out), "--limit", "1"]))
    with pytest.raises(SystemExit):
        run_all(parse_args(["--engine", "graph", "--oracle", "--accuracy", "--out", str(out),
                            "--resume"]))


def test_search_terms_reads_an_apostrophe_inside_a_word_as_part_of_it():
    terms = search_terms("What is O'Brien's rate? Hint: 'Free Meal Count (K-12)'")
    assert terms[0] == "Free Meal Count (K-12)"
    assert "Brien" not in terms
