"""Smaller fixes from the audit: config merging, tracing, CSV paths and CLI rendering."""

import threading

import duckdb
from rich.console import Console

import local.run as cli
import local.trace as trace
from local.seed_db import TABLES, table_sql
from utility.config_loading import deep_merge


def test_deep_merge_does_not_share_nested_objects():
    base = {"llm": {"parameters": {"temperature": 0.0}}, "tags": ["a"]}
    custom = {"llm": {"models": {"m": {}}}, "extra": {"k": [1]}}
    merged = deep_merge(base, custom)
    assert merged == {"llm": {"parameters": {"temperature": 0.0}, "models": {"m": {}}}, "tags": ["a"], "extra": {"k": [1]}}
    merged["llm"]["parameters"]["temperature"] = 1.0
    merged["tags"].append("b")
    merged["extra"]["k"].append(2)
    assert base == {"llm": {"parameters": {"temperature": 0.0}}, "tags": ["a"]}
    assert custom == {"llm": {"models": {"m": {}}}, "extra": {"k": [1]}}


def test_a_listener_can_read_events_without_deadlocking(monkeypatch):
    monkeypatch.setattr(trace, "_listeners", [])
    monkeypatch.setattr(trace, "_events", [])
    seen = []
    trace.subscribe(lambda event: seen.append(len(trace.events())))
    worker = threading.Thread(target=trace.record, args=("test",), daemon=True)
    worker.start()
    worker.join(timeout=2)
    assert not worker.is_alive(), "record() deadlocked"
    assert seen == [1]


def test_csv_paths_with_a_quote_load(tmp_path):
    folder = tmp_path / "o'list"
    folder.mkdir()
    csv = folder / "product_category_name_translation.csv"
    csv.write_text("product_category_name,product_category_name_english\nbeleza_saude,health_beauty\n")
    rows = duckdb.connect().execute(table_sql(TABLES["commerce"]["category_translation"], csv)).fetchall()
    assert rows == [("beleza_saude", "health_beauty")]


def test_cli_table_shows_brackets_in_data_literally(monkeypatch):
    console = Console(record=True, width=200)
    monkeypatch.setattr(cli, "console", console)
    content = {"final_response": "", "final_table_data": {"columns": ["[col]"], "data": [{"[col]": "[bold]nota[/bold] [5]"}]}}
    cli.print_summary(content, {})
    output = console.export_text()
    assert "[bold]nota[/bold] [5]" in output and "[col]" in output
