"""Run the local natural-language SQL assistant."""


import argparse
import functools
import html
import json
import re
import sys
import webbrowser
from typing import Any

from local import bootstrap

bootstrap.install()

from loguru import logger  # noqa: E402
from rich.console import Console  # noqa: E402
from rich.markdown import Markdown  # noqa: E402
from rich.markup import escape  # noqa: E402
from rich.panel import Panel  # noqa: E402
from rich.syntax import Syntax  # noqa: E402
from rich.table import Table  # noqa: E402
from rich.text import Text  # noqa: E402

from local import plot, seed_db, trace, warehouse  # noqa: E402

LOG_FILE = warehouse.LOCAL_DIR / "logs" / "run.log"
console = Console()


# ============================================================
# Pipeline loading + instrumentation
# ============================================================
_instrumented = False


def load_pipeline(retrieval: str | None = None, top_k: int | None = None):
    from endpoint.data_assistant import llm_chain
    from endpoint.data_assistant.chains.sql import chain as sql_chain
    from endpoint.data_assistant.chains.sql import sql_run
    from endpoint.data_assistant.config import llm_service, schema_retrieval_config

    # Same dict object chains/sql/chain.py passes to every agent, so update it in place.
    if retrieval:
        schema_retrieval_config["mode"] = retrieval
    if top_k:
        schema_retrieval_config["top_k"] = top_k
    global _instrumented
    if not _instrumented:
        # Wrap once per process; wrapping again would record every event twice.
        _trace_llm_calls(llm_service)
        _tag_sql_agent_threads(sql_chain)
        _trace_schema_context(sql_run)
        _instrumented = True
    return llm_chain.DataAssistant().get_full_chain()


def _trace_llm_calls(gateway) -> None:
    """Record every LLM call (rendered prompt, output, token usage)."""
    invoke = gateway.invoke

    def traced(prompt, stage_name: str = "unknown_step", model_name: str | None = None, **kwargs):
        template_vars = {k: v for k, v in kwargs.items() if k not in ("output_parser", "extra_param")}
        try:
            rendered = prompt.format(**template_vars)
        except Exception:
            rendered = str(prompt)
        trace.record("llm_start", stage=stage_name, model=model_name, prompt=rendered)
        try:
            result, usage = invoke(prompt, stage_name=stage_name, model_name=model_name, **kwargs)
        except Exception as e:
            trace.record("llm_error", stage=stage_name, error=str(e))
            raise
        trace.record("llm_end", stage=stage_name, output=result, usage=usage)
        return result, usage

    gateway.invoke = traced


def _tag_sql_agent_threads(sql_chain_module) -> None:
    """Label trace events from each parallel SQL agent with its agent name."""
    run_sql_agent = sql_chain_module.run_sql_agent

    @functools.wraps(run_sql_agent)
    def tagged(inputs: dict[str, Any]) -> dict[str, Any]:
        token = trace.current_agent.set(str(inputs["agent_name"]).lower())
        try:
            return run_sql_agent(inputs)
        finally:
            trace.current_agent.reset(token)

    sql_chain_module.run_sql_agent = tagged


def _trace_schema_context(sql_run_module) -> None:
    """Record the size of the schema text each agent hands to the query-plan prompt."""
    retrieve = sql_run_module.retrieve_schemas_str

    @functools.wraps(retrieve)
    def traced(*args, **kwargs) -> str:
        schema_str = retrieve(*args, **kwargs)
        trace.record(
            "schema_context",
            mode=(kwargs.get("retrieval") or {}).get("mode", "full"),
            tables=schema_str.count("TABLE:"),
            columns=schema_str.count("\n    - "),
            chars=len(schema_str),
        )
        return schema_str

    sql_run_module.retrieve_schemas_str = traced


# ============================================================
# Live printing
# ============================================================
def _stage_label(stage: str) -> str:
    if stage.startswith("Router"):
        return "1. Router: pick agents / answer directly"
    if stage.startswith("Running instruction text"):
        return "2b. Query plan (schema understanding)"
    if stage.startswith("Running sql agent generation"):
        return "2c. SQL generation"
    if stage.startswith("SQL fix prompt"):
        return "2e. SQL repair: " + stage.split("(", 1)[-1].rstrip(")")
    if stage.startswith("Running synthesize"):
        return "3. Synthesize final answer"
    return stage


def make_printer(show_prompts: bool):
    def print_event(event: dict[str, Any]) -> None:
        tag = f"[bold cyan]\\[{event['agent']}][/] " if event["agent"] else ""
        kind = event["kind"]

        if kind == "llm_start":
            console.rule(f"{tag}{_stage_label(event['stage'])}", align="left")
            if show_prompts:
                console.print(Panel(Text(event["prompt"]), title="prompt", border_style="dim"))
            else:
                console.print(f"[dim]prompt: {len(event['prompt']):,} chars (use --show-prompts to see it)[/]")
        elif kind == "llm_end":
            output = event["output"] if isinstance(event["output"], str) else json.dumps(event["output"])
            is_sql = "SQL" in _stage_label(event["stage"]) and "plan" not in _stage_label(event["stage"])
            body = Syntax(output, "sql", word_wrap=True) if is_sql else Text(output)
            usage = event["usage"] or {}
            cached = f", {usage['cached_prompt_tokens']:,} prompt tokens cached" if usage.get("cached_prompt_tokens") else ""
            console.print(Panel(body, title=f"{tag}LLM output", subtitle=f"{usage.get('total_tokens', '?')} tokens{cached}", border_style="green"))
        elif kind == "llm_error":
            console.print(f"{tag}[red]LLM call failed:[/] {escape(event['error'])}")
        elif kind == "schema_retrieval":
            if event["filters"]:
                console.print(f"{tag}key expansion: read {event['rows']} columns of the matched tables to add their PK/FK columns")
                return
            console.rule(f"{tag}2a. Schema retrieval", align="left")
            if event["zero_query_vector"]:
                console.print(
                    f"index [bold]{event['index']}[/]: {event['rows']} column docs across "
                    f"{len(event['tables'])} tables"
                )
                return
            console.print(f"index [bold]{event['index']}[/]: top {event['rows']} columns by similarity to the question")
            by_table: dict[str, list[str]] = {}
            for table, column, score in event["hits"]:
                by_table.setdefault(table.rsplit(".", 1)[-1], []).append(f"{column} {score:.2f}")
            for table, cols in by_table.items():
                console.print(Text(f"  {table}: {', '.join(cols)}"))
        elif kind == "schema_context":
            console.print(
                f"{tag}[dim]schema context ({event['mode']}): {event['tables']} tables, "
                f"{event['columns']} columns, {event['chars']:,} chars[/]"
            )
        elif kind == "sql_execute":
            title = "2d. Execute SQL" if event["ok"] else "2d. Execute SQL - [red]FAILED[/]"
            console.rule(f"{tag}{title}", align="left")
            if not event["ok"]:
                console.print(Text(event["error"], style="red"))
        elif kind == "sql_rows":
            cut_off = " (cut off; the query returned more)" if event.get("truncated") else ""
            console.print(f"{tag}[green]{event['row_count']} rows returned{cut_off}[/]")

    return print_event


# post_process_answer / post_process_table turn links into HTML <a> tags
# for the frontend. Rich renders inline HTML as blank lines, so convert them
# back for terminal display only (--json still shows the real payload).
_HTML_LINK = re.compile(r'<a\s+href="([^"]*)"[^>]*>(.*?)</a>', re.IGNORECASE | re.DOTALL)


def _links_to_markdown(text: str) -> str:
    return _HTML_LINK.sub(lambda m: f"[{html.unescape(m.group(2))}]({html.unescape(m.group(1))})", text)


def _links_to_text(text: str) -> str:
    return _HTML_LINK.sub(lambda m: html.unescape(m.group(2)), text)


def _sum_tokens(usage: Any) -> int:
    if isinstance(usage, dict):
        if "total_tokens" in usage:
            return int(usage["total_tokens"])
        return sum(_sum_tokens(v) for v in usage.values())
    if isinstance(usage, list):
        return sum(_sum_tokens(v) for v in usage)
    return 0


def print_summary(content: dict[str, Any], usage: dict[str, Any]) -> None:
    console.rule("[bold]Result", style="bold magenta")
    console.print(f"agents_to_use: [bold]{content.get('agents_to_use')}[/]")
    console.print("revised_query:", Text(str(content.get("revised_query"))))
    for agent, sql in (content.get("sql_queries_map") or {}).items():
        console.print(Panel(Syntax(sql or "", "sql", word_wrap=True), title=f"final SQL \\[{agent}]"))

    response = _links_to_markdown(content.get("final_response") or "")
    console.print(Panel(Markdown(response), title="final_response", border_style="magenta"))

    table_data = content.get("final_table_data") or {}
    rows = table_data.get("data") or []
    if rows:
        columns = table_data.get("columns") or list(rows[0].keys())
        shown = ", first 15" if len(rows) > 15 else ""
        table = Table(title=f"final_table_data ({len(rows)} rows{shown})")
        for col in columns:
            table.add_column(escape(str(col)), overflow="fold")
        for row in rows[:15]:
            # Text(), not str: data such as review text can contain [brackets] that Rich would read as markup.
            table.add_row(*(Text(_links_to_text(str(row.get(c, "")))) for c in columns))
        console.print(table)

    chart = content.get("final_chart_data") or {}
    if chart:
        traces = chart.get("data") or []
        console.print(Text(f"final_chart_data: {len(traces)} series, type={traces[0].get('type') if traces else None}, "
                           f"title={chart.get('layout', {}).get('title')!r}"))
    console.print(f"[dim]total tokens: {_sum_tokens(usage):,}  |  full log: {LOG_FILE}[/]")


# ============================================================
# Main
# ============================================================
HISTORY_MESSAGES_KEPT = 20


def add_turn(history: list[dict], query: str, content: dict[str, Any]) -> list[dict]:
    """Append a question and its answer, including the table and chart, keeping the last messages.

    The endpoint trims further for the model; this only stops a long session from growing without bound.
    """
    answer = {"role": "assistant", "content": content.get("final_response") or ""}
    if content.get("final_table_data"):
        answer["table"] = content["final_table_data"]
    if content.get("final_chart_data"):
        answer["chart"] = content["final_chart_data"]
    return [*history, {"role": "user", "content": query}, answer][-HISTORY_MESSAGES_KEPT:]


def build_request(query: str, llm: str, history: list[dict]) -> dict[str, Any]:
    """Same payload shape the serving endpoint receives."""
    payload = {"user_query": query, "llm": llm, "conversation_history": history}
    return {"messages": [{"role": "user", "content": json.dumps(payload)}]}


def show_chart(content: dict[str, Any], query: str) -> None:
    chart = content.get("final_chart_data") or {}
    if not chart:
        console.print("[yellow]--plot: the response has no chart (final_chart_data is empty).[/]")
        return
    path = plot.write_chart_html(chart, query)
    if not plot.is_plotly_shape(chart):
        console.print("[yellow]--plot: final_chart_data is not in Plotly shape; the page shows the raw JSON.[/]")
    console.print(f"[dim]chart: {path}[/]")
    webbrowser.open(path.as_uri())


def ask(chain, query: str, llm: str, history: list[dict], as_json: bool, show_plot: bool) -> dict[str, Any]:
    trace.reset()
    console.print(Panel(Text(query), title="user query", border_style="blue"))
    response = chain.invoke(build_request(query, llm, history))
    content = json.loads(response["choices"][0]["message"]["content"])
    if as_json:
        console.print_json(json.dumps(response, default=str))
    else:
        print_summary(content, response.get("usage") or {})
    if show_plot:
        show_chart(content, query)
    return content


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("query", nargs="?", help="Question to ask. Omit for interactive mode.")
    parser.add_argument("--llm", default="gpt-4.1", help="Model name from base_config.yaml (default: gpt-4.1). "
                        "Locally every name is served by LOCAL_LLM_MODEL.")
    parser.add_argument("--show-prompts", action="store_true", help="Print every fully rendered prompt.")
    parser.add_argument("--json", action="store_true", help="Print the raw endpoint response instead of a summary.")
    parser.add_argument("--retrieval", choices=["full", "vector"],
                        help="Schema retrieval mode (default: schema_retrieval.mode in config.yaml, i.e. full).")
    parser.add_argument("--top-k", type=int, help="Columns kept per agent in vector mode (default: config.yaml).")
    parser.add_argument("--plot", action="store_true", help="Open final_chart_data as a Plotly chart in your browser.")
    parser.add_argument("--verbose", action="store_true", help="Also stream the pipeline's own loguru logs.")
    args = parser.parse_args()

    LOG_FILE.parent.mkdir(exist_ok=True)
    logger.remove()
    logger.add(LOG_FILE, level="DEBUG", rotation="10 MB", retention=3)
    if args.verbose:
        logger.add(sys.stderr, level="INFO")

    if not warehouse.db_path().exists():
        console.print("[yellow]Local database not found, seeding it now...[/]")
        from endpoint.data_assistant.config import schema_retrieval_config

        retrieval_mode = args.retrieval or schema_retrieval_config.get("mode", "full")
        seed_db.build(with_embeddings=retrieval_mode == "vector")

    chain = load_pipeline(args.retrieval, args.top_k)
    trace.subscribe(make_printer(args.show_prompts))

    if args.query:
        ask(chain, args.query, args.llm, [], args.json, args.plot)
        return

    history: list[dict] = []
    console.print("[dim]Interactive mode. Ctrl-D or 'exit' to quit.[/]")
    while True:
        try:
            query = console.input("[bold blue]you> [/]").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if query.lower() in ("exit", "quit"):
            break
        if not query:
            continue
        content = ask(chain, query, args.llm, history, args.json, args.plot)
        history = add_turn(history, query, content)


if __name__ == "__main__":
    main()
