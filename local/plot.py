"""
Renders `final_chart_data` from an endpoint response to a standalone HTML page,
the way a frontend using Plotly would, so you can see what users would get.
"""

import html
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from .warehouse import LOCAL_DIR

PLOTS_DIR = LOCAL_DIR / "plots"
PLOTLY_JS = "https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2/plotly.min.js"


def is_plotly_shape(chart: dict[str, Any]) -> bool:
    """True if the chart is in the shape post_process_chart produces."""
    traces = chart.get("data")
    return (
        isinstance(chart.get("layout"), dict)
        and isinstance(traces, list)
        and bool(traces)
        and all(isinstance(t, dict) and "x" in t and "y" in t for t in traces)
    )


def _script_json(value: Any) -> str:
    # Keep "</script>" inside data from closing the script tag.
    return json.dumps(value, ensure_ascii=False, default=str).replace("</", "<\\/")


def write_chart_html(chart: dict[str, Any], query: str) -> Path:
    PLOTS_DIR.mkdir(exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", query.lower()).strip("-")[:40] or "chart"
    path = PLOTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}-{slug}.html"

    if is_plotly_shape(chart):
        body = f"""
<div id="chart"></div>
<script src="{PLOTLY_JS}"></script>
<script>
  const chart = {_script_json(chart)};
  Plotly.newPlot("chart", chart.data, chart.layout, {{responsive: true}});
</script>"""
    else:
        body = f"""
<p class="warn">This chart is not in the Plotly shape that <code>post_process_chart</code> produces
(<code>{{"layout": ..., "data": [{{"x", "y", "name", "type"}}]}}</code>), so a frontend
expecting that shape could not render it. Raw <code>final_chart_data</code>:</p>
<pre>{html.escape(json.dumps(chart, indent=2, ensure_ascii=False, default=str))}</pre>"""

    path.write_text(f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Testing data chart</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 24px; background: #fff; color: #1a1a1a; }}
  h1 {{ font-size: 16px; font-weight: 600; }}
  #chart {{ width: 100%; height: 75vh; }}
  .warn {{ background: #fff4e5; border-left: 4px solid #e08a00; padding: 8px 12px; }}
  pre {{ background: #f5f5f5; padding: 12px; overflow-x: auto; }}
</style>
</head>
<body>
<h1>{html.escape(query)}</h1>
{body}
</body>
</html>
""", encoding="utf-8")
    return path
