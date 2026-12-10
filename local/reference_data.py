"""Public Brazilian reference data that joins to the Olist tables.

Sources (all open data, fetched once and saved as CSV under local/data/raw/reference):
- IBGE localities API: states, regions and municipalities.
- IBGE SIDRA tables 6579 (population estimates) and 5938 (GDP by state).
- BrasilAPI: national holidays per year.
- Banco Central do Brasil SGS series 1 (USD/BRL PTAX selling rate) and 433 (IPCA monthly inflation).

The transform functions are pure, so they can be tested without network access.
"""

import calendar as calendar_module
import csv
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import requests

from .warehouse import DATA_DIR

REFERENCE_DIR = DATA_DIR / "raw" / "reference"
FIRST_DAY, LAST_DAY = date(2016, 9, 1), date(2018, 12, 31)
YEARS = range(FIRST_DAY.year, LAST_DAY.year + 1)

IBGE = "https://servicodados.ibge.gov.br/api"
URLS = {
    "states": f"{IBGE}/v1/localidades/estados",
    "municipalities": f"{IBGE}/v1/localidades/municipios",
    "state_population": f"{IBGE}/v3/agregados/6579/periodos/2017|2018/variaveis/9324?localidades=N3[all]",
    "municipality_population": f"{IBGE}/v3/agregados/6579/periodos/2018/variaveis/9324?localidades=N6[all]",
    "state_gdp": f"{IBGE}/v3/agregados/5938/periodos/2017/variaveis/37?localidades=N3[all]",
    "holidays": "https://brasilapi.com.br/api/feriados/v1/{year}",
    # A week early, so the first days have a rate to carry even if the range starts on a weekend or holiday.
    "usd_brl": "https://api.bcb.gov.br/dados/serie/bcdata.sgs.1/dados?formato=json"
    f"&dataInicial={FIRST_DAY - timedelta(days=7):%d/%m/%Y}&dataFinal={LAST_DAY:%d/%m/%Y}",
    "ipca": "https://api.bcb.gov.br/dados/serie/bcdata.sgs.433/dados?formato=json"
    f"&dataInicial={FIRST_DAY:%d/%m/%Y}&dataFinal={LAST_DAY:%d/%m/%Y}",
}

FILES = ["regions.csv", "states.csv", "municipalities.csv", "calendar.csv", "exchange_rates.csv", "inflation.csv"]


def city_key_sql(expression: str) -> str:
    """SQL that normalizes a city name: no accents, lowercase, hyphens and apostrophes as spaces.

    Used on both sides of the city join (IBGE names and Olist's city text), so they match by construction.
    """
    return (
        f"trim(regexp_replace(regexp_replace(lower(strip_accents({expression})), '[-'']', ' ', 'g'), "
        r"'\s+', ' ', 'g'))"
    )


# ============================================================
# Download
# ============================================================
def download(target: Path = REFERENCE_DIR) -> None:
    """Fetch the sources and write the reference CSVs, skipping files that already exist."""
    if all((target / name).exists() for name in FILES):
        return
    target.mkdir(parents=True, exist_ok=True)
    print("Downloading reference data from IBGE, BrasilAPI and Banco Central...")
    states = state_rows(_get(URLS["states"]), _get(URLS["state_population"]), _get(URLS["state_gdp"]))
    _write(target / "states.csv", states)
    _write(target / "regions.csv", region_rows(states))
    _write(
        target / "municipalities.csv",
        municipality_rows(_get(URLS["municipalities"]), _get(URLS["municipality_population"])),
    )
    holidays = {year: _get(URLS["holidays"].format(year=year)) for year in YEARS}
    _write(target / "calendar.csv", calendar_rows(holidays, FIRST_DAY, LAST_DAY))
    _write(target / "exchange_rates.csv", exchange_rate_rows(_get(URLS["usd_brl"]), FIRST_DAY, LAST_DAY))
    _write(target / "inflation.csv", inflation_rows(_get(URLS["ipca"])))


def _get(url: str) -> Any:
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    return response.json()


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write to a temporary file and rename it into place, so an interrupted run never leaves a partial CSV
    that a later run would take as complete."""
    partial = path.with_name(path.name + ".partial")
    with open(partial, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    partial.replace(path)


# ============================================================
# Transforms (pure)
# ============================================================
def _sidra_values(payload: list[dict]) -> dict[str, dict[str, str]]:
    """IBGE SIDRA response -> {locality id: {period: value}}."""
    series = payload[0]["resultados"][0]["series"]
    return {s["localidade"]["id"]: s["serie"] for s in series}


def state_rows(states: list[dict], population: list[dict], gdp: list[dict]) -> list[dict[str, Any]]:
    people, product = _sidra_values(population), _sidra_values(gdp)
    rows = []
    for state in sorted(states, key=lambda s: s["sigla"]):
        sid = str(state["id"])
        population_2017 = int(people[sid]["2017"])
        gdp_2017 = int(product[sid]["2017"]) * 1000  # SIDRA reports thousands of reais
        rows.append({
            "state_code": state["sigla"],
            "state_name": state["nome"],
            "region_code": state["regiao"]["sigla"],
            "region_name": state["regiao"]["nome"],
            "population_2017": population_2017,
            "population_2018": int(people[sid]["2018"]),
            "gdp_2017_brl": gdp_2017,
            "gdp_per_capita_2017_brl": round(gdp_2017 / population_2017, 2),
        })
    return rows


def _int_or_blank(value: str | None) -> int | str:
    """SIDRA marks missing values with symbols such as "..." or "-"; those become blank (null when loaded)."""
    return int(value) if value and value.isdigit() else ""


def region_rows(states: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sum state figures to Brazil's five regions, so region-level questions have their own table."""
    regions: dict[str, dict[str, Any]] = {}
    for state in states:
        region = regions.setdefault(state["region_code"], {
            "region_code": state["region_code"], "region_name": state["region_name"], "state_count": 0,
            "population_2017": 0, "population_2018": 0, "gdp_2017_brl": 0,
        })
        region["state_count"] += 1
        for field in ("population_2017", "population_2018", "gdp_2017_brl"):
            region[field] += state[field]
    for region in regions.values():
        region["gdp_per_capita_2017_brl"] = round(region["gdp_2017_brl"] / region["population_2017"], 2)
    return sorted(regions.values(), key=lambda r: r["region_code"])


def _municipality_state(municipality: dict) -> str:
    # A few municipalities have no micro-region in the API; the immediate region always names the state.
    micro = municipality.get("microrregiao")
    if micro:
        return micro["mesorregiao"]["UF"]["sigla"]
    return municipality["regiao-imediata"]["regiao-intermediaria"]["UF"]["sigla"]


def municipality_rows(municipalities: list[dict], population: list[dict]) -> list[dict[str, Any]]:
    people = _sidra_values(population)
    return [
        {
            "municipality_id": m["id"],
            "municipality_name": m["nome"],
            "state_code": _municipality_state(m),
            "population_2018": _int_or_blank(people.get(str(m["id"]), {}).get("2018")),
        }
        for m in sorted(municipalities, key=lambda m: m["id"])
    ]


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """The n-th given weekday (Monday=0) of a month."""
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))


def retail_events(year: int) -> dict[date, str]:
    """Big Brazilian e-commerce dates that are not public holidays."""
    black_friday = _nth_weekday(year, 11, calendar_module.THURSDAY, 4) + timedelta(days=1)
    return {
        black_friday: "Black Friday",
        black_friday + timedelta(days=3): "Cyber Monday",
        _nth_weekday(year, 5, calendar_module.SUNDAY, 2): "Mother's Day",
    }


def calendar_rows(holidays_by_year: dict[int, list[dict]], first: date, last: date) -> list[dict[str, Any]]:
    holidays = {
        date.fromisoformat(h["date"]): h["name"]
        for year_holidays in holidays_by_year.values()
        for h in year_holidays
        if h.get("type", "national") == "national"
    }
    events = {day: name for year in range(first.year, last.year + 1) for day, name in retail_events(year).items()}
    rows, day = [], first
    while day <= last:
        is_weekend = day.weekday() >= 5
        holiday = holidays.get(day, "")
        rows.append({
            "date": day.isoformat(),
            "year": day.year,
            "month": day.month,
            "month_start": day.replace(day=1).isoformat(),
            "weekday": calendar_module.day_name[day.weekday()],
            "is_weekend": is_weekend,
            "holiday_name": holiday,
            "is_holiday": bool(holiday),
            "is_business_day": not is_weekend and not holiday,
            "retail_event": events.get(day, ""),
        })
        day += timedelta(days=1)
    return rows


def _bcb_date(value: str) -> str:
    day, month, year = value.split("/")
    return f"{year}-{month}-{day}"


def exchange_rate_rows(series: list[dict], first: date, last: date) -> list[dict[str, Any]]:
    """One row per day. Quotes exist only on business days, so other days carry the latest earlier quote,
    with rate_date recording which day it came from. A plain join on date then covers every order."""
    quotes = {date.fromisoformat(_bcb_date(p["data"])): float(p["valor"]) for p in series}
    earlier = [day for day in quotes if day < first]
    rows, day, latest = [], first, max(earlier) if earlier else None
    while day <= last:
        if day in quotes:
            latest = day
        if latest is not None:
            rows.append({"date": day.isoformat(), "usd_brl": quotes[latest], "rate_date": latest.isoformat()})
        day += timedelta(days=1)
    return rows


def inflation_rows(series: list[dict]) -> list[dict[str, Any]]:
    return [{"month": _bcb_date(point["data"]), "ipca_pct": float(point["valor"])} for point in series]
