"""Reference data transforms, from API payloads to CSV rows. No network access."""

from datetime import date

import duckdb
import pytest

from local.reference_data import (
    calendar_rows, city_key_sql, exchange_rate_rows, inflation_rows, municipality_rows, region_rows, retail_events,
    state_rows,
)


def sidra(values):
    return [{"resultados": [{"series": [{"localidade": {"id": k}, "serie": v} for k, v in values.items()]}]}]


def test_state_rows_compute_gdp_per_capita_in_reais():
    states = [{"id": 35, "sigla": "SP", "nome": "São Paulo", "regiao": {"sigla": "SE", "nome": "Sudeste"}}]
    rows = state_rows(states, sidra({"35": {"2017": "1000", "2018": "1100"}}), sidra({"35": {"2017": "50"}}))
    assert rows == [{"state_code": "SP", "state_name": "São Paulo", "region_code": "SE", "region_name": "Sudeste",
                     "population_2017": 1000, "population_2018": 1100, "gdp_2017_brl": 50_000,
                     "gdp_per_capita_2017_brl": 50.0}]


def test_region_rows_sum_their_states():
    states = [
        {"region_code": "S", "region_name": "Sul", "population_2017": 100, "population_2018": 110, "gdp_2017_brl": 1000},
        {"region_code": "S", "region_name": "Sul", "population_2017": 300, "population_2018": 310, "gdp_2017_brl": 3000},
        {"region_code": "N", "region_name": "Norte", "population_2017": 50, "population_2018": 60, "gdp_2017_brl": 100},
    ]
    assert region_rows(states) == [
        {"region_code": "N", "region_name": "Norte", "state_count": 1, "population_2017": 50, "population_2018": 60,
         "gdp_2017_brl": 100, "gdp_per_capita_2017_brl": 2.0},
        {"region_code": "S", "region_name": "Sul", "state_count": 2, "population_2017": 400, "population_2018": 420,
         "gdp_2017_brl": 4000, "gdp_per_capita_2017_brl": 10.0},
    ]


def test_municipality_rows_handle_missing_population_and_micro_region():
    uf = {"UF": {"sigla": "MT"}}
    municipalities = [
        {"id": 2, "nome": "Nova", "microrregiao": None, "regiao-imediata": {"regiao-intermediaria": uf}},
        {"id": 1, "nome": "Velha", "microrregiao": {"mesorregiao": uf}},
    ]
    rows = municipality_rows(municipalities, sidra({"1": {"2018": "500"}, "2": {"2018": "..."}}))
    assert [(r["municipality_id"], r["state_code"], r["population_2018"]) for r in rows] == [(1, "MT", 500), (2, "MT", "")]


@pytest.mark.parametrize(
    ("year", "black_friday", "mothers_day"),
    [(2016, date(2016, 11, 25), date(2016, 5, 8)), (2017, date(2017, 11, 24), date(2017, 5, 14)),
     (2018, date(2018, 11, 23), date(2018, 5, 13))],
)
def test_retail_events(year, black_friday, mothers_day):
    events = retail_events(year)
    assert events[black_friday] == "Black Friday"
    assert events[mothers_day] == "Mother's Day"
    assert [d for d, name in events.items() if name == "Cyber Monday"] == [date(year, 11, black_friday.day + 3)]


def test_calendar_rows_flag_holidays_weekends_and_business_days():
    holidays = {2017: [{"date": "2017-12-25", "name": "Natal", "type": "national"},
                       {"date": "2017-12-26", "name": "Local", "type": "municipal"}]}
    rows = {r["date"]: r for r in calendar_rows(holidays, date(2017, 12, 23), date(2017, 12, 26))}
    assert (rows["2017-12-23"]["weekday"], rows["2017-12-23"]["is_weekend"]) == ("Saturday", True)
    assert (rows["2017-12-25"]["holiday_name"], rows["2017-12-25"]["is_business_day"]) == ("Natal", False)
    assert rows["2017-12-26"]["is_holiday"] is False and rows["2017-12-26"]["is_business_day"] is True
    assert rows["2017-12-26"]["month_start"] == "2017-12-01"


def test_exchange_rates_cover_every_day_with_the_latest_quote():
    series = [{"data": "02/09/2016", "valor": "3.25"}, {"data": "05/09/2016", "valor": "3.30"}]  # Fri, Mon
    rows = exchange_rate_rows(series, date(2016, 9, 1), date(2016, 9, 5))
    assert rows == [
        {"date": "2016-09-02", "usd_brl": 3.25, "rate_date": "2016-09-02"},
        {"date": "2016-09-03", "usd_brl": 3.25, "rate_date": "2016-09-02"},
        {"date": "2016-09-04", "usd_brl": 3.25, "rate_date": "2016-09-02"},
        {"date": "2016-09-05", "usd_brl": 3.30, "rate_date": "2016-09-05"},
    ]


def test_inflation_dates_become_iso():
    assert inflation_rows([{"data": "01/10/2016", "valor": "0.26"}]) == [{"month": "2016-10-01", "ipca_pct": 0.26}]


@pytest.mark.parametrize(
    ("name", "key"),
    [("São Paulo", "sao paulo"), ("Alta Floresta D'Oeste", "alta floresta d oeste"),
     ("Embu-Guaçu", "embu guacu"), ("  mogi   das cruzes ", "mogi das cruzes"), ("sao paulo", "sao paulo")],
)
def test_city_key_matches_ibge_names_and_olist_text(name, key):
    assert duckdb.connect().execute(f"SELECT {city_key_sql('?')}", [name]).fetchone()[0] == key


def test_exchange_rates_start_from_a_quote_before_the_range():
    series = [{"data": "02/09/2016", "valor": "3.25"}, {"data": "05/09/2016", "valor": "3.30"}]  # Fri, Mon
    rows = exchange_rate_rows(series, date(2016, 9, 3), date(2016, 9, 5))  # starts on a Saturday
    assert [(r["date"], r["rate_date"]) for r in rows] == [
        ("2016-09-03", "2016-09-02"), ("2016-09-04", "2016-09-02"), ("2016-09-05", "2016-09-05")]


def test_csv_writes_never_leave_a_partial_file(tmp_path, monkeypatch):
    from local import reference_data

    target = tmp_path / "rates.csv"
    reference_data._write(target, [{"a": 1}])
    assert target.read_text() == "a\n1\n" or target.read_text() == "a\r\n1\r\n"
    assert list(tmp_path.iterdir()) == [target]

    class Boom(Exception):
        pass

    def fail_midway(self, rows):
        raise Boom
    monkeypatch.setattr(reference_data.csv.DictWriter, "writerows", fail_midway)
    with pytest.raises(Boom):
        reference_data._write(target, [{"a": 2}])
    assert "1" in target.read_text()  # the earlier complete file is untouched
