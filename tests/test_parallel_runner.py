"""ParallelRunner: order, failures and no hidden retries."""

from core.parrallel_engine import ParallelRunner


def test_no_inputs():
    assert ParallelRunner.run(lambda item: item, []) == []


def test_single_input():
    assert ParallelRunner.run(lambda item: {"v": item["v"] * 2}, [{"v": 2}]) == [{"v": 4}]


def test_results_keep_input_order():
    inputs = [{"v": i} for i in range(20)]
    assert ParallelRunner.run(lambda item: item["v"], inputs) == list(range(20))


def test_failing_input_is_left_out_and_not_retried():
    calls = []

    def worker(item):
        calls.append(item["v"])
        if item["v"] == 1:
            raise RuntimeError("order 429 failed")  # contains "429" but is not a rate limit
        return item["v"]

    assert ParallelRunner.run(worker, [{"v": 0}, {"v": 1}, {"v": 2}]) == [0, 2]
    assert sorted(calls) == [0, 1, 2]
