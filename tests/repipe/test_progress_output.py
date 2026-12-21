import asyncio

import polars as pl
import pytest

from repipe.asset.asset import asset
from repipe.cli.selector import ResourceQuery, build_graph
from repipe.project import Repipe
from repipe.runtime import Runtime, _duration, run


@pytest.mark.parametrize("seconds, expected", [(0.42, "0.4s"), (75, "1m 15s"), (3723, "1h 2m 3s")])
def test_duration(seconds: float, expected: str) -> None:
    assert _duration(seconds) == expected


def _run_all(app: Repipe) -> None:
    asyncio.run(run(Runtime(graph=build_graph(app.assets), selection=ResourceQuery.parse([]))))


def test_a_run_says_when_it_starts_and_finishes_each_asset(tmp_path, capsys):
    @asset
    def a() -> pl.DataFrame:
        return pl.DataFrame({"x": [1]})

    @asset(dependencies=["a"])
    def b(a: pl.LazyFrame) -> pl.LazyFrame:
        return a

    _run_all(Repipe(assets=[a, b], base_storage_path=tmp_path))

    lines = [line.split(" ", 1)[1].split(" in ")[0] for line in capsys.readouterr().out.splitlines()]
    assert lines == ["[1/2] starting a", "[1/2] materialized a", "[2/2] starting b (takes a)", "[2/2] materialized b"]


def test_an_asset_that_raises_is_reported_as_failed(tmp_path, capsys):
    @asset
    def a() -> pl.DataFrame:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        _run_all(Repipe(assets=[a], base_storage_path=tmp_path))

    assert "[1/1] failed a after " in capsys.readouterr().out
