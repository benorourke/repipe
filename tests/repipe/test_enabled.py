import polars as pl
import pytest

from repipe.asset.asset import AssetContext, asset
from repipe.asset.multi_asset import MultiAssetOut, multi_asset
from repipe.cli.selector import ResourceQuery, build_graph
from repipe.project import Repipe
from repipe.testing.data_quality import data_quality_test


def _graph(tmp_path, *assets):
    return build_graph(Repipe(list(assets), base_storage_path=tmp_path).assets)


def test_assets_are_enabled_by_default(tmp_path):
    @asset
    def on(context: AssetContext) -> pl.LazyFrame:
        return pl.DataFrame().lazy()

    assert set(_graph(tmp_path, on)) == {"on"}


def test_a_disabled_asset_is_not_in_the_graph_or_any_selection(tmp_path):
    @asset
    def on(context: AssetContext) -> pl.LazyFrame:
        return pl.DataFrame().lazy()

    @asset(enabled=False)
    def off(context: AssetContext) -> pl.LazyFrame:
        return pl.DataFrame().lazy()

    graph = _graph(tmp_path, on, off)

    assert set(graph) == {"on"}
    assert ResourceQuery.parse([]).resolve(graph) == {"on"}
    with pytest.raises(ValueError, match="No asset or test matched"):
        ResourceQuery.parse(["off"]).resolve(graph)


def test_an_enabled_asset_taking_a_disabled_one_is_an_error(tmp_path):
    @asset(enabled=False)
    def off(context: AssetContext) -> pl.LazyFrame:
        return pl.DataFrame().lazy()

    @asset(dependencies=["off"])
    def child(context: AssetContext) -> pl.LazyFrame:
        return pl.DataFrame().lazy()

    with pytest.raises(ValueError, match="depends on.*off.*disabled"):
        _graph(tmp_path, off, child)


def test_a_disabled_asset_may_take_a_disabled_one(tmp_path):
    @asset(enabled=False)
    def off(context: AssetContext) -> pl.LazyFrame:
        return pl.DataFrame().lazy()

    @asset(enabled=False, dependencies=["off"])
    def child(context: AssetContext) -> pl.LazyFrame:
        return pl.DataFrame().lazy()

    assert _graph(tmp_path, off, child) == {}


def test_a_disabled_assets_tests_go_with_it(tmp_path):
    @data_quality_test
    def always_ok(off: pl.LazyFrame):
        return None

    @asset(enabled=False, tests=[always_ok])
    def off(context: AssetContext) -> pl.LazyFrame:
        return pl.DataFrame().lazy()

    assert _graph(tmp_path, off) == {}


def test_a_multi_asset_is_disabled_as_a_whole(tmp_path):
    @multi_asset(outputs={"a": MultiAssetOut(), "b": MultiAssetOut()}, enabled=False)
    def both(context: AssetContext):
        return {}

    assert _graph(tmp_path, both) == {}
