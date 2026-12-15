import asyncio
from pathlib import Path

import polars as pl
import pytest

from repipe.asset import AssetContext, MultiAssetOut, asset, multi_asset
from repipe.cli.selector import build_graph
from repipe.project import Repipe
from repipe.runtime import materialize
from repipe.storage import get_storage_concrete
from repipe.storage.storage import scratch_root


def _run(app: Repipe, name: str = "a") -> None:
    asyncio.run(materialize(app.assets[name], build_graph(app.assets)))


def _load(app: Repipe, name: str = "a") -> pl.DataFrame:
    config = app.assets[name].settings.storage
    return get_storage_concrete(config).load(config, app.assets[name]).collect()


def test_a_function_with_a_context_gets_an_empty_directory_under_the_base_path(tmp_path):
    seen: dict[str, object] = {}

    @asset
    def a(context: AssetContext) -> pl.DataFrame:
        seen["dir"] = context.scratch_dir
        seen["files"] = list(context.scratch_dir.iterdir())
        return pl.DataFrame({"x": [1]})

    _run(Repipe(assets=[a], base_storage_path=tmp_path))

    assert seen["dir"].parent == scratch_root(tmp_path)
    assert seen["files"] == []


def test_the_directory_is_removed_after_the_run(tmp_path):
    seen: dict[str, Path] = {}

    @asset
    def a(context: AssetContext) -> pl.DataFrame:
        (context.scratch_dir / "part.parquet").write_bytes(b"x")
        seen["dir"] = context.scratch_dir
        return pl.DataFrame({"x": [1]})

    _run(Repipe(assets=[a], base_storage_path=tmp_path))

    assert not seen["dir"].exists()


def test_a_frame_read_from_the_directory_is_still_there_when_it_is_written(tmp_path):
    @asset
    def a(context: AssetContext) -> pl.LazyFrame:
        path = context.scratch_dir / "rows.parquet"
        pl.DataFrame({"x": [1, 2, 3]}).write_parquet(path)
        return pl.scan_parquet(path)

    app = Repipe(assets=[a], base_storage_path=tmp_path)
    _run(app)

    assert _load(app)["x"].to_list() == [1, 2, 3]
    assert not any(scratch_root(tmp_path).iterdir())


def test_the_directory_is_removed_when_the_function_fails(tmp_path):
    seen: dict[str, Path] = {}

    @asset
    def a(context: AssetContext) -> pl.DataFrame:
        seen["dir"] = context.scratch_dir
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        _run(Repipe(assets=[a], base_storage_path=tmp_path))

    assert not seen["dir"].exists()


def test_a_function_without_a_context_makes_no_directory(tmp_path):
    @asset
    def a() -> pl.DataFrame:
        return pl.DataFrame({"x": [1]})

    _run(Repipe(assets=[a], base_storage_path=tmp_path))

    assert not scratch_root(tmp_path).exists()


def test_the_directory_is_removed_when_an_input_cannot_be_loaded(tmp_path):
    seen: dict[str, Path] = {}

    @asset
    def source() -> pl.DataFrame:
        return pl.DataFrame({"x": [1]})

    @asset(dependencies=["source"])
    def a(source: pl.DataFrame, context: AssetContext) -> pl.DataFrame:
        seen["dir"] = context.scratch_dir
        return source

    app = Repipe(assets=[source, a], base_storage_path=tmp_path)
    with pytest.raises(Exception):
        _run(app)  # `source` was never built, so loading it fails before `a` runs

    assert not scratch_root(tmp_path).exists() or not any(scratch_root(tmp_path).iterdir())


def test_a_generator_asset_keeps_the_directory_until_its_write_is_done(tmp_path):
    @asset
    def a(context: AssetContext):
        path = context.scratch_dir / "rows.parquet"
        pl.DataFrame({"x": [1, 2]}).write_parquet(path)
        yield pl.scan_parquet(path)
        assert path.exists()  # still there when the generator is resumed after the write

    app = Repipe(assets=[a], base_storage_path=tmp_path)
    _run(app)

    assert _load(app)["x"].to_list() == [1, 2]
    assert not any(scratch_root(tmp_path).iterdir())


def test_a_multi_asset_gets_one_directory_for_all_its_outputs(tmp_path):
    seen: list[Path] = []

    @multi_asset(outputs={"b": MultiAssetOut(), "c": MultiAssetOut()})
    def both(context: AssetContext):
        seen.append(context.scratch_dir)
        return {"b": pl.DataFrame({"x": [1]}), "c": pl.DataFrame({"x": [2]})}

    app = Repipe(assets=[both], base_storage_path=tmp_path)
    asyncio.run(materialize(app.assets["b"], build_graph(app.assets)))

    assert len(seen) == 1 and not seen[0].exists()


def test_clear_staging_removes_the_scratch_root(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    import repipe.cli.cli as cli_module
    from repipe.cli.selector import ResourceQuery
    from repipe.runtime import Runtime

    @asset
    def a() -> pl.DataFrame:
        return pl.DataFrame({"x": [1]})

    project = Repipe(assets=[a], base_storage_path=tmp_path)
    monkeypatch.setattr(
        cli_module, "_build_runtime",
        lambda selectors: Runtime(graph=build_graph(project.assets), selection=ResourceQuery.parse(selectors or [])),
    )
    leftover = scratch_root(tmp_path) / "crashed-run"
    leftover.mkdir(parents=True)
    (leftover / "rows.parquet").write_bytes(b"x")

    result = CliRunner().invoke(cli_module.app, ["clear", "--staging", "a"])

    assert result.exit_code == 0, result.output
    assert not scratch_root(tmp_path).exists()
