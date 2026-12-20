# repipe

Framework for quantitative research &amp; data pipelining.

## Defining assets

Assets are plain Python functions decorated with `@asset`, returning a `polars` frame (or an ML model):

```python
import polars as pl
from repipe.asset.asset import asset, AssetContext


@asset
def raw_data(context: AssetContext) -> pl.LazyFrame:
    return pl.DataFrame({"a": [1, 2, 3]}).lazy()


@asset(dependencies=["raw_data"])
def transformed(context: AssetContext) -> pl.LazyFrame:
    ...
```

## Working files

A function that takes `context` gets `context.scratch_dir`, an empty directory for its own working files. Repipe removes it once the run's writes are done, whether the run
worked or not, and `repipe clear --staging` removes any left behind by a run that was killed. This matters for an asset that returns a lazy frame: the frame is only computed
while it is written, after the function has returned, so a file it reads can't be in a directory the function cleans up itself.

```python
@asset(dependencies=["raw_data"])
def features(raw_data: pl.LazyFrame, context: AssetContext) -> pl.LazyFrame:
    staged = context.scratch_dir / "stage.parquet"
    raw_data.sink_parquet(staged)
    return pl.scan_parquet(staged).with_columns(...)
```

## Files with different columns

When an asset gains a column, the files written before it don't have it. `schema_evolution` on the Parquet and Arrow
storage says what reading it does:

```python
@asset(storage=ParquetStorageConfig(schema_evolution=SchemaEvolution.STRICT))
def features(context: AssetContext) -> pl.LazyFrame:
    ...
```

- `UNION` (the default) reads every column, null where a file lacks it. A column whose type changed raises.
- `STRICT` raises a `SchemaError`.

## Disabling an asset

`@asset(enabled=False)` takes an asset out of the graph, as dbt's `enabled: false` does. Nothing selects, runs or
tests it (so a bare `repipe run` skips it, and naming it finds nothing), and its stored data is left alone. An enabled
asset or test that takes a disabled one is an error when the project loads. A `@multi_asset(enabled=False)` disables
all of its outputs.

## Setting up a project

`repipe` isn't published, so add it as a local editable dependency to your own `uv` project:

```bash
uv init my_project
cd my_project
uv add --editable /path/to/repipe
```

Then point `repipe` at the file that defines your assets, in `pyproject.toml`:

```toml
[tool.repipe]
main = "my_pipeline.py"
```

`repipe run` walks up from your current directory to find the nearest `pyproject.toml`, so it works from any
subdirectory of your project, not just the root.

## Running

```bash
uv run repipe run                        # everything, in dependency order
uv run repipe run my_asset                # just my_asset
uv run repipe run +my_asset                # my_asset and everything upstream of it
uv run repipe run my_asset+                # my_asset and everything downstream of it
uv run repipe run '!my_asset'              # everything except my_asset (quote the `!`)
uv run repipe run '!my_asset+'              # everything except my_asset and its downstream (quote the `!`)
uv run repipe run label:nightly            # everything labeled "nightly"]
uv run repipe test my_test                 # this test must not apply to several assets
uv run repipe test my_asset::my_test       # a test, qualified by the asset it's attached to (use when a test applies to several assets)
```

## Examples

[`examples/simple`](examples/simple)
