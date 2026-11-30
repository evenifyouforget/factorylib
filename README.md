# factorylib

Useful math models for factory games. Intended more as a playground than a production-ready library. No stable public API exists.

## Setup

Recommended: [uv](https://docs.astral.sh/uv/) manages the venv and dependencies for you.

```sh
uv sync --extra dev
```

Without uv, a plain venv works too:

```sh
python -m venv venv && source venv/bin/activate
pip install -e ".[dev]"
```

To run the linter on all files, which may cause some files to change:

```sh
uv pip install prek
uv run prek run --all-files
```

To run all tests:

```sh
uv run pytest
```

(drop the `uv run` prefix for either command if you're using the plain venv instead)

## Optional: Graphviz diagrams

`factorylib.endfield`'s CLI can render a production plan as a Graphviz diagram (`--diagram PATH`). This needs two separate installs:

1. `uv sync --extra diagram` (or `pip install -e ".[diagram]"`) installs the Python `graphviz` package -- a thin wrapper around the `dot` command, not the renderer itself.
2. The actual Graphviz binaries (providing the `dot` executable) aren't distributed on PyPI at all, so they must be installed separately via your OS package manager:
   - Debian/Ubuntu: `apt-get install graphviz`. Newer releases (for example Ubuntu 26.04) ship the layout engines in separate packages: the diagram uses the `sfdp` layout, so also install `libgvplugin-neato-layout8` (the exact name can differ by release; `apt-cache search libgvplugin-neato-layout` finds it). Without it rendering fails with `There is no layout engine support for "sfdp"`.
   - macOS: `brew install graphviz`
   - Windows: `choco install graphviz`

   To check that the install includes the needed layout engine, this should exit without an error: `echo 'digraph{a->b}' | dot -Ksfdp -Tpdf -o /dev/null`

If `dot` isn't installed, `--diagram PATH` still writes the raw `.dot` source instead of a rendered image -- open it in any online Graphviz viewer, or rerun once `dot` is installed to render it properly.

When running from a source checkout (not a wheel install), the CLI also writes this diagram by default to `output/wuling-diagram.png` (gitignored) unless `--diagram PATH` or `--no-diagram` says otherwise.

## Example usage

Show the help text:

```sh
uv run python3 -m factorylib.endfield -h
```

Calculate max $/min in the default scenario and output to stdout:

```sh
uv run python3 -m factorylib.endfield
```

Calculate a certain scenario, save the plan, and produce a graph:

```sh
mkdir -p output
uv run python3 -m factorylib.endfield -f -t mixed -o output/wuling.gv > output/wuling.txt
```

Run max $/min for 1.7: (need $1716/min to fully supply outposts, this makes $4733/min)

```sh
mkdir -p output
uv run python3 -m factorylib.endfield -O 600 -F 120 -C 600 -I 540 -X 340 -T 12 -M 16 -L -o output/wuling_1p7.gv > output/wuling_1p7.txt
```

Make a subjectively easy to follow guide for 1.7 (normal version + max NWEZ quota version):

```sh
mkdir -p output
uv run python3 -m factorylib.endfield -f -t mixed -D 2400 -P 11000 -O 600 -F 120 -C 600 -I 540 -X 250 -M 16 -L -z nonzero -d -o output/wuling_1p7_guide.gv > output/wuling_1p7_guide.txt
uv run python3 -m factorylib.endfield -f -t mixed -D 2400 -P 11000 -O 600 -F 120 -C 600 -I 540 -X 250 -M 16 -L -z max -d -o output/wuling_1p7_nwez.gv > output/wuling_1p7_nwez.txt
```
