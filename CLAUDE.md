# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A starter kit for a hackathon where fly connectome circuits (FlyWire / Janelia) drive a Petoi Bittle X robot dog. It is a **uv workspace** (Python ≥ 3.11). Members are `packages/*`, `apps/*` and `demos/*`. Every member uses a `src/` layout with hatchling, and the root `pyproject.toml` lists each one as a dependency and as a workspace source.

## Commands

```bash
uv sync                                    # install the whole workspace (re-run after adding a member)
uv run pytest                              # all tests
uv run pytest demos/fly-pursuit            # one package
uv run pytest packages/flybrain-edge/tests/test_bittle_robot.py::test_name   # one test
uv run ruff check . && uv run ruff format . # lint/format (line length 100)

uv run flydeck                             # the launcher app (window on macOS, browser elsewhere)
uv run flydeck list                        # every demo Flydeck sees, with spec errors
uv run flydeck new-demo my-idea            # copy demos/hello-robot, register it in root pyproject
uv run fly-compass --mock --open           # any demo on the simulator; leg-moving ones also need --i-have-space
uv run flybrain-bittle probe --mock        # robot link check (--port / --ble for real hardware)
uv run flydeck build-app                   # Apple Silicon only: dist/Flydeck.app + .dmg
```

The C-export tests in `flybrain-edge` skip when no `cc`/`c++` is on PATH, and some Flydeck tests are macOS-only.

## Architecture

The dependency chain runs **data → models → edge → demos/apps**:

- **`flybrain-data`**: turns the connectome into "circuit packs" (`packs/*.npz`: a signed sparse `W[post, pre]` plus a neuron table) and builds `rewired`/`random` null-model controls. Packs ship in the package, so nothing is downloaded at runtime.
- **`flybrain-models`**: one module per circuit (`compass`, `escape`, `pursuit`). Each has the same set of siblings:
  - `<m>_tasks.py`: training and benchmark episode sets with disjoint seeds.
  - `<m>_fit.py`: fits only one or two scalar gains, never per-synapse weights, and writes `<m>_params.json`.
  - `<m>_benchmark.py`: compares the connectome against controls, ablations and simple baselines, and writes `<m>_benchmark.json`.
  - Run these with `uv run python -m flybrain_models.<m>_fit` or `uv run python -m flybrain_models.<m>_benchmark`.

  Comparing against the controls is central to the project. Keep the connectome-vs-control framing when you change a model.
- **`flybrain-edge`**:
  - `bittle/`: the robot link. `Bittle` in `robot.py` sends one command at a time and waits for each echo. `transport.py` covers USB serial, BLE through bleak and the mock. `MockBittle` in `mock.py` is a simulator that speaks the firmware protocol. `macos.py` is the BLE helper app.
  - Every protocol fact is recorded in `packages/flybrain-edge/NOTES.md` with its firmware source line. Check it before you change the protocol or the mock.
  - `export/`: generates C for the on-robot firmware.
- **`firmware/bittle/fly_escape`, `fly_pursuit`**: OpenCatEsp32 extension modules (command letters `E` and `P`). `apply_to_opencat.py` patches an OpenCatEsp32 checkout in place, idempotently.
  - `*_all.h` is **generated**. Regenerate it with `uv run flybrain-export {escape,pursuit} --single-header --out firmware/bittle/<module>/src`.
  - Tests compare the shipped header with a fresh export, and check numerical equivalence between C and Python. Regenerate the header whenever the model or its params change.
- **`flybrain-demo-api`**: a package with no dependencies. It provides `DemoSpec`/`Option` in `spec.py`, `status` (stdout lines of the form `FLYDECK {json}`), the web hub for dashboards, and shared assets (fonts, CSS, Bittle art).
- **`apps/flydeck`**: finds demos through the `flybrain.demos` entry point group (`registry.py`). It runs each demo as `python -m <module> <flags>` in its own process group with `FLYDECK_STATUS=1` (`runner.py`), and reads the status lines and exit codes the demo produces. `build_app.py` builds the Mac app; `launcher.c` is its native launcher.
- **`demos/<name>`**: each demo follows the same shape:
  - `cli.py`: argparse plus the main loop.
  - `flydeck.py`: `SPEC = DemoSpec(...)`, registered under `[project.entry-points."flybrain.demos"]`.
  - `static/index.html`: the dashboard, fed by `hub.publish({...})`.
  - `tests/`: smoke tests on the mock, using `*_fakes.py` helpers.

  `hello-robot` is the template.

## Rules for demo and robot code

These come from `docs/adding-a-demo.md`, which also holds the full Flydeck contract: flags, status calls, exit codes 0–5 and spec fields.

- The robot must always end at rest. Call `Bittle.close()` in a `finally:`. The first SIGINT only sets the stop event, and later signals are ignored. The one exception is a demo that never moves the robot, such as `fly-escape-onboard`; it uses `close(rest=False)`.
- Never write to the transport directly. Go through `Bittle` (`send`/`skill`/`set_joint`/`stand`). The firmware merges back-to-back commands and drops one of them.
- Leg motion needs `--i-have-space` on a real robot and `legs_move=` in the spec.
- Loops must stop within a few seconds: use `stop.wait(...)`, not long sleeps. Flydeck kills a demo 20 s after Stop.
- Report failures in plain words with `status.failed(...)`, not as tracebacks.
- A new demo must be added to both the root `pyproject.toml` dependencies and `[tool.uv.sources]`. `flydeck new-demo` does this for you.

## Conventions

READMEs and firmware notes state what was measured on real hardware, with dates, builds and numbers, separately from what was assumed or not tested. Keep that distinction when you update them.
