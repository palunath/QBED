# QBED

**Quantum Block Encoding Discovery** is a local research prototype for
constructing, verifying, and measuring quantum block encodings. QBED includes
its D2 diagonal constructor and an optional adapter to the upstream FABLE
implementation. It does not claim to discover new algorithms or provide a
quantum advantage.

## Current capabilities

| Component | Status |
| --- | --- |
| D2 diagonal block encoding | Available; exact and explicit approximate modes |
| FABLE block encoding | Optional upstream `fable-circuits` adapter; independently tested |
| SVD dilation reference | Generic dense, one-ancilla reference; not SIABLE |
| Matrix analysis and compatibility registry | Available; explicit tolerances and resource limits |
| Independent numerical verifier | Available |
| Reproducible multi-method benchmark and Pareto selection | Legacy runner/UI: D2 and FABLE; `run_candidates`: all registered builders, including SVD |
| Deterministic matrix families | Available; bounded working-set estimate |
| Local Streamlit laboratory, experiment history, and comparison archive | Available |
| Native PySide6 desktop laboratory | Available; matrix workbench, LCU quantum addition, block-encoding builds, circuit explorer, benchmarks, history, and settings |
| S-FABLE, LS-FABLE, BITBLE, Unitaria, Laplacian and selected sparse methods | Literature/external-code registry only; no QBED adapters |

The project is a prototype. Numerical verification within a tolerance is not
a proof of exact mathematical equality. Float64 phase/rotation synthesis can
lose relative accuracy for very small normalized coefficients; D2 reports
these cases. See [the D2 derivation and limitations](docs/D2_MATHEMATICS.md)
and [current project progress](docs/PROJECT_PROGRESS.md).

## Installation

Python 3.12 is the tested runtime. On Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The declared web dependencies are Streamlit 1.69.0 and Plotly 7.2.0. The
scientific stack uses Qiskit 2.6.3, NumPy, SciPy, pytest, and the supporting
packages in `requirements.txt`. Dependency versions other than the explicit
pins may resolve to newer compatible releases.

FABLE is optional and is not installed with the base requirements. To enable
the upstream implementation adapter:

```powershell
python -m pip install -r requirements-fable.txt
```

QBED does not vendor or redistribute FABLE source code. Review the upstream
distribution terms before redistribution.

## Run a reproducible example

From the project root:

```powershell
.\.venv\Scripts\python.exe examples\first_experiment.py
```

The example constructs a complex diagonal matrix, independently extracts and
checks the ancilla-zero block, and prints the measured errors and gate list.
It was run with the project's Python 3.12.10 / Qiskit 2.6.3 environment; the
block spectral error was approximately `1.21e-16` and the unitarity error
approximately `6.81e-16`. These are measured floating-point results for this
small example, not a general proof.

## Run the local laboratory

The Windows launcher binds Streamlit to loopback, disables its usage
statistics collection, and uses port 8501:

```powershell
.\run_lab.ps1
```

Or run it directly:

```powershell
.\.venv\Scripts\python.exe -m streamlit run qbed\web\app.py --server.address=127.0.0.1 --server.port=8501 --browser.gatherUsageStats=false
```

Open [http://localhost:8501](http://localhost:8501). The app performs matrix
analysis and D2 construction locally; it does not call an external service.
After installing dependencies, no Internet connection is needed for normal
local use.

### Native desktop application

The PySide6 desktop app runs as a native local window and uses the same
scientific builders and independent verifier as the rest of QBED:

```powershell
.\.venv\Scripts\python.exe -m qbed.desktop
```

It includes a complex matrix editor and operations, compatible block-encoding
builders (including E8 transformations), source/transpiled circuit inspection
and export, reproducible benchmarks, settings, and a local experiment history.
Desktop experiments are stored under the operating system's user data
directory (`%LOCALAPPDATA%\QBED\experiments` on Windows, or the XDG data
directory on Linux); the desktop app does not require a hosted service.

#### Quantum Addition Lab

The Matrix Lab workbench contains a dedicated **Quantum Addition Lab** tab.
It computes the classical `C = A + B`, chooses a compatible existing builder
for each input (D2 for exactly diagonal matrices, otherwise the generic SVD
dilation), and builds a separate LCU circuit:

`PREP† · SELECT(U_A, U_B) · PREP`, with
`alpha_C = alpha_A + alpha_B`.

The LCU selection qubit uses positive weights proportional to the input
normalizations; each branch retains its own block-encoding ancillas. QBED
independently verifies the extracted zero-ancilla block against the zero-padded
sum, before and after the same reproducible transpilation configuration. Three
result tabs display the input and sum matrices alongside the actual source and
transpiled circuits, metrics, and measured spectral/Frobenius errors. PREP,
SELECT, and PREP† are also viewable. QPY export preserves the Qiskit circuit;
OpenQASM 2 export is offered only when the generated text can be parsed back.
Because the selection angle is computed numerically, the LCU result is not
marked exact and has no certified error bound; a passing tolerance is not a
proof. This is a sum via LCU, not merely a direct encoding of `A+B`.

### Laboratory pages

- **Dashboard:** real saved-experiment counts, implemented method/module
  states, known limitations, and an optional local pytest run.
- **New experiment:** manual complex matrix entry or CSV/NPY import, generated
  examples, property analysis, method compatibility, construction mode,
  verification and transpilation settings.
- **History & compare:** reopen stored experiments, compare measured resources,
  reproduce with saved settings, and export a complete ZIP bundle.
- **Benchmarks:** compare actual recorded dimensions, gates, depths, times,
  block errors, and validation statuses.
- **Method comparison:** run compatible D2/FABLE circuits against generated
  or supplied matrices, review registry status, choose Pareto objectives, and
  save or download matrices, parameters, versions, verification reports, and QPY circuits.

Input uploads are limited to 8 MiB and 128 rows/columns in the UI. Dense
verification is limited to 9 total qubits to bound memory use. Large circuits
are shown as bounded text rather than rendered as oversized diagrams.

## D2 mathematical convention

For `N × N` diagonal `A`, D2 sets `n = ceil(log2(N))`, pads to
`2**n`, uses `n` system qubits and one ancilla, and chooses
`alpha = max(abs(diag(A)))` (or `alpha = 1` for the zero matrix). The circuit
obeys, in exact arithmetic,

`(<0| ⊗ I) U (|0> ⊗ I) = A / alpha`.

Complex diagonal entries are implemented using multiplexed `RY` and `RZ`
rotations. The FWHT and Gray-code synthesis emits only `RY`, `RZ`, `CX`, and
`X` gates. Zero-padding entries encode zero. The derivation, little-endian
convention, approximation bounds, and floating-point caveats are documented
in [docs/D2_MATHEMATICS.md](docs/D2_MATHEMATICS.md).

Exact mode rejects all nonzero off-diagonal entries and nonzero tolerances.
Approximate mode supports two explicit thresholds with different units:

- `tolerance`: absolute modulus of input entries that may be dropped.
- `rotation_tolerance`: absolute Walsh rotation angle in radians that may be
  omitted.

Reports distinguish the input truncation bound, the sum of omitted-rotation
bounds, and the error measured from the actual circuit.

## Verification and benchmark results

The independent verifier does not call D2's synthesis helpers. It reports
unitarity error, extracted ancilla block, spectral block error
`||A - alpha B||_2`, relative error when defined, and whether a supplied
theoretical bound covers the measured result. It can verify circuits after
transpilation and compare a `qc.control(1)` circuit using explicit
little-endian qubit ordering.

On the tested matrix `diag([1, 0.5, -0.5, -1])`, Qiskit 2.6.3 produced:

- `alpha = 1`
- block spectral error about `2.30e-16`
- unitarity error about `2.48e-16`
- 3 qubits total, 12 operations (`8 CX`, `2 RY`, `2 RZ`)
- depth 12 before and after the tested `{RY, RZ, CX, X}` transpilation
- independent verification passed within `1e-10` before and after transpilation

These are real measurements for this small matrix only. Timings vary by
machine and are recorded per experiment rather than presented as universal
performance claims. No comparison to an unimplemented method is displayed.

Run tests with:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Local experiment storage

Experiments are saved under `results/experiments/<id>/` as:

- `metadata.json`: parameters, statuses, warnings, dependency versions, seed,
  benchmark settings, and verification summaries.
- `matrices.npz`: input matrix and available extracted/reconstructed/error
  matrices, loaded with pickle disabled.
- `circuit.qpy` and `transpiled_circuit.qpy`: Qiskit circuits.

The app also supports bundle export and reproduction using the saved
transpiler seed and construction parameters. Local experiment data is not
intended to be committed or shared automatically.

Method comparisons are stored separately under `results/comparisons/<id>/`.
Each record contains the input matrix, provenance, method/status table,
settings and software versions, measured verification/resources, and source
and transpiled QPY circuits. Saving a comparison never removes or rewrites
existing D2 experiments.

## Project structure

```text
qbed/
  builders/                 D2, optional FABLE, and generic SVD adapters
  discovery/                Matrix analysis, registry, and strategy selection
  verifier/                 Independent numerical checks
  benchmarker/              Matrix families, candidate campaigns, and Pareto selection
  experiments/              JSON / NPZ / QPY persistence
  visualization/            Matrix heatmaps and circuit text
  web/
    app.py                  Streamlit entry point and page routing
    dashboard.py            Status and local test runner
    new_experiment.py       Matrix input and D2 construction page
    history_page.py         Saved experiment history and comparison
    benchmarks_page.py      Recorded benchmark table
    method_comparison_page.py  Method comparison and Pareto page
    components.py           Shared circuit, matrix, and result views
    matrix_input.py         Bounded manual / CSV / NPY parsing
  desktop/                  Native PySide6 workbench and local experiment UI
    quantum_addition.py     LCU circuit construction and independent verification
    quantum_addition_lab.py Three-matrix/circuit addition interface
tests/                      Independent pytest coverage
docs/                       Derivation, state of art, protocol, and progress
examples/                   Reproducible experiments
results/                    Local experiment artifacts
```

See [the state-of-the-art review](docs/STATE_OF_THE_ART.md),
[the benchmark protocol](docs/BENCHMARK_PROTOCOL.md), and
[open research questions](docs/RESEARCH_QUESTIONS.md) for scope, sources, and
interpretation limits.

The scientific engine remains separate from the Streamlit interface.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for testing and scientific review
expectations. Keep the distinction between mathematical claims, numerical
verification, approximation bounds, and simulator error explicit.

## License decision remains open

No license has been selected or added. A public GitHub repository without a
license generally retains all rights by default; public visibility alone does
not grant permission to reuse the code.

- **MIT:** short and permissive, but has no explicit patent grant.
- **Apache-2.0:** permissive and includes an express patent license, with
  additional NOTICE and patent-termination terms.
- **GPL-3.0:** requires distributed derivative works to remain under the
  same license, which can constrain downstream distribution.

Choose a license only after deciding the intended reuse and patent policy.
