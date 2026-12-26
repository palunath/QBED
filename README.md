# QBED

**Quantum Block Encoding Discovery** (QBED) is a local scientific desktop
research laboratory for constructing, verifying, and measuring quantum block
encodings. Its primary interface is a native PySide6 application. QBED includes
its D2 diagonal constructor and an optional adapter to the upstream FABLE
implementation. It does not claim to discover new algorithms or provide a
quantum advantage.

## Scientific Scope

### Scientific objective

QBED is a reproducible research prototype for constructing, inspecting,
independently verifying, and benchmarking quantum block encodings. It provides
an experimental environment for studying construction methods, resource costs,
approximation errors, and implementation trade-offs.

### Implementation status

- **Implemented QBED constructions:** D2 for diagonal matrices and the E8.3
  circulant/Fourier construction. E8.1 applies unitary transformations to
  existing block encodings; E8.2 provides conditional error-propagation
  calculations. These E8 transformations and diagnostics are not additional
  general-purpose source-matrix builders.
- **Optional external adapter:** FABLE is integrated through an adapter to the
  upstream `fable-circuits` implementation. It requires the optional FABLE
  dependency and is independently verified when available.
- **Reference construction:** the generic dense SVD dilation is implemented as
  a reference builder; it is not SIABLE.
- **Literature or external-code references without QBED integration:** S-FABLE
  and LS-FABLE are literature entries. Explicit sparse circuits, `sparse_be`,
  Unitària, Laplacian BEQC, and BITBLE refer to external implementations or
  research methods; QBED does not currently provide their builders or adapters.
  Their presence in the method registry is informational and does not mean they
  can be run or verified by QBED.

### Verification and scientific rigor

Numerical verification checks the constructed circuit's unitarity and its
independently extracted encoded block using floating-point tolerances. Passing
these checks is evidence within the stated tolerances, not a mathematical
proof of exactness. Measured approximation errors must remain distinct from
theoretical bounds; conditional or uncertified estimates are identified as
such.

Resource measurements depend on the transpilation configuration, simulator,
matrix dimensions, and other experimental settings. Reproducible benchmarks
make like-for-like comparisons possible when those settings are recorded, but
do not establish quantum advantage.

### Explicit non-claims

QBED does not claim:

- To discover new quantum algorithms automatically.
- To prove mathematical correctness solely through numerical experiments.
- To demonstrate quantum advantage.
- To make hardware performance claims unless actual hardware experiments have
  been performed and documented.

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
| Native PySide6 desktop laboratory (primary interface) | Available; matrix workbench, LCU quantum addition, block-encoding builds and transformations, circuit explorer, benchmarks, history, and settings |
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

The scientific and desktop stack uses PySide6, Qiskit 2.6.3, NumPy, SciPy,
pytest, and the supporting packages in `requirements.txt`. That file also
retains Streamlit 1.69.0 and Plotly 7.2.0 for the secondary local interface;
the primary desktop application runs as a native window. Dependency versions
other than the explicit pins may resolve to newer compatible releases.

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

## QBED Desktop Laboratory (primary interface)

Launch the native PySide6 application from the project root:

```powershell
.\.venv\Scripts\python.exe -m qbed.desktop
```

On Linux, use the project environment's Python:

```bash
python -m qbed.desktop
```

The desktop app runs locally as a native window. Its scientific workbench
includes:

- **Matrix Lab:** complex matrix entry/import, analysis, and supported matrix
  operations.
- **Quantum Addition Lab:** classical `C = A + B` alongside a separate LCU
  circuit using the compatible block encodings of A and B.
- **Block encodings and transformations:** available builders, including the
  E8 transformations, with explicit compatibility and resource limits.
- **Circuit Explorer:** logical/structural explanations plus the actual
  Qiskit source and transpiled circuits, with inspection and export.
- **Independent verification:** numerical checks of the block extracted from
  the constructed circuits, clearly distinguished from proofs of exactness.
- **Reproducible benchmarks:** resource measurements using an explicit,
  reproducible transpilation configuration.
- **Experiment history and persistence:** save, reopen, compare, and reproduce
  local experiments.
- **Settings and local storage:** configure verification and benchmark options;
  experiment data is stored under `%LOCALAPPDATA%\QBED\experiments` on Windows
  or the XDG data directory on Linux.

The desktop application does not require a hosted service. After installing
its dependencies, it can be used offline.

### Limitations

- The shared CSV/NPY matrix loader limits file payloads to 8 MiB. The desktop
  TXT import path reads text files directly and does not apply this byte-size
  limit.
- Matrix editors and import parsers limit matrices to 128 rows and 128 columns.
- Dense verification supports at most 9 total qubits; the desktop setting can
  lower this limit but cannot raise it.
- Circuit text output is capped at 200,000 characters. Graphical circuit views
  show windows of at most 18 operations rather than drawing a large circuit as
  one oversized diagram.

### Quantum Addition Lab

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
  builders/                 D2, FABLE, SVD, and E8 construction /
                            transformation modules
  core/                     Block-encoding models, builder interfaces, and registry
  discovery/                Matrix analysis, method compatibility, and strategy
                            selection
  verifier/                 Independent numerical checks
  benchmarker/              Matrix families, candidate campaigns, and Pareto
                            selection
  experiments/              Experiment and comparison persistence
  visualization/            Matrix heatmaps and bounded circuit text
  web/                      Secondary local Streamlit interface
  desktop/
    app.py                  Native PySide6 entry point
    build_service.py        Builder orchestration, verification, and metrics
    matrix_lab.py           Matrix editor and local matrix operations
    block_lab.py            Block-encoding construction workflow
    quantum_addition.py     LCU circuit construction and independent verification
    quantum_addition_lab.py LCU addition interface
    circuit_explorer.py     Logical, source, transpiled, and text circuit views
    benchmark_lab.py        Reproducible desktop benchmarks
    history_page.py         Local experiment history
    settings_page.py        Verification and benchmark settings
    storage.py              Local experiment persistence
tests/                      Independent pytest coverage
docs/                       Derivation, state of art, protocol, and progress
examples/                   Reproducible experiments
results/                    Local experiment artifacts
```

See [the state-of-the-art review](docs/STATE_OF_THE_ART.md),
[the benchmark protocol](docs/BENCHMARK_PROTOCOL.md), and
[open research questions](docs/RESEARCH_QUESTIONS.md) for scope, sources, and
interpretation limits.

The scientific engine is independent of its user-interface layers; the native
PySide6 application is the primary QBED interface.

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
