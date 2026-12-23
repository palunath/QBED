# QBED project progress

## Objective

Build a reproducible research prototype for quantum block encodings with an
independently verifiable D2 diagonal constructor, measured resources, and a
private local web laboratory. The prototype does not claim quantum advantage
or algorithm discovery.

## Completed

- Implemented complex diagonal D2 with one ancilla, zero-padding,
  FWHT/Gray-code multiplexed RY/RZ rotations, and the allowed RY, RZ, CX, and X
  gates. Exact and explicit approximate modes report numerical limitations
  and conservative approximation bounds.
- Documented the D2 derivation, little-endian conventions, approximation
  bounds, and floating-point limitations in `D2_MATHEMATICS.md`.
- Added an independent verifier for unitarity, ancilla-block extraction,
  controlled circuits, global phase, and measured versus theoretical error.
- Added seeded resource benchmarking before and after transpilation.
- Added matrix property analysis and honest method-availability reporting;
  unsupported constructors remain explicitly unavailable.
- Added local experiment persistence using JSON, NPZ, and QPY, including
  reload, ZIP export, comparison, and reproduction.
- Added a local Streamlit lab for matrix entry and bounded CSV/NPY import,
  analysis, D2 construction, verification, benchmarks, experiment history, and
  export. The UI is split into focused entry-point, page, and component
  modules; the largest web module is under 230 lines.
- Added a loopback-only Windows launcher with telemetry disabled and a
  reproducible complex-matrix example.
- Updated project, mathematical, installation, and contribution
  documentation. The license decision remains open.
- Verified the launcher binds only to `127.0.0.1`; UI upload limits are 8 MiB
  and 128 rows/columns, and dense verification is bounded to 9 qubits.

## Verification

- Full test suite: **58 passed**. Three warnings are from Qiskit's deprecated
  `Gate.control()` argument behavior.
- `compileall`, dependency consistency check, and Streamlit `AppTest` smoke
  tests pass.
- Browser-tested all pages, local CSV upload, D2 construction and verification,
  saved experiment reloading, matrices/resources tabs, and benchmark display.
- The dashboard's local pytest runner recorded the same passing test result in
  `results/test_status.json`.

## Technical decisions and limitations

- Scientific construction and verification remain separate from the
  Streamlit interface.
- D2 uses one ancilla, `ceil(log2(N))` system qubits, and zero-padding to the
  next power of two.
- Exact mode rejects nonzero off-diagonal entries and nonzero tolerances.
  Approximate mode has separate absolute input-entry and rotation-angle
  tolerances, with distinct conservative bounds.
- Numerical verification within tolerance is not a mathematical proof.
  Float64 phase and rotation synthesis can lose relative accuracy for tiny
  normalized coefficients; these cases are surfaced in reports.
- Only D2 is implemented. D3, D4, D5, D6, and FABLE are not available.
- The app stores experiment data locally; it does not transmit matrix data to
  external services.

## Final packaging

The initial workspace had no Git repository or `.gitignore`. After the final
source and secret review, add an appropriate `.gitignore`, initialize Git, and
create one reviewed local snapshot. Do not configure a remote or push.
