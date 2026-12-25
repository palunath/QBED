# QBED project progress

## Objective

Build a reproducible research prototype for quantum block encodings with
independently verifiable D2, FABLE, and generic SVD-dilation builders, measured
resources, and a private local web laboratory. The prototype does not claim
quantum advantage or algorithm discovery.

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
  modules.
- Added Phase 2 matrix analysis with explicit tolerances and bounded expensive
  work, a source-aware method registry, deterministic matrix families, and
  compatibility-gated D2/FABLE comparisons with selectable Pareto objectives.
- Integrated the optional upstream `fable-circuits` 1.0.2 implementation
  without vendoring its code. The adapter records FABLE scaling, padded size,
  registers, compression threshold, package version, and construction timing.
- Added separate append-only JSON/NPZ/QPY persistence for method comparisons;
  existing D2 experiment records are neither removed nor rewritten.
- Added the dedicated “Method comparison” page, including registry status,
  hard qubit caps, measured resource/error output, Pareto fronts, and local
  saving.
- Added the state-of-the-art review, benchmark protocol, and open research
  questions. Literature results and external-only software are not shown as
  QBED benchmark results.
- Added a loopback-only Windows launcher with telemetry disabled and a
  reproducible complex-matrix example.
- Updated project, mathematical, installation, and contribution
  documentation. The license decision remains open.
- Verified the launcher binds only to `127.0.0.1`; UI upload limits are 8 MiB
  and 128 rows/columns, and dense verification is bounded to 9 qubits.
- Integrated Phase 3 E1-E7 on `phase3-integration`: transpiled-circuit
  verification uses Qiskit's final layout once and records source/transpiled
  tolerances independently; original comparison calls remain compatible.
- Added a common `BlockEncoding`/`Builder` interface and registry with D2,
  optional FABLE, and generic SVD-dilation adapters. The generic campaign
  runner retains inapplicable candidates and per-candidate errors while
  measuring every executable registered builder.
- Added D2 `signed_ry` and exact parity-based CX pruning options. Defaults
  preserve the previous synthesis, and any approximation is reflected in
  exactness and its reported error bound.
- Added spectral normalization and resource metrics, distinct candidate
  identities for variants, and an explicitly model-dependent generic
  parameter-counting lower bound.
- Added a dense one-ancilla SVD dilation reference targeting
  `alpha = ||A||_2`. It does not truncate singular values and is explicitly
  not SIABLE; numerical synthesis errors are measured, not claimed as rigorous
  bounds, and the full block is independently checked.
- Consolidated Phase 3 benchmark persistence: generic candidate campaigns
  preserve outcomes and key circuits by stable candidate ID, including
  multiple variants of one builder. Builder warnings and prior-art notes are
  stored separately from verifier warnings.
- Added canonical builder-option serialization, effective historical D2
  parameters, matrix shape/dtype/SHA-256 metadata, and the QBED Git commit when
  available. Existing comparison archives without these optional metadata
  fields remain readable.
- Separated tolerance-based diagonal detection from exact D2 admissibility.
  The experiment page asks the D2 builder before enabling exact construction;
  the classification tolerances are unchanged.

## Verification

- Original baseline before Phase 3: **72 passed**.
- Full suite after E1-E7 work: **143 passed**; the earlier 140-test count was
  stale.
- Full suite after Phase B consolidation: **153 passed, 0 failed, 0 skipped**.
  Three warnings are from Qiskit's deprecated `Gate.control()` argument
  behavior.
- Phase B `compileall` and `pip check` pass.
- Streamlit `AppTest` exercised comparison execution and local save/reload.
- Browser-tested the new comparison route and a real generated D2/FABLE
  comparison; both source and transpiled circuits independently verified.
- The project venv has optional FABLE 1.0.2 installed for these tests; base
  installations remain supported without the optional dependency.

## Technical decisions and limitations

- Scientific construction and verification remain separate from the
  Streamlit interface.
- D2 uses one ancilla, `ceil(log2(N))` system qubits, and zero-padding to the
  next power of two.
- Exact mode rejects nonzero off-diagonal entries and nonzero tolerances.
  Approximate mode has separate absolute input-entry and rotation-angle
  tolerances, with distinct conservative bounds.
- `is_diagonal` is a structural detection under configured tolerances;
  `is_exactly_diagonal` is a separate exact-zero fact used for D2 eligibility.
  Neither classification changes the builder's mathematical requirements.
- Numerical verification within tolerance is not a mathematical proof.
  Float64 phase and rotation synthesis can lose relative accuracy for tiny
  normalized coefficients; these cases are surfaced in reports.
- D2, the optional FABLE adapter, and a generic SVD reference are integrated.
  S-FABLE, LS-FABLE, BITBLE, Unitaria, Laplacian BEQC, and selected
  explicit-sparse implementations are tracked as literature or external-code
  references, not QBED-run methods.
- FABLE and all other dense verification remain subject to a hard 9-qubit
  cap. The matrix-family generator also estimates its working set before
  allocation.
- The registry and measured comparisons do not imply novelty, a universal
  winner, or quantum advantage.
- The compatibility Streamlit comparison page and `run_method_comparison`
  continue to execute the existing D2/FABLE workflow. Generic builder
  campaigns are exposed through the Python `run_candidates` API; the web page
  has not been migrated to that engine.
- Dense SVD dilation is capped at eight system qubits plus one ancilla.
  SIABLE's recursive Block-ZXZ and diagonal migration construction remains
  unimplemented.
- The app stores experiment data locally; it does not transmit matrix data to
  external services.
- A saved comparison fingerprint covers the stored complex128 matrix's
  shape, dtype, and canonical little-endian data. The recorded Git commit
  identifies `HEAD` when Git is available; neither the hash nor commit alone
  guarantees complete reproduction or captures uncommitted source changes.

## Phase 2 deliverables

- `STATE_OF_THE_ART.md`: cited method scope and explicit QBED/external status.
- `BENCHMARK_PROTOCOL.md`: reproducible inputs, settings, metrics, memory cap,
  Pareto interpretation, persistence format, and the E1-E7 builder campaign.
- `RESEARCH_QUESTIONS.md`: scoped questions requiring future measured evidence.
- The existing repository history and experiment archive are preserved. Phase 2
  is recorded locally without configuring a remote or pushing.
