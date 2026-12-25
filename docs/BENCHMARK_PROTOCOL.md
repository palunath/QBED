# Reproducible matrix-comparison protocol

## Purpose

The protocol compares only circuits QBED actually constructs and can verify.
The compatibility comparison API runs D2 for exact diagonal matrices and the
optional upstream FABLE adapter. The generic candidate engine additionally
runs the registered dense SVD dilation reference. Methods marked reference-only
are reported in compatibility tables but are never assigned simulated metrics.

## Matrix inputs

`generate_matrix_families(seed, dimension)` creates deterministic synthetic
cases for diagonal, sparse, dense, scientific, low-rank, Toeplitz, circulant,
Kronecker, and repeated-motif structures. Cases include real/complex
diagonals, tridiagonal/banded/circulant matrices, graph adjacency,
finite-difference Laplacians, dense random/symmetric/Hermitian/non-Hermitian
matrices, a rank-at-most-one outer product, and structured motifs. The
two-dimensional Laplacian is emitted only for square dimensions; the
Kronecker case is emitted only for even dimensions. These are generated test
inputs, not empirical or application data.

The generator is seeded, returns immutable matrix cases, and checks an
estimated dense working set before allocating. Its default working-set budget
is 32 MiB. The web input path independently limits uploads to 8 MiB and matrix
side lengths to 128. Store the generated case ID, dimension, seed, and
description with each saved result.

## Construction and verification

1. Analyze input shape, finiteness, numerical structure, rank where within the
   configured dense limit, and coefficient statistics under the recorded
   absolute/relative tolerances.
2. Select candidates from explicit compatibility facts. D2 requires exact
   zero off-diagonal entries; FABLE requires a finite square matrix and the
   optional package; the generic SVD reference accepts finite square matrices
   within its dense-verification limit. Unsupported builders are marked
   inapplicable rather than silently omitted.
3. Pad the input with zeros only as required by the builder. Record the
   builder's scale `alpha` and the register partition.
4. Transpile all candidates with the same basis, optimization level, and seed.
   The comparison UI defaults to `rz`, `sx`, `x`, `cx`, optimization level 0,
   and seed 0. Changing these settings defines a different benchmark run.
5. Independently inspect both source and transpiled circuits. Report unitary
   error and the spectral block error `||A_padded - alpha B||_2`. A run is
   eligible for the Pareto front only when its transpiled circuit passes the
   selected verification tolerance.

For FABLE, the adapter records the upstream package version and uses
`alpha = package_scale * padded_dimension`, as required by the upstream
normalization. A nonzero compression threshold acts on transformed Walsh
rotation angles, not input coefficients; measured circuit error is authoritative
for that run. D2 comparisons use its exact construction mode. Approximate D2
benchmarks remain available on the existing “New experiment” page.

`run_candidates` evaluates every registered builder by default and also
accepts repeated `CandidateRequest` entries to compare variants of one
builder. Inapplicable candidates and per-candidate errors are retained in the
run report; they do not stop other candidates. Its successful measurements
can be passed directly to `pareto_front`. Candidate option mappings are
serialized canonically; when options are specified, the candidate ID includes
a SHA-256 digest of the canonical request options and builder-declared variant.
The effective builder parameters are recorded separately. The legacy
`run_method_comparison` API remains the
compatibility-gated D2/FABLE path and records its effective D2 defaults.
Canonical options accept finite JSON-like values, complex numbers, and numeric
NumPy scalars/arrays; unsupported value types are rejected rather than assigned
an unstable identity.

The executable builder registry and the scientific method registry have
different purposes. The candidate runner uses the former; compatibility and
publication metadata use the latter. An executable reference builder such as
the generic SVD dilation need not be represented as a published method.

The SVD dilation is a generic dense reference using one ancilla and targeting
`alpha = ||A||_2`; it is not an implementation or reproduction of SIABLE.
It does not truncate singular values. Unitary synthesis errors are numerically
measured and checked, but are not claimed as rigorous analytic bounds, so its
reported `error_bound` is unknown (`null`). The complete block is independently
verified before returning a circuit. Verification is limited to circuits of
at most 9 qubits (up to 8 system qubits plus the ancilla); this small dense
reference is not intended for large-scale matrix synthesis.

## Resource metrics

Record source and transpiled gate counts, total size, circuit depth, two-qubit
gate count and depth, total qubits, construction time, and transpilation time.
Also record the matrix spectral norm, `alpha / ||A||_2`, and the diagnostic
`(alpha / ||A||_2) * transpiled_two_qubit_gate_count`. The latter is a
normalization-aware comparison indicator, not a universal estimate of the cost
of every downstream quantum algorithm: success probability, controlled
operations, depth, ancillas, non-Clifford synthesis, and the algorithm's own
access model may change end-to-end cost. For the zero matrix, the ratio is
undefined and is recorded as `null`.
All candidates in one run use the same basis and transpiler configuration.
Gate-count/depth figures are circuit properties under that configuration;
wall-clock construction and transpilation times are environment-dependent and
must not be treated as universal algorithmic complexity.

The parameter-counting lower bound is for almost all matrices in a specified
generic family under the stated circuit model (arbitrary one-qubit gates and
CX entanglers, with the normalization convention held fixed). It is not a
per-instance optimum and must not be compared directly with an unrestricted
two-qubit-gate count under an unrelated gate basis. Report its assumptions and
the exact gate basis alongside any comparison.

The runner enforces a hard maximum of 9 total qubits for dense verification.
FABLE's circuit width is `2n+1` for padded system dimension `2^n`; larger
candidate circuits are rejected before construction/simulation when they
exceed the selected cap. No dense unitary is constructed above the cap.

## Multiobjective selection

The user explicitly chooses one or more minimization objectives:

- normalization `alpha`;
- transpiled circuit size;
- transpiled depth;
- transpiled two-qubit gate count;
- measured block error;
- construction time;
- transpilation time.

A candidate is dominated when another verified candidate is no worse on every
selected objective (within the configured numeric comparison tolerance) and
strictly better on at least one. The reported front is a set, not a single
“best” method. Since timing and floating-point errors can vary, Pareto
membership is only meaningful alongside the selected objectives, tolerances,
and measured run.

## Persistence and reproduction

Each saved comparison gets a new ID under `results/comparisons/<id>/`. The
record includes:

- matrix data, case provenance, matrix shape, and generation seed when
  applicable;
- method compatibility/status and methods actually run;
- normalization, approximation/compression parameters, numerical errors,
  resources, builder warnings, prior-art notes, and separate source/transpiled
  verifier warnings;
- Python, NumPy, SciPy, Qiskit, Aer, and optional FABLE versions;
- transpiler basis, optimization level, seed, verification tolerance, and
  dense qubit cap;
- source and transpiled circuits in QPY format, plus metadata JSON and an NPZ
  matrix archive.
- matrix shape and stored dtype, SHA-256 fingerprint, supplied provenance and
  seed, and the QBED Git `HEAD` commit when available.

Generic candidate campaigns are persisted with their completed, inapplicable,
and failed outcomes. Circuits and Pareto membership use `candidate_id` so
variants of one builder remain distinct; `method_id` is retained as the
builder/method key. Existing archives without candidate IDs or fingerprint
metadata remain loadable. On loading a new archive, the matrix shape, dtype,
and fingerprint are checked.

The fingerprint is computed over a deterministic representation: a
little-endian complex128 matrix in C order, with its shape and dtype included
in the hashed header. This fingerprints the matrix actually used by the
comparison, which is stored as complex128; it is not a record of the caller's
pre-conversion NumPy dtype. A hash identifies stored matrix data but does not
guarantee complete reproducibility. The commit records `HEAD`, not uncommitted
changes; preserve the source tree and supplied provenance as well. Timings
remain environment-dependent.

Comparison persistence is append-only from the UI; it does not delete or
rewrite the existing D2 experiment history. The store can reload and export a
saved comparison. Exact reproduction of timings is not promised; the stored
matrix, settings, versions, and circuits preserve the evidence for review.

## Interpretation

Do not compare a method's published query complexity with another method's
transpiled gate count as if they were the same metric. Keep normalization,
success probability implications, ancillas, access assumptions, error, and
classical preprocessing visible. This protocol measures small circuits for
software validation and research exploration; it does not establish quantum
advantage or a general winner.
