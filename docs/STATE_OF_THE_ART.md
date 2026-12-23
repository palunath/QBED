# Block-encoding methods and implementation status

## Scope and comparison rules

This note surveys representative methods that construct explicit circuits or
software abstractions for block encodings of classical matrices. It is not an
exhaustive literature review. A method's asymptotic query complexity is not
the same quantity as the gates used to synthesize its circuit from an explicit
array: access model, normalization, approximation error, ancillas, classical
preprocessing, and transpilation all affect the result.

QBED distinguishes four separate facts: a publication exists, external code
exists, a QBED adapter exists, and the adapter has passed independent numeric
verification. The registry in `qbed/discovery/method_registry.py` is the
machine-readable source for these distinctions. A reference-only or
unintegrated method is never presented as a measured result.

## Representative approaches

| Method | Intended scope and reported characteristics | QBED status |
| --- | --- | --- |
| D2 diagonal | QBED's own exact/approximate constructor for finite real or complex diagonal arrays. Uses one ancilla, zero-padding to a power of two, and `alpha=max(abs(diag(A)))` (or 1 for the zero matrix). | Integrated and independently verified; not claimed as a published discovery. |
| FABLE | General explicit dense-matrix synthesis with a simple one-/two-qubit circuit structure. For an N=2^n padded matrix, the upstream circuit uses n system qubits and n+1 ancillas. The adapter reports `alpha = upstream_scale * N`; compression thresholds apply to transformed rotation angles. Paper-reported preprocessing is O(N^2 log N), with O(N^2) worst-case one-/two-qubit gates. | Optional upstream `fable-circuits` 1.0.2 adapter, independently tested on real and complex small matrices. Dense verification remains capped at 9 total qubits. |
| S-FABLE | Sparse-FABLE applies FABLE to the Hadamard-conjugated matrix and wraps the circuit with Hadamards. The paper reports favorable empirical gate scaling for tested O(N)-sparse matrices (about O(N) rotations and O(N log N) CNOTs), rather than a universal guarantee. | Literature reference only; no QBED adapter or benchmark result. |
| LS-FABLE | “Lazy” S-FABLE directly constructs the sparse-entry rotation data to avoid S-FABLE's quadratic preprocessing; the paper reports a small accuracy penalty in its tested cases. | Literature reference only; no QBED adapter or benchmark result. |
| Explicit sparse circuits | Hand-derived circuits for selected structured sparse matrices and quantum walks. The publication emphasizes that efficient circuits depend on known structure; sparse-oracle access alone does not provide an explicit circuit. Its paper code is MATLAB. | Publication and separate ports are tracked, but no general QBED adapter is integrated. |
| `sparse_be` port | A third-party Python/Qiskit implementation reports only selected banded-circulant and symmetric 2x2 cases. Its README and code require checking for each input: normalization and complex support are not established generically. | External code only; not executed or trusted by QBED. |
| BITBLE | Binary Tree Block Encoding of Classical Matrix. The paper highlights a trade-off among gate count, normalization, and classical parameter computation; it reports O(n 2^(2n)) parameter computation and Theta(2^(2n)) memory for its stated 2^n-by-2^n input setting. Its reported “size” metric includes gate count times normalization. | Paper and external implementations are tracked; no native QBED/Qiskit adapter. Its paper metric is not compared directly with QBED metrics. |
| Unitaria | A composable Python interface for matrix expressions and block-encoding operations, including a classical matrix-arithmetic evaluation path. Its cited implementation uses Tequila/Qulacs by default rather than QBED's Qiskit pipeline. | External software only; backend interoperability and comparable transpiled resources are not established. |
| Laplacian BEQC | Structure-specialized explicit circuits for finite-difference Laplacians and boundary conditions. It cannot be treated as a general dense-matrix constructor. | External Qiskit implementation is recorded for future adapter work; not integrated or benchmarked by QBED. |

The FABLE result does not imply that FABLE is the best method for every input.
Likewise, sparse or specialized methods can be excellent within their
assumptions while being inapplicable to a general matrix. The comparison page
therefore reports compatibility before execution and does not synthesize
surrogate results for unavailable methods.

## Sources

1. D. Camps and R. Van Beeumen, “FABLE: Fast Approximate Quantum Circuits for
   Block-Encodings,” arXiv:2205.00081 (2022),
   <https://arxiv.org/abs/2205.00081>; upstream package,
   <https://pypi.org/project/fable-circuits/> and
   <https://github.com/QuantumComputingLab/fable>.
2. P. Kuklinski and B. Rempfer, “S-FABLE and LS-FABLE: Fast approximate
   block-encoding algorithms for unstructured sparse matrices,”
   arXiv:2401.04234 (2024), <https://arxiv.org/abs/2401.04234>.
3. D. Camps, L. Lin, R. Van Beeumen, and C. Yang, “Explicit Quantum Circuits
   for Block Encodings of Certain Sparse Matrices,” arXiv:2203.10236 (2022),
   <https://arxiv.org/abs/2203.10236>.
4. Z. Li et al., “Binary Tree Block Encoding of Classical Matrix,”
   arXiv:2504.05624 (2025), <https://arxiv.org/abs/2504.05624>;
   <https://github.com/zexianLIPolyU/BITBLE>.
5. M. Deiml et al., “Unitaria: Quantum Linear Algebra via Block Encodings,”
   arXiv:2605.10768 (2026), <https://arxiv.org/abs/2605.10768>;
   <https://github.com/tequilahub/unitaria>.
6. A. Boutot and V. Dsouza, “Explicit Block Encodings of Discrete Laplacians
   with Mixed Boundary Conditions,” arXiv:2603.12405 (2026),
   <https://arxiv.org/abs/2603.12405>;
   <https://github.com/TDC28/laplacian_beqc>.
7. `sparse_be` Python/Qiskit port and its scope notes:
   <https://github.com/AlessandroZ94/sparse_be>.

The FABLE package is installed only through the optional manifest
`requirements-fable.txt`; QBED does not copy or vendor upstream source code.
The FABLE repository's license text and PyPI's abbreviated license metadata
are not identical in specificity. Review the actual distribution terms before
redistribution. Other referenced repositories have their own licensing and
dependency terms; this survey is not legal advice.

## Scientific limitations

- The registry's complexity descriptions are literature summaries, not
  measured QBED results.
- Every resource result shown by QBED is tied to a concrete matrix, circuit,
  parameter set, software version, transpiler seed, and basis.
- Numerical verification within tolerance is evidence for that finite test,
  not a symbolic proof or a quantum-advantage claim.
- No method has been found or established as a new discovery by this project.
