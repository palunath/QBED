"""Evidence-backed registry separating papers, external code, and QBED status."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class MethodStatus(str, Enum):
    AVAILABLE = "AVAILABLE"
    INTEGRATED = "INTEGRATED"
    VERIFIED = "VERIFIED"
    UNSUPPORTED = "UNSUPPORTED"
    REFERENCE_ONLY = "REFERENCE_ONLY"


@dataclass(frozen=True)
class MethodSpec:
    """Scientific and implementation metadata for one named method."""

    method_id: str
    name: str
    status: MethodStatus
    matrix_families: tuple[str, ...]
    ancillas: str
    normalization: str
    classical_complexity: str
    quantum_complexity: str
    depth: str
    complex_support: str
    precision_and_compression: str
    qiskit_compatibility: str
    published: bool
    external_implementation: bool
    qbed_integrated: bool
    independently_verified: bool
    implementation_url: str | None
    license_summary: str
    references: tuple[str, ...]
    limitations: tuple[str, ...]


METHODS: tuple[MethodSpec, ...] = (
    MethodSpec(
        method_id="d2_diagonal",
        name="QBED D2 diagonal",
        status=MethodStatus.VERIFIED,
        matrix_families=("finite diagonal matrices",),
        ancillas="1",
        normalization="max(abs(diagonal)); alpha=1 for the zero matrix",
        classical_complexity="O(N log N) FWHT synthesis",
        quantum_complexity="O(N log N) rotations and CX for the implemented synthesis",
        depth="Measured per circuit; no general depth optimum claimed",
        complex_support="Yes",
        precision_and_compression="Exact mode or explicit entry/rotation tolerances with measured verification",
        qiskit_compatibility="Integrated and tested with Qiskit 2.6.3",
        published=False,
        external_implementation=False,
        qbed_integrated=True,
        independently_verified=True,
        implementation_url=None,
        license_summary="QBED code; project license remains undecided",
        references=(),
        limitations=("Diagonal matrices only.",),
    ),
    MethodSpec(
        method_id="fable",
        name="FABLE",
        status=MethodStatus.VERIFIED,
        matrix_families=("dense square matrices", "structured matrices compressible in Walsh space"),
        ancillas="n+1 for padded dimension N=2^n",
        normalization="Upstream scale s times padded dimension N",
        classical_complexity="O(N^2 log N) parameter synthesis",
        quantum_complexity="O(N^2) worst-case one- and two-qubit gates",
        depth="Depends on compressed rotation pattern and transpiler; measured per circuit",
        complex_support="Yes in the upstream Python implementation",
        precision_and_compression="Optional threshold on Walsh-domain rotation angles; error measured after construction",
        qiskit_compatibility="Adapter tested with fable-circuits 1.0.2 and Qiskit 2.6.3",
        published=True,
        external_implementation=True,
        qbed_integrated=True,
        independently_verified=True,
        implementation_url="https://github.com/QuantumComputingLab/fable",
        license_summary=(
            "Upstream repository has a BSD-3-Clause-like license with an "
            "additional enhancement grant; PyPI metadata is less specific. "
            "QBED does not vendor the package."
        ),
        references=(
            "https://arxiv.org/abs/2205.00081",
            "https://pypi.org/project/fable-circuits/",
        ),
        limitations=(
            "FABLE uses n+1 ancillas and pads the matrix to a power-of-two dimension.",
            "Dense verification is capped by QBED's configured qubit limit.",
            "Compression threshold is on transformed angles, not input entries.",
        ),
    ),
    MethodSpec(
        method_id="s_fable",
        name="S-FABLE",
        status=MethodStatus.REFERENCE_ONLY,
        matrix_families=("unstructured sparse matrices",),
        ancillas="Inherited from FABLE: n+1 for the padded dimension",
        normalization="FABLE normalization of H^n A H^n; report-specific",
        classical_complexity="O(N^2 log N) for Hadamard-conjugated input and angles",
        quantum_complexity="Empirical O(N) rotations and O(N log N) CX for O(N)-sparse cases in the paper",
        depth="No QBED measurement; depends on compression and transpilation",
        complex_support="Paper's analysis is stated for real matrices",
        precision_and_compression="Approximate FABLE compression; measured matrix error is required",
        qiskit_compatibility="No maintained upstream S-FABLE adapter identified",
        published=True,
        external_implementation=False,
        qbed_integrated=False,
        independently_verified=False,
        implementation_url=None,
        license_summary="Paper only; no implementation license to assess",
        references=("https://arxiv.org/abs/2401.04234",),
        limitations=(
            "Paper reports reduced efficacy for structured, symmetric, and nonnegative sparse matrices.",
            "Not executable in QBED; registry entry is not a benchmark candidate.",
        ),
    ),
    MethodSpec(
        method_id="ls_fable",
        name="LS-FABLE",
        status=MethodStatus.REFERENCE_ONLY,
        matrix_families=("unstructured sparse matrices",),
        ancillas="Inherited from FABLE: n+1 for the padded dimension",
        normalization="FABLE normalization; application-specific scaling must be reported",
        classical_complexity="O(nnz) entry-to-angle preprocessing in the paper",
        quantum_complexity="Empirical O(nnz) rotations and O(nnz log N) CX for tested sparse cases",
        depth="No QBED measurement; depends on compression and transpilation",
        complex_support="Paper's analysis is stated for real matrices",
        precision_and_compression="First-order approximation to S-FABLE; paper reports a small accuracy penalty",
        qiskit_compatibility="No maintained upstream LS-FABLE adapter identified",
        published=True,
        external_implementation=False,
        qbed_integrated=False,
        independently_verified=False,
        implementation_url=None,
        license_summary="Paper only; no implementation license to assess",
        references=("https://arxiv.org/abs/2401.04234",),
        limitations=(
            "Paper reports reduced efficacy for structured, symmetric, and nonnegative sparse matrices.",
            "Not executable in QBED; registry entry is not a benchmark candidate.",
        ),
    ),
    MethodSpec(
        method_id="explicit_sparse",
        name="Explicit circuits for selected sparse matrices",
        status=MethodStatus.AVAILABLE,
        matrix_families=("selected s-sparse matrices", "symmetric stochastic matrices", "selected quantum walks"),
        ancillas="Depends on sparsity and construction; no universal count",
        normalization="The generic construction encodes A/s; tailored constructions differ",
        classical_complexity="Polynomial in log dimension for explicit structure/oracle circuits",
        quantum_complexity="Structure-specific; no single gate bound applies to all examples",
        depth="Construction-specific",
        complex_support="Examples in the paper use real-valued structures",
        precision_and_compression="Exact examples; not a general approximate dense-matrix method",
        qiskit_compatibility="Paper provides MATLAB/QCLAB; a separate Python/Qiskit project implements a restricted subset",
        published=True,
        external_implementation=True,
        qbed_integrated=False,
        independently_verified=False,
        implementation_url="https://github.com/QuantumComputingLab/explicit-block-encodings",
        license_summary="Paper code and separate ports have separate licensing; verify each repository",
        references=("https://arxiv.org/abs/2203.10236",),
        limitations=(
            "Requires known matrix structure; black-box sparse access alone does not produce an explicit circuit.",
            "Normalization by sparsity can reduce downstream success probability.",
        ),
    ),
    MethodSpec(
        method_id="sparse_be",
        name="sparse_be Python/Qiskit port",
        status=MethodStatus.AVAILABLE,
        matrix_families=("banded circulant matrices", "symmetric 2x2 matrices"),
        ancillas="2 or 3 for the banded-circulant path; 2 for the 2x2 path",
        normalization="Function returns an additional scale factor; encoded alpha must be independently checked",
        classical_complexity="Small structure-specific circuit synthesis",
        quantum_complexity="Structure-specific; no general sparse-matrix bound",
        depth="Must be measured after target-basis transpilation",
        complex_support="Not established by the README; implementation contains real-value comparisons",
        precision_and_compression="No general approximation controls",
        qiskit_compatibility="Repository declares Qiskit >=1.3.1; not integrated or tested by QBED",
        published=True,
        external_implementation=True,
        qbed_integrated=False,
        independently_verified=False,
        implementation_url="https://github.com/AlessandroZ94/sparse_be",
        license_summary="MIT",
        references=("https://arxiv.org/abs/2203.10236",),
        limitations=(
            "Upstream README explicitly limits the implementation to banded circulant and symmetric 2x2 cases.",
            "Normalization and complex-input support require adapter-level verification.",
        ),
    ),
    MethodSpec(
        method_id="unitaria",
        name="Unitària",
        status=MethodStatus.AVAILABLE,
        matrix_families=("composable matrix expressions", "user-supplied dense operators"),
        ancillas="Operation-dependent",
        normalization="Tracked by the expression/operator; no single method-wide alpha",
        classical_complexity="Expression evaluation and method-dependent decomposition",
        quantum_complexity="Depends on chosen operations and backend",
        depth="Backend-dependent",
        complex_support="Python/NumPy array-like interface; verify each encoding path",
        precision_and_compression="Library-specific",
        qiskit_compatibility="Not Qiskit-native; uses Tequila circuits and Qulacs by default",
        published=True,
        external_implementation=True,
        qbed_integrated=False,
        independently_verified=False,
        implementation_url="https://github.com/tequilahub/unitaria",
        license_summary="MIT; Python >=3.12",
        references=("https://arxiv.org/abs/2605.10768",),
        limitations=(
            "Circuit interoperability and basis-gate/resource comparability with QBED are not established.",
            "Dense ConstantMatrix inputs are documented as typically not circuit-efficient.",
        ),
    ),
    MethodSpec(
        method_id="laplacian_beqc",
        name="Laplacian BEQC",
        status=MethodStatus.AVAILABLE,
        matrix_families=("finite-difference Laplacians", "mixed boundary conditions"),
        ancillas="Construction-specific; code uses boundary/control registers and dimension selectors",
        normalization="Structure- and grid-dependent",
        classical_complexity="Explicit formulas and circuit construction for Laplacian stencils",
        quantum_complexity="Analytical estimates in the paper; not imported into QBED estimates",
        depth="Published benchmarks use Qiskit transpilation to an IBM basis",
        complex_support="The cited discretized Laplacians are real",
        precision_and_compression="Exact structured construction is claimed; benchmark the actual circuit",
        qiskit_compatibility="Public Qiskit implementation, but not tested against QBED's Qiskit 2.6.3",
        published=True,
        external_implementation=True,
        qbed_integrated=False,
        independently_verified=False,
        implementation_url="https://github.com/TDC28/laplacian_beqc",
        license_summary="MIT",
        references=("https://arxiv.org/abs/2603.12405",),
        limitations=(
            "Specialized to discrete Laplacian operators and boundary-condition inputs.",
            "Repository's implementation uses custom controlled gates and Aer save instructions.",
        ),
    ),
    MethodSpec(
        method_id="bitble",
        name="BITBLE",
        status=MethodStatus.AVAILABLE,
        matrix_families=("general classical matrices",),
        ancillas="n for two variants; n+2 for the third, on 2^n x 2^n inputs",
        normalization="Frobenius norm for two variants; mu_p(A^T) for another",
        classical_complexity="Paper reports O(n 2^(2n)) parameter computation and Theta(2^(2n)) memory",
        quantum_complexity="Dense general-matrix circuits; paper compares size times normalization",
        depth="Implementation- and transpiler-dependent",
        complex_support="Not established for the cited reference implementation",
        precision_and_compression="Repository offers cutoff/percentage compression controls",
        qiskit_compatibility="Reference code is MATLAB/QCLAB; separate Python port targets MindQuantum/PyQPanda",
        published=True,
        external_implementation=True,
        qbed_integrated=False,
        independently_verified=False,
        implementation_url="https://github.com/zexianLIPolyU/BITBLE",
        license_summary="MIT in the cited repository; related ports may have separate terms",
        references=("https://arxiv.org/abs/2504.05624",),
        limitations=(
            "No native Qiskit adapter was identified in the cited repository.",
            "Paper metrics and QBED transpiled metrics are not directly interchangeable.",
        ),
    ),
)

METHODS_BY_ID = {method.method_id: method for method in METHODS}


def get_method(method_id: str) -> MethodSpec:
    """Return one registered method or raise a clear lookup error."""
    try:
        return METHODS_BY_ID[method_id]
    except KeyError as error:
        raise KeyError(f"Unknown QBED method id: {method_id!r}") from error


__all__ = ["METHODS", "METHODS_BY_ID", "MethodSpec", "MethodStatus", "get_method"]
