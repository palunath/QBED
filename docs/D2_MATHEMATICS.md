# D2 mathematical construction

## Contract and padding

For an input diagonal matrix `A` of size `N`, D2 chooses

`n = ceil(log2(N))`, `M = 2**n`, and
`alpha = max_j |A[j,j]|` (with `alpha = 1` for the zero matrix).

The diagonal is extended to length `M` with zeros. The system register has
`n` qubits and one additional qubit is the ancilla. In Qiskit's little-endian
convention, system qubit `system[k]` stores bit `k` of the diagonal index;
the ancilla occupies the final circuit-qubit position. The ancilla-zero block
therefore has dimension `M`. The first `N` entries encode `A/alpha`; padded
entries encode zero.

## Complex diagonal entries

For each padded diagonal entry, let

`z_j = A[j,j] / alpha = rho_j * exp(i * psi_j)`, with `0 <= rho_j <= 1`.

Choose

`theta_j = 2 * atan2(sqrt((1-rho_j)(1+rho_j)), rho_j)`
and `phi_j = -2 * psi_j` (take `psi_j = 0` when `z_j = 0`).

The ancilla unitary for system basis state `j` is

`U_j = RZ(phi_j) * RY(theta_j)`.

Using Qiskit's matrices

`RY(theta) = [[cos(theta/2), -sin(theta/2)], [sin(theta/2), cos(theta/2)]]`

and

`RZ(phi) = diag(exp(-i*phi/2), exp(i*phi/2))`,

its ancilla-zero amplitude is

`<0|U_j|0> = exp(-i*phi_j/2) * cos(theta_j/2) = z_j`.

Thus the upper-left ancilla block is diagonal with entries `A[j,j]/alpha`.
Each `U_j` is unitary, so their direct sum over orthogonal system basis states
is unitary. This establishes the block-encoding identity in exact arithmetic;
finite-precision synthesis and simulation errors are separate matters.

## Walsh-Hadamard and Gray-code synthesis

An uniformly controlled rotation has target angles `theta[j]` indexed by
system bit strings `j`. For a Walsh mask `m`, define

`beta[m] = (1/M) * sum_j (-1)**popcount(m & j) * theta[j]`.

FWHT computes these coefficients in `O(M log M)` arithmetic operations. A
binary-reflected Gray sequence visits the masks
`g[k] = k XOR (k >> 1)`. For each mask in this sequence, apply the
uncontrolled target rotation by `beta[g[k]]`, followed by a CX from the
control bit changed between `g[k]` and `g[k+1]` (including the wraparound
transition). On a fixed system basis state `j`, the accumulated target angle
is

`sum_k (-1)**popcount(g[k] & j) * beta[g[k]] = theta[j]`,

by Walsh-Hadamard inversion. The same synthesis applies independently to
`RY(theta)` and `RZ(phi)`. All emitted gates are RY, RZ, CX, and (for an
exactly zero matrix) X; no dense-unitary or initialized-state instruction is
used.

No separate global phase is required: the complex phase of each encoded
diagonal coefficient is carried by its multiplexed `RZ(phi)` with
`phi = -2*arg(z)`. The current circuit global phase remains zero. Any future
change that moves phases into `global_phase` must re-check controlled-circuit
semantics, because controlling a circuit global phase makes it relative.

## Approximate mode and error bounds

Approximate mode has two explicit thresholds with different units:

- `tolerance`: absolute modulus of input entries that may be discarded.
- `rotation_tolerance`: absolute angle in radians for Walsh rotations that
  may be omitted.

The discarded-entry Frobenius norm is a rigorous upper bound on its spectral
norm. For one omitted RY or RZ rotation of angle `delta`,

`||R(delta) - I||_2 = 2 * |sin(delta/4)|`.

For a product of unitary gates, telescoping and unitary invariance of the
operator norm give a total circuit-unitary error no larger than the sum of
these per-rotation bounds. Consequently an upper bound on
`||A - alpha*B||_2` is the input truncation bound plus `alpha` times the
rotation-unitary bound. These are conservative theoretical bounds; the
verifier separately measures the realized error. The report lists each
omitted rotation once so the sum does not double-count it.

## Numerical scope

Inputs and angles are represented with complex128/float64. A mathematically
nonzero normalized coefficient can be too small to survive the conversion
from amplitude to a float64 rotation angle. D2 reports reconstruction
warnings for such cases; it does not claim that tiny relative errors are
preserved. An independent verifier measures the block from the actual
Qiskit circuit. Passing a numerical tolerance is not a proof of equality in
finite precision.
