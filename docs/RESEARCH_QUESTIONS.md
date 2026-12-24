# Open research questions

QBED is an exploratory prototype. The questions below describe future work,
not findings or claims of novelty.

1. **When does structure-aware synthesis outperform a general constructor?**
   Compare exact diagonal, banded, circulant, Toeplitz, low-rank, and
   Laplacian-specific inputs after normalizing for error, `alpha`, ancillas,
   and a common transpiler basis.
2. **How should normalization affect method choice?** A smaller circuit with a
   larger `alpha` can change downstream success probabilities and amplitude
   amplification costs. Track normalization alongside gates rather than
   optimizing gate count alone.
3. **What is the practical error/resource curve for FABLE compression?**
   Sweep angle thresholds on a fixed matrix suite, measure the actual
   block-encoding error before and after transpilation, and compare it with
   conservative analytical bounds where available.
4. **Can sparse specialized methods be adapted without overstating scope?**
   Verify register ordering, normalization, real/complex support, and
   ancilla-zero blocks for each method/input family before adding it as a
   runnable candidate.
5. **How much does classical preprocessing matter?** Record preprocessing
   time and memory as well as quantum resources, particularly for dense
   parameter generation and sparse transforms.
6. **Which properties are useful for safe candidate screening?** Test whether
   explicit structural facts improve compatibility selection without using
   tolerance-based labels to claim exact support.
7. **How stable are conclusions across basis sets and optimization levels?**
   Repeat runs with declared target bases and seeds; separate source-circuit
   metrics from transpiler-specific metrics.
8. **Which Pauli diagonalization model is actually used?** Future Pauli-based
   builders must report global commutation and qubit-wise commutation
   separately, and distinguish a general Clifford diagonalizer from local
   Clifford transformations. Global commutation alone does not establish a
   local-only implementation.
9. **Are isometry APIs used with the intended dimensions and wire order?**
   Before relying on Qiskit's isometry synthesis for a future builder, verify
   the installed API signature, dimension conventions, and qubit ordering, then
   independently check the resulting encoded block.

Every question requires an explicit protocol and measured data before any
conclusion is reported. The current Pareto front is descriptive for the
selected run and objectives only.
