# Contributing to QBED

QBED is an experimental scientific software project. Contributions should
preserve reproducibility and distinguish mathematical reasoning from
floating-point evidence.

## Development setup

Use Python 3.12 and install `requirements.txt` in a virtual environment. Run
commands from the project root.

## Before submitting changes

1. Add focused tests for any new behavior or corrected failure.
2. Run the full suite:

   ```powershell
   .\.venv\Scripts\python.exe -m pytest -q
   ```

3. For circuit changes, test small dense `Operator` cases, circuit unitarity,
   ancilla-block extraction, the target gate set, and transpilation.
4. Record Qiskit seeds and transpiler settings for resource comparisons.
5. Update the relevant scientific notes and `docs/PROJECT_PROGRESS.md`.
6. Do not claim a construction is validated solely because it builds or
   matches one simulated example.

## Scientific review

- Keep exact and approximate modes separate.
- Make truncation explicit and quantify it.
- Report numerical warnings and measured errors; do not silently coerce
  complex inputs or suppress precision loss.
- Keep the verifier independent from constructor internals.
- Do not compare against methods that are not implemented and verified.
- Never claim quantum advantage without complete classical and quantum cost
  analysis.

## Scope and licensing

Do not add a license without resolving the project owner's license choice.
Avoid unrelated refactors and new dependencies unless their need is documented.
