# CPU candidate screening

`porousxrd screen-batch` compares fixed CIFs on one profile. The NumPy and optional Numba paths reuse reflection tables, scattering weights, and sparse peak profiles for candidates with the same invariants. Each score fits a nonnegative scale and unconstrained Chebyshev background. Use `--backend numpy` for a run without compiled Numba kernels.

```sh
python -m pip install '.[accelerated]'
porousxrd --workspace work screen-batch sample.xye a.cif b.cif --backend numba --threads 4
```

Candidate search accepts a `batch_engine` in project JSON. `reference` uses the scalar scoring and immediate-update search. Batched scoring uses deferred differential evolution updates, so recovery trajectories can vary. Separate JIT startup, fixed-pool throughput, and recovery time when reporting performance.

Candidate pools with different cells or symmetry settings reuse less preparation. Follow up with whole-profile fitting and chemistry checks. [Project fields](project.md)
