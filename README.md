# Bobot

This project uses only [Mathru](https://crates.io/crates/mathru) as a direct dependency, with optional native BLAS/LAPACK features disabled.

The program demonstrates XOR as a small, fixed two-layer threshold network using Mathru matrix multiplication. Its weights are specified by hand: Mathru is a numerical mathematics library, not a neural-network training framework, so this example does not train a model or provide automatic differentiation. It is not a general-purpose AI.

## Run

```powershell
cargo run
```

Run the training test with:

```powershell
cargo test
```

Cargo is configured to compile one crate at a time to reduce peak memory. Cargo downloads dependencies on the first build and then reuses its cache.
