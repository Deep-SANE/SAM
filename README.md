# SAM: Symmetry Adapted Model

**SAM** is a computational framework for symmetry-adapted many-body nuclear structure calculations based on the $\mathrm{U(3)}\times\mathrm{U(4)}$ algebraic formulation of the nuclear shell model.

SAM constructs symmetry-adapted many-nucleon bases, computes and expands single- and two-body nuclear interactions and electroweak transition operators in terms of U(3)×U(4) tensors, computes matrix elements across multiple harmonic oscillator shells, and calculates observables using high-performance parallel eigensolvers (Spectra, OpenMP, MPI).

- **Prerequisites / Sibling libraries:** [u3lib](https://github.com/Deep-SANE/u3lib) (U(3) algebra), [u4lib](https://github.com/Deep-SANE/u4lib) (U(4) algebra), [untou3](https://github.com/Deep-SANE/untou3) (U(N) to U(3) reductions), and [krans](https://github.com/Deep-SANE/krans) (optional sparse null-space solver via `u3lib`/`u4lib`).

---

## Key Capabilities

- **Many-Nucleon Basis Construction** — Construct multi-shell symmetry-adapted bases labelled by proton/neutron numbers, $N_{\max}$, $\mathrm{U(3)}\times\mathrm{U(4)}$ irreps, angular momentum $L$, spin $S$, total angular momentum $J$, and isospin $T$, stored in compact CSR tables with deduplicated $(L,S,T)$ decompositions (`ManyNucleonBasis::DecompositionView`).
- **Tensor Expansion of Operators** — Fast, low-memory J-scheme tree recoupling of one- and two-body operators (e.g., kinetic energy and chiral EFT potentials) into $\mathrm{U(3)}\times\mathrm{U(4)}$ tensor components using dense lower-triangular `TwBME` channels and lazy per-quad task generation (`maxShell = 14` in ~1 minute on a multi-core CPU).
- **Electroweak & Transition Operators** — Matrix-free streaming evaluation (`Operator::expectationValue`, `Operator::transitionStrength`) of electromagnetic ($E2$, $M1$, radius) and weak transition operators (Fermi, Gamow-Teller $\beta$-decay) without materializing the full operator matrix.
- **Hybrid Parallel Evaluation** — Hybrid OpenMP and MPI multi-node evaluation of multi-shell tensor matrix elements with deterministic 2D-cyclic MPI pair distribution, `mmap`-striped CSR assembly (~1.01× final CSR residency, ~1.3× peak), bounded per-thread RME/W-block caches, and a compact CSR `OnDemandHamiltonian` for block/row/diagonal/element queries without storing the full Hamiltonian.
- **Eigenvalues & Observables** — Large-scale sparse symmetric diagonalization powered by Spectra, lower-triangle CSR storage, deterministic parallel Lanczos, and optional `bcast_evecs` control on multi-rank MPI runs.

---

## Build System

SAM uses a self-contained configuration system matching `u3lib` and `u4lib`. No environment variables are required:

```bash
make config         # Auto-detects u3lib, u4lib, untou3, MPI (required), OpenMP, Spectra, Boost, Eigen, fmt
make data           # Downloads the released operator expansions (see below)
make -j 8           # Compiles lib/libsam.a and all programs in app/
make -j 8 lib       # Compiles only lib/libsam.a
make -j 8 apps      # Compiles only the programs in app/ -> bin/tutorial, bin/work
make -j 8 test      # Builds and runs the regression tests in test/
make python         # Builds the Python extension (python/sam.so)
make clean          # Cleans build artifacts
make distclean      # Resets to pristine state
```

`-j 8` compiles 8 files at a time; use about the number of cores, but not
many more than 8: each of the heavier sources needs about 1 GB of memory to
compile, and a shared login node is not yours alone.

### Data Directory and Released Data
`make config` asks where SAM should keep its data (operator expansions, `rmes`, `hws`). The default is `SAM/data`. On a cluster, give a path on a work file system instead (e.g. `/work/$USER/sam-data`): the data then lives there and `SAM/data` becomes a link to it. The chosen path is built into the binaries; setting the `SAM_DATA_DIR` environment variable overrides it at run time.

Precomputed `maxShell = 14` expansions of the standard one- and two-body operators and six bare chiral NN interactions are released with SAM (`data-v2`), so you can run calculations right away:

```bash
make data          # download the released expansions into the data directory
make data-verify   # check them against the release checksums
make data-list     # show what is available
```

See [config/data_release/README.md](config/data_release/README.md) for the list of files and their details; `make data` also puts a copy in `<data dir>/data_release/`.

### Configuration Options
Run `./config/configure.sh --help` for available options:
- `--u3lib=PATH`: Path to `u3lib` root [default: `../u3lib`]
- `--u4lib=PATH`: Path to `u4lib` root [default: `../u4lib`]
- `--untou3=PATH`: Path to `untou3` root [default: `../untou3`]
- `--spectra=PATH`: Path to Spectra headers
- `--mpicxx=PATH`: MPI compiler wrapper [default: `mpicxx` on the path]
- `--cxx=PATH`: Compiler that the MPI wrapper calls [default: the one u3lib/u4lib were built with]
- `--data-dir=PATH`: Where SAM keeps its data [default: `SAM/data`]; another path makes `SAM/data` a link to it
- `--yes`, `-y`: Non-interactive mode (accept all defaults)

### Runtime Memory & Cache Controls
SAM bounds its internal thread caches automatically and releases freed pages to the OS (`malloc_zone_pressure_relief` on macOS, `malloc_trim` on glibc) inside `sam::clear()` (which also clears `u3`, `u4`, `u9`, `SO3_*`, and `HO::twbme_mscheme_cache()`). The defaults can be tuned at runtime via environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `SAM_DATA_DIR` | configured path | Override the SAM data directory at run time. |
| `SAM_U9_CACHE_MB` | `32` | Soft per-thread cap (MiB) across U(3)+U(4) 9-symbol thread caches during RME assembly (`0` = uncapped). |
| `U3_SO3_CACHE_MAX` | `65536` | Soft per-thread entry cap for each `SO3_{CGC,Racah,Fano}` map in `u3lib` (~1.4 MiB/thread/map; `0` = uncapped). |
| `SAM_EXPAND_COEFF_CLEAR` | `8` | Clear `u3`/`u4` coefficient caches every *N* batches/quads during 2B J-scheme expansion (`0` = disable). |
| `SAM_DECOMP_CACHE_CAP` | `0` (bytes) | Byte cap for the lazy `SSTDecomp_phys_db` single-shell decomposition cache (`0` = uncapped; see also `SAM_DECOMP_NOCACHE_ABOVE`, `SAM_DECOMP_OVERFLOW`). |
| `SAM_EXPAND_WRITE_ONLY` | unset | In `TwoBodyOperator::expand_new_MPI` / `expand_exist_MPI`, write the expansion file without reading all tensors back onto every rank. |

On large multi-rank MPI diagonalizations where only rank 0 needs eigenvectors, pass `bcast_evecs = false` to `utils::eigensolver_symmetric_spectra()` to avoid allocating `evecs` on worker ranks.

---

## Repository Layout

- `include/` — Public headers defining the SAM API (`sam.h`, basis, tensor expansion, operators).
- `src/` — Implementation files building `lib/libsam.a`.
- `app/tutorial/` — Example programs shipped with SAM (spectra, observables, operator expansions, tensors), built into `bin/tutorial/`; see [app/tutorial/README.md](app/tutorial/README.md). Copy one into `app/work/` to change it.
- `app/work/` — Your own programs, built into `bin/work/`. Created by `make config` and ignored by git, so it can be a git repository of your own (see [app/tutorial/README.md](app/tutorial/README.md)).
- `config/` — Configuration script and the data release definition (`config/data_release/`: README, checksums, download script).
- `python/` — Optional `pybind11` Python extension (`pysam.cpp`, `Makefile` -> `python/sam.so`), built with `make python`.
- `test/` — Regression tests run by `make test` (see [test/README.md](test/README.md)).
- `utils/` — Self-contained numerical utilities (`mmap`-striped `CSRMatrix` with CSR-to-Eigen conversion, Spectra eigensolver, binary I/O, compatibility forwarding to `u3lib/utils`).
- `data/` — Data directory (or a link to it): operator expansions, interaction matrix elements, precomputed single-shell RME and HWS caches (`rmes`, `hws`), and saved eigenpairs. Not tracked by git.

---

## License

MIT License. See [LICENSE](LICENSE) for details.
