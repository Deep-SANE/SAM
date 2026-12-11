# SAM: Symmetry Adapted Model

**SAM** is a computational framework for symmetry-adapted many-body nuclear structure calculations based on the $\mathrm{U(3)}\times\mathrm{U(4)}$ algebraic formulation of the nuclear shell model.

SAM constructs symmetry-adapted many-nucleon bases, computes and expands single- and two-body nuclear interactions and electroweak transition operators in terms of U(3)×U(4) tensors, computes matrix elements across multiple harmonic oscillator shells, and calculates observables using high-performance parallel eigensolvers (Spectra, OpenMP, MPI).

- **Prerequisites / Sibling libraries:** [u3lib](https://github.com/Deep-SANE/u3lib) (U(3) algebra), [u4lib](https://github.com/Deep-SANE/u4lib) (U(4) algebra), and [untou3](https://github.com/Deep-SANE/untou3) (U(N) to U(3) reductions).

---

## Key Capabilities

- **Many-Nucleon Basis Construction** — Construct multi-shell symmetry-adapted bases labelled by proton/neutron numbers, $N_{\max}$, $\mathrm{U(3)}\times\mathrm{U(4)}$ irreps, angular momentum $L$, spin $S$, total angular momentum $J$, and isospin $T$.
- **Tensor Expansion of Operators** — Fast J-scheme tree recoupling of one- and two-body operators (e.g., kinetic energy and chiral EFT potentials) into $\mathrm{U(3)}\times\mathrm{U(4)}$ tensor components (`maxShell = 14` in ~1 minute on a multi-core CPU).
- **Electroweak & Transition Operators** — Evaluation of electromagnetic ($E2$, $M1$, radius) and weak transition operators (Fermi, Gamow-Teller $\beta$-decay).
- **Hybrid Parallel Evaluation** — Hybrid OpenMP and MPI multi-node evaluation of multi-shell tensor matrix elements with dynamic work distribution.
- **Eigenvalues & Observables** — Large-scale sparse symmetric diagonalization powered by Spectra, CSR storage, and deterministic parallel Lanczos.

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

---

## Repository Layout

- `include/` — Public headers defining the SAM API (`sam.h`, basis, tensor expansion, operators).
- `src/` — Implementation files building `lib/libsam.a`.
- `app/tutorial/` — Example programs shipped with SAM (spectra, observables, operator expansions, tensors), built into `bin/tutorial/`; see [app/tutorial/README.md](app/tutorial/README.md). Copy one into `app/work/` to change it.
- `app/work/` — Your own programs, built into `bin/work/`. Created by `make config` and ignored by git, so it can be a git repository of your own (see [app/tutorial/README.md](app/tutorial/README.md)).
- `config/` — Configuration script and the data release definition (`config/data_release/`: README, checksums, download script).
- `python/` — Optional `pybind11` Python extension (`pysam.cpp`, `Makefile` -> `python/sam.so`), built with `make python`.
- `test/` — Regression tests run by `make test` (see [test/README.md](test/README.md)).
- `utils/` — Self-contained numerical utilities (CSRMatrix, Spectra eigensolver, compatibility forwarding to `u3lib/utils`).
- `data/` — Data directory (or a link to it): operator expansions, interaction matrix elements, precomputed single-shell RME and HWS caches (`rmes`, `hws`), and saved eigenpairs. Not tracked by git.

---

## License

MIT License. See [LICENSE](LICENSE) for details.
