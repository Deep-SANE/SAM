# SAM data release

Before computing matrix elements, SAM represents each operator as a sum of
U(3)xU(4) tensors. This release (`data-v2`) provides precomputed `maxShell = 14`
expansions of the one- and two-body operators below — including six bare chiral
NN interactions — so you can run calculations right away without generating or
expanding interaction matrix-element files. The files are published as assets of
the GitHub release named in `manifest.tsv`, and `make data` downloads them.

## Getting the data

```
make config          # choose the data directory (default SAM/data)
make data            # download every released expansion
make data OPS="Kinetic N3LO_EMN500_bare"   # or only some operators
make data-list       # show what the release contains
```

Each file lands at `<data dir>/<Body>/<Operator>/Expansion/<Operator>_hw20`,
which is where SAM looks for it. A copy of this README and of `manifest.tsv`
goes into `<data dir>/data_release/`, so the list sits next to the data. Files
that are already present and correct are skipped. To upgrade an existing
`data-v1` directory to `data-v2`, run `make data FORCE=1`. To put the data
somewhere else for one run, use `make data SAM_DATA_DIR=/path`.

## Checking the files

The expansions are binary files. Any change, even one byte, makes them garbage,
and SAM can't detect it while reading. For that reason:

- `make data` checks every download against the SHA-256 checksum in
  `manifest.tsv` and makes the file read-only.
- `make data-verify` re-checks all downloaded files at any time. If it reports
  a modified file, restore it with `make data FORCE=1`.
- A file you extended yourself to a larger maxShell is reported as extended,
  not modified, and `make data` never replaces it, even with `FORCE=1`.

## What is available

<!-- table:begin -->
| Body | Operator | Description | maxShell | Tensors | Size |
|---|---|---|---:|---:|---:|
| One | `CoMNumberOp` | one-body part of the CoM HO number operator | 14 | 14 | 1 kB |
| One | `E2` | electric quadrupole | 14 | 54 | 4 kB |
| One | `FermiMinus` | Fermi (isospin lowering) | 14 | 15 | 1 kB |
| One | `FermiPlus` | Fermi (isospin raising) | 14 | 15 | 1 kB |
| One | `GamowTellerMinus` | Gamow-Teller (isospin lowering) | 14 | 15 | 1 kB |
| One | `GamowTellerPlus` | Gamow-Teller (isospin raising) | 14 | 15 | 1 kB |
| One | `Kinetic` | one-body part of the relative kinetic energy | 14 | 28 | 2 kB |
| One | `L.L` | one-body part of L.L | 14 | 27 | 2 kB |
| One | `L.S` | one-body part of L.S | 14 | 14 | 1 kB |
| One | `M1` | magnetic dipole | 14 | 43 | 3 kB |
| One | `NumberOp` | HO number operator (total quanta) | 14 | 14 | 1 kB |
| One | `Radius` | point-nucleon radius squared | 14 | 28 | 2 kB |
| One | `Radius_n` | point-neutron radius squared | 14 | 56 | 4 kB |
| One | `Radius_p` | point-proton radius squared | 14 | 56 | 4 kB |
| One | `Rrel` | one-body part of the intrinsic radius squared | 14 | 28 | 2 kB |
| Two | `CoMNumberOp` | two-body part of the CoM HO number operator | 14 | 126 | 13 kB |
| Two | `Kinetic` | two-body part of the relative kinetic energy | 14 | 331 | 35 kB |
| Two | `L.L` | two-body part of L.L | 14 | 194 | 15 kB |
| Two | `L.S` | two-body part of L.S | 14 | 189 | 15 kB |
| Two | `N2LO_EMN500_bare` | N2LO Entem-Machleidt-Nosyk 500 MeV, bare | 14 | 518,973 | 71.7 MB |
| Two | `N2LO_opt_bare` | NNLOopt chiral NN, bare | 14 | 530,814 | 73.1 MB |
| Two | `N2LO_sat_bare` | NNLOsat chiral NN part, bare | 14 | 530,798 | 73.1 MB |
| Two | `N3LO_EM500_bare` | N3LO Entem-Machleidt 500 MeV, bare | 14 | 530,867 | 73.1 MB |
| Two | `N3LO_EMN500_bare` | N3LO Entem-Machleidt-Nosyk 500 MeV, bare | 14 | 530,824 | 73.0 MB |
| Two | `N4LO_EMN500_bare` | N4LO Entem-Machleidt-Nosyk 500 MeV, bare | 14 | 530,831 | 73.0 MB |
| Two | `Rrel` | two-body part of the intrinsic radius squared | 14 | 331 | 35 kB |
<!-- table:end -->

**maxShell** is the highest harmonic-oscillator shell the expansion covers (it
was made with Nmax = maxShell and no valence shell). A one-body file serves a
calculation whose maxShell (valence shell v + Nmax) is not larger. A two-body
file holds the pairs of up to maxShell quanta, and a calculation needs pairs of
up to 2v + Nmax quanta: the maxShell-14 interactions serve 4He up to Nmax = 14,
p-shell nuclei up to Nmax = 12, and sd-shell nuclei up to Nmax = 10. Symmetric
two-body expansions store only the lower-triangle-active tensors (omitting
upper-triangle-only partners that never contribute to the symmetric Hamiltonian
matrix). Only bare NN interactions are included in the release; with the
J-scheme expander, SRG-evolved or custom interactions can be expanded locally in
about a minute up to maxShell = 14. Otherwise,
or when a file is missing, SAM stops with a message: expanding is never started
automatically from a matrix calculation. To expand or extend an operator
yourself, copy `app/tutorial/OneBodyOperatorJT.cpp` or
`app/tutorial/TwoBodyOperatorJT.cpp` into `app/work/`, set the operator name, hw
and maxShell in the copy, rebuild with `make -j 8 apps`, and run
`bin/work/OneBodyOperatorJT` or `bin/work/TwoBodyOperatorJT` with `mpirun`. A
released file is read-only, so unlock it first with `chmod u+w`.

**hw.** Operators computed on the fly (all one-body operators, and the two-body
`L.L`, `L.S`, `Kinetic`, `CoMNumberOp` and `Rrel`) are stored once at hw = 20
MeV and used for any hw; SAM rescales `Kinetic` and `Rrel`. The NN interactions
depend on hw, and these files serve hw = 20 MeV only.

## File format

Each file holds `maxShell` (int8), the number of tensors (64-bit unsigned,
little-endian), then the tensors. The files were written on a little-endian
64-bit machine and read correctly on x86-64 and ARM64.

## Not included

Log files, expansions to smaller Nmax, other hw values, SRG-evolved or custom
interactions (expand locally with `TwoBodyOperatorJT`), the `rmes` and `hws`
caches (SAM generates them on demand; `decomp_phys` is only used by the
single-/multi-shell decomposition tutorials), and the interaction input files.

## For maintainers

```
python3 config/data_release/make_release.py --data-dir data --out ../SAM-data-v2 --release data-v2
gh release create data-v2 --repo Deep-SANE/SAM --title "SAM data v2" \
   --notes "Operator expansions (maxShell=14, bare NN); see config/data_release/README.md" ../SAM-data-v2/*.gz
```

The release definition lives in the repository at `config/data_release/`
(`README.md`, `manifest.tsv`, `fetch.sh`, `make_release.py`). `make_release.py`
writes one gzip file per expansion, regenerates `manifest.tsv` and the table
above. For a new release, bump the tag (`data-v2`, ...). Users get
the new files with `make data` once the updated manifest is committed.
