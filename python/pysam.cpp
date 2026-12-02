// ============================================================================
//  pysam.cpp  --  Python bindings for SAM (pybind11).  Module name: sam.
//
//  Design goal: mirror the C++ API 1:1 so users who know SAM use the same
//  names in Python. Also provides packed zero-copy NumPy table export
//  (ManyNucleonBasis.export_tables) for Python/NumPy workflows.
//
//  ==========================================================================
//  COMPLETE LIST OF EXPOSED NAMES  (Python side; C++ counterpart in sam::/U3xU4::)
//  ==========================================================================
//
//  Module-level functions
//    initialize()                 set up MPI + u3lib + u4lib + SAM (call once)
//    finalize()                   tear down SAM + u4lib + u3lib (call at end)
//    initialize_thread()          per-thread setup (advanced / multithreaded)
//    finalize_thread()            per-thread teardown
//    clear()                      clear all thread-local and shared caches
//    is_initialized()             True only between initialize() and finalize()
//    data_dir()                   path to the SAM operator data directory
//    mpi_rank()                   current MPI rank (0 in single-process runs)
//    mpi_size()                   total number of MPI ranks
//    target_isospin_subspaces(Nmax, TT)
//                                 list of hw_subspace filtering each hw to TT
//    matrix_CSR(basis, interaction=..., hw=20, lawson=0.0)
//                                 full (lower-triangle) CSR matrix as NumPy arrays
//
//  U3xU4 submodule (also aliased at top level of sam)
//    hw_subspace(hw, SSs=[], TTs=[])
//      hw, SSs(), TTs(), str, repr
//
//    GammaElement                 single-shell U(3)xU(4) basis label
//      shell(), alphamax(), quanta(), particles(), vacuum(),
//      u3() -> (n13,n23,n33), u4() -> (n14,n24,n34,n44),
//      n13(), n23(), n33(), n14(), n24(), n34(), n44(), ==, !=, str, repr
//
//    OmegaElement                 coupled multi-shell U(3)xU(4) label
//      rhomax(), etamax(), vacuum(),
//      u3() -> (n13,n23,n33), u4() -> (n14,n24,n34,n44),
//      n13(), n23(), n33(), n14(), n24(), n34(), n44(), ==, !=, str, repr
//
//    Irrep                        single basis irrep (ManyNucleonBasis::Irrep)
//      gamma, omega, alphamax(), pad(n_shells), repr
//
//    IrrepUnifier                 shell unifier / padding utility
//      IrrepUnifier.pad(irr, n_shells) -> padded Irrep
//
//    ManyNucleonBasis             U(3)xU(4) many-nucleon basis
//      ManyNucleonBasis(N, Z, Nmax, JJ)
//      ManyNucleonBasis(N, Z, Nmax, JJ, hw_subspaces)
//      ManyNucleonBasis(N, Z, Nmax, JJ, TT)
//      construct()                build distributions, gammas, omegas, labels
//      dim()                      total number of many-body basis states
//      A(), Z(), N(), Nmax(), JJ(), MMT()
//      valenceShell(), maxShell(), quanta0hw(), isTruncated()
//      n_irreps()                 number of U(3)xU(4) irreps in the basis
//      irrep(irrep_id, pad=False) get single Irrep (optionally padded to D)
//      irrep_offset(irrep_id)     starting state index of irrep_id
//      decomposition()            nested list of [kmax, LL, zmax, SS, TT, off]
//      export_tables()            (header, irreps_buf, labels_buf, states_buf)
//                                 packed NumPy byte buffers for basis tables
//
//    OnDemandHamiltonian          On-demand symmetry-adapted Hamiltonian
//      OnDemandHamiltonian(basis, interaction="Hamiltonian with N2LO_opt_bare",
//                          hw=20, lawson=0.0, clear_after_query=False)
//      dim(), n_irreps(), n_terminal_blocks()
//      n_connected_irrep_pairs(), n_connected_term_blocks()
//      interaction(), hw(), lawson()
//      clear_after_query(), set_clear_after_query(flag)
//      clear_caches(flush_rme=False)
//      diagonal()                 1-D float64 NumPy array of H_ii
//      within_blocks(blocks, lower=False)
//                                 (rows, cols, vals) 1-D NumPy arrays
//      rows(states)               (row_ptr, col_idx, values) CSR NumPy arrays
//      elements(rows, cols)       1-D float64 NumPy array of H[rows[m], cols[m]]
//      irrep_offsets()            1-D uint64 NumPy array (length n_irreps + 1)
//      irrep_terminal_blocks()    1-D uint32 NumPy array (length n_irreps)
//      connected_irrep_pairs()    (bra_ids, ket_ids, block_ids) uint32 arrays
//      bilinear_irrep_pairs(pair_indices, bra_vec, ket_vec)
//                                 1-D float64 NumPy array of block contractions
// ============================================================================

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <sam.h>
#include <OperatorJT.h>
#include <U3xU4ManyNucleonBasis.h>
#include <U3xU4OnDemandHamiltonian.h>

namespace py = pybind11;

namespace
{

inline void require_init()
{
  if (!sam::is_initialized())
  {
    throw std::runtime_error(
        "sam is not initialized; call sam.initialize() first.");
  }
}

template <typename T>
std::string to_str(const T& x)
{
  std::ostringstream os;
  os << x;
  return os.str();
}

template <typename T>
py::array_t<T> vec_to_numpy(std::vector<T>&& v)
{
  auto* heap_vec = new std::vector<T>(std::move(v));
  py::capsule free_when_done(heap_vec,
                             [](void* p)
                             { delete static_cast<std::vector<T>*>(p); });
  return py::array_t<T>({static_cast<py::ssize_t>(heap_vec->size())},
                        {static_cast<py::ssize_t>(sizeof(T))},
                        heap_vec->data(), free_when_done);
}

int16_t to_i16(int x)
{
  if (x < std::numeric_limits<int16_t>::min() ||
      x > std::numeric_limits<int16_t>::max())
  {
    throw std::out_of_range("Basis label does not fit in int16: " +
                            std::to_string(x));
  }
  return static_cast<int16_t>(x);
}

// Verify that padding kept SAM's stored labels: every occupied gamma, and
// every omega between two occupied sides, in order.
void check_padding(const U3xU4::ManyNucleonBasis::Irrep& irr,
                   const U3xU4::ManyNucleonBasis::Irrep& padded)
{
  auto same_u3u4 = [](const auto& x, const auto& y)
  {
    return x.u3().n13() == y.u3().n13() && x.u3().n23() == y.u3().n23() &&
           x.u3().n33() == y.u3().n33() && x.u4().n14() == y.u4().n14() &&
           x.u4().n24() == y.u4().n24() && x.u4().n34() == y.u4().n34() &&
           x.u4().n44() == y.u4().n44();
  };

  size_t g = 0;
  for (const auto& pg : padded.gamma)
  {
    if (g < irr.gamma.size() && pg.shell() == irr.gamma[g].shell())
    {
      const auto& og = irr.gamma[g++];
      if (pg.alphamax() != og.alphamax() || !same_u3u4(pg, og))
      {
        throw std::runtime_error("Padding changed a gamma element");
      }
    }
  }
  if (g != irr.gamma.size())
  {
    throw std::runtime_error("Padding lost an occupied shell");
  }

  size_t o = 0;
  bool occupied_so_far = !padded.gamma[0].vacuum();
  for (size_t k = 1; k < padded.gamma.size(); ++k)
  {
    const auto& po = padded.omega[k - 1];
    if (occupied_so_far && !padded.gamma[k].vacuum())
    {
      const auto& oo = irr.omega.at(o++);
      if (po.rhomax() != oo.rhomax() || po.etamax() != oo.etamax() ||
          !same_u3u4(po, oo))
      {
        throw std::runtime_error("Padding changed an omega element");
      }
    }
    else if (po.rhomax() != 1 || po.etamax() != 1)
    {
      throw std::runtime_error(
          "A coupling with an empty shell has a multiplicity");
    }
    occupied_so_far = occupied_so_far || !padded.gamma[k].vacuum();
  }
  if (o != irr.omega.size())
  {
    throw std::runtime_error("Padding did not use every omega");
  }
}

std::vector<U3xU4::hw_subspace> make_target_isospin_subspaces(int Nmax, int TT)
{
  std::vector<U3xU4::hw_subspace> subs;
  if (TT < 0) return subs;
  for (int n = Nmax % 2; n <= Nmax; n += 2)
  {
    subs.emplace_back(static_cast<HO::qn_t>(n), u3::irreps{}, u4::irreps{},
                      std::vector<HO::qn_t>{},
                      std::vector<HO::qn_t>{static_cast<HO::qn_t>(TT)});
  }
  return subs;
}

struct StateRecord
{
  uint32_t irrep_id;
  uint32_t label_id;
  uint32_t a;
  uint16_t kappa;
  uint16_t zeta;
};
static_assert(sizeof(StateRecord) == 16, "StateRecord must be 16 bytes packed");

// Export the basis irrep, subgroup-label, and state tables into packed byte
// buffers suitable for viewing as structured NumPy arrays.
py::tuple export_basis_tables(const U3xU4::ManyNucleonBasis& basis)
{
  auto irreps = basis.irreps();
  const auto& labels = basis.decomposition();

  const size_t dim = basis.dim();
  const size_t n_irreps = irreps.size();
  const int D = basis.maxShell() + 1;

  if (labels.size() != n_irreps)
  {
    throw std::runtime_error("Basis irreps and labels are not aligned");
  }

  size_t n_labels = 0;
  for (const auto& l : labels) n_labels += l.size();

  // Byte size of one packed irrep record:
  //   5 * uint64 (offset, block_dim, alphamax, label_begin, label_count)
  // + 1 * int16  (n_active)
  // + D * 9 * int16 (gamma)
  // + (D - 1) * 9 * int16 (omega)
  const size_t irrep_i16_count =
      1 + 9 * static_cast<size_t>(D) + 9 * static_cast<size_t>(D - 1);
  const size_t irrep_record_bytes =
      5 * sizeof(uint64_t) + irrep_i16_count * sizeof(int16_t);

  py::array_t<uint8_t> irreps_buf(
      static_cast<py::ssize_t>(n_irreps * irrep_record_bytes));
  py::array_t<uint8_t> labels_buf(
      static_cast<py::ssize_t>(n_labels * 6 * sizeof(int32_t)));
  py::array_t<uint8_t> states_buf(
      static_cast<py::ssize_t>(dim * sizeof(StateRecord)));

  uint8_t* irrep_bytes = irreps_buf.mutable_data();
  int32_t* label_ptr = reinterpret_cast<int32_t*>(labels_buf.mutable_data());
  StateRecord* state_ptr =
      reinterpret_cast<StateRecord*>(states_buf.mutable_data());

  {
    py::gil_scoped_release release;

    std::vector<char> filled(dim, 0);
    size_t label_begin = 0;

    for (size_t id = 0; id < n_irreps; ++id)
    {
      const auto irr = irreps[id];
      const auto& irr_labels = labels[id];
      if (irr_labels.empty())
      {
        throw std::runtime_error("An irrep has no (L,S,T) labels");
      }

      const auto& last = irr_labels.back();
      const uint64_t offset = irreps.offset(id);
      const uint64_t block_dim =
          static_cast<uint64_t>(last[5] + last[0] * last[2]);
      const uint64_t amax = irr.alphamax();
      const uint64_t l_begin = static_cast<uint64_t>(label_begin);
      const uint64_t l_count = static_cast<uint64_t>(irr_labels.size());

      uint8_t* rec = irrep_bytes + id * irrep_record_bytes;
      const uint64_t header_u64[5] = {offset, block_dim, amax, l_begin, l_count};
      std::memcpy(rec, header_u64, sizeof(header_u64));

      int16_t* rec_i16 =
          reinterpret_cast<int16_t*>(rec + 5 * sizeof(uint64_t));
      *rec_i16++ = to_i16(static_cast<int>(irr.gamma.size()));

      const auto padded = U3xU4::IrrepUnifier::pad(irr, D);
      check_padding(irr, padded);

      for (const auto& g : padded.gamma)
      {
        *rec_i16++ = to_i16(g.shell());
        *rec_i16++ = to_i16(g.alphamax());
        *rec_i16++ = to_i16(g.u3().n13());
        *rec_i16++ = to_i16(g.u3().n23());
        *rec_i16++ = to_i16(g.u3().n33());
        *rec_i16++ = to_i16(g.u4().n14());
        *rec_i16++ = to_i16(g.u4().n24());
        *rec_i16++ = to_i16(g.u4().n34());
        *rec_i16++ = to_i16(g.u4().n44());
      }

      for (const auto& o : padded.omega)
      {
        *rec_i16++ = to_i16(o.rhomax());
        *rec_i16++ = to_i16(o.u3().n13());
        *rec_i16++ = to_i16(o.u3().n23());
        *rec_i16++ = to_i16(o.u3().n33());
        *rec_i16++ = to_i16(o.etamax());
        *rec_i16++ = to_i16(o.u4().n14());
        *rec_i16++ = to_i16(o.u4().n24());
        *rec_i16++ = to_i16(o.u4().n34());
        *rec_i16++ = to_i16(o.u4().n44());
      }

      for (size_t l = 0; l < irr_labels.size(); ++l)
      {
        const auto& [kmax, LL, zmax, SS, TT, loff] = irr_labels[l];
        int32_t* l_dst = label_ptr + 6 * (label_begin + l);
        l_dst[0] = static_cast<int32_t>(kmax);
        l_dst[1] = static_cast<int32_t>(LL);
        l_dst[2] = static_cast<int32_t>(zmax);
        l_dst[3] = static_cast<int32_t>(SS);
        l_dst[4] = static_cast<int32_t>(TT);
        l_dst[5] = static_cast<int32_t>(loff);

        for (uint64_t a = 0; a < amax; ++a)
        {
          for (int k = 0; k < kmax; ++k)
          {
            for (int z = 0; z < zmax; ++z)
            {
              const size_t i =
                  offset + a * block_dim + static_cast<size_t>(loff + k * zmax + z);
              if (i >= dim || filled[i])
              {
                throw std::runtime_error(
                    "State index convention does not cover the basis one-to-one");
              }
              filled[i] = 1;
              state_ptr[i] = {static_cast<uint32_t>(id),
                              static_cast<uint32_t>(label_begin + l),
                              static_cast<uint32_t>(a),
                              static_cast<uint16_t>(k),
                              static_cast<uint16_t>(z)};
            }
          }
        }
      }

      label_begin += irr_labels.size();
    }

    for (size_t i = 0; i < dim; ++i)
    {
      if (!filled[i])
      {
        throw std::runtime_error("Basis state " + std::to_string(i) +
                                 " has no labels");
      }
    }
  }

  py::dict header;
  header["Z"] = basis.Z();
  header["N"] = basis.N();
  header["Nmax"] = basis.Nmax();
  header["JJ"] = basis.JJ();
  header["MMT"] = basis.MMT();
  header["D"] = D;
  header["dim"] = dim;
  header["n_irreps"] = n_irreps;
  header["n_labels"] = n_labels;
  header["N0"] = basis.quanta0hw();

  return py::make_tuple(header, irreps_buf, labels_buf, states_buf);
}

} // namespace

PYBIND11_MODULE(sam, m)
{
  m.doc() =
      "SAM: Symmetry-Adapted Many-nucleon basis and Hamiltonian library "
      "(U(3) x U(4) coupling scheme). Call sam.initialize() before using.";

  // ==========================================================================
  //  1. Lifecycle and environment
  // ==========================================================================
  m.def(
      "initialize", []() { sam::initialize(); },
      "Initialize MPI (if not yet initialized), u3lib, u4lib, and SAM.");
  m.def(
      "finalize", []() { sam::finalize(); },
      "Finalize SAM, u4lib, and u3lib, releasing all cached tables.");
  m.def(
      "initialize_thread", []() { sam::initialize_thread(); },
      "Per-thread initialization for worker threads.");
  m.def(
      "finalize_thread", []() { sam::finalize_thread(); },
      "Per-thread teardown for worker threads.");
  m.def(
      "clear", []() { sam::clear(); },
      "Clear all coupling, recoupling, and RME caches while keeping SAM "
      "initialized.");
  m.def(
      "is_initialized", []() { return sam::is_initialized(); },
      "Return True if sam.initialize() has been called and not yet finalized.");
  m.def(
      "data_dir", []() { return sam::data_dir(); },
      "Return the SAM operator data directory (honoring SAM_DATA_DIR).");
  m.def(
      "mpi_rank",
      []()
      {
        require_init();
        int rank = 0;
#ifdef USE_MPI
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif
        return rank;
      },
      "Return the MPI rank of this process.");
  m.def(
      "mpi_size",
      []()
      {
        require_init();
        int size = 1;
#ifdef USE_MPI
        MPI_Comm_size(MPI_COMM_WORLD, &size);
#endif
        return size;
      },
      "Return the number of MPI ranks.");
  m.def("target_isospin_subspaces", &make_target_isospin_subspaces,
        py::arg("Nmax"), py::arg("TT"),
        "Build hw_subspace list filtering each hw in 0..Nmax to doubled "
        "isospin TT.");
  m.def(
      "matrix_CSR",
      [](const U3xU4::ManyNucleonBasis& basis, const std::string& interaction,
         int hw, double lawson)
      {
        require_init();
        std::vector<int64_t> row_ptr;
        std::vector<uint32_t> col_idx;
        std::vector<double> values;
        bool symmetric = false;
        {
          py::gil_scoped_release release;
          HO::Table_nljmjmt ho_labels(basis.maxShell());
          U3xU4::Table_gelfand gelfand_labels(basis.maxShell());
          JT::Operator op(interaction, basis.N(), basis.Z(), hw, basis.Nmax(),
                          ho_labels, gelfand_labels);
          if (lawson != 0.0) op.set_Lawson(lawson);
          auto mat = op.matrix_CSR(basis);
          mat.finalize();
          const auto& rp = mat.get_row_ptr();
          row_ptr.assign(rp.begin(), rp.end());
          col_idx = std::move(mat.col_idx);
          values = std::move(mat.values);
          symmetric = mat.is_symmetric();
        }
        return py::make_tuple(vec_to_numpy(std::move(row_ptr)),
                              vec_to_numpy(std::move(col_idx)),
                              vec_to_numpy(std::move(values)), symmetric);
      },
      py::arg("basis"),
      py::arg("interaction") = "Hamiltonian with N2LO_opt_bare",
      py::arg("hw") = 20, py::arg("lawson") = 0.0,
      "Build the full (lower-triangle) CSR matrix via JT::Operator::matrix_CSR "
      "and return (row_ptr, col_idx, values, symmetric).");

  // ==========================================================================
  //  2. U3xU4 submodule
  // ==========================================================================
  py::module_ m_u3u4 =
      m.def_submodule("U3xU4", "U(3) x U(4) many-nucleon basis and labels");

  // ---- U3xU4::hw_subspace --------------------------------------------------
  auto cls_hw_subspace =
      py::class_<U3xU4::hw_subspace>(m_u3u4, "hw_subspace",
                                     "Single hw excitation subspace filter.")
          .def(py::init<>())
          .def(py::init(
                   [](int hw, const std::vector<int>& SSs,
                      const std::vector<int>& TTs)
                   {
                     std::vector<HO::qn_t> s(SSs.begin(), SSs.end());
                     std::vector<HO::qn_t> t(TTs.begin(), TTs.end());
                     return U3xU4::hw_subspace(static_cast<HO::qn_t>(hw),
                                               u3::irreps{}, u4::irreps{}, s,
                                               t);
                   }),
               py::arg("hw"), py::arg("SSs") = std::vector<int>{},
               py::arg("TTs") = std::vector<int>{})
          .def_property_readonly(
              "hw", [](const U3xU4::hw_subspace& s) { return static_cast<int>(s.hw); })
          .def(
              "SSs",
              [](const U3xU4::hw_subspace& s)
              {
                return std::vector<int>(s.SSs.begin(), s.SSs.end());
              })
          .def(
              "TTs",
              [](const U3xU4::hw_subspace& s)
              {
                return std::vector<int>(s.TTs.begin(), s.TTs.end());
              })
          .def("__str__", &to_str<U3xU4::hw_subspace>)
          .def("__repr__",
               [](const U3xU4::hw_subspace& s)
               {
                 return "<sam.U3xU4.hw_subspace hw=" +
                        std::to_string(static_cast<int>(s.hw)) + ">";
               });

  // ---- U3xU4::GammaElement -------------------------------------------------
  auto cls_gamma =
      py::class_<U3xU4::GammaElement>(
          m_u3u4, "GammaElement",
          "Single-shell U(3) x U(4) label with U(N)->U(3) multiplicity "
          "alphamax.")
          .def("shell", &U3xU4::GammaElement::shell)
          .def("alphamax", &U3xU4::GammaElement::alphamax)
          .def("quanta", &U3xU4::GammaElement::quanta)
          .def("particles", &U3xU4::GammaElement::particles)
          .def("vacuum", &U3xU4::GammaElement::vacuum)
          .def("n13", [](const U3xU4::GammaElement& g) { return g.u3().n13(); })
          .def("n23", [](const U3xU4::GammaElement& g) { return g.u3().n23(); })
          .def("n33", [](const U3xU4::GammaElement& g) { return g.u3().n33(); })
          .def("n14", [](const U3xU4::GammaElement& g) { return g.u4().n14(); })
          .def("n24", [](const U3xU4::GammaElement& g) { return g.u4().n24(); })
          .def("n34", [](const U3xU4::GammaElement& g) { return g.u4().n34(); })
          .def("n44", [](const U3xU4::GammaElement& g) { return g.u4().n44(); })
          .def(
              "u3",
              [](const U3xU4::GammaElement& g)
              {
                return py::make_tuple(g.u3().n13(), g.u3().n23(), g.u3().n33());
              })
          .def(
              "u4",
              [](const U3xU4::GammaElement& g)
              {
                return py::make_tuple(g.u4().n14(), g.u4().n24(), g.u4().n34(),
                                      g.u4().n44());
              })
          .def("__eq__",
               [](const U3xU4::GammaElement& a, const U3xU4::GammaElement& b)
               { return a == b; })
          .def("__ne__",
               [](const U3xU4::GammaElement& a, const U3xU4::GammaElement& b)
               { return !(a == b); })
          .def("__str__", &to_str<U3xU4::GammaElement>)
          .def("__repr__",
               [](const U3xU4::GammaElement& g)
               {
                 return "<sam.U3xU4.GammaElement shell=" +
                        std::to_string(g.shell()) + " " + to_str(g) + ">";
               });

  // ---- U3xU4::OmegaElement -------------------------------------------------
  auto cls_omega =
      py::class_<U3xU4::OmegaElement>(
          m_u3u4, "OmegaElement",
          "Intershell coupled U(3) x U(4) label with multiplicities rhomax and "
          "etamax.")
          .def("rhomax", &U3xU4::OmegaElement::rhomax)
          .def("etamax", &U3xU4::OmegaElement::etamax)
          .def("vacuum", &U3xU4::OmegaElement::vacuum)
          .def("n13", [](const U3xU4::OmegaElement& o) { return o.u3().n13(); })
          .def("n23", [](const U3xU4::OmegaElement& o) { return o.u3().n23(); })
          .def("n33", [](const U3xU4::OmegaElement& o) { return o.u3().n33(); })
          .def("n14", [](const U3xU4::OmegaElement& o) { return o.u4().n14(); })
          .def("n24", [](const U3xU4::OmegaElement& o) { return o.u4().n24(); })
          .def("n34", [](const U3xU4::OmegaElement& o) { return o.u4().n34(); })
          .def("n44", [](const U3xU4::OmegaElement& o) { return o.u4().n44(); })
          .def(
              "u3",
              [](const U3xU4::OmegaElement& o)
              {
                return py::make_tuple(o.u3().n13(), o.u3().n23(), o.u3().n33());
              })
          .def(
              "u4",
              [](const U3xU4::OmegaElement& o)
              {
                return py::make_tuple(o.u4().n14(), o.u4().n24(), o.u4().n34(),
                                      o.u4().n44());
              })
          .def("__eq__",
               [](const U3xU4::OmegaElement& a, const U3xU4::OmegaElement& b)
               { return a == b; })
          .def("__ne__",
               [](const U3xU4::OmegaElement& a, const U3xU4::OmegaElement& b)
               { return !(a == b); })
          .def("__str__", &to_str<U3xU4::OmegaElement>)
          .def("__repr__",
               [](const U3xU4::OmegaElement& o)
               { return "<sam.U3xU4.OmegaElement " + to_str(o) + ">"; });

  // ---- U3xU4::ManyNucleonBasis::Irrep --------------------------------------
  auto cls_irrep =
      py::class_<U3xU4::ManyNucleonBasis::Irrep>(
          m_u3u4, "Irrep",
          "Single basis irrep holding occupied (or padded) gamma and omega "
          "chains.")
          .def_readonly("gamma", &U3xU4::ManyNucleonBasis::Irrep::gamma)
          .def_readonly("omega", &U3xU4::ManyNucleonBasis::Irrep::omega)
          .def("alphamax", &U3xU4::ManyNucleonBasis::Irrep::alphamax)
          .def(
              "pad",
              [](const U3xU4::ManyNucleonBasis::Irrep& self, int n_shells)
              { return U3xU4::IrrepUnifier::pad(self, n_shells); },
              py::arg("n_shells"),
              "Pad this irrep to shells 0..n_shells-1 using vacuum gammas.")
          .def("__repr__",
               [](const U3xU4::ManyNucleonBasis::Irrep& self)
               {
                 return "<sam.U3xU4.Irrep n_gamma=" +
                        std::to_string(self.gamma.size()) + " alphamax=" +
                        std::to_string(self.alphamax()) + ">";
               });

  // ---- U3xU4::IrrepUnifier -------------------------------------------------
  auto cls_unifier =
      py::class_<U3xU4::IrrepUnifier>(
          m_u3u4, "IrrepUnifier",
          "Utility for shell unification and padding of basis irreps.")
          .def(py::init<>())
          .def_static("pad", &U3xU4::IrrepUnifier::pad, py::arg("irr"),
                      py::arg("n_shells"),
                      "Pad an irrep to all shells 0..n_shells-1.");

  // ---- U3xU4::ManyNucleonBasis ---------------------------------------------
  auto cls_basis =
      py::class_<U3xU4::ManyNucleonBasis>(
          m_u3u4, "ManyNucleonBasis",
          "U(3) x U(4) many-nucleon basis for (N, Z, Nmax, JJ).")
          .def(py::init<int, int, int, int>(), py::arg("N"), py::arg("Z"),
               py::arg("Nmax"), py::arg("JJ"))
          .def(py::init<int, int, int, int,
                        const std::vector<U3xU4::hw_subspace>&>(),
               py::arg("N"), py::arg("Z"), py::arg("Nmax"), py::arg("JJ"),
               py::arg("hw_subspaces"))
          .def(py::init(
                   [](int N, int Z, int Nmax, int JJ, int TT)
                   {
                     if (TT >= 0)
                     {
                       return U3xU4::ManyNucleonBasis(
                           N, Z, Nmax, JJ,
                           make_target_isospin_subspaces(Nmax, TT));
                     }
                     return U3xU4::ManyNucleonBasis(N, Z, Nmax, JJ);
                   }),
               py::arg("N"), py::arg("Z"), py::arg("Nmax"), py::arg("JJ"),
               py::arg("TT"))
          .def(
              "construct",
              [](U3xU4::ManyNucleonBasis& self)
              {
                require_init();
                py::gil_scoped_release release;
                self.construct();
              },
              "Construct the many-nucleon basis (releases the GIL; uses "
              "OpenMP).")
          .def("dim", &U3xU4::ManyNucleonBasis::dim)
          .def("A", &U3xU4::ManyNucleonBasis::A)
          .def("Z", &U3xU4::ManyNucleonBasis::Z)
          .def("N", &U3xU4::ManyNucleonBasis::N)
          .def("Nmax", &U3xU4::ManyNucleonBasis::Nmax)
          .def("JJ", &U3xU4::ManyNucleonBasis::JJ)
          .def("MMT", &U3xU4::ManyNucleonBasis::MMT)
          .def("valenceShell", &U3xU4::ManyNucleonBasis::valenceShell)
          .def("maxShell", &U3xU4::ManyNucleonBasis::maxShell)
          .def("quanta0hw", &U3xU4::ManyNucleonBasis::quanta0hw)
          .def("isTruncated", &U3xU4::ManyNucleonBasis::isTruncated)
          .def(
              "n_irreps",
              [](const U3xU4::ManyNucleonBasis& self)
              { return self.irreps().size(); },
              "Return the number of U(3) x U(4) irreps in the constructed "
              "basis.")
          .def(
              "irrep",
              [](const U3xU4::ManyNucleonBasis& self, size_t irrep_id, bool pad)
              {
                auto db = self.irreps();
                if (irrep_id >= db.size())
                {
                  throw py::index_error("irrep_id out of range");
                }
                auto irr = db[irrep_id];
                if (pad)
                {
                  return U3xU4::IrrepUnifier::pad(irr, self.maxShell() + 1);
                }
                return irr;
              },
              py::arg("irrep_id"), py::arg("pad") = false,
              "Return basis irrep by ID (optionally padded to all D shells).")
          .def(
              "irrep_offset",
              [](const U3xU4::ManyNucleonBasis& self, size_t irrep_id)
              {
                auto db = self.irreps();
                if (irrep_id >= db.size())
                {
                  throw py::index_error("irrep_id out of range");
                }
                return db.offset(irrep_id);
              },
              py::arg("irrep_id"),
              "Return the starting basis state index of irrep_id.")
          .def(
              "decomposition",
              [](const U3xU4::ManyNucleonBasis& self)
              { return self.decomposition(); },
              "Return the (kmax, LL, zmax, SS, TT, offset) decomposition per "
              "irrep.")
          .def(
              "export_tables",
              [](const U3xU4::ManyNucleonBasis& self)
              {
                require_init();
                return export_basis_tables(self);
              },
              "Export (header_dict, irreps_buf, labels_buf, states_buf) packed "
              "NumPy byte buffers for the irrep, label, and state tables.")
          .def("__repr__",
               [](const U3xU4::ManyNucleonBasis& self)
               {
                 return "<sam.U3xU4.ManyNucleonBasis Z=" +
                        std::to_string(self.Z()) +
                        " N=" + std::to_string(self.N()) +
                        " Nmax=" + std::to_string(self.Nmax()) +
                        " JJ=" + std::to_string(self.JJ()) +
                        " dim=" + std::to_string(self.dim()) + ">";
               });

  // ---- U3xU4::OnDemandHamiltonian ------------------------------------------
  auto cls_hamiltonian =
      py::class_<U3xU4::OnDemandHamiltonian>(
          m_u3u4, "OnDemandHamiltonian",
          "On-demand symmetry-adapted Hamiltonian evaluator grouped by "
          "terminal-irrep blocks.")
          .def(
              py::init(
                  [](const U3xU4::ManyNucleonBasis& basis,
                     const std::string& interaction, int hw, double lawson,
                     bool clear_after_query)
                  {
                    require_init();
                    py::gil_scoped_release release;
                    return std::make_unique<U3xU4::OnDemandHamiltonian>(
                        basis, interaction, hw, lawson, clear_after_query);
                  }),
              py::arg("basis"),
              py::arg("interaction") = "Hamiltonian with N2LO_opt_bare",
              py::arg("hw") = 20, py::arg("lawson") = 0.0,
              py::arg("clear_after_query") = false, py::keep_alive<1, 2>())
          .def("dim", &U3xU4::OnDemandHamiltonian::dim)
          .def("n_irreps", &U3xU4::OnDemandHamiltonian::n_irreps)
          .def("n_terminal_blocks",
               &U3xU4::OnDemandHamiltonian::n_terminal_blocks)
          .def("n_connected_irrep_pairs",
               &U3xU4::OnDemandHamiltonian::n_connected_irrep_pairs)
          .def("n_connected_term_blocks",
               &U3xU4::OnDemandHamiltonian::n_connected_term_blocks)
          .def("interaction", &U3xU4::OnDemandHamiltonian::interaction)
          .def("hw", &U3xU4::OnDemandHamiltonian::hw)
          .def("lawson", &U3xU4::OnDemandHamiltonian::lawson)
          .def("clear_after_query",
               &U3xU4::OnDemandHamiltonian::clear_after_query)
          .def("set_clear_after_query",
               &U3xU4::OnDemandHamiltonian::set_clear_after_query,
               py::arg("flag"))
          .def(
              "clear_caches",
              [](U3xU4::OnDemandHamiltonian& self, bool flush_rme)
              {
                require_init();
                py::gil_scoped_release release;
                self.clear_caches(flush_rme);
              },
              py::arg("flush_rme") = false,
              "Clear u3lib, u4lib, and SAM caches (and optionally flush/clear "
              "RME_db).")
          .def(
              "diagonal",
              [](U3xU4::OnDemandHamiltonian& self)
              {
                require_init();
                std::vector<double> diag_copy;
                {
                  py::gil_scoped_release release;
                  const auto& d = self.diagonal();
                  diag_copy = d;
                }
                return vec_to_numpy(std::move(diag_copy));
              },
              "Return the diagonal matrix elements H_ii as a 1-D float64 "
              "NumPy array.")
          .def(
              "within_blocks",
              [](U3xU4::OnDemandHamiltonian& self,
                 py::array_t<int32_t,
                             py::array::c_style | py::array::forcecast>
                     blocks_arr,
                 bool lower)
              {
                require_init();
                std::vector<int32_t> blocks(
                    blocks_arr.data(),
                    blocks_arr.data() + blocks_arr.size());
                std::vector<int64_t> r;
                std::vector<int64_t> c;
                std::vector<double> v;
                {
                  py::gil_scoped_release release;
                  std::tie(r, c, v) = self.within_blocks(blocks, lower);
                }
                return py::make_tuple(vec_to_numpy(std::move(r)),
                                      vec_to_numpy(std::move(c)),
                                      vec_to_numpy(std::move(v)));
              },
              py::arg("blocks"), py::arg("lower") = false,
              "Return (rows, cols, vals) for all nonzeros inside the given "
              "terminal-irrep blocks.")
          .def(
              "rows",
              [](U3xU4::OnDemandHamiltonian& self,
                 py::array_t<int64_t,
                             py::array::c_style | py::array::forcecast>
                     states_arr)
              {
                require_init();
                std::vector<int64_t> states(
                    states_arr.data(),
                    states_arr.data() + states_arr.size());
                std::vector<int64_t> row_ptr;
                std::vector<int32_t> col_idx;
                std::vector<double> values;
                {
                  py::gil_scoped_release release;
                  std::tie(row_ptr, col_idx, values) = self.rows(states);
                }
                return py::make_tuple(vec_to_numpy(std::move(row_ptr)),
                                      vec_to_numpy(std::move(col_idx)),
                                      vec_to_numpy(std::move(values)));
              },
              py::arg("states"),
              "Return CSR arrays (row_ptr, col_idx, values) for the requested "
              "rows of H.")
          .def(
              "elements",
              [](U3xU4::OnDemandHamiltonian& self,
                 py::array_t<int64_t,
                             py::array::c_style | py::array::forcecast>
                     rows_arr,
                 py::array_t<int64_t,
                             py::array::c_style | py::array::forcecast>
                     cols_arr)
              {
                require_init();
                std::vector<int64_t> r(rows_arr.data(),
                                       rows_arr.data() + rows_arr.size());
                std::vector<int64_t> c(cols_arr.data(),
                                       cols_arr.data() + cols_arr.size());
                std::vector<double> vals;
                {
                  py::gil_scoped_release release;
                  vals = self.elements(r, c);
                }
                return vec_to_numpy(std::move(vals));
              },
              py::arg("rows"), py::arg("cols"),
              "Return 1-D float64 NumPy array of H[rows[m], cols[m]].")
          .def(
              "irrep_offsets",
              [](const U3xU4::OnDemandHamiltonian& self)
              {
                auto copy = self.irrep_offsets();
                return vec_to_numpy(std::move(copy));
              },
              "Return 1-D uint64 NumPy array of basis-irrep state offsets "
              "(length n_irreps + 1).")
          .def(
              "irrep_terminal_blocks",
              [](const U3xU4::OnDemandHamiltonian& self)
              {
                auto copy = self.irrep_terminal_blocks();
                return vec_to_numpy(std::move(copy));
              },
              "Return 1-D uint32 NumPy array mapping each basis irrep to its "
              "terminal-irrep block index.")
          .def(
              "connected_irrep_pairs",
              [](const U3xU4::OnDemandHamiltonian& self)
              {
                std::vector<uint32_t> bra_ids;
                std::vector<uint32_t> ket_ids;
                std::vector<uint32_t> block_ids;
                {
                  py::gil_scoped_release release;
                  std::tie(bra_ids, ket_ids, block_ids) =
                      self.connected_irrep_pairs();
                }
                return py::make_tuple(vec_to_numpy(std::move(bra_ids)),
                                      vec_to_numpy(std::move(ket_ids)),
                                      vec_to_numpy(std::move(block_ids)));
              },
              "Return (bra_ids, ket_ids, block_ids) 1-D uint32 NumPy arrays "
              "for all canonical lower-triangle symmetry-allowed irrep pairs.")
          .def(
              "bilinear_irrep_pairs",
              [](U3xU4::OnDemandHamiltonian& self,
                 py::array_t<int64_t,
                             py::array::c_style | py::array::forcecast>
                     pair_indices_arr,
                 py::array_t<double,
                             py::array::c_style | py::array::forcecast>
                     bra_arr,
                 py::array_t<double,
                             py::array::c_style | py::array::forcecast>
                     ket_arr)
              {
                require_init();
                if (static_cast<size_t>(bra_arr.size()) != self.dim() ||
                    static_cast<size_t>(ket_arr.size()) != self.dim())
                {
                  throw std::invalid_argument(
                      "bra_vec and ket_vec must have length dim()");
                }
                const size_t m = static_cast<size_t>(pair_indices_arr.size());
                const size_t n_pairs = self.n_connected_irrep_pairs();
                const int64_t* p_ptr = pair_indices_arr.data();
                std::vector<uint32_t> pair_indices(m);
                for (size_t k = 0; k < m; ++k)
                {
                  if (p_ptr[k] < 0 ||
                      static_cast<size_t>(p_ptr[k]) >= n_pairs)
                  {
                    throw std::out_of_range(
                        "pair index out of range in bilinear_irrep_pairs()");
                  }
                  pair_indices[k] = static_cast<uint32_t>(p_ptr[k]);
                }
                const double* bra_ptr = bra_arr.data();
                const double* ket_ptr = ket_arr.data();
                std::vector<double> vals;
                {
                  py::gil_scoped_release release;
                  vals = self.bilinear_irrep_pairs(pair_indices, bra_ptr,
                                                   ket_ptr);
                }
                return vec_to_numpy(std::move(vals));
              },
              py::arg("pair_indices"), py::arg("bra_vec"), py::arg("ket_vec"),
              "Return 1-D float64 NumPy array of bilinear contractions "
              "bra_vec[bra]^T H^(ci) ket_vec[ket] for the requested connected "
              "irrep-pair indices.")
          .def("__repr__",
               [](const U3xU4::OnDemandHamiltonian& self)
               {
                 return "<sam.U3xU4.OnDemandHamiltonian dim=" +
                        std::to_string(self.dim()) + " connected_pairs=" +
                        std::to_string(self.n_connected_irrep_pairs()) +
                        " term_blocks=" +
                        std::to_string(self.n_connected_term_blocks()) + ">";
               });

  // Top-level convenience aliases
  m.attr("hw_subspace") = cls_hw_subspace;
  m.attr("GammaElement") = cls_gamma;
  m.attr("OmegaElement") = cls_omega;
  m.attr("Irrep") = cls_irrep;
  m.attr("IrrepUnifier") = cls_unifier;
  m.attr("ManyNucleonBasis") = cls_basis;
  m.attr("OnDemandHamiltonian") = cls_hamiltonian;
}
