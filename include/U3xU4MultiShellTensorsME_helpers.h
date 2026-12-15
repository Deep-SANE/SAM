#pragma once

// Shared machinery for the MatrixElements_* builders (split across
// U3xU4MultiShellTensorsME_Square.cpp, ..._ME_Rectangular.cpp [CSR], and
// U3xU4MultiShellTensorsME_Eigen_Square.cpp, ..._ME_Eigen_Rectangular.cpp):
// memory diagnostics, the block-local coupling-coefficient caches, the
// terminal-irrep reordering, and the assembly-timing macros.

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <span>
#include <string>
#include <tuple>
#include <vector>

#include <boost/container_hash/hash.hpp>
#include <boost/unordered/unordered_flat_map.hpp>

#ifdef USE_MPI
#include <mpi.h>
#endif

#ifdef USE_OPENMP
#include <omp.h>
#endif

#include <U3xU4MultiShellTensors.h>

// Memory diagnostics
#define DIAGNOSE_MEMORY
#if defined(__APPLE__)
#include <mach/mach.h>
#endif
#include <sys/resource.h>

inline double rss_gb()
{
#if defined(__linux__)
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line))
    if (line.rfind("VmRSS:", 0) == 0)
      return std::stoul(line.substr(6)) / (1024.0 * 1024.0);
#elif defined(__APPLE__)
  mach_task_basic_info info;
  mach_msg_type_number_t size = MACH_TASK_BASIC_INFO_COUNT;
  if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                (task_info_t)&info, &size) == KERN_SUCCESS)
    return info.resident_size / (1024.0 * 1024.0 * 1024.0);
#endif
  return 0.0;
}

// Peak (high-water) RSS since process start. The instantaneous rss_gb() can
// both miss transient peaks inside a phase and over-report freed-but-cached
// allocator pages; this is the number that decides OOM.
inline double rss_peak_gb()
{
  struct rusage ru;
  if (getrusage(RUSAGE_SELF, &ru) == 0)
#if defined(__APPLE__)
    return ru.ru_maxrss / (1024.0 * 1024.0 * 1024.0);  // bytes on macOS
#else
    return ru.ru_maxrss / (1024.0 * 1024.0);           // kilobytes on Linux
#endif
  return 0.0;
}

#ifdef USE_MPI
inline void print_rss(const std::string& label, int mpi_rank, int mpi_size)
{
  double rss = rss_gb();
  double peak = rss_peak_gb();
  double rss_min, rss_max, rss_sum, peak_max;
  MPI_Reduce(&rss, &rss_min, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
  MPI_Reduce(&rss, &rss_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  MPI_Reduce(&rss, &rss_sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
  MPI_Reduce(&peak, &peak_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  if (mpi_rank == 0)
    std::cerr << "[MEM] " << label
              << "  min=" << rss_min
              << "  avg=" << rss_sum / mpi_size
              << "  max=" << rss_max
              << "  peak=" << peak_max << " GB" << std::endl;
}
#else
inline void print_rss(const std::string& label, int = 0, int = 1)
{
  std::cerr << "[MEM] " << label << "  rss=" << rss_gb()
            << "  peak=" << rss_peak_gb() << " GB" << std::endl;
}
#endif

// Attribute part of the RSS to the (per-rank) RME_db cache -- pass its live GB
// and (files, records) from RME_db::cache_bytes()/cache_stats(). With lazy
// loading this should read ~0 right after RMEdb construction and grow to its
// peak by the end of the OMP assembly block; the max across ranks is what a
// node must hold x ranks-per-node.
#ifdef USE_MPI
inline void print_rme_mem(const std::string& label, double rme_gb,
                          std::size_t files, std::size_t recs,
                          int mpi_rank, int /*mpi_size*/)
{
  double rme_max = rme_gb, rme_sum = rme_gb;
  MPI_Reduce(&rme_gb, &rme_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  MPI_Reduce(&rme_gb, &rme_sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
  if (mpi_rank == 0)
    std::cerr << "[MEM] " << label << "  RME cache: max=" << rme_max
              << " GB  total=" << rme_sum << " GB across ranks  (rank0 "
              << files << " files / " << recs << " recs)" << std::endl;
}
#else
inline void print_rme_mem(const std::string& label, double rme_gb,
                          std::size_t files, std::size_t recs, int = 0, int = 1)
{
  std::cerr << "[MEM] " << label << "  RME cache: " << rme_gb << " GB  ("
            << files << " files / " << recs << " recs)" << std::endl;
}
#endif

#define EXPLOIT_SYMMETRIC

  // Uncomment to print a coarse split of the matrix-element assembly time
  // ([assembly] compute+merge vs teardown+finalize) in MatrixElements_CSR,
  // plus a per-phase breakdown (unify / rme / coeff-lookups / accum).
// #define TIME_ASSEMBLY

#ifdef TIME_ASSEMBLY
  namespace {
    struct AsmProf { double unify = 0, rme = 0, work = 0, flush = 0; };
    AsmProf g_asm_prof[256];
    // RAII accumulator: adds elapsed time to `acc` on scope exit, so it also
    // captures the early `continue`s in the coefficient/label loops.
    struct AsmScope {
      double& acc;
      std::chrono::high_resolution_clock::time_point t0;
      explicit AsmScope(double& a)
        : acc(a), t0(std::chrono::high_resolution_clock::now()) {}
      ~AsmScope() {
        acc += std::chrono::duration<double>(
            std::chrono::high_resolution_clock::now() - t0).count();
      }
    };
  }
  #ifdef USE_OPENMP
    #define ASM_TID (omp_get_thread_num())
  #else
    #define ASM_TID 0
  #endif
  #define ASM_TIC(v) auto v = std::chrono::high_resolution_clock::now()
  #define ASM_TOC(field, v) g_asm_prof[ASM_TID].field +=                    \
      std::chrono::duration<double>(                                        \
          std::chrono::high_resolution_clock::now() - (v)).count()
#else
  #define ASM_TIC(v)
  #define ASM_TOC(field, v)
#endif

namespace U3xU4
{
  // --- Block-local coupling-coefficient reuse (basis/tensor reordering) ------
  // The compute loop iterates connected pairs SORTED by terminal (bra_irr,
  // ket_irr). Within such a block the coupling coefficients cgcU3/cgcU4 depend
  // only on (terminal irreps, tensor_irr, subgroup labels) -- all fixed by the
  // block -- so they are computed once (paying the irrep/physicalvector setup,
  // DB visit, and matrix copy a single time) and reused by reference across
  // every instance and label pair in the block. `g_asm_block` marks the current
  // block (set per iteration in the sorted loop); when it changes, each thread
  // drops the previous block's table. Keyed by the byte-sized labels, as in
  // u3lib/u4lib. Non-sorted callers leave g_asm_block untouched -> the table
  // simply persists (still correct).
  inline thread_local uint32_t g_asm_block = 0xFFFFFFFFu;

  namespace detail
  {
    inline thread_local std::vector<void (*)()> g_asm_coeff_clearers;

    template <class Map>
    struct AsmBlockCacheSlot
    {
      Map map;
      uint32_t cur = 0xFFFFFFFFu;
    };

    template <class Map>
    inline AsmBlockCacheSlot<Map>& asm_coeff_slot()
    {
      thread_local AsmBlockCacheSlot<Map> slot;
      thread_local bool registered = []()
      {
        g_asm_coeff_clearers.push_back([]()
        {
          auto& s = asm_coeff_slot<Map>();
          Map().swap(s.map);
          s.cur = 0xFFFFFFFFu;
        });
        return true;
      }();
      (void)registered;
      return slot;
    }

    // Internal flag allowing MatrixElements_Eigen to delegate to
    // MatrixElements_CSR while always assembling the full local matrix even
    // when mpi_size > 1.
    inline thread_local bool g_force_full_local_csr = false;

    struct ForceFullLocalCSRGuard
    {
      bool prev;
      ForceFullLocalCSRGuard() : prev(g_force_full_local_csr)
      {
        g_force_full_local_csr = true;
      }
      ~ForceFullLocalCSRGuard() { g_force_full_local_csr = prev; }
    };
  } // namespace detail

  // Swap-free all per-thread cached_U3SO3 / cached_U4SU2SU2 maps (releasing
  // their bucket arrays) and reset g_asm_block.
  inline void clear_asm_coeff_caches()
  {
    for (auto fn : detail::g_asm_coeff_clearers) fn();
    g_asm_block = 0xFFFFFFFFu;
  }

  template <class DB>
  const auto& cached_U3SO3(DB& db, int a, int b, int c, int d, int e,
                           int f, int g, int h, int i)
  {
    using Key = std::array<uint8_t, 9>;
    using Val = decltype(db.get_U3SO3(a, b, c, d, e, f, g, h, i));
    using Map = boost::unordered_flat_map<Key, Val, boost::hash<Key>>;
    auto& slot = detail::asm_coeff_slot<Map>();
    if (g_asm_block != slot.cur) { slot.map.clear(); slot.cur = g_asm_block; }

    Key k{ (uint8_t)a, (uint8_t)b, (uint8_t)c, (uint8_t)d, (uint8_t)e,
           (uint8_t)f, (uint8_t)g, (uint8_t)h, (uint8_t)i };
    auto it = slot.map.find(k);
    if (it != slot.map.end()) return it->second;
    return slot.map.emplace(k, db.get_U3SO3(a, b, c, d, e, f, g, h, i))
        .first->second;
  }

  template <class DB>
  const auto& cached_U4SU2SU2(DB& db, int a, int b, int c, int d, int e,
                              int f, int g, int h, int i, int j,
                              int k, int l, int m, int n, int o)
  {
    using Key = std::array<uint8_t, 15>;
    using Val = decltype(db.get_U4SU2SU2(a, b, c, d, e, f, g, h, i, j,
                                         k, l, m, n, o));
    using Map = boost::unordered_flat_map<Key, Val, boost::hash<Key>>;
    auto& slot = detail::asm_coeff_slot<Map>();
    if (g_asm_block != slot.cur) { slot.map.clear(); slot.cur = g_asm_block; }

    Key key{ (uint8_t)a, (uint8_t)b, (uint8_t)c, (uint8_t)d, (uint8_t)e,
             (uint8_t)f, (uint8_t)g, (uint8_t)h, (uint8_t)i, (uint8_t)j,
             (uint8_t)k, (uint8_t)l, (uint8_t)m, (uint8_t)n, (uint8_t)o };
    auto it = slot.map.find(key);
    if (it != slot.map.end()) return it->second;
    return slot.map.emplace(key,
        db.get_U4SU2SU2(a, b, c, d, e, f, g, h, i, j, k, l, m, n, o))
        .first->second;
  }

  // Compact 12-byte connected (bra, ket, tensor-set) descriptor (halves the
  // 24-byte std::tuple<size_t, size_t, size_t> layout).
  struct ConnectedIrrepPair
  {
    uint32_t bra_id;
    uint32_t ket_id;
    uint32_t tset_id;
  };
  static_assert(sizeof(ConnectedIrrepPair) == 12);

  // Flat CSR-style storage for connected tensor ID sets (replaces
  // vector<vector<size_t>> with reserve(100), eliminating 26x over-allocation
  // and per-gamma-pair heap allocations).
  struct FlatTensorSets
  {
    std::vector<uint32_t> ids;
    std::vector<uint32_t> offsets{0};

    std::span<const uint32_t> operator[](size_t set_id) const
    {
      return {ids.data() + offsets[set_id],
              offsets[set_id + 1] - offsets[set_id]};
    }

    size_t size() const { return offsets.empty() ? 0 : offsets.size() - 1; }

    void clear_and_shrink()
    {
      std::vector<uint32_t>().swap(ids);
      std::vector<uint32_t>().swap(offsets);
    }
  };

  // Extract terminal (lam, mu, P1, P2, P3) of every irrep in a basis.
  template <class IrrepsDB>
  inline std::vector<std::array<int16_t, 5>>
  make_terminal_irreps(const IrrepsDB& db)
  {
    std::vector<std::array<int16_t, 5>> term(db.size());
    for (size_t id = 0; id < term.size(); ++id)
    {
      auto ir = db[id];
      const U3xU4::irrep& t =
          ir.omega.empty() ? ir.gamma[0].u3u4() : ir.omega.back().u3u4();
      term[id] = {static_cast<int16_t>(t.lam()), static_cast<int16_t>(t.mu()),
                  static_cast<int16_t>(t.P1()), static_cast<int16_t>(t.P2()),
                  static_cast<int16_t>(t.P3())};
    }
    return term;
  }

  // Sort the work list into contiguous terminal-irrep blocks and order the
  // tensors within each connected set by terminal irrep (basis + tensor
  // reordering, cf. lsu3shell). Returns block_id per connected pair. Reorders
  // connected_irreps and connected_tensors in place; only affects locality.
  // Optional precomputed term_bra / term_ket avoid redundant basis scans.
  template <class IrrepsDB, class TensorType>
  std::vector<uint32_t> reorder_into_blocks(
      std::vector<ConnectedIrrepPair>& connected_irreps,
      FlatTensorSets& connected_tensors,
      const IrrepsDB& bras_irreps,
      const IrrepsDB& kets_irreps,
      const std::vector<TensorType>& tensors,
      const std::vector<std::array<int16_t, 5>>* term_bra_ptr = nullptr,
      const std::vector<std::array<int16_t, 5>>* term_ket_ptr = nullptr)
  {
    std::vector<std::array<int16_t, 5>> owned_bra, owned_ket;
    if (!term_bra_ptr)
    {
      owned_bra = make_terminal_irreps(bras_irreps);
      term_bra_ptr = &owned_bra;
    }
    if (!term_ket_ptr)
    {
      if (&bras_irreps == &kets_irreps)
        term_ket_ptr = term_bra_ptr;
      else
      {
        owned_ket = make_terminal_irreps(kets_irreps);
        term_ket_ptr = &owned_ket;
      }
    }
    const auto& term_bra = *term_bra_ptr;
    const auto& term_ket = *term_ket_ptr;

    // tensor reordering (ShareGammas has no single terminal irrep -> skip)
    if constexpr (requires (const TensorType& t) { t.getLastIrrep(); })
    {
      const size_t n_sets = connected_tensors.size();
      for (size_t s = 0; s < n_sets; ++s)
      {
        auto beg = connected_tensors.ids.begin() + connected_tensors.offsets[s];
        auto end =
            connected_tensors.ids.begin() + connected_tensors.offsets[s + 1];
        std::sort(beg, end, [&](uint32_t a, uint32_t b)
        {
          const auto& ia = tensors[a].getLastIrrep();
          const auto& ib = tensors[b].getLastIrrep();
          return std::array<int, 5>{ia.lam(), ia.mu(), ia.P1(), ia.P2(), ia.P3()}
               < std::array<int, 5>{ib.lam(), ib.mu(), ib.P1(), ib.P2(), ib.P3()};
        });
      }
    }

    // sort connected pairs by (bra_irr, ket_irr, bra_id) so consecutive pairs
    // reuse both block-local coupling caches and the decoded bra irrep
    std::sort(connected_irreps.begin(), connected_irreps.end(),
      [&](const ConnectedIrrepPair& x, const ConnectedIrrepPair& y)
      {
        const auto& bx = term_bra[x.bra_id]; const auto& kx = term_ket[x.ket_id];
        const auto& by = term_bra[y.bra_id]; const auto& ky = term_ket[y.ket_id];
        if (bx != by) return bx < by;
        if (kx != ky) return kx < ky;
        return x.bra_id < y.bra_id;
      });

    std::vector<uint32_t> block_id_of_ci(connected_irreps.size());
    uint32_t blk = 0;
    for (size_t ci = 0; ci < connected_irreps.size(); ci++)
    {
      if (ci > 0)
      {
        const auto& a = connected_irreps[ci];
        const auto& p = connected_irreps[ci - 1];
        if (term_bra[a.bra_id] != term_bra[p.bra_id] ||
            term_ket[a.ket_id] != term_ket[p.ket_id])
          blk++;
      }
      block_id_of_ci[ci] = blk;
    }
    return block_id_of_ci;
  }

  // Helper function to map distribution to indices of gamma elements
  inline std::vector<int>
    map_by_positive_order(const std::span<const uint16_t>& v)
  {
    std::vector<int> res;
    // std::cout << "map_by_positive_order: " << v.size() << std::endl;
    res.reserve(v.size());

    int counter = 0;
    for (const auto& x : v)
    {
      if (x == 0) res.push_back(-1);
      else res.push_back(counter++);
    }
    return res;
  }

  // Precompute active-shell bitmask, first active shell, lexicographically
  // sorted Omega branch order, and per-branch tensor alphamax for each tensor.
  // Used in prep (spectator-shell mismatch filter) and compute (early Pass-3
  // rejection, zero-sort prefix-sharing branch order, and W pre-filtering).
  struct TensorShellInfo
  {
    std::vector<uint32_t> shell_mask;
    std::vector<uint8_t> first_shell;
    std::vector<uint32_t> branch_offset; // size = tensors.size() + 1
    std::vector<uint32_t> branch_perm;   // sorted orig_idx per tensor
    std::vector<uint32_t> branch_amax;   // alphamax indexed by offset + orig_idx

    void clear_and_shrink()
    {
      std::vector<uint32_t>().swap(shell_mask);
      std::vector<uint8_t>().swap(first_shell);
      std::vector<uint32_t>().swap(branch_offset);
      std::vector<uint32_t>().swap(branch_perm);
      std::vector<uint32_t>().swap(branch_amax);
    }
  };

  template <typename TensorType>
  inline TensorShellInfo precompute_tensor_shell_info(
      const std::vector<TensorType>& tensors)
  {
    TensorShellInfo info;
    const size_t n_tensors = tensors.size();
    info.shell_mask.resize(n_tensors, 0);
    info.first_shell.resize(n_tensors, 255);
    info.branch_offset.resize(n_tensors + 1, 0);

    size_t total_branches = 0;
    for (size_t i = 0; i < n_tensors; ++i)
    {
      info.branch_offset[i] = static_cast<uint32_t>(total_branches);
      if constexpr (std::is_same_v<TensorType, MultiShellTensor_ShareGammas_phys>)
        total_branches += tensors[i].Omegas_LLSSTTstrengths().size();
      else
        total_branches += 1;
    }
    info.branch_offset[n_tensors] = static_cast<uint32_t>(total_branches);
    info.branch_perm.resize(total_branches);
    info.branch_amax.resize(total_branches);

    for (size_t i = 0; i < n_tensors; ++i)
    {
      const auto& gammas = tensors[i].Gammas();
      uint32_t mask = 0;
      for (const auto& G : gammas)
      {
        assert(G.shell() >= 0 && G.shell() < 32);
        mask |= (1u << static_cast<unsigned>(G.shell()));
      }
      info.shell_mask[i] = mask;
      if (!gammas.empty())
        info.first_shell[i] = static_cast<uint8_t>(gammas[0].shell());

      const uint32_t base = info.branch_offset[i];
      if constexpr (std::is_same_v<TensorType, MultiShellTensor_ShareGammas_phys>)
      {
        const auto& branches = tensors[i].Omegas_LLSSTTstrengths();
        const size_t nb = branches.size();
        for (size_t b = 0; b < nb; ++b)
        {
          info.branch_perm[base + b] = static_cast<uint32_t>(b);
          info.branch_amax[base + b] = static_cast<uint32_t>(
              U3xU4::alphamax(gammas, branches[b].first));
        }
        if (nb > 1)
        {
          std::sort(info.branch_perm.begin() + base,
                    info.branch_perm.begin() + base + nb,
                    [&](uint32_t ba, uint32_t bb)
          {
            const auto& oa = branches[ba].first;
            const auto& ob = branches[bb].first;
            for (size_t m = 0; m < oa.size(); ++m)
            {
              if (oa[m].u3u4() != ob[m].u3u4())
                return oa[m].u3u4() < ob[m].u3u4();
              if (oa[m].rhomax() != ob[m].rhomax())
                return oa[m].rhomax() < ob[m].rhomax();
              if (oa[m].etamax() != ob[m].etamax())
                return oa[m].etamax() < ob[m].etamax();
            }
            return false;
          });
        }
      }
      else
      {
        info.branch_perm[base] = 0;
        info.branch_amax[base] = static_cast<uint32_t>(
            U3xU4::alphamax(gammas, tensors[i].Omegas()));
      }
    }
    return info;
  }

  // Bitmask of HO shells where bra_gamma and ket_gamma differ (occupancy or
  // single-shell irrep). Any tensor connecting this (bra_gamma, ket_gamma)
  // pair must act on every shell in this mask (spectators require equality).
  template <class GammaSpan>
  inline uint32_t compute_diff_shell_mask(
      const std::vector<int>& bra_dist_to_gamma, const GammaSpan& bra_gamma,
      const std::vector<int>& ket_dist_to_gamma, const GammaSpan& ket_gamma)
  {
    const size_t n_shells =
        std::max(bra_dist_to_gamma.size(), ket_dist_to_gamma.size());
    assert(n_shells <= 32);
    uint32_t mask = 0;
    for (size_t n = 0; n < n_shells; ++n)
    {
      const int bi = (n < bra_dist_to_gamma.size()) ? bra_dist_to_gamma[n] : -1;
      const int ki = (n < ket_dist_to_gamma.size()) ? ket_dist_to_gamma[n] : -1;
      if (bi < 0 && ki < 0) continue;
      if (bi < 0 || ki < 0 ||
          bra_gamma[bi].su3 != ket_gamma[ki].su3 ||
          bra_gamma[bi].u4 != ket_gamma[ki].u4 ||
          bra_gamma[bi].alphamax != ket_gamma[ki].alphamax)
        mask |= (1u << static_cast<unsigned>(n));
    }
    return mask;
  }

  // Maximum allowed first active shell for any tensor connecting unified
  // (ubra, uket): at the first intermediate coupling i where ubra.omega[i] and
  // uket.omega[i] differ in SU(3)xSU(4), active_prefix[i + 1] cannot be 0, so
  // tensor.Gammas()[0].shell() must be <= ubra.gamma[i + 1].shell().
  inline uint8_t compute_max_first_shell(
      const ManyNucleonBasis::Irrep& ubra,
      const ManyNucleonBasis::Irrep& uket)
  {
    const size_t n_omega = ubra.omega.size();
    for (size_t i = 0; i < n_omega; ++i)
    {
      const auto& b = ubra.omega[i].u3u4();
      const auto& k = uket.omega[i].u3u4();
      if (b.su3() != k.su3() ||
          b.P1() != k.P1() || b.P2() != k.P2() || b.P3() != k.P3())
        return static_cast<uint8_t>(ubra.gamma[i + 1].shell());
    }
    return 255;
  }

  // Consuming CSR builders: identical to MatrixElements_CSR(), except they
  // release `tensors` immediately after the OMP compute loop and BEFORE
  // CSRMatrix::finalize() so operator tensors do not overlap with finalize().
  utils::CSRMatrix MatrixElements_CSR_move(
      MultiShellTensors_ShareGammas_phys&& tensors,
      const U3xU4::ManyNucleonBasis& basis,
      const U3xU4::Table_gelfand& gelfand_labels);

  utils::CSRMatrix MatrixElements_CSR_move(
      MultiShellTensors_ShareGammas_phys&& tensors,
      const U3xU4::ManyNucleonBasis& bras,
      const U3xU4::ManyNucleonBasis& kets,
      const U3xU4::Table_gelfand& gelfand_labels);

  // Pair of state vectors for matrix-free streaming quadratic form
  // left^T * M * right.
  struct QuadraticFormPair
  {
    const double* left;   // length = bra_dim
    const double* right;  // length = ket_dim
  };

  // Matrix-free streaming quadratic-form evaluators: compute
  // left[p]^T * M * right[p] for all p directly during block assembly (reusing
  // WBlockCache, UnifiedShareGammas, and RME_db) without allocating a CSRMatrix
  // or row buffers, releasing `tensors` before returning. Under MPI, work is
  // block-distributed across ranks and reduced via MPI_Allreduce.
  std::vector<double> MatrixElements_QuadraticForm_move(
      MultiShellTensors_ShareGammas_phys&& tensors,
      const U3xU4::ManyNucleonBasis& basis,
      const U3xU4::Table_gelfand& gelfand_labels,
      std::span<const QuadraticFormPair> pairs);

  std::vector<double> MatrixElements_QuadraticForm_move(
      MultiShellTensors_ShareGammas_phys&& tensors,
      const U3xU4::ManyNucleonBasis& bras,
      const U3xU4::ManyNucleonBasis& kets,
      const U3xU4::Table_gelfand& gelfand_labels,
      std::span<const QuadraticFormPair> pairs);
} // namespace U3xU4
