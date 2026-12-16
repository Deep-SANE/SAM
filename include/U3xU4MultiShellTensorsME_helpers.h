#pragma once

// Shared machinery for the MatrixElements_* builders (split across
// U3xU4MultiShellTensorsME_Square.cpp, ..._ME_Rectangular.cpp [CSR], and
// U3xU4MultiShellTensorsME_Eigen_Square.cpp, ..._ME_Eigen_Rectangular.cpp):
// memory diagnostics, the block-local coupling-coefficient caches, the
// terminal-irrep reordering, and the assembly-timing macros.

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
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
#include <U3xU4SingleShellTensorsRME_Database.h>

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

  // Dense lexicographical terminal-irrep ranks in [0, n_unique). Uses uint16_t
  // whenever n_unique <= 65535 (~34 KiB for Nmax=8, 100% L1d-resident) with a
  // lossless uint32_t fallback for >65535 unique terminal irreps.
  struct TerminalRanks
  {
    std::vector<uint16_t> rank16;
    std::vector<uint32_t> rank32;
    uint32_t n_unique = 0;

    bool is_u16() const noexcept { return rank32.empty(); }

    uint32_t at(size_t id) const noexcept
    {
      return rank32.empty() ? static_cast<uint32_t>(rank16[id]) : rank32[id];
    }
  };

  inline TerminalRanks make_terminal_ranks(
      const std::vector<std::array<int16_t, 5>>& term)
  {
    TerminalRanks out;
    if (term.empty()) return out;
    std::vector<std::array<int16_t, 5>> uniq = term;
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    out.n_unique = static_cast<uint32_t>(uniq.size());
    if (out.n_unique <= 65535u)
    {
      out.rank16.resize(term.size());
      for (size_t id = 0; id < term.size(); ++id)
      {
        auto it = std::lower_bound(uniq.begin(), uniq.end(), term[id]);
        out.rank16[id] = static_cast<uint16_t>(it - uniq.begin());
      }
    }
    else
    {
      out.rank32.resize(term.size());
      for (size_t id = 0; id < term.size(); ++id)
      {
        auto it = std::lower_bound(uniq.begin(), uniq.end(), term[id]);
        out.rank32[id] = static_cast<uint32_t>(it - uniq.begin());
      }
    }
    return out;
  }

  // Per-thread flat prep accumulator shared by Square and Rectangular MODE 2.
  struct PrepThreadBuf
  {
    std::vector<uint32_t> tensor_ids;
    std::vector<uint32_t> tensor_offsets{0};
    std::vector<std::pair<uint32_t, uint32_t>> irrep_pairs;
    std::vector<uint32_t> pair_offsets{0};
  };

  // In-place O(N) counting permutation (American Flag pass) partitioning
  // `pairs` into contiguous `term_bra` buckets using 0 extra pair memory.
  // Returns bucket_start[0..n_tb] (size n_tb + 1).
  template <class PairVec>
  inline std::vector<size_t> partition_by_bra_rank_inplace(
      PairVec& pairs, const TerminalRanks& bra_ranks)
  {
    const size_t n_tb = bra_ranks.n_unique;
    std::vector<size_t> bucket_start(n_tb + 1, 0);
    if (pairs.empty() || n_tb == 0) return bucket_start;

    const size_t n = pairs.size();
    if (bra_ranks.is_u16())
    {
      const uint16_t* const br = bra_ranks.rank16.data();
      for (size_t i = 0; i < n; ++i) ++bucket_start[br[pairs[i].bra_id] + 1];
      for (size_t b = 0; b < n_tb; ++b) bucket_start[b + 1] += bucket_start[b];

      std::vector<size_t> cur = bucket_start;
      for (size_t b = 0; b < n_tb; ++b)
      {
        const size_t b_end = bucket_start[b + 1];
        while (cur[b] < b_end)
        {
          auto x = pairs[cur[b]];
          size_t target = br[x.bra_id];
          if (target == b)
          {
            ++cur[b];
          }
          else
          {
            do
            {
              std::swap(x, pairs[cur[target]++]);
              target = br[x.bra_id];
            } while (target != b);
            pairs[cur[b]++] = x;
          }
        }
      }
    }
    else
    {
      const uint32_t* const br = bra_ranks.rank32.data();
      for (size_t i = 0; i < n; ++i) ++bucket_start[br[pairs[i].bra_id] + 1];
      for (size_t b = 0; b < n_tb; ++b) bucket_start[b + 1] += bucket_start[b];

      std::vector<size_t> cur = bucket_start;
      for (size_t b = 0; b < n_tb; ++b)
      {
        const size_t b_end = bucket_start[b + 1];
        while (cur[b] < b_end)
        {
          auto x = pairs[cur[b]];
          size_t target = br[x.bra_id];
          if (target == b)
          {
            ++cur[b];
          }
          else
          {
            do
            {
              std::swap(x, pairs[cur[target]++]);
              target = br[x.bra_id];
            } while (target != b);
            pairs[cur[b]++] = x;
          }
        }
      }
    }
    return bucket_start;
  }

  // Parallel per-bucket sort inside pre-partitioned `term_bra` buckets
  // [bucket_start[tb], bucket_start[tb+1]) by (ket_rank, tset_id, bra_id,
  // ket_id) — grouping identical (bra_gamma, ket_gamma) tset_ids into maximal
  // runs inside every (term_bra, term_ket) block — and parallel block_id_of_ci
  // + non-empty group_start construction.
  inline std::pair<std::vector<uint32_t>, std::vector<size_t>>
  sort_term_bra_buckets_and_blocks(
      std::vector<ConnectedIrrepPair>& connected_irreps,
      const std::vector<size_t>& bucket_start,
      const TerminalRanks& ket_ranks)
  {
    const size_t n_pairs = connected_irreps.size();
    const size_t n_tb =
        bucket_start.empty() ? 0 : (bucket_start.size() - 1);
    std::vector<uint32_t> block_id_of_ci(n_pairs);
    std::vector<size_t> group_start;
    if (n_pairs == 0 || n_tb == 0)
    {
      group_start.push_back(0);
      return {std::move(block_id_of_ci), std::move(group_start)};
    }

    std::vector<size_t> active_tbs;
    active_tbs.reserve(n_tb);
    for (size_t tb = 0; tb < n_tb; ++tb)
    {
      if (bucket_start[tb] < bucket_start[tb + 1])
      {
        group_start.push_back(bucket_start[tb]);
        active_tbs.push_back(tb);
      }
    }
    group_start.push_back(n_pairs);

    // Schedule largest term_bra buckets first across OpenMP threads.
    std::vector<size_t> sort_order = active_tbs;
    std::sort(sort_order.begin(), sort_order.end(), [&](size_t a, size_t b)
    {
      return (bucket_start[a + 1] - bucket_start[a]) >
             (bucket_start[b + 1] - bucket_start[b]);
    });

    std::vector<uint32_t> tb_nblocks(n_tb, 0);
    const size_t n_active = sort_order.size();
    const bool use_u16 = ket_ranks.is_u16();
    const uint16_t* const kr16 = use_u16 ? ket_ranks.rank16.data() : nullptr;
    const uint32_t* const kr32 = use_u16 ? nullptr : ket_ranks.rank32.data();

#ifdef USE_OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (n_pairs >= 16384)
#endif
    for (size_t idx = 0; idx < n_active; ++idx)
    {
      const size_t tb = sort_order[idx];
      const size_t beg = bucket_start[tb];
      const size_t end = bucket_start[tb + 1];
      if (use_u16)
      {
        std::sort(connected_irreps.begin() + beg,
                  connected_irreps.begin() + end,
                  [kr16](const ConnectedIrrepPair& x,
                         const ConnectedIrrepPair& y)
        {
          const uint16_t kx = kr16[x.ket_id];
          const uint16_t ky = kr16[y.ket_id];
          if (kx != ky) return kx < ky;
          if (x.tset_id != y.tset_id) return x.tset_id < y.tset_id;
          if (x.bra_id != y.bra_id) return x.bra_id < y.bra_id;
          return x.ket_id < y.ket_id;
        });
        uint32_t nb = 1;
        uint16_t prev_k = kr16[connected_irreps[beg].ket_id];
        for (size_t ci = beg + 1; ci < end; ++ci)
        {
          const uint16_t cur_k = kr16[connected_irreps[ci].ket_id];
          if (cur_k != prev_k)
          {
            ++nb;
            prev_k = cur_k;
          }
        }
        tb_nblocks[tb] = nb;
      }
      else
      {
        std::sort(connected_irreps.begin() + beg,
                  connected_irreps.begin() + end,
                  [kr32](const ConnectedIrrepPair& x,
                         const ConnectedIrrepPair& y)
        {
          const uint32_t kx = kr32[x.ket_id];
          const uint32_t ky = kr32[y.ket_id];
          if (kx != ky) return kx < ky;
          if (x.tset_id != y.tset_id) return x.tset_id < y.tset_id;
          if (x.bra_id != y.bra_id) return x.bra_id < y.bra_id;
          return x.ket_id < y.ket_id;
        });
        uint32_t nb = 1;
        uint32_t prev_k = kr32[connected_irreps[beg].ket_id];
        for (size_t ci = beg + 1; ci < end; ++ci)
        {
          const uint32_t cur_k = kr32[connected_irreps[ci].ket_id];
          if (cur_k != prev_k)
          {
            ++nb;
            prev_k = cur_k;
          }
        }
        tb_nblocks[tb] = nb;
      }
    }

    std::vector<uint32_t> tb_block_base(n_tb, 0);
    uint32_t running_blk = 0;
    for (size_t tb = 0; tb < n_tb; ++tb)
    {
      tb_block_base[tb] = running_blk;
      running_blk += tb_nblocks[tb];
    }

#ifdef USE_OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (n_pairs >= 16384)
#endif
    for (size_t idx = 0; idx < n_active; ++idx)
    {
      const size_t tb = sort_order[idx];
      const size_t beg = bucket_start[tb];
      const size_t end = bucket_start[tb + 1];
      uint32_t blk = tb_block_base[tb];
      block_id_of_ci[beg] = blk;
      if (use_u16)
      {
        uint16_t prev_k = kr16[connected_irreps[beg].ket_id];
        for (size_t ci = beg + 1; ci < end; ++ci)
        {
          const uint16_t cur_k = kr16[connected_irreps[ci].ket_id];
          if (cur_k != prev_k)
          {
            ++blk;
            prev_k = cur_k;
          }
          block_id_of_ci[ci] = blk;
        }
      }
      else
      {
        uint32_t prev_k = kr32[connected_irreps[beg].ket_id];
        for (size_t ci = beg + 1; ci < end; ++ci)
        {
          const uint32_t cur_k = kr32[connected_irreps[ci].ket_id];
          if (cur_k != prev_k)
          {
            ++blk;
            prev_k = cur_k;
          }
          block_id_of_ci[ci] = blk;
        }
      }
    }

    return {std::move(block_id_of_ci), std::move(group_start)};
  }

  // Parallel 2-pass counting scatter-merge from per-thread PrepThreadBufs
  // directly into term_bra buckets of `connected_irreps`, followed by parallel
  // per-bucket sorting by (ket_rank, tset_id, bra_id, ket_id) and parallel
  // block_id_of_ci + group_start construction. Releases each tbuf as soon as
  // its scatter completes.
  template <class TensorType>
  inline std::pair<std::vector<uint32_t>, std::vector<size_t>>
  merge_and_reorder_prep_tbufs(
      std::vector<PrepThreadBuf>& tbufs,
      FlatTensorSets& connected_tensors,
      std::vector<ConnectedIrrepPair>& connected_irreps,
      const std::vector<TensorType>& tensors,
      const std::vector<std::array<int16_t, 5>>& term_bra,
      const std::vector<std::array<int16_t, 5>>& term_ket)
  {
    const size_t n_threads = tbufs.size();
    std::vector<size_t> tid_base(n_threads + 1, 0);
    std::vector<size_t> tset_base(n_threads + 1, 0);
    size_t total_pairs = 0;
    for (size_t t = 0; t < n_threads; ++t)
    {
      tid_base[t + 1] = tid_base[t] + tbufs[t].tensor_ids.size();
      tset_base[t + 1] = tset_base[t] + (tbufs[t].tensor_offsets.size() - 1);
      total_pairs += tbufs[t].irrep_pairs.size();
    }
    const size_t total_tids = tid_base[n_threads];
    const size_t total_tsets = tset_base[n_threads];

    if (total_pairs == 0)
    {
      std::vector<PrepThreadBuf>().swap(tbufs);
      return {{}, {0}};
    }

    const TerminalRanks bra_ranks = make_terminal_ranks(term_bra);
    const bool same_terms = (&term_bra == &term_ket);
    TerminalRanks owned_ket_ranks;
    if (!same_terms) owned_ket_ranks = make_terminal_ranks(term_ket);
    const TerminalRanks& ket_ranks = same_terms ? bra_ranks : owned_ket_ranks;
    const size_t n_tb = bra_ranks.n_unique;

    connected_tensors.ids.resize(total_tids);
    connected_tensors.offsets.resize(total_tsets + 1);
    connected_tensors.offsets[0] = 0;

    // Pass 1 (parallel over tbufs): copy connected_tensors slices + count pairs
    // per (thread, term_bra) bucket.
    std::vector<size_t> tb_counts(n_threads * n_tb, 0);
    const bool bra_u16 = bra_ranks.is_u16();
    const uint16_t* const br16 = bra_u16 ? bra_ranks.rank16.data() : nullptr;
    const uint32_t* const br32 = bra_u16 ? nullptr : bra_ranks.rank32.data();

#ifdef USE_OPENMP
#pragma omp parallel for schedule(static, 1) if (n_threads > 1 && total_pairs >= 16384)
#endif
    for (size_t t = 0; t < n_threads; ++t)
    {
      auto& tb = tbufs[t];
      const uint32_t t_off = static_cast<uint32_t>(tid_base[t]);
      const size_t s_off = tset_base[t];
      if (!tb.tensor_ids.empty())
      {
        std::memcpy(connected_tensors.ids.data() + t_off, tb.tensor_ids.data(),
                    tb.tensor_ids.size() * sizeof(uint32_t));
      }
      const size_t n_hits = tb.tensor_offsets.size() - 1;
      for (size_t h = 0; h < n_hits; ++h)
        connected_tensors.offsets[s_off + h + 1] =
            t_off + tb.tensor_offsets[h + 1];

      std::vector<uint32_t>().swap(tb.tensor_ids);
      std::vector<uint32_t>().swap(tb.tensor_offsets);

      size_t* const cnt = tb_counts.data() + t * n_tb;
      const auto* const pairs = tb.irrep_pairs.data();
      const size_t np = tb.irrep_pairs.size();
      if (bra_u16)
      {
        for (size_t i = 0; i < np; ++i) ++cnt[br16[pairs[i].first]];
      }
      else
      {
        for (size_t i = 0; i < np; ++i) ++cnt[br32[pairs[i].first]];
      }
    }

    // Prefix sum across (term_bra, thread) -> disjoint write offsets in
    // connected_irreps.
    std::vector<size_t> bucket_start(n_tb + 1, 0);
    std::vector<size_t> write_off(n_threads * n_tb, 0);
    size_t cursor = 0;
    for (size_t b = 0; b < n_tb; ++b)
    {
      bucket_start[b] = cursor;
      for (size_t t = 0; t < n_threads; ++t)
      {
        write_off[t * n_tb + b] = cursor;
        cursor += tb_counts[t * n_tb + b];
      }
    }
    bucket_start[n_tb] = cursor;
    assert(cursor == total_pairs);

    // Tensor reordering (ShareGammas has no single terminal irrep -> skip).
    if constexpr (requires (const TensorType& t) { t.getLastIrrep(); })
    {
      const size_t n_sets = connected_tensors.size();
#ifdef USE_OPENMP
#pragma omp parallel for schedule(static) if (n_sets >= 256)
#endif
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

    // Pass 2 (parallel over tbufs): scatter pairs directly into their exact
    // term_bra bucket and release each tbuf immediately.
    connected_irreps.resize(total_pairs);
    ConnectedIrrepPair* const dst = connected_irreps.data();

#ifdef USE_OPENMP
#pragma omp parallel for schedule(static, 1) if (n_threads > 1 && total_pairs >= 16384)
#endif
    for (size_t t = 0; t < n_threads; ++t)
    {
      auto& tb = tbufs[t];
      size_t* const woff = write_off.data() + t * n_tb;
      const uint32_t s_base = static_cast<uint32_t>(tset_base[t]);
      const size_t n_hits = tb.pair_offsets.size() - 1;
      const auto* const pairs = tb.irrep_pairs.data();
      if (bra_u16)
      {
        for (size_t h = 0; h < n_hits; ++h)
        {
          const uint32_t tset_id = s_base + static_cast<uint32_t>(h);
          const uint32_t p0 = tb.pair_offsets[h];
          const uint32_t p1 = tb.pair_offsets[h + 1];
          for (uint32_t pi = p0; pi < p1; ++pi)
          {
            const auto [bid, kid] = pairs[pi];
            dst[woff[br16[bid]]++] = {bid, kid, tset_id};
          }
        }
      }
      else
      {
        for (size_t h = 0; h < n_hits; ++h)
        {
          const uint32_t tset_id = s_base + static_cast<uint32_t>(h);
          const uint32_t p0 = tb.pair_offsets[h];
          const uint32_t p1 = tb.pair_offsets[h + 1];
          for (uint32_t pi = p0; pi < p1; ++pi)
          {
            const auto [bid, kid] = pairs[pi];
            dst[woff[br32[bid]]++] = {bid, kid, tset_id};
          }
        }
      }
      std::vector<std::pair<uint32_t, uint32_t>>().swap(tb.irrep_pairs);
      std::vector<uint32_t>().swap(tb.pair_offsets);
    }
    std::vector<PrepThreadBuf>().swap(tbufs);

    // Pass 3: parallel per-bucket sort + parallel block_id_of_ci & group_start.
    return sort_term_bra_buckets_and_blocks(connected_irreps, bucket_start,
                                            ket_ranks);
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
#ifdef USE_OPENMP
#pragma omp parallel for schedule(static) if (n_sets >= 256)
#endif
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

    if (connected_irreps.empty()) return {};

    const TerminalRanks bra_ranks = make_terminal_ranks(term_bra);
    const bool same_terms = (term_bra_ptr == term_ket_ptr);
    TerminalRanks owned_ket_ranks;
    if (!same_terms) owned_ket_ranks = make_terminal_ranks(term_ket);
    const TerminalRanks& ket_ranks = same_terms ? bra_ranks : owned_ket_ranks;

    const auto bucket_start =
        partition_by_bra_rank_inplace(connected_irreps, bra_ranks);
    auto [block_id_of_ci, _unused_groups] = sort_term_bra_buckets_and_blocks(
        connected_irreps, bucket_start, ket_ranks);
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

  // Zero-alloc reusable-buffer variant of map_by_positive_order.
  inline void fill_positive_order(std::span<const uint16_t> v,
                                  std::vector<int>& out)
  {
    out.resize(v.size());
    int counter = 0;
    for (size_t i = 0; i < v.size(); ++i)
      out[i] = (v[i] == 0) ? -1 : counter++;
  }

  // Per-active-shell occupancy & deduplicated coupling-check reference.
  struct ActiveShellEntry
  {
    uint32_t check_id; // dense index into TensorShellInfo::shell_checks
    uint8_t shell;     // G.shell()
    uint8_t min_ats;   // G.num_ats()
  };
  static_assert(sizeof(ActiveShellEntry) == 8);

  // Unique (shell, G.u3(), G.u4()) coupling predicate across all tensors.
  struct ShellCouplingCheck
  {
    u3::irrep u3;
    u4::irrep u4;
    uint8_t shell;
  };

  // Precompute active-shell bitmask, first active shell, lexicographically
  // sorted Omega branch order, per-branch tensor alphamax, and prep-only
  // diff-signature / coupling-dedup indices for each tensor.
  // Used in prep (L1-delta bailout, packed diff-signature bucketing,
  // spectator-shell mismatch filter, O(1) memoized shell coupling) and compute
  // (early Pass-3 rejection, zero-sort prefix-sharing branch order, and W
  // pre-filtering).
  // Compact per-tensor metadata kept across compute for cache-friendly Pass 1
  // and Pass 3 unification without dereferencing tensor.Gammas().
  struct TensorUnifyMeta
  {
    uint32_t shell_mask = 0;   // bitmask of active shells (< 32)
    uint8_t first_shell = 255; // Gammas()[0].shell()
    uint8_t ng = 0;            // Gammas().size()
    uint8_t g0[5] = {};        // Gammas()[0] {lam, mu, P1, P2, P3}
    uint8_t pad = 0;
  };
  static_assert(sizeof(TensorUnifyMeta) == 12);

  struct TensorShellInfo
  {
    std::vector<uint32_t> shell_mask;
    std::vector<uint8_t> first_shell;
    std::vector<TensorUnifyMeta> unify_meta;
    std::vector<uint32_t> branch_offset; // size = tensors.size() + 1
    std::vector<uint32_t> branch_perm;   // sorted orig_idx per tensor
    std::vector<uint32_t> branch_amax;   // alphamax indexed by offset + orig_idx

    // Persistent dense SingleShellTensor IDs (kept across release_prep_indices()
    // for bound SingleRmeThreadCache lookup & lazy-atomic RMEFile* resolution).
    std::vector<uint32_t> sst_id_offset; // size = tensors.size() + 1
    std::vector<uint32_t> sst_ids;       // dense sst_id per (tensor, gamma)
    uint32_t num_unique_sst = 0;
    std::unique_ptr<std::atomic<RME_db::RMEFile*>[]> sst_files;
    const RME_db* bound_rme_db = nullptr;
    uint64_t bound_rme_epoch = 0;

    // Prep-only indices (freed via release_prep_indices() immediately after
    // prep so zero memory persists into compute / finalize / Spectra):
    // 1. Packed nonzero (shell, dA) diff-signature bucketing.
    uint32_t max_l1_delta = 0;
    boost::unordered_flat_map<uint64_t, std::pair<uint32_t, uint32_t>>
        diff_bucket_range;               // packed key -> (offset, count)
    std::vector<uint32_t> diff_bucket_tids; // ascending tensor IDs per bucket
    std::vector<uint32_t> fallback_tids;    // >4 nz shells or out-of-range
    // 2. Per-tensor active shells & dense unique (shell, u3, u4) check table.
    std::vector<uint32_t> active_shell_offset; // size = tensors.size() + 1
    std::vector<ActiveShellEntry> active_shells;
    std::vector<ShellCouplingCheck> shell_checks;

    // Bind the lazy-atomic RMEFile* array to `db` before a parallel compute
    // region (zero eager disk I/O; clears cached pointers if `db` changed or
    // was finalized since last bind).
    void bind_rme_db(const RME_db& db)
    {
      const uint64_t ep = db.epoch();
      if (bound_rme_db == &db && bound_rme_epoch == ep &&
          (num_unique_sst == 0 || sst_files))
        return;
      if (!sst_files && num_unique_sst > 0)
        sst_files =
            std::make_unique<std::atomic<RME_db::RMEFile*>[]>(num_unique_sst);
      if (sst_files)
      {
        for (uint32_t i = 0; i < num_unique_sst; ++i)
          sst_files[i].store(nullptr, std::memory_order_relaxed);
      }
      bound_rme_db = &db;
      bound_rme_epoch = ep;
    }

    // Drop cached RMEFile* handles (call whenever the bound RME_db finalizes).
    void reset_rme_files() noexcept
    {
      if (sst_files)
      {
        for (uint32_t i = 0; i < num_unique_sst; ++i)
          sst_files[i].store(nullptr, std::memory_order_relaxed);
      }
      bound_rme_db = nullptr;
      bound_rme_epoch = 0;
    }

    void release_prep_indices()
    {
      max_l1_delta = 0;
      boost::unordered_flat_map<uint64_t, std::pair<uint32_t, uint32_t>>()
          .swap(diff_bucket_range);
      std::vector<uint32_t>().swap(diff_bucket_tids);
      std::vector<uint32_t>().swap(fallback_tids);
      std::vector<uint32_t>().swap(active_shell_offset);
      std::vector<ActiveShellEntry>().swap(active_shells);
      std::vector<ShellCouplingCheck>().swap(shell_checks);
    }

    void clear_and_shrink()
    {
      std::vector<uint32_t>().swap(shell_mask);
      std::vector<uint8_t>().swap(first_shell);
      std::vector<TensorUnifyMeta>().swap(unify_meta);
      std::vector<uint32_t>().swap(branch_offset);
      std::vector<uint32_t>().swap(branch_perm);
      std::vector<uint32_t>().swap(branch_amax);
      std::vector<uint32_t>().swap(sst_id_offset);
      std::vector<uint32_t>().swap(sst_ids);
      sst_files.reset();
      num_unique_sst = 0;
      bound_rme_db = nullptr;
      bound_rme_epoch = 0;
      release_prep_indices();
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
    info.unify_meta.resize(n_tensors);
    info.branch_offset.resize(n_tensors + 1, 0);
    info.sst_id_offset.resize(n_tensors + 1, 0);
    info.active_shell_offset.resize(n_tensors + 1, 0);

    size_t total_branches = 0;
    size_t total_active_shells = 0;
    for (size_t i = 0; i < n_tensors; ++i)
    {
      info.branch_offset[i] = static_cast<uint32_t>(total_branches);
      if constexpr (std::is_same_v<TensorType, MultiShellTensor_ShareGammas_phys>)
        total_branches += tensors[i].Omegas_LLSSTTstrengths().size();
      else
        total_branches += 1;
      total_active_shells += tensors[i].Gammas().size();
    }
    info.branch_offset[n_tensors] = static_cast<uint32_t>(total_branches);
    info.branch_perm.resize(total_branches);
    info.branch_amax.resize(total_branches);
    info.sst_ids.reserve(total_active_shells);
    info.active_shells.reserve(total_active_shells);

    using CheckKey = std::array<int16_t, 6>;
    boost::unordered_flat_map<CheckKey, uint32_t, boost::hash<CheckKey>>
        check_map;
    boost::unordered_flat_map<SingleShellTensorKey, uint32_t,
                              SingleShellTensorKeyHash>
        sst_map;
    boost::unordered_flat_map<uint64_t, uint32_t> bucket_counts;
    std::vector<uint64_t> tensor_sig(n_tensors, 0);
    std::vector<uint8_t> tensor_packable(n_tensors, 0);

    for (size_t i = 0; i < n_tensors; ++i)
    {
      const auto& gammas = tensors[i].Gammas();
      info.sst_id_offset[i] = static_cast<uint32_t>(info.sst_ids.size());
      info.active_shell_offset[i] =
          static_cast<uint32_t>(info.active_shells.size());

      uint32_t mask = 0;
      int delta[32]{};
      for (const auto& G : gammas)
      {
        const int sh = G.shell();
        assert(sh >= 0 && sh < 32);
        mask |= (1u << static_cast<unsigned>(sh));
        delta[sh] += G.num_ads() - G.num_ats();

        const SingleShellTensorKey sk = G.structural_key();
        const uint32_t next_sst_id = static_cast<uint32_t>(sst_map.size());
        auto [sit, sinserted] = sst_map.emplace(sk, next_sst_id);
        (void)sinserted;
        info.sst_ids.push_back(sit->second);

        const CheckKey ck{static_cast<int16_t>(sh),
                          static_cast<int16_t>(G.u3().lam()),
                          static_cast<int16_t>(G.u3().mu()),
                          static_cast<int16_t>(G.u4().P1()),
                          static_cast<int16_t>(G.u4().P2()),
                          static_cast<int16_t>(G.u4().P3())};
        auto [it, inserted] = check_map.emplace(
            ck, static_cast<uint32_t>(info.shell_checks.size()));
        if (inserted)
        {
          info.shell_checks.push_back(
              {G.u3(), G.u4(), static_cast<uint8_t>(sh)});
        }
        assert(G.num_ats() >= 0 && G.num_ats() <= 255);
        info.active_shells.push_back({it->second, static_cast<uint8_t>(sh),
                                      static_cast<uint8_t>(G.num_ats())});
      }
      info.shell_mask[i] = mask;
      if (!gammas.empty())
      {
        const uint8_t fsh = static_cast<uint8_t>(gammas[0].shell());
        info.first_shell[i] = fsh;
        assert(gammas.size() <= 32);
        auto& um = info.unify_meta[i];
        um.shell_mask = mask;
        um.first_shell = fsh;
        um.ng = static_cast<uint8_t>(gammas.size());
        const auto& g0 = gammas[0];
        um.g0[0] = static_cast<uint8_t>(g0.u3().lam());
        um.g0[1] = static_cast<uint8_t>(g0.u3().mu());
        um.g0[2] = static_cast<uint8_t>(g0.u4().P1());
        um.g0[3] = static_cast<uint8_t>(g0.u4().P2());
        um.g0[4] = static_cast<uint8_t>(g0.u4().P3());
      }

      // Pack up to 4 nonzero (shell, dA) diffs in ascending shell order.
      // Active shells with net dA == 0 are intentionally omitted from the key
      // and validated via active_shells min_ats / max_shells checks.
      uint32_t l1 = 0;
      unsigned n_nz = 0;
      uint64_t key = 0;
      bool packable = true;
      for (unsigned s = 0; s < 32; ++s)
      {
        const int d = delta[s];
        if (d == 0) continue;
        l1 += static_cast<uint32_t>(d > 0 ? d : -d);
        if (packable)
        {
          if (n_nz < 4 && d >= -127 && d <= 127)
          {
            const uint64_t slot =
                static_cast<uint64_t>(s & 0xFFu) |
                (static_cast<uint64_t>(
                     static_cast<uint8_t>(static_cast<int8_t>(d))) << 8);
            key |= (slot << (n_nz * 16u));
            ++n_nz;
          }
          else
          {
            packable = false;
          }
        }
      }
      if (l1 > info.max_l1_delta) info.max_l1_delta = l1;
      if (packable)
      {
        tensor_sig[i] = key;
        tensor_packable[i] = 1;
        ++bucket_counts[key];
      }
      else
      {
        info.fallback_tids.push_back(static_cast<uint32_t>(i));
      }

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
    info.sst_id_offset[n_tensors] = static_cast<uint32_t>(info.sst_ids.size());
    info.num_unique_sst = static_cast<uint32_t>(sst_map.size());
    info.active_shell_offset[n_tensors] =
        static_cast<uint32_t>(info.active_shells.size());

    // Flatten diff-signature buckets preserving strictly ascending tensor IDs.
    info.diff_bucket_range.reserve(bucket_counts.size());
    uint32_t total_packed = 0;
    for (auto& [k, cnt] : bucket_counts)
    {
      const uint32_t off = total_packed;
      const uint32_t n = cnt;
      info.diff_bucket_range.emplace(k, std::make_pair(off, n));
      cnt = off; // reuse map entry as write cursor
      total_packed += n;
    }
    info.diff_bucket_tids.resize(total_packed);
    for (size_t i = 0; i < n_tensors; ++i)
    {
      if (!tensor_packable[i]) continue;
      uint32_t& cursor = bucket_counts[tensor_sig[i]];
      info.diff_bucket_tids[cursor++] = static_cast<uint32_t>(i);
    }

    return info;
  }

  // Summary of active-shell masks across tensors1 for early gamma-pair bailout.
  struct DistMatchSummary
  {
    uint32_t union_shell_mask = 0;
    uint32_t max_active_shells = 0;
  };

  // Filter tensors matching (bra_dist, ket_dist) occupancy conservation into
  // `tensors1` (strictly ascending tensor IDs). Uses upfront L1-delta bailout
  // and O(1) packed nonzero-(shell, dA) signature bucketing, with an exact
  // fallback bucket for >4 nonzero-diff shells or out-of-range shell/dA.
  template <typename TensorType>
  inline DistMatchSummary filter_dist_pair_tensors(
      const TensorShellInfo& info,
      const std::vector<TensorType>& tensors,
      std::span<const uint16_t> bra_dist,
      std::span<const uint16_t> ket_dist,
      std::vector<uint32_t>& tensors1,
      std::vector<int>& delta_fallback)
  {
    tensors1.clear();
    DistMatchSummary summary;

    const size_t n_bra = bra_dist.size();
    const size_t n_ket = ket_dist.size();
    const size_t max_shells = std::max(n_bra, n_ket);

    uint32_t l1 = 0;
    unsigned n_nz = 0;
    uint64_t key = 0;
    bool packable = true;
    for (size_t s = 0; s < max_shells; ++s)
    {
      const int b = (s < n_bra) ? static_cast<int>(bra_dist[s]) : 0;
      const int k = (s < n_ket) ? static_cast<int>(ket_dist[s]) : 0;
      const int d = b - k;
      if (d == 0) continue;
      l1 += static_cast<uint32_t>(d > 0 ? d : -d);
      if (l1 > info.max_l1_delta) return summary;
      if (packable)
      {
        if (n_nz < 4 && s <= 255 && d >= -127 && d <= 127)
        {
          const uint64_t slot =
              static_cast<uint64_t>(s & 0xFFu) |
              (static_cast<uint64_t>(
                   static_cast<uint8_t>(static_cast<int8_t>(d))) << 8);
          key |= (slot << (n_nz * 16u));
          ++n_nz;
        }
        else
        {
          packable = false;
        }
      }
    }

    const auto* const active_off = info.active_shell_offset.data();
    const auto* const active_sh = info.active_shells.data();
    const auto* const shell_masks = info.shell_mask.data();

    if (packable)
    {
      auto it = info.diff_bucket_range.find(key);
      if (it == info.diff_bucket_range.end()) return summary;
      const uint32_t beg = it->second.first;
      const uint32_t end = beg + it->second.second;
      const uint32_t* const tids = info.diff_bucket_tids.data();
      for (uint32_t pos = beg; pos < end; ++pos)
      {
        const uint32_t i = tids[pos];
        const uint32_t a_beg = active_off[i];
        const uint32_t a_end = active_off[i + 1];
        bool ok = true;
        for (uint32_t a = a_beg; a < a_end; ++a)
        {
          const auto& e = active_sh[a];
          const size_t s = e.shell;
          if (s >= max_shells)
          {
            ok = false;
            break;
          }
          const int ket_occ = (s < n_ket) ? static_cast<int>(ket_dist[s]) : 0;
          if (ket_occ < static_cast<int>(e.min_ats))
          {
            ok = false;
            break;
          }
        }
        if (ok)
        {
          tensors1.push_back(i);
          summary.union_shell_mask |= shell_masks[i];
          const uint32_t cnt = a_end - a_beg;
          if (cnt > summary.max_active_shells) summary.max_active_shells = cnt;
        }
      }
      return summary;
    }

    if (info.fallback_tids.empty()) return summary;
    for (const uint32_t i : info.fallback_tids)
    {
      delta_fallback.assign(max_shells, 0);
      bool ok = true;
      for (const auto& G : tensors[i].Gammas())
      {
        const size_t n = static_cast<size_t>(G.shell());
        if (n >= max_shells)
        {
          ok = false;
          break;
        }
        delta_fallback[n] += G.num_ads() - G.num_ats();
        const int ket_occ = (n < n_ket) ? static_cast<int>(ket_dist[n]) : 0;
        if (ket_occ < G.num_ats())
        {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      for (size_t n = 0; n < max_shells; ++n)
      {
        const int ket_occ = (n < n_ket) ? static_cast<int>(ket_dist[n]) : 0;
        const int bra_occ = (n < n_bra) ? static_cast<int>(bra_dist[n]) : 0;
        if (ket_occ + delta_fallback[n] != bra_occ)
        {
          ok = false;
          break;
        }
      }
      if (ok)
      {
        tensors1.push_back(i);
        summary.union_shell_mask |= shell_masks[i];
        const uint32_t cnt = active_off[i + 1] - active_off[i];
        if (cnt > summary.max_active_shells) summary.max_active_shells = cnt;
      }
    }
    return summary;
  }

  // Per-thread generation-stamped O(1) memoization table for single-shell
  // (shell, u3, u4) coupling checks within a (bra_gamma, ket_gamma) pair.
  struct ShellCouplingMemo
  {
    std::vector<uint32_t> stamps; // packs (gen << 1) | ok
    uint32_t gen = 0;

    explicit ShellCouplingMemo(size_t n_checks = 0) : stamps(n_checks, 0u) {}

    uint32_t next_gen_tag() noexcept
    {
      if (gen == 0x7FFFFFFFu)
      {
        std::fill(stamps.begin(), stamps.end(), 0u);
        gen = 0u;
      }
      ++gen;
      return gen << 1;
    }
  };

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

  // Filter `tensors1` for a (bra_gamma, ket_gamma) pair into `tensors2`
  // (preserving exact tensor-ID order). Applies the passive-shell diff mask
  // and generation-stamped O(1) memoization of (shell, u3, u4) coupling checks.
  template <class GammaSpan>
  inline void filter_gamma_pair_tensors(
      const TensorShellInfo& info,
      const std::vector<uint32_t>& tensors1,
      const DistMatchSummary& match_summary,
      const std::vector<int>& bra_dist_to_gamma, const GammaSpan& bra_gamma,
      const std::vector<int>& ket_dist_to_gamma, const GammaSpan& ket_gamma,
      ShellCouplingMemo& memo,
      std::vector<uint32_t>& tensors2)
  {
    tensors2.clear();
    const uint32_t diff_shell_mask = compute_diff_shell_mask(
        bra_dist_to_gamma, bra_gamma, ket_dist_to_gamma, ket_gamma);
    if ((match_summary.union_shell_mask & diff_shell_mask) != diff_shell_mask)
      return;
    if (static_cast<uint32_t>(std::popcount(diff_shell_mask)) >
        match_summary.max_active_shells)
      return;

    const uint32_t gen_tag = memo.next_gen_tag();
    uint32_t* const cache = memo.stamps.data();
    const auto* const shell_masks = info.shell_mask.data();
    const auto* const active_off = info.active_shell_offset.data();
    const auto* const active_sh = info.active_shells.data();
    const auto* const checks = info.shell_checks.data();
    const size_t n_bra_map = bra_dist_to_gamma.size();
    const size_t n_ket_map = ket_dist_to_gamma.size();

    for (const uint32_t i : tensors1)
    {
      if ((shell_masks[i] & diff_shell_mask) != diff_shell_mask) continue;

      const uint32_t a_beg = active_off[i];
      const uint32_t a_end = active_off[i + 1];
      bool ok = true;
      for (uint32_t a = a_beg; a < a_end; ++a)
      {
        const uint32_t cid = active_sh[a].check_id;
        const uint32_t entry = cache[cid];
        if ((entry & ~1u) == gen_tag)
        {
          if ((entry & 1u) == 0u)
          {
            ok = false;
            break;
          }
        }
        else
        {
          const auto& chk = checks[cid];
          const size_t n = chk.shell;
          su3::irrep i3, f3;
          u4::irrep i4, f4;
          if (n < n_bra_map && bra_dist_to_gamma[n] >= 0)
          {
            const auto& bg = bra_gamma[bra_dist_to_gamma[n]];
            f3 = bg.su3;
            f4 = bg.u4;
          }
          if (n < n_ket_map && ket_dist_to_gamma[n] >= 0)
          {
            const auto& kg = ket_gamma[ket_dist_to_gamma[n]];
            i3 = kg.su3;
            i4 = kg.u4;
          }
          const bool pass =
              u3::Rho(i3, chk.u3, f3) > 0 && u4::Eta(i4, chk.u4, f4) > 0;
          cache[cid] = gen_tag | static_cast<uint32_t>(pass);
          if (!pass)
          {
            ok = false;
            break;
          }
        }
      }
      if (ok) tensors2.push_back(i);
    }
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
