#pragma once

// Shared machinery for the MatrixElements_* builders (split across
// U3xU4MultiShellTensorsME.cpp [CSR] and ..._ME_Eigen.cpp [Eigen]):
// memory diagnostics, the block-local coupling-coefficient caches, the
// terminal-irrep reordering, and the assembly-timing macros.

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <span>
#include <string>
#include <tuple>
#include <vector>

#include <Eigen/Dense>
#include <boost/container_hash/hash.hpp>
#include <boost/unordered/unordered_flat_map.hpp>

#ifdef USE_MPI
#include <mpi.h>
#endif

#ifdef USE_OPENMP
#include <omp.h>
#endif

#include <RME.h>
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

  template <class DB>
  const auto& cached_U3SO3(DB& db, int a, int b, int c, int d, int e,
                           int f, int g, int h, int i)
  {
    using Key = std::array<uint8_t, 9>;
    using Val = decltype(db.get_U3SO3(a, b, c, d, e, f, g, h, i));
    thread_local boost::unordered_flat_map<Key, Val, boost::hash<Key>> cache;
    thread_local uint32_t cur = 0xFFFFFFFFu;
    if (g_asm_block != cur) { cache.clear(); cur = g_asm_block; }

    Key k{ (uint8_t)a, (uint8_t)b, (uint8_t)c, (uint8_t)d, (uint8_t)e,
           (uint8_t)f, (uint8_t)g, (uint8_t)h, (uint8_t)i };
    auto it = cache.find(k);
    if (it != cache.end()) return it->second;
    return cache.emplace(k, db.get_U3SO3(a, b, c, d, e, f, g, h, i))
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
    thread_local boost::unordered_flat_map<Key, Val, boost::hash<Key>> cache;
    thread_local uint32_t cur = 0xFFFFFFFFu;
    if (g_asm_block != cur) { cache.clear(); cur = g_asm_block; }

    Key key{ (uint8_t)a, (uint8_t)b, (uint8_t)c, (uint8_t)d, (uint8_t)e,
             (uint8_t)f, (uint8_t)g, (uint8_t)h, (uint8_t)i, (uint8_t)j,
             (uint8_t)k, (uint8_t)l, (uint8_t)m, (uint8_t)n, (uint8_t)o };
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    return cache.emplace(key,
        db.get_U4SU2SU2(a, b, c, d, e, f, g, h, i, j, k, l, m, n, o))
        .first->second;
  }

  // --- Block-local pre-contracted subgroup weight cache + GEMM accumulator --
  // Within a fixed terminal-irrep block (bra_irr, ket_irr) and fixed subgroup
  // label decompositions (bra_labels, ket_labels), the tensor-subgroup weight
  //
  //   W[(p, q), (a0, rho, eta)] =
  //     sum_{L, S, T} cgcU2 * sum_{k, z} strengths(a0, k, z)
  //         * cgcU3(ket_k, k, bra_k, rho) * cgcU4(ket_z, z, bra_z, eta)
  //
  // depends only on (block, bra_label_id, ket_label_id, tensor_id, orig_idx)
  // -- not on bra_id or ket_id. Pre-contracting W once per block eliminates
  // repeated cgcs/racah9/U3SO3/U4SU2SU2 lookups and collapses the 11-deep
  // accumulation loop into a single dense contraction
  //
  //   Delta[(bra_a, ket_a), c] = R[(bra_a, ket_a), K] * W[c, K]^T
  //
  // over active (p, q) columns c (using Eigen GEMM when M*K*N is large and
  // direct dot products for the common M = 1 case).
  //
  // Instantiated inside each parallel region (one per thread, not thread_local)
  // so memory is released as soon as MatrixElements_CSR finishes and separate
  // operator calls never alias.
  struct WActiveCol
  {
    uint32_t p;   // bra subgroup index in [0, bra_dim)
    uint32_t q;   // ket subgroup index in [0, ket_dim)
    uint32_t pq;  // p * ket_dim + q (direct MEs index when bra_amax == ket_amax == 1)
  };

  struct WEntry
  {
    size_t K = 0; // tensor_amax * rhomax * etamax
    std::vector<WActiveCol> cols;
    std::vector<double> data; // row-major [cols.size() x K]
  };

  struct WKey
  {
    uint32_t tensor_id;
    uint32_t orig_idx;
    uint32_t bra_lbl_id;
    uint32_t ket_lbl_id;
    bool operator==(const WKey&) const = default;
  };

  struct WKeyHash
  {
    size_t operator()(const WKey& k) const noexcept
    {
      uint64_t a = (uint64_t(k.tensor_id) << 32) | k.orig_idx;
      uint64_t b = (uint64_t(k.bra_lbl_id) << 32) | k.ket_lbl_id;
      a ^= a >> 30; a *= 0xbf58476d1ce4e5b9ULL;
      b ^= b >> 30; b *= 0x94d049bb133111ebULL;
      uint64_t h = a ^ (b + 0x9e3779b97f4a7c15ULL + (a << 6) + (a >> 2));
      h ^= h >> 31;
      return static_cast<size_t>(h);
    }
  };

  struct WBlockCache
  {
    boost::unordered_flat_map<WKey, WEntry, WKeyHash> map;
    uint32_t cur_block = 0xFFFFFFFFu;
    size_t cached_doubles = 0;
    static constexpr size_t kMaxCachedDoubles = 4'000'000; // ~32 MB per thread cap

    // Reusable scratch buffers for building W on misses and accumulating M > 1.
    std::vector<int32_t> col_map;
    std::vector<WActiveCol> touched_cols;
    std::vector<double> w_buf;
    std::vector<double> t4_buf;
    std::vector<double> delta_buf;

    void set_block(uint32_t blk)
    {
      if (blk != cur_block)
      {
        map.clear();
        cached_doubles = 0;
        cur_block = blk;
      }
    }

    template <class CGCs, class Racah9, class U3DB, class U4DB, class LabelsVec,
              class StrengthsList>
    const WEntry& get_or_build(
        uint32_t tensor_id, uint32_t orig_idx,
        uint32_t bra_lbl_id, uint32_t ket_lbl_id,
        const U3xU4::irrep& bra_irr, const U3xU4::irrep& ket_irr,
        const U3xU4::irrep& irr,
        const LabelsVec& bra_labels, size_t bra_dim,
        const LabelsVec& ket_labels, size_t ket_dim,
        size_t tensor_amax, size_t rhomax, size_t etamax,
        const StrengthsList& LLSSTTstrengths,
        double cgcJ,
        int ket_JJ, int JJ_opt, int bra_JJ,
        int ket_MMT, int MMT_opt, int bra_MMT,
        CGCs& cgcs, Racah9& racah9,
        U3DB& wigU3SO3db, U4DB& wigU4SU2SU2db)
    {
      const WKey key{tensor_id, orig_idx, bra_lbl_id, ket_lbl_id};
      if (auto it = map.find(key); it != map.end())
        return it->second;

      if (cached_doubles > kMaxCachedDoubles)
      {
        map.clear();
        cached_doubles = 0;
      }

      const size_t K = tensor_amax * rhomax * etamax;
      const size_t pq_size = bra_dim * ket_dim;
      if (col_map.size() < pq_size) col_map.assign(pq_size, -1);
      touched_cols.clear();
      w_buf.clear();

      for (const auto& [kmax, LL, zmax, SS, TT, strengths] : LLSSTTstrengths)
      {
        const double* s_ptr = strengths->data();
        for (const auto& bra_label : bra_labels)
        {
          const size_t bra_kmax = static_cast<size_t>(bra_label[0]);
          const int bra_LL = bra_label[1];
          const size_t bra_zmax = static_cast<size_t>(bra_label[2]);
          const int bra_SS = bra_label[3];
          const int bra_TT = bra_label[4];
          const size_t bra_off = static_cast<size_t>(bra_label[5]);

          for (const auto& ket_label : ket_labels)
          {
            const size_t ket_kmax = static_cast<size_t>(ket_label[0]);
            const int ket_LL = ket_label[1];
            const size_t ket_zmax = static_cast<size_t>(ket_label[2]);
            const int ket_SS = ket_label[3];
            const int ket_TT = ket_label[4];
            const size_t ket_off = static_cast<size_t>(ket_label[5]);

            const double cgcT =
                cgcs.get({ket_TT, TT, bra_TT, ket_MMT, MMT_opt, bra_MMT});
            const double cgcU2 =
                cgcJ * cgcT *
                racah9.get({ket_LL, ket_SS, ket_JJ,
                            LL, SS, JJ_opt,
                            bra_LL, bra_SS, bra_JJ});
            if (std::fabs(cgcU2) < 1e-12) continue;

            const auto& cgcU3 = cached_U3SO3(wigU3SO3db,
                ket_irr.lam(), ket_irr.mu(), ket_LL / 2,
                irr.lam(), irr.mu(), LL / 2,
                bra_irr.lam(), bra_irr.mu(), bra_LL / 2);
            if (cgcU3.empty()) continue;

            const auto& cgcU4 = cached_U4SU2SU2(wigU4SU2SU2db,
                ket_irr.P1(), ket_irr.P2(), ket_irr.P3(), ket_SS, ket_TT,
                irr.P1(), irr.P2(), irr.P3(), SS, TT,
                bra_irr.P1(), bra_irr.P2(), bra_irr.P3(), bra_SS, bra_TT);
            if (cgcU4.empty()) continue;

            // Factored contraction:
            // Step 1: contract z -> t4[tensor_a, k, ket_z, bra_z, eta]
            const size_t t4_stride_kz = bra_zmax * etamax;
            const size_t t4_stride_ak = ket_zmax * t4_stride_kz;
            const size_t ak_max = tensor_amax * static_cast<size_t>(kmax);
            t4_buf.resize(ak_max * t4_stride_ak);

            for (size_t tensor_a = 0; tensor_a < tensor_amax; ++tensor_a)
            {
              for (size_t k = 0; k < static_cast<size_t>(kmax); ++k)
              {
                const size_t ak = tensor_a * static_cast<size_t>(kmax) + k;
                const double* s_ak = s_ptr + ak * static_cast<size_t>(zmax);
                double* t4_ak = t4_buf.data() + ak * t4_stride_ak;

                for (size_t ket_z = 0; ket_z < ket_zmax; ++ket_z)
                {
                  for (size_t bra_z = 0; bra_z < bra_zmax; ++bra_z)
                  {
                    double* t4_row =
                        t4_ak + ket_z * t4_stride_kz + bra_z * etamax;
                    for (size_t eta = 0; eta < etamax; ++eta) t4_row[eta] = 0.0;
                    for (size_t z = 0; z < static_cast<size_t>(zmax); ++z)
                    {
                      const double sc = cgcU2 * s_ak[z];
                      if (sc == 0.0) continue;
                      for (size_t eta = 0; eta < etamax; ++eta)
                        t4_row[eta] += sc * cgcU4(ket_z, z, bra_z, eta);
                    }
                  }
                }
              }
            }

            // Step 2: contract k with cgcU3 -> w_buf[col, (tensor_a, rho, eta)]
            for (size_t bra_k = 0; bra_k < bra_kmax; ++bra_k)
            {
              for (size_t ket_k = 0; ket_k < ket_kmax; ++ket_k)
              {
                // Skip (bra_k, ket_k) if all cgcU3(ket_k, k, bra_k, rho) == 0.
                bool any_c3 = false;
                for (size_t k = 0; k < static_cast<size_t>(kmax) && !any_c3; ++k)
                  for (size_t rho = 0; rho < rhomax; ++rho)
                    if (cgcU3(ket_k, k, bra_k, rho) != 0.0) { any_c3 = true; break; }
                if (!any_c3) continue;

                for (size_t bra_z = 0; bra_z < bra_zmax; ++bra_z)
                {
                  const uint32_t p =
                      static_cast<uint32_t>(bra_off + bra_k * bra_zmax + bra_z);
                  for (size_t ket_z = 0; ket_z < ket_zmax; ++ket_z)
                  {
                    const uint32_t q =
                        static_cast<uint32_t>(ket_off + ket_k * ket_zmax + ket_z);
                    const uint32_t pq = p * static_cast<uint32_t>(ket_dim) + q;

                    int32_t col = col_map[pq];
                    if (col < 0)
                    {
                      col = static_cast<int32_t>(touched_cols.size());
                      col_map[pq] = col;
                      touched_cols.push_back({p, q, pq});
                      w_buf.resize(w_buf.size() + K, 0.0);
                    }
                    double* dst = w_buf.data() + static_cast<size_t>(col) * K;

                    for (size_t k = 0; k < static_cast<size_t>(kmax); ++k)
                    {
                      for (size_t rho = 0; rho < rhomax; ++rho)
                      {
                        const double c3 = cgcU3(ket_k, k, bra_k, rho);
                        if (c3 == 0.0) continue;
                        for (size_t tensor_a = 0; tensor_a < tensor_amax; ++tensor_a)
                        {
                          const size_t ak =
                              tensor_a * static_cast<size_t>(kmax) + k;
                          const double* t4_row =
                              t4_buf.data() + ak * t4_stride_ak +
                              ket_z * t4_stride_kz + bra_z * etamax;
                          double* d_row =
                              dst + (tensor_a * rhomax + rho) * etamax;
                          for (size_t eta = 0; eta < etamax; ++eta)
                            d_row[eta] += c3 * t4_row[eta];
                        }
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }

      // Compact non-zero active columns into WEntry and reset touched col_map slots.
      WEntry entry;
      entry.K = K;
      entry.cols.reserve(touched_cols.size());
      entry.data.reserve(touched_cols.size() * K);

      for (size_t c = 0; c < touched_cols.size(); ++c)
      {
        col_map[touched_cols[c].pq] = -1;
        const double* src = w_buf.data() + c * K;
        bool nonzero = false;
        for (size_t k = 0; k < K; ++k)
          if (src[k] != 0.0) { nonzero = true; break; }
        if (nonzero)
        {
          entry.cols.push_back(touched_cols[c]);
          entry.data.insert(entry.data.end(), src, src + K);
        }
      }

      cached_doubles += entry.data.size();
      auto [it, _] = map.emplace(key, std::move(entry));
      return it->second;
    }

    // Accumulate MEs += R * W^T for one (bra, ket) irrep pair and one branch.
    // `rmes` is already row-major [(bra_amax * ket_amax) x K] with zero copy.
    inline void accumulate(const sam::RME& rmes, const WEntry& W,
                           size_t bra_amax, size_t bra_dim,
                           size_t ket_amax, size_t ket_dim,
                           double* MEs)
    {
      const size_t N = W.cols.size();
      if (N == 0) return;

      const size_t K = W.K;
      const size_t M = bra_amax * ket_amax;
      assert(rmes.a0max() * rmes.rhomax() * rmes.etamax() == K);
      assert(rmes.afmax() == bra_amax && rmes.aimax() == ket_amax);

      const double* r_ptr = rmes.data().data();
      const double* w_ptr = W.data.data();
      const WActiveCol* cols = W.cols.data();

      // Common fast path (~99% of calls): bra_amax == ket_amax == 1.
      // MEs is bra_dim x ket_dim, so (p, q) maps directly to MEs[cols[c].pq].
      if (M == 1)
      {
        if (K == 1)
        {
          const double r0 = r_ptr[0];
          for (size_t c = 0; c < N; ++c)
            MEs[cols[c].pq] += r0 * w_ptr[c];
        }
        else if (K == 2)
        {
          const double r0 = r_ptr[0], r1 = r_ptr[1];
          for (size_t c = 0; c < N; ++c)
            MEs[cols[c].pq] += r0 * w_ptr[2 * c] + r1 * w_ptr[2 * c + 1];
        }
        else if (K == 3)
        {
          const double r0 = r_ptr[0], r1 = r_ptr[1], r2 = r_ptr[2];
          for (size_t c = 0; c < N; ++c)
            MEs[cols[c].pq] += r0 * w_ptr[3 * c] + r1 * w_ptr[3 * c + 1] +
                               r2 * w_ptr[3 * c + 2];
        }
        else if (K == 4)
        {
          const double r0 = r_ptr[0], r1 = r_ptr[1], r2 = r_ptr[2], r3 = r_ptr[3];
          for (size_t c = 0; c < N; ++c)
            MEs[cols[c].pq] += r0 * w_ptr[4 * c] + r1 * w_ptr[4 * c + 1] +
                               r2 * w_ptr[4 * c + 2] + r3 * w_ptr[4 * c + 3];
        }
        else
        {
          for (size_t c = 0; c < N; ++c)
          {
            const double* wc = w_ptr + c * K;
            double s = 0.0;
            for (size_t k = 0; k < K; ++k) s += r_ptr[k] * wc[k];
            MEs[cols[c].pq] += s;
          }
        }
        return;
      }

      // Multi-multiplicity path (M = bra_amax * ket_amax > 1):
      // Delta[M x N] = R[M x K] * W[N x K]^T via Eigen GEMM (when nontrivial)
      // or tight dot-product loop, then scatter into MEs[(bra_a*bra_dim+p), (ket_a*ket_dim+q)].
      delta_buf.resize(M * N);
      if (M * K * N >= 128 && N >= 2 && K >= 2)
      {
        using RowMatXd =
            Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
        Eigen::Map<RowMatXd>(delta_buf.data(), static_cast<Eigen::Index>(M),
                             static_cast<Eigen::Index>(N)).noalias() =
            Eigen::Map<const RowMatXd>(r_ptr, static_cast<Eigen::Index>(M),
                                       static_cast<Eigen::Index>(K)) *
            Eigen::Map<const RowMatXd>(w_ptr, static_cast<Eigen::Index>(N),
                                       static_cast<Eigen::Index>(K)).transpose();
      }
      else
      {
        for (size_t m = 0; m < M; ++m)
        {
          const double* rm = r_ptr + m * K;
          double* dm = delta_buf.data() + m * N;
          for (size_t c = 0; c < N; ++c)
          {
            const double* wc = w_ptr + c * K;
            double s = 0.0;
            for (size_t k = 0; k < K; ++k) s += rm[k] * wc[k];
            dm[c] = s;
          }
        }
      }

      const size_t C = ket_amax * ket_dim;
      for (size_t bra_a = 0; bra_a < bra_amax; ++bra_a)
      {
        const size_t i_base = bra_a * bra_dim;
        for (size_t ket_a = 0; ket_a < ket_amax; ++ket_a)
        {
          const size_t j_base = ket_a * ket_dim;
          const double* d_row =
              delta_buf.data() + (bra_a * ket_amax + ket_a) * N;
          for (size_t c = 0; c < N; ++c)
            MEs[(i_base + cols[c].p) * C + (j_base + cols[c].q)] += d_row[c];
        }
      }
    }
  };

  // Deduplicate basis.decomposition() tables into compact uint32_t IDs so the
  // block-local W cache stays exact even under per-hw SS/TT truncations.
  inline std::vector<uint32_t>
  make_label_ids(const std::vector<std::vector<std::array<int, 6>>>& lbls)
  {
    boost::unordered_flat_map<std::vector<std::array<int, 6>>, uint32_t,
                              boost::hash<std::vector<std::array<int, 6>>>> seen;
    std::vector<uint32_t> ids(lbls.size());
    for (size_t id = 0; id < lbls.size(); ++id)
    {
      auto [it, _] = seen.emplace(lbls[id], static_cast<uint32_t>(seen.size()));
      ids[id] = it->second;
    }
    return ids;
  }

  // Sort the work list into contiguous terminal-irrep blocks and order the
  // tensors within each connected set by terminal irrep (basis + tensor
  // reordering, cf. lsu3shell). Returns block_id per connected pair; the
  // compute loop publishes it to g_asm_block so the block-local coupling-
  // coefficient tables reuse within a block. Reorders connected_irreps and
  // connected_tensors in place; only affects locality, not results.
  template <class IrrepsDB, class TensorType>
  std::vector<uint32_t> reorder_into_blocks(
      std::vector<std::tuple<size_t, size_t, size_t>>& connected_irreps,
      std::vector<std::vector<size_t>>& connected_tensors,
      const IrrepsDB& bras_irreps,   // bra basis (== kets_irreps when square)
      const IrrepsDB& kets_irreps,   // ket basis
      const std::vector<TensorType>& tensors)
  {
    // terminal (lam, mu, P1, P2, P3) of each irrep, per basis
    auto make_term = [](const IrrepsDB& db)
    {
      std::vector<std::array<int16_t, 5>> term(db.size());
      for (size_t id = 0; id < term.size(); id++)
      {
        auto ir = db[id];
        const U3xU4::irrep& t = ir.omega.empty() ? ir.gamma[0].u3u4()
                                                 : ir.omega.back().u3u4();
        term[id] = { (int16_t)t.lam(), (int16_t)t.mu(),
                     (int16_t)t.P1(), (int16_t)t.P2(), (int16_t)t.P3() };
      }
      return term;
    };
    const auto term_bra = make_term(bras_irreps);
    const auto term_ket = make_term(kets_irreps);

    // tensor reordering (ShareGammas has no single terminal irrep -> skip)
    if constexpr (requires (const TensorType& t) { t.getLastIrrep(); })
    {
      for (auto& t2 : connected_tensors)
        std::sort(t2.begin(), t2.end(), [&](size_t a, size_t b)
        {
          const auto& ia = tensors[a].getLastIrrep();
          const auto& ib = tensors[b].getLastIrrep();
          return std::array<int, 5>{ia.lam(), ia.mu(), ia.P1(), ia.P2(), ia.P3()}
               < std::array<int, 5>{ib.lam(), ib.mu(), ib.P1(), ib.P2(), ib.P3()};
        });
    }

    // sort connected pairs by (bra_irr, ket_irr)
    std::sort(connected_irreps.begin(), connected_irreps.end(),
      [&](const auto& x, const auto& y)
      {
        const auto& bx = term_bra[std::get<0>(x)]; const auto& kx = term_ket[std::get<1>(x)];
        const auto& by = term_bra[std::get<0>(y)]; const auto& ky = term_ket[std::get<1>(y)];
        if (bx != by) return bx < by;
        return kx < ky;
      });

    std::vector<uint32_t> block_id_of_ci(connected_irreps.size());
    uint32_t blk = 0;
    for (size_t ci = 0; ci < connected_irreps.size(); ci++)
    {
      if (ci > 0)
      {
        const auto& a = connected_irreps[ci];
        const auto& p = connected_irreps[ci - 1];
        if (term_bra[std::get<0>(a)] != term_bra[std::get<0>(p)] ||
            term_ket[std::get<1>(a)] != term_ket[std::get<1>(p)])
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
} // namespace U3xU4
