#pragma once

// Block-local pre-contracted subgroup weight cache and GEMM matrix-element
// accumulator shared by all square and rectangular MatrixElements_* builders.
//
// Within a fixed terminal-irrep block (bra_irr, ket_irr) and fixed subgroup
// decompositions (bra_labels, ket_labels), the subgroup-contracted weight
//
//   W[(p, q), (a0, rho, eta)] =
//     sum_{L, S, T} cgcU2 * sum_{k, z} strengths(a0, k, z)
//         * cgcU3(ket_k, k, bra_k, rho) * cgcU4(ket_z, z, bra_z, eta)
//
// depends only on (block, bra_label_id, ket_label_id, tensor_id, orig_idx) --
// not on bra_id or ket_id. Pre-contracting W once per block removes repeated
// cgcs/racah9/U3SO3/U4SU2SU2 lookups and collapses the 11-deep accumulation
// loop into a single dense contraction
//
//   Delta[(bra_a, ket_a), c] = R[(bra_a, ket_a), K] * W[c, K]^T
//
// over active (p, q) columns c (direct dot products for the common M = 1 case
// and zero-copy Eigen GEMM for M > 1).
//
// Instantiated per thread inside #pragma omp parallel (not thread_local) so
// memory is freed immediately on parallel-region exit and separate operator
// calls never alias.

#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <unordered_set>
#include <vector>

#include <Eigen/Dense>
#include <boost/container_hash/hash.hpp>
#include <boost/unordered/unordered_flat_map.hpp>

#include <RME.h>
#include <U3SO3xU3SO3.h>
#include <U4SU2SU2xU4SU2SU2.h>
#include <U3xU4MultiShellTensorsME_helpers.h>
#include <U3xU4UnifiedShareGammas.h>

namespace U3xU4
{
  struct WActiveCol
  {
    uint32_t p;  // bra subgroup index in [0, bra_dim)
    uint32_t q;  // ket subgroup index in [0, ket_dim)
    uint32_t pq; // p * ket_dim + q (direct MEs index when bra_amax == ket_amax == 1)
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
      a ^= a >> 30;
      a *= 0xbf58476d1ce4e5b9ULL;
      b ^= b >> 30;
      b *= 0x94d049bb133111ebULL;
      uint64_t h = a ^ (b + 0x9e3779b97f4a7c15ULL + (a << 6) + (a >> 2));
      h ^= h >> 31;
      return static_cast<size_t>(h);
    }
  };

  struct WBlockCache
  {
    // Map WKey -> entry index into `entries`. Index 0 is a permanent empty
    // sentinel so empty W results are cached without storing a WEntry struct,
    // and integer handles stay valid across map rehashes / entries growth.
    static constexpr uint32_t kEmptyWId = 0;
    boost::unordered_flat_map<WKey, uint32_t, WKeyHash> map;
    std::vector<WEntry> entries{1};
    uint32_t cur_block = 0xFFFFFFFFu;
    size_t cached_doubles = 0;
    static constexpr size_t kMaxCachedDoubles = 4'000'000; // ~32 MB per thread cap

    // Block-local U3->SO(3) and U4->SU(2)xSU(2) Wigner coupling caches
    // (explicit per-thread members, zero emulated-TLS overhead, cleared on
    // block change and freed on parallel-region exit). The coefficients live
    // in u3_vals / u4_vals and are referred to by index, so handles stay
    // valid while the tables grow.
    using U3SO3Key = std::array<uint8_t, 9>;
    using U3SO3Val =
        decltype(u3::wigU3SO3db().get_U3SO3(0, 0, 0, 0, 0, 0, 0, 0, 0));
    using U4SU2SU2Key = std::array<uint8_t, 15>;
    using U4SU2SU2Val = decltype(u4::wigU4SU2SU2db().get_U4SU2SU2(
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
    static constexpr uint32_t kNoCoeff = 0xFFFFFFFFu; // vanishing coefficient
    boost::unordered_flat_map<U3SO3Key, uint32_t, boost::hash<U3SO3Key>>
        u3so3_ids;
    boost::unordered_flat_map<U4SU2SU2Key, uint32_t, boost::hash<U4SU2SU2Key>>
        u4su2su2_ids;
    std::vector<U3SO3Val> u3_vals;
    std::vector<U4SU2SU2Val> u4_vals;

    // Block-local subgroup couplings of one tensor component, i.e. one
    // (terminal irrep, LL, SS, TT) entry of a branch's LLSSTTstrengths, between
    // the bra and ket label sets: the label pairs whose U(2) factor
    //   cgcU2 = cgcJ * cgcT * Fano
    // survives, in bra-outer / ket-inner order, with handles to their U(3) and
    // U(4) coefficients. Every tensor branch in the block that carries the
    // same component shares the list, so the cgcs/racah9 lookups and the
    // selection-rule zeros are paid once per component instead of once per
    // tensor branch.
    struct LabelPairCoeff
    {
      uint32_t bra_li; // index into bra_labels
      uint32_t ket_li; // index into ket_labels
      uint32_t u3_id;  // index into u3_vals
      uint32_t u4_id;  // index into u4_vals
      double cgcU2;
    };

    struct CompKey
    {
      uint64_t irr_lst; // bytes (lam, mu, P1, P2, P3, LL, SS, TT)
      uint32_t bra_lbl_id;
      uint32_t ket_lbl_id;
      bool operator==(const CompKey&) const = default;
    };

    struct CompKeyHash
    {
      size_t operator()(const CompKey& k) const noexcept
      {
        uint64_t a = k.irr_lst;
        uint64_t b = (uint64_t(k.bra_lbl_id) << 32) | k.ket_lbl_id;
        a ^= a >> 30;
        a *= 0xbf58476d1ce4e5b9ULL;
        b ^= b >> 30;
        b *= 0x94d049bb133111ebULL;
        uint64_t h = a ^ (b + 0x9e3779b97f4a7c15ULL + (a << 6) + (a >> 2));
        h ^= h >> 31;
        return static_cast<size_t>(h);
      }
    };

    // range [first, last) of comp_pairs per component
    boost::unordered_flat_map<CompKey, std::pair<uint32_t, uint32_t>,
                              CompKeyHash>
        comp_map;
    std::vector<LabelPairCoeff> comp_pairs;

    static uint64_t pack_component(const U3xU4::irrep& irr, int LL, int SS,
                                   int TT)
    {
      return (uint64_t(uint8_t(irr.lam())) << 56) |
             (uint64_t(uint8_t(irr.mu())) << 48) |
             (uint64_t(uint8_t(irr.P1())) << 40) |
             (uint64_t(uint8_t(irr.P2())) << 32) |
             (uint64_t(uint8_t(irr.P3())) << 24) |
             (uint64_t(uint8_t(LL)) << 16) | (uint64_t(uint8_t(SS)) << 8) |
             uint64_t(uint8_t(TT));
    }

#ifdef SAM_ME_STATS
    struct Stats
    {
      uint64_t w_calls = 0, w_miss = 0, w_empty = 0;
      uint64_t lst_entries = 0, label_pairs = 0, nz_u2 = 0, nz_u3u4 = 0;
      uint64_t acc_calls = 0, acc_flops = 0, acc_cols = 0, acc_m1 = 0;
      uint64_t blocks = 0, pairs = 0;
      uint64_t distinct_irr_lst = 0, distinct_irr = 0;
      uint64_t tensors_visited = 0, unify_ok = 0, branches = 0, active = 0;
      std::unordered_set<uint64_t> seen_irr_lst, seen_irr;
    } stats;
    static uint64_t pack_irr(const U3xU4::irrep& r)
    {
      return (uint64_t(uint8_t(r.lam())) << 56) | (uint64_t(uint8_t(r.mu())) << 48) |
             (uint64_t(uint8_t(r.P1())) << 40) | (uint64_t(uint8_t(r.P2())) << 32) |
             (uint64_t(uint8_t(r.P3())) << 24);
    }
#endif

    // Reusable scratch buffers for cache-miss builds and M > 1 GEMM output.
    std::vector<int32_t> col_map;
    std::vector<WActiveCol> touched_cols;
    std::vector<double> w_buf;
    std::vector<double> t4_buf;
    std::vector<double> delta_buf;

    void set_block(uint32_t blk)
    {
      if (blk != cur_block)
      {
#ifdef SAM_ME_STATS
        stats.blocks++;
        stats.seen_irr_lst.clear();
        stats.seen_irr.clear();
#endif
        map.clear();
        entries.resize(1);
        cached_doubles = 0;
        u3so3_ids.clear();
        u4su2su2_ids.clear();
        u3_vals.clear();
        u4_vals.clear();
        comp_map.clear();
        comp_pairs.clear();
        cur_block = blk;
      }
    }

    // index of the U3 -> SO(3) coefficient in u3_vals, or kNoCoeff when it
    // vanishes:
    template <class U3DB>
    uint32_t get_u3so3_id(U3DB& db, int a, int b, int c, int d, int e, int f,
                          int g, int h, int i)
    {
      const U3SO3Key k{static_cast<uint8_t>(a), static_cast<uint8_t>(b),
                       static_cast<uint8_t>(c), static_cast<uint8_t>(d),
                       static_cast<uint8_t>(e), static_cast<uint8_t>(f),
                       static_cast<uint8_t>(g), static_cast<uint8_t>(h),
                       static_cast<uint8_t>(i)};
      if (auto it = u3so3_ids.find(k); it != u3so3_ids.end())
        return it->second;
      auto v = db.get_U3SO3(a, b, c, d, e, f, g, h, i);
      uint32_t id = kNoCoeff;
      if (!v.empty())
      {
        id = static_cast<uint32_t>(u3_vals.size());
        u3_vals.push_back(std::move(v));
      }
      u3so3_ids.emplace(k, id);
      return id;
    }

    // index of the U4 -> SU(2) x SU(2) coefficient in u4_vals, or kNoCoeff
    // when it vanishes:
    template <class U4DB>
    uint32_t get_u4su2su2_id(U4DB& db, int a, int b, int c, int d, int e,
                             int f, int g, int h, int i, int j, int k, int l,
                             int m, int n, int o)
    {
      const U4SU2SU2Key key{static_cast<uint8_t>(a), static_cast<uint8_t>(b),
                            static_cast<uint8_t>(c), static_cast<uint8_t>(d),
                            static_cast<uint8_t>(e), static_cast<uint8_t>(f),
                            static_cast<uint8_t>(g), static_cast<uint8_t>(h),
                            static_cast<uint8_t>(i), static_cast<uint8_t>(j),
                            static_cast<uint8_t>(k), static_cast<uint8_t>(l),
                            static_cast<uint8_t>(m), static_cast<uint8_t>(n),
                            static_cast<uint8_t>(o)};
      if (auto it = u4su2su2_ids.find(key); it != u4su2su2_ids.end())
        return it->second;
      auto v = db.get_U4SU2SU2(a, b, c, d, e, f, g, h, i, j, k, l, m, n, o);
      uint32_t id = kNoCoeff;
      if (!v.empty())
      {
        id = static_cast<uint32_t>(u4_vals.size());
        u4_vals.push_back(std::move(v));
      }
      u4su2su2_ids.emplace(key, id);
      return id;
    }

    // Surviving label pairs of the component (irr; LL, SS, TT) in this block,
    // as a range [first, last) of comp_pairs (built on first use).
    template <class CGCs, class Racah9, class U3DB, class U4DB, class LabelsVec>
    std::pair<uint32_t, uint32_t> component_pairs(
        const U3xU4::irrep& bra_irr, const U3xU4::irrep& ket_irr,
        const U3xU4::irrep& irr, int LL, int SS, int TT,
        uint32_t bra_lbl_id, uint32_t ket_lbl_id,
        const LabelsVec& bra_labels, const LabelsVec& ket_labels,
        double cgcJ,
        int ket_JJ, int JJ_opt, int bra_JJ,
        int ket_MMT, int MMT_opt, int bra_MMT,
        CGCs& cgcs, Racah9& racah9,
        U3DB& wigU3SO3db, U4DB& wigU4SU2SU2db)
    {
      const CompKey key{pack_component(irr, LL, SS, TT), bra_lbl_id,
                        ket_lbl_id};
      if (auto it = comp_map.find(key); it != comp_map.end())
        return it->second;

      const uint32_t first = static_cast<uint32_t>(comp_pairs.size());
      for (size_t bi = 0; bi < bra_labels.size(); ++bi)
      {
        const auto& bra_label = bra_labels[bi];
        const int bra_LL = bra_label[1];
        const int bra_SS = bra_label[3];
        const int bra_TT = bra_label[4];

        for (size_t ki = 0; ki < ket_labels.size(); ++ki)
        {
          const auto& ket_label = ket_labels[ki];
          const int ket_LL = ket_label[1];
          const int ket_SS = ket_label[3];
          const int ket_TT = ket_label[4];

          const double cgcT =
              cgcs.get({ket_TT, TT, bra_TT, ket_MMT, MMT_opt, bra_MMT});
          const double cgcU2 =
              cgcJ * cgcT *
              racah9.get({ket_LL, ket_SS, ket_JJ,
                          LL, SS, JJ_opt,
                          bra_LL, bra_SS, bra_JJ});
#ifdef SAM_ME_STATS
          stats.label_pairs++;
#endif
          if (std::fabs(cgcU2) < 1e-12) continue;
#ifdef SAM_ME_STATS
          stats.nz_u2++;
#endif

          const uint32_t u3_id = get_u3so3_id(wigU3SO3db,
              ket_irr.lam(), ket_irr.mu(), ket_LL / 2,
              irr.lam(), irr.mu(), LL / 2,
              bra_irr.lam(), bra_irr.mu(), bra_LL / 2);
          if (u3_id == kNoCoeff) continue;

          const uint32_t u4_id = get_u4su2su2_id(wigU4SU2SU2db,
              ket_irr.P1(), ket_irr.P2(), ket_irr.P3(), ket_SS, ket_TT,
              irr.P1(), irr.P2(), irr.P3(), SS, TT,
              bra_irr.P1(), bra_irr.P2(), bra_irr.P3(), bra_SS, bra_TT);
          if (u4_id == kNoCoeff) continue;
#ifdef SAM_ME_STATS
          stats.nz_u3u4++;
#endif

          comp_pairs.push_back({static_cast<uint32_t>(bi),
                                static_cast<uint32_t>(ki), u3_id, u4_id,
                                cgcU2});
        }
      }

      const std::pair<uint32_t, uint32_t> range{
          first, static_cast<uint32_t>(comp_pairs.size())};
      comp_map.emplace(key, range);
      return range;
    }

    // Evict between tensors (never mid-tensor) so entry IDs collected during
    // a tensor's branch pre-filter remain valid through compute_RMEs_stream().
    void maybe_evict()
    {
      if (cached_doubles > kMaxCachedDoubles)
      {
        map.clear();
        entries.resize(1);
        cached_doubles = 0;
      }
    }

    const WEntry& entry(uint32_t id) const { return entries[id]; }

    template <class CGCs, class Racah9, class U3DB, class U4DB, class LabelsVec,
              class StrengthsList>
    uint32_t get_or_build_id(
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
#ifdef SAM_ME_STATS
      stats.w_calls++;
#endif
      if (auto it = map.find(key); it != map.end())
        return it->second;
#ifdef SAM_ME_STATS
      stats.w_miss++;
      if (stats.seen_irr.insert(pack_irr(irr)).second) stats.distinct_irr++;
#endif

      const size_t K = tensor_amax * rhomax * etamax;
      const size_t pq_size = bra_dim * ket_dim;
      if (col_map.size() < pq_size) col_map.assign(pq_size, -1);
      touched_cols.clear();
      w_buf.clear();

      for (const auto& [kmax, LL, zmax, SS, TT, strengths] : LLSSTTstrengths)
      {
#ifdef SAM_ME_STATS
        stats.lst_entries++;
        if (stats.seen_irr_lst.insert(pack_irr(irr) | (uint64_t(uint8_t(LL)) << 16) |
                                      (uint64_t(uint8_t(SS)) << 8) | uint64_t(uint8_t(TT))).second)
          stats.distinct_irr_lst++;
#endif
        const double* s_ptr = nullptr;
        if constexpr (requires { strengths->data(); })
          s_ptr = strengths->data();
        else
          s_ptr = strengths.data();

        const auto [first, last] = component_pairs(
            bra_irr, ket_irr, irr, LL, SS, TT, bra_lbl_id, ket_lbl_id,
            bra_labels, ket_labels, cgcJ, ket_JJ, JJ_opt, bra_JJ,
            ket_MMT, MMT_opt, bra_MMT,
            cgcs, racah9, wigU3SO3db, wigU4SU2SU2db);

        for (uint32_t c = first; c < last; ++c)
        {
          const LabelPairCoeff& lp = comp_pairs[c];
          const auto& bra_label = bra_labels[lp.bra_li];
          const size_t bra_kmax = static_cast<size_t>(bra_label[0]);
          const size_t bra_zmax = static_cast<size_t>(bra_label[2]);
          const size_t bra_off = static_cast<size_t>(bra_label[5]);
          const auto& ket_label = ket_labels[lp.ket_li];
          const size_t ket_kmax = static_cast<size_t>(ket_label[0]);
          const size_t ket_zmax = static_cast<size_t>(ket_label[2]);
          const size_t ket_off = static_cast<size_t>(ket_label[5]);
          const double cgcU2 = lp.cgcU2;

          // cgcU3(ket_k, k, bra_k, rho) and cgcU4(ket_z, z, bra_z, eta),
          // row-major:
          const auto& U3 = u3_vals[lp.u3_id];
          const auto& U4 = u4_vals[lp.u4_id];
          assert(U3.kappaAmax() == ket_kmax && U3.kappaBmax() == kmax &&
                 U3.kappaCmax() == bra_kmax && U3.rhomax() == rhomax);
          assert(U4.zetaAmax() == ket_zmax && U4.zetaBmax() == zmax &&
                 U4.zetaCmax() == bra_zmax && U4.etamax() == etamax);
          const double* c3_ptr = U3.data().data();
          const double* c4_ptr = U4.data().data();
          const size_t c3_s_bk = rhomax;
          const size_t c3_s_k = bra_kmax * c3_s_bk;
          const size_t c3_s_kk = static_cast<size_t>(kmax) * c3_s_k;
          const size_t c4_s_bz = etamax;
          const size_t c4_s_z = bra_zmax * c4_s_bz;
          const size_t c4_s_kz = static_cast<size_t>(zmax) * c4_s_z;

          // Step 1: contract z -> t4[tensor_a, k, ket_z, bra_z, eta]
          const size_t t4_stride_kz = bra_zmax * etamax;
          const size_t t4_stride_ak = ket_zmax * t4_stride_kz;
          const size_t ak_max = tensor_amax * static_cast<size_t>(kmax);
          const size_t t4_need = ak_max * t4_stride_ak;
          if (t4_buf.size() < t4_need) t4_buf.resize(t4_need);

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
                    const double* c4_row = c4_ptr + ket_z * c4_s_kz +
                                           z * c4_s_z + bra_z * c4_s_bz;
                    for (size_t eta = 0; eta < etamax; ++eta)
                      t4_row[eta] += sc * c4_row[eta];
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
              // cgcU3(ket_k, k, bra_k, rho) = c3_kb[k * c3_s_k + rho]
              const double* c3_kb = c3_ptr + ket_k * c3_s_kk + bra_k * c3_s_bk;
              bool any_c3 = false;
              for (size_t k = 0; k < static_cast<size_t>(kmax) && !any_c3; ++k)
                for (size_t rho = 0; rho < rhomax; ++rho)
                  if (c3_kb[k * c3_s_k + rho] != 0.0) { any_c3 = true; break; }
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
                      const double c3 = c3_kb[k * c3_s_k + rho];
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

      if (touched_cols.empty())
      {
#ifdef SAM_ME_STATS
        stats.w_empty++;
#endif
        map.emplace(key, kEmptyWId);
        return kEmptyWId;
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

      if (entry.cols.empty())
      {
        map.emplace(key, kEmptyWId);
        return kEmptyWId;
      }

      cached_doubles += entry.data.size();
      const uint32_t id = static_cast<uint32_t>(entries.size());
      entries.push_back(std::move(entry));
      map.emplace(key, id);
      return id;
    }

    // Accumulate MEs += phase * R * W^T directly from a streaming RmeStepBuf
    // (row-major [(bra_amax * ket_amax) x K]) with zero copy or negation buffer.
    inline void accumulate_buf(const RmeStepBuf& fin, int8_t phase,
                               const WEntry& W,
                               size_t bra_amax, size_t bra_dim,
                               size_t ket_amax, size_t ket_dim,
                               double* MEs)
    {
      const size_t N = W.cols.size();
      if (N == 0) return;

      const size_t K = W.K;
      const size_t M = bra_amax * ket_amax;
#ifdef SAM_ME_STATS
      stats.acc_calls++;
      stats.acc_flops += M * K * N;
      stats.acc_cols += N;
      if (M == 1) stats.acc_m1++;
#endif
      assert(fin.a0 * fin.rho * fin.eta == K);
      assert(fin.af == bra_amax && fin.ai == ket_amax);

      const double* r_ptr = fin.data.data();
      const double* w_ptr = W.data.data();
      const WActiveCol* cols = W.cols.data();
      const double sgn = static_cast<double>(phase);

      // Common fast path (~99% of calls): bra_amax == ket_amax == 1.
      if (M == 1)
      {
        if (K == 1)
        {
          const double r0 = sgn * r_ptr[0];
          for (size_t c = 0; c < N; ++c)
            MEs[cols[c].pq] += r0 * w_ptr[c];
        }
        else if (K == 2)
        {
          const double r0 = sgn * r_ptr[0], r1 = sgn * r_ptr[1];
          for (size_t c = 0; c < N; ++c)
            MEs[cols[c].pq] += r0 * w_ptr[2 * c] + r1 * w_ptr[2 * c + 1];
        }
        else if (K == 3)
        {
          const double r0 = sgn * r_ptr[0], r1 = sgn * r_ptr[1],
                       r2 = sgn * r_ptr[2];
          for (size_t c = 0; c < N; ++c)
            MEs[cols[c].pq] += r0 * w_ptr[3 * c] + r1 * w_ptr[3 * c + 1] +
                               r2 * w_ptr[3 * c + 2];
        }
        else if (K == 4)
        {
          const double r0 = sgn * r_ptr[0], r1 = sgn * r_ptr[1],
                       r2 = sgn * r_ptr[2], r3 = sgn * r_ptr[3];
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
            MEs[cols[c].pq] += sgn * s;
          }
        }
        return;
      }

      // Multi-multiplicity path (M > 1): Delta[M x N] = R[M x K] * W[N x K]^T.
      if (delta_buf.size() < M * N) delta_buf.resize(M * N);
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
      if (phase > 0)
      {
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
      else
      {
        for (size_t bra_a = 0; bra_a < bra_amax; ++bra_a)
        {
          const size_t i_base = bra_a * bra_dim;
          for (size_t ket_a = 0; ket_a < ket_amax; ++ket_a)
          {
            const size_t j_base = ket_a * ket_dim;
            const double* d_row =
                delta_buf.data() + (bra_a * ket_amax + ket_a) * N;
            for (size_t c = 0; c < N; ++c)
              MEs[(i_base + cols[c].p) * C + (j_base + cols[c].q)] -= d_row[c];
          }
        }
      }
    }
  };

  // Deduplicate basis.decomposition() tables into compact uint32_t IDs so the
  // block-local W cache key stays exact even under per-hw SS/TT truncations.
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

  // Accumulate all connected tensors for one (bra, ket) irrep pair into the
  // flat row-major block MEs[(bra_amax * bra_dim) x (ket_amax * ket_dim)]
  // using zero-copy UnifiedShareGammas, per-thread SingleRmeThreadCache, and
  // block-local WBlockCache (direct dot product for M = 1, Eigen GEMM for
  // M > 1). Pre-filters surviving branches through WBlockCache BEFORE running
  // compute_RMEs_stream() so branches with vanishing subgroup weight skip RME
  // evaluation entirely.
  template <typename TensorType, class LabelsVec,
            class CGCs, class Racah9, class U3DB, class U4DB>
  inline void accumulate_pair_tensors(
      const std::vector<TensorType>& tensors,
      const std::vector<size_t>& tensors2,
      const TensorShellInfo& tensor_shell_info,
      uint8_t max_first_shell,
      const ManyNucleonBasis::Irrep& ubra,
      const ManyNucleonBasis::Irrep& uket,
      const U3xU4::irrep& bra_irr,
      const U3xU4::irrep& ket_irr,
      uint32_t bra_lbl_id, uint32_t ket_lbl_id,
      const LabelsVec& bra_labels, size_t bra_amax, size_t bra_dim,
      const LabelsVec& ket_labels, size_t ket_amax, size_t ket_dim,
      double cgcJ,
      int ket_JJ, int JJ_opt, int bra_JJ,
      int ket_MMT, int MMT_opt, int bra_MMT,
      const U3xU4::Table_gelfand& gelfand_labels,
      U3xU4::RME_db& RMEdb,
      CGCs& cgcs, Racah9& racah9,
      U3DB& wigU3SO3db, U4DB& wigU4SU2SU2db,
      U3xU4::UnifiedShareGammas& uT_view,
      U3xU4::SingleRmeThreadCache& single_rme_cache,
      U3xU4::RmeComputeScratch& rme_scratch,
      U3xU4::WBlockCache& w_cache,
      double* MEs)
  {
    struct StreamCtx
    {
      WBlockCache* w_cache;
      const ActiveBranch* active;
      size_t bra_amax, bra_dim, ket_amax, ket_dim;
      double* MEs;
    };

    auto on_branch = [](void* raw, size_t active_idx,
                        const RmeStepBuf& fin, int8_t phase)
    {
      auto* ctx = static_cast<StreamCtx*>(raw);
      ctx->w_cache->accumulate_buf(
          fin, phase, ctx->w_cache->entry(ctx->active[active_idx].w_id),
          ctx->bra_amax, ctx->bra_dim, ctx->ket_amax, ctx->ket_dim, ctx->MEs);
    };

    const size_t n_omega = ubra.omega.size();

    for (const auto& tensor_id : tensors2)
    {
      if (tensor_shell_info.first_shell[tensor_id] > max_first_shell) continue;
      const auto& tensor = tensors[tensor_id];
      const uint32_t branch_base = tensor_shell_info.branch_offset[tensor_id];
      const uint32_t* branch_perm =
          tensor_shell_info.branch_perm.data() + branch_base;

      ASM_TIC(_t_unify);
      const bool ok = uT_view.unify(tensor, ubra, uket, /*prevalidated=*/true,
                                    branch_perm);
      ASM_TOC(unify, _t_unify);
#ifdef SAM_ME_STATS
      w_cache.stats.tensors_visited++;
#endif
      if (!ok) continue;
#ifdef SAM_ME_STATS
      w_cache.stats.unify_ok++;
      w_cache.stats.branches += uT_view.n_branches();
#endif

      // Pre-filter surviving branches against WBlockCache before computing RMEs.
      w_cache.maybe_evict();
      uT_view.active_branches.clear();
      {
#ifdef TIME_ASSEMBLY
        AsmScope _sw(g_asm_prof[ASM_TID].work);
#endif
        const size_t n_br = uT_view.n_branches();
        for (size_t b = 0; b < n_br; ++b)
        {
          const uint32_t orig_idx = uT_view.surviving_omega_idx[b];
          const auto& irr = uT_view.terminal_irrep(orig_idx);
          const size_t tensor_amax =
              tensor_shell_info.branch_amax[branch_base + orig_idx];
          const size_t rhomax =
              (n_omega > 0)
                  ? static_cast<size_t>(uT_view.branch_rho_acbd(b, n_omega - 1))
                  : static_cast<size_t>(
                        u3::Rho(ket_irr.u3(), irr.u3(), bra_irr.u3()));
          const size_t etamax =
              (n_omega > 0)
                  ? static_cast<size_t>(uT_view.branch_eta_acbd(b, n_omega - 1))
                  : static_cast<size_t>(
                        u4::Eta(ket_irr.u4(), irr.u4(), bra_irr.u4()));

          const auto& LLSSTTstrengths = [&]() -> const auto&
          {
            if constexpr (std::is_same_v<TensorType,
                                         MultiShellTensor_ShareGammas_phys>)
              return tensor.Omegas_LLSSTTstrengths()[orig_idx].second;
            else
              return tensor.LLSSTTstrengths();
          }();

          const uint32_t w_id = w_cache.get_or_build_id(
              static_cast<uint32_t>(tensor_id), orig_idx,
              bra_lbl_id, ket_lbl_id,
              bra_irr, ket_irr, irr,
              bra_labels, bra_dim, ket_labels, ket_dim,
              tensor_amax, rhomax, etamax, LLSSTTstrengths,
              cgcJ, ket_JJ, JJ_opt, bra_JJ,
              ket_MMT, MMT_opt, bra_MMT,
              cgcs, racah9, wigU3SO3db, wigU4SU2SU2db);

          if (w_id != WBlockCache::kEmptyWId)
            uT_view.active_branches.push_back(
                {static_cast<uint32_t>(b), w_id});
        }
      }

#ifdef SAM_ME_STATS
      w_cache.stats.active += uT_view.active_branches.size();
#endif
      if (uT_view.active_branches.empty()) continue;

      StreamCtx sctx{&w_cache, uT_view.active_branches.data(),
                     bra_amax, bra_dim, ket_amax, ket_dim, MEs};

      ASM_TIC(_t_rme);
      uT_view.compute_RMEs_stream(ubra, uket, gelfand_labels, RMEdb,
                                  uT_view.active_branches.data(),
                                  uT_view.active_branches.size(),
                                  on_branch, &sctx, &single_rme_cache,
                                  &rme_scratch);
      ASM_TOC(rme, _t_rme);
    }
  }
} // namespace U3xU4
