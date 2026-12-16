#pragma once

// Block-local subgroup coupling cache and matrix-element accumulator shared by
// all square and rectangular MatrixElements_* builders.
//
// A connected (bra, ket) irrep pair receives, from every surviving coupling
// branch of every connected tensor,
//
//   MEs[(bra_a, ket_a), (p, q)] +=
//     sum_{L, S, T} sum_{a0, k, z, rho, eta} R[(bra_a, ket_a), (a0, rho, eta)]
//         * strengths_{LST}(a0, k, z) * C_{LST}[(p, q), (k, z, rho, eta)]
//
// with the subgroup coupling block
//
//   C_{LST}[(p, q), (k, z, rho, eta)] =
//     cgcU2 * cgcU3(ket_k, k, bra_k, rho) * cgcU4(ket_z, z, bra_z, eta),
//   cgcU2 = cgcJ * cgcT * Fano,
//
// where p = (bra label, bra_k, bra_z) and q = (ket label, ket_k, ket_z). C
// depends only on the tensor component c = (terminal irrep irr; LL, SS, TT)
// and on the terminal-irrep block (bra_irr, ket_irr) with its label sets --
// not on the tensor, nor on bra_id or ket_id. So, per block, each component's
// C is built once (WBlockCache::get_component).
//
// Depending on the pair's subgroup block size pq_size = bra_dim * ket_dim,
// accumulate_pair_tensors() chooses the cheaper contraction path:
//
//   1. Small-column path (pq_size <= kDirectWMaxPQ, e.g. J=0 or T-truncated
//      blocks where active columns per branch are ~1-8): fold each branch's
//      strengths directly with its cached C_c entries into a compact flat-pool
//      W[(p, q), (a0, rho, eta)] cached per (tensor_id, orig_idx, bra_lbl_id,
//      ket_lbl_id), and stream MEs += phase * R * W^T directly in one call.
//
//   2. Large-column path (pq_size > kDirectWMaxPQ, where folding per-branch W
//      would redo large column loops): cache each branch's surviving component
//      list (c_id, strengths) once per block in branch_map, accumulate RMEs
//      into per-pair component vectors
//
//        Y_c[(bra_a, ket_a), (k, z, rho, eta)] += phase * R * strengths_c
//
//      (WBlockCache::accumulate_y), and contract MEs += Y_c * C_c^T once per
//      component at the end of the pair (WBlockCache::flush_pair).
//
// Both paths share accumulate_block() (direct dot products for M = 1, Eigen
// GEMM for M > 1), and branches whose components all vanish skip RME
// evaluation.
//
// Instantiated per thread inside #pragma omp parallel (not thread_local) so
// memory is freed immediately on parallel-region exit and separate operator
// calls never alias.

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef USE_OPENMP
#include <omp.h>
#endif

#include <Eigen/Dense>
#include <boost/container_hash/hash.hpp>
#include <boost/unordered/unordered_flat_map.hpp>

#include <RME.h>
#include <SharedCoeffs.h>
#include <U3SO3xU3SO3.h>
#include <U4SU2SU2xU4SU2SU2.h>
#include <U3xU4MultiShellTensorsME_helpers.h>
#include <U3xU4UnifiedShareGammas.h>

namespace U3xU4
{
  struct WActiveCol
  {
    uint16_t p;  // bra subgroup index in [0, bra_dim)
    uint16_t q;  // ket subgroup index in [0, ket_dim)
    uint32_t pq; // p * ket_dim + q (direct MEs index when bra_amax == ket_amax == 1)
  };
  static_assert(sizeof(WActiveCol) == 8);

  // Subgroup coupling block C of one tensor component, stored in flat
  // block-local pools (c_cols_pool / c_data_pool; zero per-component heap
  // allocations and zero pre-filter over-reservation).
  struct CEntry
  {
    uint32_t col_off = 0;
    uint32_t col_cnt = 0;
    uint32_t data_off = 0;
    uint32_t K = 0; // kmax * zmax * rhomax * etamax
    uint16_t kmax = 0;
    uint16_t zmax = 0;
    uint16_t rhomax = 0;
    uint16_t etamax = 0;
  };
  static_assert(sizeof(CEntry) == 24);

  // Pre-folded branch weight W[(p, q), (a0, rho, eta)] for small-column pairs
  // (bra_dim * ket_dim <= kDirectWMaxPQ), built from CEntry into flat
  // block-local pools (zero per-entry heap allocations).
  struct WEntry
  {
    uint32_t col_off = 0;
    uint32_t col_cnt = 0;
    uint32_t data_off = 0;
    uint32_t K = 0; // tensor_amax * rhomax * etamax
  };

  struct WBlockCache
  {
    uint32_t cur_block = 0xFFFFFFFFu;

    // Thread-scaled pool caps (initialized in constructor so total cache RAM
    // across all OpenMP threads stays bounded). Evictions trigger at half cap
    // so std::vector geometric growth never doubles past the cap.
    size_t max_w_doubles = 4'000'000;
    size_t max_w_entries = 250'000;
    size_t max_c_doubles = 8'000'000;
    size_t max_branch_entries = 250'000;

    WBlockCache()
    {
      int nt = 1;
#ifdef USE_OPENMP
      nt = std::max(1, omp_get_num_threads());
#endif
      max_w_doubles = std::clamp<size_t>(
          16'000'000 / static_cast<size_t>(nt), 500'000, 4'000'000);
      max_c_doubles = std::clamp<size_t>(
          32'000'000 / static_cast<size_t>(nt), 1'000'000, 8'000'000);
      const size_t entry_div = std::max<size_t>(1, static_cast<size_t>(nt) / 4);
      max_w_entries = std::clamp<size_t>(250'000 / entry_div, 32'768, 250'000);
      max_branch_entries =
          std::clamp<size_t>(250'000 / entry_div, 32'768, 250'000);
    }

    // Block-local U3->SO(3) and U4->SU(2)xSU(2) Wigner coupling caches
    // (explicit per-thread members, zero emulated-TLS overhead, cleared on
    // block change and freed on parallel-region exit). Storing SharedCoeffs
    // (16 B) instead of U3SO3/U4SU2SU2 wrappers (64 B) drops the unused 48 B
    // NDIndex4 from every cached entry.
    struct U3SO3Key
    {
      uint32_t w0;
      uint32_t w1;
      uint8_t b8;
      uint8_t pad0 = 0, pad1 = 0, pad2 = 0;
      bool operator==(const U3SO3Key&) const = default;
    };
    static_assert(sizeof(U3SO3Key) == 12);

    struct U3SO3KeyHash
    {
      using is_avalanching = void;

      size_t operator()(const U3SO3Key& k) const noexcept
      {
        const uint64_t a = (uint64_t(k.w0) << 32) | k.w1;
        return static_cast<size_t>(rme_detail::mix64(
            a ^ (uint64_t(k.b8) * 0x9e3779b97f4a7c15ULL)));
      }
    };

    struct U4SU2SU2Key
    {
      uint32_t w0, w1, w2, w3;
      bool operator==(const U4SU2SU2Key&) const = default;
    };
    static_assert(sizeof(U4SU2SU2Key) == 16);

    struct U4SU2SU2KeyHash
    {
      using is_avalanching = void;

      size_t operator()(const U4SU2SU2Key& k) const noexcept
      {
        const uint64_t a = (uint64_t(k.w0) << 32) | k.w1;
        const uint64_t b = (uint64_t(k.w2) << 32) | k.w3;
        return static_cast<size_t>(
            rme_detail::mix64(rme_detail::mix64(a) ^ b));
      }
    };

    static constexpr uint32_t kNoCoeff = 0xFFFFFFFFu; // vanishing coefficient
    boost::unordered_flat_map<U3SO3Key, uint32_t, U3SO3KeyHash> u3so3_ids;
    boost::unordered_flat_map<U4SU2SU2Key, uint32_t, U4SU2SU2KeyHash>
        u4su2su2_ids;
    std::vector<utils::SharedCoeffs> u3_vals;
    std::vector<utils::SharedCoeffs> u4_vals;

    // Tiny L1-resident direct-mapped per-thread caches for isospin CGC and
    // scalar-operator (JJ_opt == 0) Fano-9j values, avoiding GCC macOS
    // emulated-TLS (__emutls_get_address) and flat-map probes in SO3_CGC /
    // SO3_Fano / SO3_Racah. Lazily allocated on first miss (4 KiB + 16 KiB)
    // and valid across blocks since values depend only on angular momenta.
    struct DirectCacheSlot
    {
      uint64_t tag = std::numeric_limits<uint64_t>::max();
      double val = 0.0;
    };
    static_assert(sizeof(DirectCacheSlot) == 16);
    static constexpr size_t kCgcTCacheSize = 256;
    static constexpr size_t kFano0CacheSize = 1024;
    std::unique_ptr<DirectCacheSlot[]> cgc_t_cache;
    std::unique_ptr<DirectCacheSlot[]> fano0_cache;

    // Components (terminal irrep irr; LL, SS, TT) between the bra and ket
    // label sets, numbered per block. Id 0 is a permanent sentinel for a
    // component whose C vanishes.
    struct CompKey
    {
      uint64_t irr_lst; // bytes (lam, mu, P1, P2, P3, LL, SS, TT)
      uint32_t bra_lbl_id;
      uint32_t ket_lbl_id;
      bool operator==(const CompKey&) const = default;
    };

    struct CompKeyHash
    {
      using is_avalanching = void;

      size_t operator()(const CompKey& k) const noexcept
      {
        const uint64_t b = (uint64_t(k.bra_lbl_id) << 32) | k.ket_lbl_id;
        return static_cast<size_t>(
            rme_detail::mix64(rme_detail::mix64(k.irr_lst) ^ b));
      }
    };

    static constexpr uint32_t kEmptyComp = 0;
    boost::unordered_flat_map<CompKey, uint32_t, CompKeyHash> comp_map;
    std::vector<CEntry> c_entries{1};
    std::vector<WActiveCol> c_cols_pool;
    std::vector<double> c_data_pool;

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

    // Per-pair component vectors Y_c, stored at y_off[c] in y_buf (-1 when
    // component c has not been touched in the current pair).
    std::vector<double> y_buf;
    std::vector<int32_t> y_off{-1};
    std::vector<uint32_t> y_touched;

    // Per-block branch cache key: fixes both the surviving component list
    // (large-pq Y_c path) and the folded W entry (small-pq direct-W path).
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
      using is_avalanching = void;

      size_t operator()(const WKey& k) const noexcept
      {
        const uint64_t a = (uint64_t(k.tensor_id) << 32) | k.orig_idx;
        const uint64_t b = (uint64_t(k.bra_lbl_id) << 32) | k.ket_lbl_id;
        return static_cast<size_t>(
            rme_detail::mix64(rme_detail::mix64(a) ^ b));
      }
    };

    // Pairs with bra_dim * ket_dim <= kDirectWMaxPQ fold strengths into W
    // directly; larger pairs accumulate per-component Y_c and flush once.
    static constexpr size_t kDirectWMaxPQ = 16;

    // Large-pq per-block branch cache: WKey -> span [first, last) in `items`.
    // Index 0 is a permanent sentinel for a branch whose components all vanish.
    static constexpr uint32_t kEmptyBranch = 0;
    struct BranchItem
    {
      uint32_t c_id;
      const double* strengths; // [tensor_a][k][z]
    };
    boost::unordered_flat_map<WKey, uint32_t, WKeyHash> branch_map;
    std::vector<BranchItem> items;
    std::vector<std::pair<uint32_t, uint32_t>> branch_items{{0, 0}};

    // Small-pq per-block folded W cache: WKey -> index in `w_entries` backed
    // by flat pools w_cols_pool / w_data_pool (0 = kEmptyWId sentinel).
    static constexpr uint32_t kEmptyWId = 0;
    boost::unordered_flat_map<WKey, uint32_t, WKeyHash> w_map;
    std::vector<WEntry> w_entries{1};
    std::vector<WActiveCol> w_cols_pool;
    std::vector<double> w_data_pool;
    std::vector<WActiveCol> w_touched_cols;
    std::vector<double> w_buf;

    // Per-block tensor live-branch cache: maps (tensor_id, bra_lbl_id,
    // ket_lbl_id) -> contiguous span in live_{w,b}_pool of branches passing
    // terminal (Rho > 0, Eta > 0) and non-empty WBlockCache handle.
    struct TensorLiveKey
    {
      uint32_t tensor_id;
      uint32_t bra_lbl_id;
      uint32_t ket_lbl_id;
      bool operator==(const TensorLiveKey&) const = default;
    };

    struct TensorLiveKeyHash
    {
      using is_avalanching = void;

      size_t operator()(const TensorLiveKey& k) const noexcept
      {
        const uint64_t a = (uint64_t(k.tensor_id) << 32) | k.bra_lbl_id;
        return static_cast<size_t>(
            rme_detail::mix64(rme_detail::mix64(a) ^ uint64_t(k.ket_lbl_id)));
      }
    };

    struct LiveSpan
    {
      uint32_t off = 0;
      uint32_t cnt = 0;
    };

    boost::unordered_flat_map<TensorLiveKey, LiveSpan, TensorLiveKeyHash>
        tensor_live_w_map;
    std::vector<LiveBranch> live_w_pool;
    uint64_t w_epoch = 1;

    boost::unordered_flat_map<TensorLiveKey, LiveSpan, TensorLiveKeyHash>
        tensor_live_b_map;
    std::vector<LiveBranch> live_b_pool;
    uint64_t c_epoch = 1;

    static LiveBranch make_live_branch(uint32_t orig_idx, uint32_t handle,
                                       uint16_t rhomax, uint16_t etamax,
                                       std::span<const OmegaElement> om) noexcept
    {
      LiveBranch lb{};
      lb.orig_idx = orig_idx;
      lb.handle = handle;
      lb.rhomax = rhomax;
      lb.etamax = etamax;
      const size_t n_om = om.size();
      lb.n_om = static_cast<uint8_t>(std::min<size_t>(n_om, 255));
      const size_t n_copy = std::min<size_t>(n_om, 3);
      for (size_t m = 0; m < n_copy; ++m)
      {
        const auto& u = om[m].u3u4();
        lb.om[m][0] = static_cast<uint8_t>(u.lam());
        lb.om[m][1] = static_cast<uint8_t>(u.mu());
        lb.om[m][2] = static_cast<uint8_t>(u.P1());
        lb.om[m][3] = static_cast<uint8_t>(u.P2());
        lb.om[m][4] = static_cast<uint8_t>(u.P3());
      }
      return lb;
    }

    static bool same_om5(const uint8_t a[5], const uint8_t b[5]) noexcept
    {
      return a[0] == b[0] && a[1] == b[1] &&
             a[2] == b[2] && a[3] == b[3] && a[4] == b[4];
    }

    // Populate inline skip[0] and skip[1] in-place on live pool [off..off+cnt).
    static void fill_live_skips(LiveBranch* base, uint32_t cnt) noexcept
    {
      if (cnt == 0) return;
      if (cnt == 1)
      {
        base[0].skip[0] = 1;
        base[0].skip[1] = 1;
        return;
      }
      if (cnt > 65535) return;

      const uint8_t n_om = base[0].n_om;
      const uint16_t end_idx = static_cast<uint16_t>(cnt);
      base[cnt - 1].skip[0] = end_idx;
      base[cnt - 1].skip[1] = end_idx;

      if (n_om == 0)
      {
        for (uint32_t k = 0; k + 1 < cnt; ++k)
        {
          base[k].skip[0] = end_idx;
          base[k].skip[1] = end_idx;
        }
        return;
      }

      if (n_om == 1)
      {
        for (size_t k = cnt - 1; k-- > 0;)
        {
          const uint16_t k1 = static_cast<uint16_t>(k + 1);
          const uint16_t s0 =
              same_om5(base[k].om[0], base[k + 1].om[0]) ? base[k + 1].skip[0]
                                                         : k1;
          base[k].skip[0] = s0;
          base[k].skip[1] = k1;
        }
        return;
      }

      for (size_t k = cnt - 1; k-- > 0;)
      {
        const uint16_t k1 = static_cast<uint16_t>(k + 1);
        if (same_om5(base[k].om[0], base[k + 1].om[0]))
        {
          base[k].skip[0] = base[k + 1].skip[0];
          base[k].skip[1] =
              same_om5(base[k].om[1], base[k + 1].om[1]) ? base[k + 1].skip[1]
                                                         : k1;
        }
        else
        {
          base[k].skip[0] = k1;
          base[k].skip[1] = k1;
        }
      }
    }

#ifdef SAM_ME_STATS
    struct Stats
    {
      uint64_t blocks = 0, pairs = 0;
      uint64_t tensors_visited = 0, unify_ok = 0, branches = 0, active = 0;
      uint64_t comp_calls = 0, comps_built = 0, comps_empty = 0;
      uint64_t label_pairs = 0, nz_u2 = 0, nz_u3u4 = 0, c_cols = 0;
      uint64_t y_items = 0, y_flops = 0;
      uint64_t flush_calls = 0, flush_m1 = 0, flush_cols = 0, flush_flops = 0;
    } stats;
#endif

    // Reusable scratch buffers for single-column C builds, factored Y_c
    // contraction, and M > 1 GEMM output.
    std::vector<double> c_col_scratch;
    std::vector<double> y_core_scratch;
    std::vector<double> delta_buf;

    void clear_c_and_branch()
    {
      comp_map.clear();
      c_entries.resize(1);
      c_cols_pool.clear();
      c_data_pool.clear();
      y_off.assign(1, -1);
      branch_map.clear();
      items.clear();
      branch_items.resize(1);
      tensor_live_b_map.clear();
      live_b_pool.clear();
      ++c_epoch;
    }

    void clear_w()
    {
      w_map.clear();
      w_entries.resize(1);
      w_cols_pool.clear();
      w_data_pool.clear();
      tensor_live_w_map.clear();
      live_w_pool.clear();
      ++w_epoch;
    }

    void set_block(uint32_t blk)
    {
      if (blk != cur_block)
      {
#ifdef SAM_ME_STATS
        stats.blocks++;
#endif
        assert(y_touched.empty());
        u3so3_ids.clear();
        u4su2su2_ids.clear();
        u3_vals.clear();
        u4_vals.clear();
        clear_c_and_branch();
        clear_w();

        // Trim any outlier high-water capacity from an unusually large block.
        if (c_data_pool.capacity() > max_c_doubles)
        {
          std::vector<double>().swap(c_data_pool);
          std::vector<WActiveCol>().swap(c_cols_pool);
        }
        if (w_data_pool.capacity() > max_w_doubles)
        {
          std::vector<double>().swap(w_data_pool);
          std::vector<WActiveCol>().swap(w_cols_pool);
        }
        if (y_buf.capacity() > 1'000'000) std::vector<double>().swap(y_buf);
        if (delta_buf.capacity() > 1'000'000)
          std::vector<double>().swap(delta_buf);
        if (live_w_pool.capacity() > max_w_entries)
          std::vector<LiveBranch>().swap(live_w_pool);
        if (live_b_pool.capacity() > max_branch_entries)
          std::vector<LiveBranch>().swap(live_b_pool);

        cur_block = blk;
      }
    }

    // Evict small-pq W pool between tensors (never mid-tensor) so active
    // branch w_id handles stay valid through compute_RMEs_stream().
    // Threshold at max_w_doubles / 2 prevents std::vector 2x doubling past cap.
    // Returns true iff eviction occurred.
    bool maybe_evict_w()
    {
      if (w_data_pool.size() >= max_w_doubles / 2 ||
          w_map.size() >= max_w_entries ||
          live_w_pool.size() >= max_w_entries)
      {
        clear_w();
        if (w_data_pool.capacity() > max_w_doubles)
        {
          std::vector<double>().swap(w_data_pool);
          std::vector<WActiveCol>().swap(w_cols_pool);
        }
        return true;
      }
      return false;
    }

    // Evict component/branch caches cleanly between pairs (y_touched.empty()
    // guarantees no c_id or b_id handles are live).
    void maybe_evict_c()
    {
      assert(y_touched.empty());
      if (c_data_pool.size() >= max_c_doubles / 2 ||
          branch_map.size() >= max_branch_entries ||
          live_b_pool.size() >= max_branch_entries)
      {
        clear_c_and_branch();
        if (c_data_pool.capacity() > max_c_doubles)
        {
          std::vector<double>().swap(c_data_pool);
          std::vector<WActiveCol>().swap(c_cols_pool);
        }
      }
    }

    // index of the U3 -> SO(3) coefficient in u3_vals, or kNoCoeff when it
    // vanishes:
    template <class U3DB>
    uint32_t get_u3so3_id(U3DB& db, int a, int b, int c, int d, int e, int f,
                          int g, int h, int i)
    {
      const U3SO3Key k{
          rme_detail::pack4(static_cast<uint8_t>(a), static_cast<uint8_t>(b),
                            static_cast<uint8_t>(c), static_cast<uint8_t>(d)),
          rme_detail::pack4(static_cast<uint8_t>(e), static_cast<uint8_t>(f),
                            static_cast<uint8_t>(g), static_cast<uint8_t>(h)),
          static_cast<uint8_t>(i)};
      if (auto it = u3so3_ids.find(k); it != u3so3_ids.end())
        return it->second;
      auto v = db.get(a, b, c, d, e, f, g, h, i);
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
      const U4SU2SU2Key key{
          rme_detail::pack4(static_cast<uint8_t>(a), static_cast<uint8_t>(b),
                            static_cast<uint8_t>(c), static_cast<uint8_t>(d)),
          rme_detail::pack4(static_cast<uint8_t>(e), static_cast<uint8_t>(f),
                            static_cast<uint8_t>(g), static_cast<uint8_t>(h)),
          rme_detail::pack4(static_cast<uint8_t>(i), static_cast<uint8_t>(j),
                            static_cast<uint8_t>(k), static_cast<uint8_t>(l)),
          rme_detail::pack4(static_cast<uint8_t>(m), static_cast<uint8_t>(n),
                            static_cast<uint8_t>(o), 0u)};
      if (auto it = u4su2su2_ids.find(key); it != u4su2su2_ids.end())
        return it->second;
      auto v = db.get(a, b, c, d, e, f, g, h, i, j, k, l, m, n, o);
      uint32_t id = kNoCoeff;
      if (!v.empty())
      {
        id = static_cast<uint32_t>(u4_vals.size());
        u4_vals.push_back(std::move(v));
      }
      u4su2su2_ids.emplace(key, id);
      return id;
    }

    // Bit-exact isospin CGC lookup after integer triangle/projection/parity
    // pre-checks have passed.
    template <class CGCs>
    inline double get_cgc_t(CGCs& cgcs, int ket_TT, int TT, int bra_TT,
                            int ket_MMT, int MMT_opt, int bra_MMT)
    {
      if (ket_TT == 0 || TT == 0) return 1.0;
      if (bra_TT == 0)
      {
        const double sgn = (((ket_TT - ket_MMT) & 3) == 0) ? 1.0 : -1.0;
        return sgn / std::sqrt(static_cast<double>(ket_TT + 1));
      }
      const uint64_t tag =
          (uint64_t(static_cast<uint8_t>(ket_TT)) << 40) |
          (uint64_t(static_cast<uint8_t>(TT)) << 32) |
          (uint64_t(static_cast<uint8_t>(bra_TT)) << 24) |
          (uint64_t(static_cast<uint8_t>(static_cast<int8_t>(ket_MMT))) << 16) |
          (uint64_t(static_cast<uint8_t>(static_cast<int8_t>(MMT_opt))) << 8) |
          uint64_t(static_cast<uint8_t>(static_cast<int8_t>(bra_MMT)));
      if (!cgc_t_cache)
        cgc_t_cache = std::make_unique<DirectCacheSlot[]>(kCgcTCacheSize);
      auto& slot = cgc_t_cache[static_cast<size_t>(
          (tag * 0x9e3779b97f4a7c15ULL) >> 56)];
      if (slot.tag == tag) return slot.val;
      const double v =
          cgcs.get({ket_TT, TT, bra_TT, ket_MMT, MMT_opt, bra_MMT});
      slot.tag = tag;
      slot.val = v;
      return v;
    }

    // Bit-exact scalar-operator (JJ_opt == 0 -> LL == SS, ket_JJ == bra_JJ)
    // Fano-9j lookup backed by a 1024-entry direct-mapped L1 cache.
    template <class Racah9>
    inline double get_fano0(Racah9& racah9, int ket_LL, int ket_SS, int LL,
                            int bra_LL, int bra_SS, int bra_JJ)
    {
      if (LL == 0 || (ket_LL == 0 && ket_SS == 0)) return 1.0;
      const uint64_t tag =
          (uint64_t(static_cast<uint8_t>(ket_LL)) << 40) |
          (uint64_t(static_cast<uint8_t>(ket_SS)) << 32) |
          (uint64_t(static_cast<uint8_t>(LL)) << 24) |
          (uint64_t(static_cast<uint8_t>(bra_LL)) << 16) |
          (uint64_t(static_cast<uint8_t>(bra_SS)) << 8) |
          uint64_t(static_cast<uint8_t>(bra_JJ));
      if (!fano0_cache)
        fano0_cache = std::make_unique<DirectCacheSlot[]>(kFano0CacheSize);
      auto& slot = fano0_cache[static_cast<size_t>(
          (tag * 0x9e3779b97f4a7c15ULL) >> 54)];
      if (slot.tag == tag) return slot.val;
      const double v = racah9.get({ket_LL, ket_SS, bra_JJ,
                                   LL, LL, 0,
                                   bra_LL, bra_SS, bra_JJ});
      slot.tag = tag;
      slot.val = v;
      return v;
    }

    // Cold path for get_component(): builds CEntry on comp_map miss, keeping
    // the hot comp_map.find() lookup small and inlineable in callers.
    template <class CGCs, class Racah9, class U3DB, class U4DB, class LabelsVec>
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((noinline))
#endif
    uint32_t build_component(
        const CompKey& key,
        const U3xU4::irrep& bra_irr, const U3xU4::irrep& ket_irr,
        const U3xU4::irrep& irr,
        size_t kmax, int LL, size_t zmax, int SS, int TT,
        size_t rhomax, size_t etamax,
        const LabelsVec& bra_labels, size_t bra_dim,
        const LabelsVec& ket_labels, size_t ket_dim,
        double cgcJ,
        int ket_JJ, int JJ_opt, int bra_JJ,
        int ket_MMT, int MMT_opt, int bra_MMT,
        CGCs& cgcs, Racah9& racah9,
        U3DB& wigU3SO3db, U4DB& wigU4SU2SU2db)
    {
#ifdef SAM_ME_STATS
      stats.comps_built++;
#endif
      // Component-invariant SU(2) selection rules before touching any labels.
      const bool valid_comp =
          (std::fabs(cgcJ) >= 1e-12) &&
          ((ket_MMT + MMT_opt) == bra_MMT) &&
          (std::abs(MMT_opt) <= TT) &&
          (((TT - MMT_opt) & 1) == 0) &&
          ((JJ_opt == 0)
               ? (LL == SS && bra_JJ == ket_JJ)
               : (std::abs(LL - SS) <= JJ_opt && JJ_opt <= (LL + SS) &&
                  (((LL + SS + JJ_opt) & 1) == 0) &&
                  std::abs(ket_JJ - JJ_opt) <= bra_JJ &&
                  bra_JJ <= (ket_JJ + JJ_opt) &&
                  (((ket_JJ + JJ_opt + bra_JJ) & 1) == 0)));
      if (!valid_comp)
      {
#ifdef SAM_ME_STATS
        stats.comps_empty++;
#endif
        comp_map.emplace(key, kEmptyComp);
        return kEmptyComp;
      }

      assert(bra_dim <= 65535 && ket_dim <= 65535);
      const size_t re = rhomax * etamax;
      const size_t K = kmax * zmax * re;
      if (c_col_scratch.size() < K) c_col_scratch.resize(K);

      const uint32_t col_off = static_cast<uint32_t>(c_cols_pool.size());
      const uint32_t data_off = static_cast<uint32_t>(c_data_pool.size());

      const int abs_bra_MMT = std::abs(bra_MMT);
      const int abs_ket_MMT = std::abs(ket_MMT);
      const bool zero_mmt = (ket_MMT == 0 && MMT_opt == 0);
      const bool scalar_j = (JJ_opt == 0);
      const int ket_lam = ket_irr.lam(), ket_mu = ket_irr.mu();
      const int irr_lam = irr.lam(), irr_mu = irr.mu();
      const int bra_lam = bra_irr.lam(), bra_mu = bra_irr.mu();
      const int half_LL = LL / 2;
      const int ket_P1 = ket_irr.P1(), ket_P2 = ket_irr.P2(), ket_P3 = ket_irr.P3();
      const int irr_P1 = irr.P1(), irr_P2 = irr.P2(), irr_P3 = irr.P3();
      const int bra_P1 = bra_irr.P1(), bra_P2 = bra_irr.P2(), bra_P3 = bra_irr.P3();

      int last_u3_bra_LL = -1, last_u3_ket_LL = -1;
      uint32_t last_u3_id = kNoCoeff;
      uint64_t last_u4_st = std::numeric_limits<uint64_t>::max();
      uint32_t last_u4_id = kNoCoeff;

      for (size_t bi = 0; bi < bra_labels.size(); ++bi)
      {
        const auto& bra_label = bra_labels[bi];
        const size_t bra_kmax = static_cast<size_t>(bra_label[0]);
        const int bra_LL = bra_label[1];
        const size_t bra_zmax = static_cast<size_t>(bra_label[2]);
        const int bra_SS = bra_label[3];
        const int bra_TT = bra_label[4];
        const size_t bra_off = static_cast<size_t>(bra_label[5]);

        if (abs_bra_MMT > bra_TT || (((bra_TT - bra_MMT) & 1) != 0) ||
            std::abs(bra_LL - bra_SS) > bra_JJ ||
            bra_JJ > (bra_LL + bra_SS) ||
            (((bra_LL + bra_SS + bra_JJ) & 1) != 0))
          continue;

        const int ll_lo = std::abs(bra_LL - LL);
        const int ll_hi = bra_LL + LL;
        const int ll_par = (bra_LL + LL) & 1;
        const int ss_lo = std::abs(bra_SS - SS);
        const int ss_hi = bra_SS + SS;
        const int ss_par = (bra_SS + SS) & 1;
        const int tt_lo = std::abs(bra_TT - TT);
        const int tt_hi = bra_TT + TT;
        const int tt_par = (bra_TT + TT) & 1;

        for (size_t ki = 0; ki < ket_labels.size(); ++ki)
        {
          const auto& ket_label = ket_labels[ki];
          const size_t ket_kmax = static_cast<size_t>(ket_label[0]);
          const int ket_LL = ket_label[1];
          const size_t ket_zmax = static_cast<size_t>(ket_label[2]);
          const int ket_SS = ket_label[3];
          const int ket_TT = ket_label[4];
          const size_t ket_off = static_cast<size_t>(ket_label[5]);
#ifdef SAM_ME_STATS
          stats.label_pairs++;
#endif

          // Fast integer SU(2) triangle, projection & parity pre-checks
          // before touching SO3_CGC, SO3_Fano, U3SO3, or U4SU2SU2.
          if (ket_LL < ll_lo || ket_LL > ll_hi || ((ket_LL & 1) != ll_par) ||
              ket_SS < ss_lo || ket_SS > ss_hi || ((ket_SS & 1) != ss_par) ||
              ket_TT < tt_lo || ket_TT > tt_hi || ((ket_TT & 1) != tt_par) ||
              abs_ket_MMT > ket_TT || (((ket_TT - ket_MMT) & 1) != 0) ||
              std::abs(ket_LL - ket_SS) > ket_JJ ||
              ket_JJ > (ket_LL + ket_SS) ||
              (((ket_LL + ket_SS + ket_JJ) & 1) != 0))
            continue;

          if (zero_mmt && (((ket_TT + TT - bra_TT) & 3) != 0)) continue;

          const double cgcT =
              get_cgc_t(cgcs, ket_TT, TT, bra_TT, ket_MMT, MMT_opt, bra_MMT);
          if (std::fabs(cgcT) < 1e-12) continue;
          const double cgcJT = cgcJ * cgcT;
          if (std::fabs(cgcJT) < 1e-12) continue;

          double fano;
          if (scalar_j)
          {
            fano = get_fano0(racah9, ket_LL, ket_SS, LL, bra_LL, bra_SS, bra_JJ);
          }
          else if ((ket_LL == 0 && ket_SS == 0) || (LL == 0 && SS == 0) ||
                   (ket_LL == 0 && LL == 0) || (ket_SS == 0 && SS == 0) ||
                   (ket_SS == 0 && LL == 0))
          {
            fano = 1.0;
          }
          else if (ket_LL == 0 && SS == 0)
          {
            fano = (((ket_SS + LL - bra_JJ) & 3) == 0) ? 1.0 : -1.0;
          }
          else
          {
            fano = racah9.get({ket_LL, ket_SS, ket_JJ,
                               LL, SS, JJ_opt,
                               bra_LL, bra_SS, bra_JJ});
          }
          if (std::fabs(fano) < 1e-12) continue;

          const double cgcU2 = cgcJT * fano;
          if (std::fabs(cgcU2) < 1e-12) continue;
#ifdef SAM_ME_STATS
          stats.nz_u2++;
#endif

          uint32_t u3_id;
          if (bra_LL == last_u3_bra_LL && ket_LL == last_u3_ket_LL)
          {
            u3_id = last_u3_id;
          }
          else
          {
            u3_id = get_u3so3_id(wigU3SO3db,
                ket_lam, ket_mu, ket_LL / 2,
                irr_lam, irr_mu, half_LL,
                bra_lam, bra_mu, bra_LL / 2);
            last_u3_bra_LL = bra_LL;
            last_u3_ket_LL = ket_LL;
            last_u3_id = u3_id;
          }
          if (u3_id == kNoCoeff) continue;

          const uint64_t u4_st =
              (uint64_t(static_cast<uint8_t>(bra_SS)) << 24) |
              (uint64_t(static_cast<uint8_t>(bra_TT)) << 16) |
              (uint64_t(static_cast<uint8_t>(ket_SS)) << 8) |
              uint64_t(static_cast<uint8_t>(ket_TT));
          uint32_t u4_id;
          if (u4_st == last_u4_st)
          {
            u4_id = last_u4_id;
          }
          else
          {
            u4_id = get_u4su2su2_id(wigU4SU2SU2db,
                ket_P1, ket_P2, ket_P3, ket_SS, ket_TT,
                irr_P1, irr_P2, irr_P3, SS, TT,
                bra_P1, bra_P2, bra_P3, bra_SS, bra_TT);
            last_u4_st = u4_st;
            last_u4_id = u4_id;
          }
          if (u4_id == kNoCoeff) continue;
#ifdef SAM_ME_STATS
          stats.nz_u3u4++;
#endif

          // cgcU3(ket_k, k, bra_k, rho) and cgcU4(ket_z, z, bra_z, eta),
          // row-major:
          const auto& U3 = u3_vals[u3_id];
          const auto& U4 = u4_vals[u4_id];
          assert(U3.size() == ket_kmax * kmax * bra_kmax * rhomax);
          assert(U4.size() == ket_zmax * zmax * bra_zmax * etamax);
          const double* c3_ptr = U3.data();
          const double* c4_ptr = U4.data();
          const size_t c3_s_bk = rhomax;
          const size_t c3_s_k = bra_kmax * c3_s_bk;
          const size_t c3_s_kk = kmax * c3_s_k;
          const size_t c4_s_bz = etamax;
          const size_t c4_s_z = bra_zmax * c4_s_bz;
          const size_t c4_s_kz = zmax * c4_s_z;

          for (size_t bra_k = 0; bra_k < bra_kmax; ++bra_k)
          {
            for (size_t ket_k = 0; ket_k < ket_kmax; ++ket_k)
            {
              // cgcU3(ket_k, k, bra_k, rho) = c3[k * c3_s_k + rho]
              const double* c3 = c3_ptr + ket_k * c3_s_kk + bra_k * c3_s_bk;
              bool any_c3 = false;
              for (size_t k = 0; k < kmax && !any_c3; ++k)
                for (size_t rho = 0; rho < rhomax; ++rho)
                  if (c3[k * c3_s_k + rho] != 0.0) { any_c3 = true; break; }
              if (!any_c3) continue;

              for (size_t bra_z = 0; bra_z < bra_zmax; ++bra_z)
              {
                const uint16_t p =
                    static_cast<uint16_t>(bra_off + bra_k * bra_zmax + bra_z);
                for (size_t ket_z = 0; ket_z < ket_zmax; ++ket_z)
                {
                  const uint16_t q =
                      static_cast<uint16_t>(ket_off + ket_k * ket_zmax + ket_z);
                  const uint32_t pq = static_cast<uint32_t>(p) *
                                          static_cast<uint32_t>(ket_dim) +
                                      static_cast<uint32_t>(q);

                  double* dst = c_col_scratch.data();
                  std::fill_n(dst, K, 0.0);
                  bool nonzero = false;

                  for (size_t k = 0; k < kmax; ++k)
                  {
                    for (size_t z = 0; z < zmax; ++z)
                    {
                      // cgcU4(ket_z, z, bra_z, eta) = c4[eta]
                      const double* c4 = c4_ptr + ket_z * c4_s_kz +
                                         z * c4_s_z + bra_z * c4_s_bz;
                      double* d_kz = dst + (k * zmax + z) * re;
                      for (size_t rho = 0; rho < rhomax; ++rho)
                      {
                        const double c23 = cgcU2 * c3[k * c3_s_k + rho];
                        if (c23 == 0.0) continue;
                        for (size_t eta = 0; eta < etamax; ++eta)
                        {
                          const double val = c23 * c4[eta];
                          if (val != 0.0)
                          {
                            d_kz[rho * etamax + eta] = val;
                            nonzero = true;
                          }
                        }
                      }
                    }
                  }

                  if (nonzero)
                  {
                    c_cols_pool.push_back({p, q, pq});
                    c_data_pool.insert(c_data_pool.end(), dst, dst + K);
                  }
                }
              }
            }
          }
        }
      }

      const uint32_t col_cnt =
          static_cast<uint32_t>(c_cols_pool.size()) - col_off;
      uint32_t id = kEmptyComp;
      if (col_cnt > 0)
      {
#ifdef SAM_ME_STATS
        stats.c_cols += col_cnt;
#endif
        id = static_cast<uint32_t>(c_entries.size());
        c_entries.push_back({col_off, col_cnt, data_off,
                             static_cast<uint32_t>(K),
                             static_cast<uint16_t>(kmax),
                             static_cast<uint16_t>(zmax),
                             static_cast<uint16_t>(rhomax),
                             static_cast<uint16_t>(etamax)});
        y_off.push_back(-1);
      }
#ifdef SAM_ME_STATS
      else
        stats.comps_empty++;
#endif
      comp_map.emplace(key, id);
      return id;
    }

    // Id of the subgroup coupling block C of the tensor component
    // (irr; LL, SS, TT) in this block (built on first use), or kEmptyComp
    // when it vanishes. kmax and zmax are the SU(3) > SO(3) and
    // U(4) > SU(2) x SU(2) multiplicities of (LL) and (SS, TT) in irr, and
    // rhomax and etamax the multiplicities of ket_irr x irr -> bra_irr.
    template <class CGCs, class Racah9, class U3DB, class U4DB, class LabelsVec>
    uint32_t get_component(
        const U3xU4::irrep& bra_irr, const U3xU4::irrep& ket_irr,
        const U3xU4::irrep& irr,
        size_t kmax, int LL, size_t zmax, int SS, int TT,
        size_t rhomax, size_t etamax,
        uint32_t bra_lbl_id, uint32_t ket_lbl_id,
        const LabelsVec& bra_labels, size_t bra_dim,
        const LabelsVec& ket_labels, size_t ket_dim,
        double cgcJ,
        int ket_JJ, int JJ_opt, int bra_JJ,
        int ket_MMT, int MMT_opt, int bra_MMT,
        CGCs& cgcs, Racah9& racah9,
        U3DB& wigU3SO3db, U4DB& wigU4SU2SU2db)
    {
      const CompKey key{pack_component(irr, LL, SS, TT), bra_lbl_id,
                        ket_lbl_id};
#ifdef SAM_ME_STATS
      stats.comp_calls++;
#endif
      if (auto it = comp_map.find(key); it != comp_map.end())
        return it->second;
      return build_component(key, bra_irr, ket_irr, irr,
                             kmax, LL, zmax, SS, TT, rhomax, etamax,
                             bra_labels, bra_dim, ket_labels, ket_dim,
                             cgcJ, ket_JJ, JJ_opt, bra_JJ,
                             ket_MMT, MMT_opt, bra_MMT,
                             cgcs, racah9, wigU3SO3db, wigU4SU2SU2db);
    }

    // Build or fetch the folded WEntry for a small-pq pair (bra_dim * ket_dim
    // <= kDirectWMaxPQ) by contracting branch strengths with cached CEntrys
    // into the flat block-local pools.
    template <class CGCs, class Racah9, class U3DB, class U4DB, class LabelsVec,
              class StrengthsList>
    uint32_t get_or_build_direct_w(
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
      if (auto it = w_map.find(key); it != w_map.end())
        return it->second;

      const size_t re = rhomax * etamax;
      const size_t K = tensor_amax * re;
      const size_t pq_size = bra_dim * ket_dim;
      assert(pq_size <= kDirectWMaxPQ);
      int32_t w_col_map[kDirectWMaxPQ];
      for (size_t i = 0; i < pq_size; ++i) w_col_map[i] = -1;
      w_touched_cols.clear();
      w_buf.clear();

      for (const auto& [kmax, LL, zmax, SS, TT, strengths] : LLSSTTstrengths)
      {
        const uint32_t c_id = get_component(
            bra_irr, ket_irr, irr,
            static_cast<size_t>(kmax), LL, static_cast<size_t>(zmax),
            SS, TT, rhomax, etamax, bra_lbl_id, ket_lbl_id,
            bra_labels, bra_dim, ket_labels, ket_dim,
            cgcJ, ket_JJ, JJ_opt, bra_JJ, ket_MMT, MMT_opt, bra_MMT,
            cgcs, racah9, wigU3SO3db, wigU4SU2SU2db);
        if (c_id == kEmptyComp) continue;

        const double* s_ptr = nullptr;
        if constexpr (requires { strengths->data(); })
          s_ptr = strengths->data();
        else
          s_ptr = strengths.data();

        const CEntry& C = c_entries[c_id];
        const size_t kz = static_cast<size_t>(C.kmax) * C.zmax;
        const size_t N_c = C.col_cnt;
        const WActiveCol* c_cols = c_cols_pool.data() + C.col_off;
        const double* c_data = c_data_pool.data() + C.data_off;
        for (size_t ci = 0; ci < N_c; ++ci)
        {
          const WActiveCol& ac = c_cols[ci];
          int32_t col = w_col_map[ac.pq];
          if (col < 0)
          {
            col = static_cast<int32_t>(w_touched_cols.size());
            w_col_map[ac.pq] = col;
            w_touched_cols.push_back(ac);
            w_buf.resize(w_buf.size() + K, 0.0);
          }
          double* dst = w_buf.data() + static_cast<size_t>(col) * K;
          const double* c_row = c_data + ci * C.K;
          for (size_t a0 = 0; a0 < tensor_amax; ++a0)
          {
            const double* s_a = s_ptr + a0 * kz;
            double* d_a = dst + a0 * re;
            for (size_t j = 0; j < kz; ++j)
            {
              const double sc = s_a[j];
              if (sc == 0.0) continue;
              const double* c_j = c_row + j * re;
              for (size_t t = 0; t < re; ++t) d_a[t] += sc * c_j[t];
            }
          }
        }
      }

      if (w_touched_cols.empty())
      {
        w_map.emplace(key, kEmptyWId);
        return kEmptyWId;
      }

      const uint32_t col_off = static_cast<uint32_t>(w_cols_pool.size());
      const uint32_t data_off = static_cast<uint32_t>(w_data_pool.size());
      uint32_t col_cnt = 0;
      for (size_t c = 0; c < w_touched_cols.size(); ++c)
      {
        const double* src = w_buf.data() + c * K;
        bool nonzero = false;
        for (size_t k = 0; k < K; ++k)
          if (src[k] != 0.0) { nonzero = true; break; }
        if (nonzero)
        {
          w_cols_pool.push_back(w_touched_cols[c]);
          w_data_pool.insert(w_data_pool.end(), src, src + K);
          ++col_cnt;
        }
      }

      if (col_cnt == 0)
      {
        w_map.emplace(key, kEmptyWId);
        return kEmptyWId;
      }

      const uint32_t id = static_cast<uint32_t>(w_entries.size());
      w_entries.push_back({col_off, col_cnt, data_off, static_cast<uint32_t>(K)});
      w_map.emplace(key, id);
      return id;
    }

    // Return (building once per block) the sorted live-branch span {off, cnt}
    // into live_w_pool / live_w_skip for tensor_id in the small-pq direct-W
    // path: each branch passes terminal Rho/Eta > 0 and has a non-empty WEntry.
    template <typename TensorType, class CGCs, class Racah9, class U3DB,
              class U4DB, class LabelsVec>
    LiveSpan get_or_build_live_w_span(
        uint32_t tensor_id, const TensorType& tensor,
        const TensorShellInfo& tensor_shell_info,
        uint32_t bra_lbl_id, uint32_t ket_lbl_id,
        const U3xU4::irrep& bra_irr, const U3xU4::irrep& ket_irr,
        const LabelsVec& bra_labels, size_t bra_dim,
        const LabelsVec& ket_labels, size_t ket_dim,
        double cgcJ,
        int ket_JJ, int JJ_opt, int bra_JJ,
        int ket_MMT, int MMT_opt, int bra_MMT,
        CGCs& cgcs, Racah9& racah9,
        U3DB& wigU3SO3db, U4DB& wigU4SU2SU2db)
    {
      const TensorLiveKey key{tensor_id, bra_lbl_id, ket_lbl_id};
      if (auto it = tensor_live_w_map.find(key); it != tensor_live_w_map.end())
        return it->second;

      const uint32_t off = static_cast<uint32_t>(live_w_pool.size());
      const uint32_t branch_base = tensor_shell_info.branch_offset[tensor_id];
      const uint32_t* branch_perm =
          tensor_shell_info.branch_perm.data() + branch_base;

      const size_t nb = [&]() -> size_t
      {
        if constexpr (std::is_same_v<TensorType,
                                     MultiShellTensor_ShareGammas_phys>)
          return tensor.Omegas_LLSSTTstrengths().size();
        else
          return 1;
      }();

      const auto& gammas = tensor.Gammas();
      for (size_t k = 0; k < nb; ++k)
      {
        const uint32_t orig_idx = branch_perm[k];
        const std::span<const OmegaElement> om = [&]() -> std::span<const OmegaElement>
        {
          if constexpr (std::is_same_v<TensorType,
                                       MultiShellTensor_ShareGammas_phys>)
            return tensor.Omegas_LLSSTTstrengths()[orig_idx].first;
          else
            return tensor.Omegas();
        }();
        const U3xU4::irrep& irr =
            om.empty() ? gammas[0].u3u4() : om.back().u3u4();

        const int rhomax = u3::Rho(ket_irr.u3(), irr.u3(), bra_irr.u3());
        if (rhomax == 0) continue;
        const int etamax = u4::Eta(ket_irr.u4(), irr.u4(), bra_irr.u4());
        if (etamax == 0) continue;

        const size_t tensor_amax =
            tensor_shell_info.branch_amax[branch_base + orig_idx];
        const auto& LLSSTTstrengths = [&]() -> const auto&
        {
          if constexpr (std::is_same_v<TensorType,
                                       MultiShellTensor_ShareGammas_phys>)
            return tensor.Omegas_LLSSTTstrengths()[orig_idx].second;
          else
            return tensor.LLSSTTstrengths();
        }();

        const uint32_t w_id = get_or_build_direct_w(
            tensor_id, orig_idx, bra_lbl_id, ket_lbl_id, bra_irr, ket_irr, irr,
            bra_labels, bra_dim, ket_labels, ket_dim, tensor_amax,
            static_cast<size_t>(rhomax), static_cast<size_t>(etamax),
            LLSSTTstrengths, cgcJ, ket_JJ, JJ_opt, bra_JJ, ket_MMT, MMT_opt,
            bra_MMT, cgcs, racah9, wigU3SO3db, wigU4SU2SU2db);
        if (w_id != kEmptyWId)
        {
          live_w_pool.push_back(make_live_branch(
              orig_idx, w_id, static_cast<uint16_t>(rhomax),
              static_cast<uint16_t>(etamax), om));
        }
      }

      const uint32_t cnt = static_cast<uint32_t>(live_w_pool.size()) - off;
      fill_live_skips(live_w_pool.data() + off, cnt);
      const LiveSpan span{off, cnt};
      tensor_live_w_map.emplace(key, span);
      return span;
    }

    // Return (building once per block) the sorted live-branch span {off, cnt}
    // into live_b_pool for tensor_id in the large-pq Y_c path.
    template <typename TensorType, class CGCs, class Racah9, class U3DB,
              class U4DB, class LabelsVec>
    LiveSpan get_or_build_live_b_span(
        uint32_t tensor_id, const TensorType& tensor,
        const TensorShellInfo& tensor_shell_info,
        uint32_t bra_lbl_id, uint32_t ket_lbl_id,
        const U3xU4::irrep& bra_irr, const U3xU4::irrep& ket_irr,
        const LabelsVec& bra_labels, size_t bra_dim,
        const LabelsVec& ket_labels, size_t ket_dim,
        double cgcJ,
        int ket_JJ, int JJ_opt, int bra_JJ,
        int ket_MMT, int MMT_opt, int bra_MMT,
        CGCs& cgcs, Racah9& racah9,
        U3DB& wigU3SO3db, U4DB& wigU4SU2SU2db)
    {
      const TensorLiveKey key{tensor_id, bra_lbl_id, ket_lbl_id};
      if (auto it = tensor_live_b_map.find(key); it != tensor_live_b_map.end())
        return it->second;

      const uint32_t off = static_cast<uint32_t>(live_b_pool.size());
      const uint32_t branch_base = tensor_shell_info.branch_offset[tensor_id];
      const uint32_t* branch_perm =
          tensor_shell_info.branch_perm.data() + branch_base;

      const size_t nb = [&]() -> size_t
      {
        if constexpr (std::is_same_v<TensorType,
                                     MultiShellTensor_ShareGammas_phys>)
          return tensor.Omegas_LLSSTTstrengths().size();
        else
          return 1;
      }();

      const auto& gammas = tensor.Gammas();
      for (size_t k = 0; k < nb; ++k)
      {
        const uint32_t orig_idx = branch_perm[k];
        const std::span<const OmegaElement> om = [&]() -> std::span<const OmegaElement>
        {
          if constexpr (std::is_same_v<TensorType,
                                       MultiShellTensor_ShareGammas_phys>)
            return tensor.Omegas_LLSSTTstrengths()[orig_idx].first;
          else
            return tensor.Omegas();
        }();
        const U3xU4::irrep& irr =
            om.empty() ? gammas[0].u3u4() : om.back().u3u4();

        const int rhomax = u3::Rho(ket_irr.u3(), irr.u3(), bra_irr.u3());
        if (rhomax == 0) continue;
        const int etamax = u4::Eta(ket_irr.u4(), irr.u4(), bra_irr.u4());
        if (etamax == 0) continue;

        const WKey bkey{tensor_id, orig_idx, bra_lbl_id, ket_lbl_id};
        uint32_t b_id;
        if (auto it = branch_map.find(bkey); it != branch_map.end())
        {
          b_id = it->second;
        }
        else
        {
          const auto& LLSSTTstrengths = [&]() -> const auto&
          {
            if constexpr (std::is_same_v<TensorType,
                                         MultiShellTensor_ShareGammas_phys>)
              return tensor.Omegas_LLSSTTstrengths()[orig_idx].second;
            else
              return tensor.LLSSTTstrengths();
          }();

          const uint32_t first = static_cast<uint32_t>(items.size());
          for (const auto& [kmax, LL, zmax, SS, TT, strengths] :
               LLSSTTstrengths)
          {
            const uint32_t c_id = get_component(
                bra_irr, ket_irr, irr, static_cast<size_t>(kmax), LL,
                static_cast<size_t>(zmax), SS, TT,
                static_cast<size_t>(rhomax), static_cast<size_t>(etamax),
                bra_lbl_id, ket_lbl_id, bra_labels, bra_dim, ket_labels,
                ket_dim, cgcJ, ket_JJ, JJ_opt, bra_JJ, ket_MMT, MMT_opt,
                bra_MMT, cgcs, racah9, wigU3SO3db, wigU4SU2SU2db);
            if (c_id == kEmptyComp) continue;

            const double* s_ptr = nullptr;
            if constexpr (requires { strengths->data(); })
              s_ptr = strengths->data();
            else
              s_ptr = strengths.data();
            items.push_back({c_id, s_ptr});
          }

          const uint32_t last = static_cast<uint32_t>(items.size());
          if (last > first)
          {
            b_id = static_cast<uint32_t>(branch_items.size());
            branch_items.emplace_back(first, last);
          }
          else
          {
            b_id = kEmptyBranch;
          }
          branch_map.emplace(bkey, b_id);
        }

        if (b_id != kEmptyBranch)
        {
          live_b_pool.push_back(make_live_branch(
              orig_idx, b_id, static_cast<uint16_t>(rhomax),
              static_cast<uint16_t>(etamax), om));
        }
      }

      const uint32_t cnt = static_cast<uint32_t>(live_b_pool.size()) - off;
      fill_live_skips(live_b_pool.data() + off, cnt);
      const LiveSpan span{off, cnt};
      tensor_live_b_map.emplace(key, span);
      return span;
    }

    // Y_c += phase * R * strengths_c for one branch, from a streaming
    // RmeStepBuf R (row-major [(bra_a, ket_a) x (a0, rho, eta)]) and the
    // branch strengths of component c (row-major [a0 x (k, z)]).
    inline void accumulate_y(const RmeStepBuf& fin, int8_t phase,
                             uint32_t c_id, const double* strengths)
    {
      const CEntry& C = c_entries[c_id];
      assert(fin.rho == C.rhomax && fin.eta == C.etamax);
      const size_t M = fin.af * fin.ai;
      const size_t a0max = fin.a0;
      const size_t re = C.rhomax * C.etamax;
      const size_t kz = C.kmax * C.zmax;
      const size_t Kr = a0max * re;
      const size_t Kc = C.K;

      if (y_off[c_id] < 0)
      {
        assert(y_buf.size() <= static_cast<size_t>(INT32_MAX));
        y_off[c_id] = static_cast<int32_t>(y_buf.size());
        y_buf.resize(y_buf.size() + M * Kc, 0.0);
        y_touched.push_back(c_id);
      }
      double* Y = y_buf.data() + y_off[c_id];
      const double* R = fin.data.data();
      const double sgn = static_cast<double>(phase);
#ifdef SAM_ME_STATS
      stats.y_items++;
      stats.y_flops += M * a0max * kz * re;
#endif

      if (M == 1 && re == 1 && a0max == 1)
      {
        const double r = sgn * R[0];
        if (r == 0.0) return;
        if (kz == 1)
          Y[0] += r * strengths[0];
        else
          for (size_t j = 0; j < kz; ++j) Y[j] += r * strengths[j];
        return;
      }

      if (re == 1)
      {
        // Y[m, kz] += sgn * sum_a0 R[m, a0] * strengths[a0, kz]
        for (size_t m = 0; m < M; ++m)
        {
          double* y = Y + m * Kc;
          for (size_t a0 = 0; a0 < a0max; ++a0)
          {
            const double r = sgn * R[m * Kr + a0];
            if (r == 0.0) continue;
            const double* s = strengths + a0 * kz;
            for (size_t j = 0; j < kz; ++j) y[j] += r * s[j];
          }
        }
        return;
      }

      for (size_t m = 0; m < M; ++m)
      {
        for (size_t a0 = 0; a0 < a0max; ++a0)
        {
          const double* r = R + m * Kr + a0 * re;
          const double* s = strengths + a0 * kz;
          for (size_t j = 0; j < kz; ++j)
          {
            const double sc = sgn * s[j];
            if (sc == 0.0) continue;
            double* y = Y + m * Kc + j * re;
            for (size_t t = 0; t < re; ++t) y[t] += sc * r[t];
          }
        }
      }
    }

    // Spectator-factored Y_c accumulation (D > 1): contracts each core
    // (cf, ci) row against `strengths` ONCE into y_core_scratch[Kc], then
    // scatters onto only the D diagonal (p_bra, p_ket) rows of Y_c.
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((noinline))
#endif
    void accumulate_y_factored(const RmeStepBuf& fin, int8_t phase,
                               uint32_t c_id, const double* strengths,
                               const SpectatorMap& sm)
    {
      const CEntry& C = c_entries[c_id];
      assert(fin.rho == C.rhomax && fin.eta == C.etamax);
      assert(fin.af == sm.af_core && fin.ai == sm.ai_core);
      const size_t af_core = sm.af_core;
      const size_t ai_core = sm.ai_core;
      const size_t D = sm.D;
      const size_t ket_amax = sm.ket_amax;
      const size_t M_full = sm.bra_amax * ket_amax;
      const size_t a0max = fin.a0;
      const size_t re = static_cast<size_t>(C.rhomax) * C.etamax;
      const size_t kz = static_cast<size_t>(C.kmax) * C.zmax;
      const size_t Kr = a0max * re;
      const size_t Kc = C.K;

      if (y_off[c_id] < 0)
      {
        assert(y_buf.size() <= static_cast<size_t>(INT32_MAX));
        y_off[c_id] = static_cast<int32_t>(y_buf.size());
        y_buf.resize(y_buf.size() + M_full * Kc, 0.0);
        y_touched.push_back(c_id);
      }
      double* const Y = y_buf.data() + y_off[c_id];
      const double* const R = fin.data.data();
      const double sgn = static_cast<double>(phase);
#ifdef SAM_ME_STATS
      stats.y_items++;
      stats.y_flops += af_core * ai_core * a0max * kz * re;
#endif
      if (y_core_scratch.size() < Kc) y_core_scratch.resize(Kc);
      double* const tmp = y_core_scratch.data();

      const uint32_t* const cf_off = sm.core_f_off.data();
      const uint32_t* const ci_off = sm.core_i_off.data();
      const uint32_t* const sf_off = sm.spec_f_off.data();
      const uint32_t* const si_off = sm.spec_i_off.data();

      for (size_t cf = 0; cf < af_core; ++cf)
      {
        const uint32_t base_f = cf_off[cf];
        for (size_t ci = 0; ci < ai_core; ++ci)
        {
          const uint32_t base_i = ci_off[ci];
          const double* const r_row = R + (cf * ai_core + ci) * Kr;

          std::fill_n(tmp, Kc, 0.0);
          if (re == 1)
          {
            for (size_t a0 = 0; a0 < a0max; ++a0)
            {
              const double r = sgn * r_row[a0];
              if (r == 0.0) continue;
              const double* const s = strengths + a0 * kz;
              for (size_t j = 0; j < kz; ++j) tmp[j] += r * s[j];
            }
          }
          else
          {
            for (size_t a0 = 0; a0 < a0max; ++a0)
            {
              const double* const r = r_row + a0 * re;
              const double* const s = strengths + a0 * kz;
              for (size_t j = 0; j < kz; ++j)
              {
                const double sc = sgn * s[j];
                if (sc == 0.0) continue;
                double* const dst = tmp + j * re;
                for (size_t t = 0; t < re; ++t) dst[t] += sc * r[t];
              }
            }
          }

          for (size_t d = 0; d < D; ++d)
          {
            const size_t p_bra = base_f + sf_off[d];
            const size_t p_ket = base_i + si_off[d];
            double* const y = Y + (p_bra * ket_amax + p_ket) * Kc;
            for (size_t k = 0; k < Kc; ++k) y[k] += tmp[k];
          }
        }
      }
    }

    // MEs += Y_c * C_c^T for every component touched in the pair, then reset
    // the per-pair component vectors.
    inline void flush_pair(size_t bra_amax, size_t bra_dim,
                           size_t ket_amax, size_t ket_dim, double* MEs)
    {
      for (const uint32_t c_id : y_touched)
      {
        const CEntry& C = c_entries[c_id];
        accumulate_block(y_buf.data() + y_off[c_id], C.K,
                         c_cols_pool.data() + C.col_off,
                         c_data_pool.data() + C.data_off, C.col_cnt,
                         bra_amax, bra_dim, ket_amax, ket_dim, MEs);
        y_off[c_id] = -1;
      }
      y_touched.clear();
      y_buf.clear();
    }

    // MEs += (ApplySign ? phase : 1) * R * W^T over the active columns of W,
    // with R row-major [(bra_amax * ket_amax) x K] and W row-major [N x K].
    template <bool ApplySign = false>
    inline void accumulate_block(const double* r_ptr, size_t K,
                                 const WActiveCol* cols, const double* w_ptr,
                                 size_t N,
                                 size_t bra_amax, size_t bra_dim,
                                 size_t ket_amax, size_t ket_dim,
                                 double* MEs, int8_t phase = 1)
    {
      if (N == 0) return;

      const size_t M = bra_amax * ket_amax;
#ifdef SAM_ME_STATS
      stats.flush_calls++;
      stats.flush_flops += M * K * N;
      stats.flush_cols += N;
      if (M == 1) stats.flush_m1++;
#endif
      const double sgn = ApplySign ? static_cast<double>(phase) : 1.0;

      // Common fast path (~99% of calls): bra_amax == ket_amax == 1.
      if (M == 1)
      {
        if (K == 1)
        {
          const double r0 = ApplySign ? (sgn * r_ptr[0]) : r_ptr[0];
          for (size_t c = 0; c < N; ++c)
            MEs[cols[c].pq] += r0 * w_ptr[c];
        }
        else if (K == 2)
        {
          const double r0 = ApplySign ? (sgn * r_ptr[0]) : r_ptr[0];
          const double r1 = ApplySign ? (sgn * r_ptr[1]) : r_ptr[1];
          for (size_t c = 0; c < N; ++c)
            MEs[cols[c].pq] += r0 * w_ptr[2 * c] + r1 * w_ptr[2 * c + 1];
        }
        else if (K == 3)
        {
          const double r0 = ApplySign ? (sgn * r_ptr[0]) : r_ptr[0];
          const double r1 = ApplySign ? (sgn * r_ptr[1]) : r_ptr[1];
          const double r2 = ApplySign ? (sgn * r_ptr[2]) : r_ptr[2];
          for (size_t c = 0; c < N; ++c)
            MEs[cols[c].pq] += r0 * w_ptr[3 * c] + r1 * w_ptr[3 * c + 1] +
                               r2 * w_ptr[3 * c + 2];
        }
        else if (K == 4)
        {
          const double r0 = ApplySign ? (sgn * r_ptr[0]) : r_ptr[0];
          const double r1 = ApplySign ? (sgn * r_ptr[1]) : r_ptr[1];
          const double r2 = ApplySign ? (sgn * r_ptr[2]) : r_ptr[2];
          const double r3 = ApplySign ? (sgn * r_ptr[3]) : r_ptr[3];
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
            MEs[cols[c].pq] += ApplySign ? (sgn * s) : s;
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
      if (!ApplySign || phase > 0)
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

    // Spectator-factored direct-W accumulation (D > 1): computes the core
    // tile Delta_core[(af_core * ai_core) x N] = R_core * W^T ONCE (D^2x -> 1x
    // contraction FLOPs), then stamps +/-Delta_core onto the D diagonal
    // (p_bra, p_ket) blocks of MEs.
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((noinline))
#endif
    void accumulate_block_factored(
        const double* r_ptr, size_t K,
        const WActiveCol* cols, const double* w_ptr, size_t N,
        size_t bra_dim, size_t ket_dim,
        const SpectatorMap& sm, double* MEs, int8_t phase)
    {
      if (N == 0) return;

      const size_t af_core = sm.af_core;
      const size_t ai_core = sm.ai_core;
      const size_t M = af_core * ai_core;
      const size_t D = sm.D;
      const size_t C = sm.ket_amax * ket_dim;
#ifdef SAM_ME_STATS
      stats.flush_calls++;
      stats.flush_flops += M * K * N;
      stats.flush_cols += N;
#endif

      if (delta_buf.size() < M * N) delta_buf.resize(M * N);
      if (M * K * N >= 128 && M >= 2 && N >= 2 && K >= 2)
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
          const double* const rm = r_ptr + m * K;
          double* const dm = delta_buf.data() + m * N;
          for (size_t c = 0; c < N; ++c)
          {
            const double* const wc = w_ptr + c * K;
            double s = 0.0;
            for (size_t k = 0; k < K; ++k) s += rm[k] * wc[k];
            dm[c] = s;
          }
        }
      }

      const uint32_t* const cf_off = sm.core_f_off.data();
      const uint32_t* const ci_off = sm.core_i_off.data();
      const uint32_t* const sf_off = sm.spec_f_off.data();
      const uint32_t* const si_off = sm.spec_i_off.data();

      if (phase > 0)
      {
        for (size_t cf = 0; cf < af_core; ++cf)
        {
          const uint32_t base_f = cf_off[cf];
          for (size_t ci = 0; ci < ai_core; ++ci)
          {
            const uint32_t base_i = ci_off[ci];
            const double* const d_row =
                delta_buf.data() + (cf * ai_core + ci) * N;
            for (size_t d = 0; d < D; ++d)
            {
              const size_t i_base = (base_f + sf_off[d]) * bra_dim;
              const size_t j_base = (base_i + si_off[d]) * ket_dim;
              for (size_t c = 0; c < N; ++c)
                MEs[(i_base + cols[c].p) * C + (j_base + cols[c].q)] += d_row[c];
            }
          }
        }
      }
      else
      {
        for (size_t cf = 0; cf < af_core; ++cf)
        {
          const uint32_t base_f = cf_off[cf];
          for (size_t ci = 0; ci < ai_core; ++ci)
          {
            const uint32_t base_i = ci_off[ci];
            const double* const d_row =
                delta_buf.data() + (cf * ai_core + ci) * N;
            for (size_t d = 0; d < D; ++d)
            {
              const size_t i_base = (base_f + sf_off[d]) * bra_dim;
              const size_t j_base = (base_i + si_off[d]) * ket_dim;
              for (size_t c = 0; c < N; ++c)
                MEs[(i_base + cols[c].p) * C + (j_base + cols[c].q)] -= d_row[c];
            }
          }
        }
      }
    }
  };

  // Deduplicate basis.decomposition() tables into compact uint32_t IDs so the
  // block-local component key stays exact even under per-hw SS/TT truncations.
  // Keyed by pointer so distinct label vectors are never copied.
  inline std::vector<uint32_t>
  make_label_ids(const std::vector<std::vector<std::array<int, 6>>>& lbls)
  {
    using LblVec = std::vector<std::array<int, 6>>;
    struct PtrHash
    {
      size_t operator()(const LblVec* p) const noexcept
      {
        return boost::hash<LblVec>{}(*p);
      }
    };
    struct PtrEq
    {
      bool operator()(const LblVec* a, const LblVec* b) const noexcept
      {
        return a == b || *a == *b;
      }
    };
    boost::unordered_flat_map<const LblVec*, uint32_t, PtrHash, PtrEq> seen;
    std::vector<uint32_t> ids(lbls.size());
    for (size_t id = 0; id < lbls.size(); ++id)
    {
      auto [it, _] = seen.emplace(&lbls[id], static_cast<uint32_t>(seen.size()));
      ids[id] = it->second;
    }
    return ids;
  }

  // Accumulate all connected tensors for one (bra, ket) irrep pair into the
  // flat row-major block MEs[(bra_amax * bra_dim) x (ket_amax * ket_dim)]
  // using zero-copy UnifiedShareGammas, per-thread SingleRmeThreadCache, and
  // the block-local WBlockCache: each surviving branch is mapped to its
  // tensor components before compute_RMEs_stream() (branches whose components
  // all vanish skip RME evaluation), the RME stream sums the branches into
  // the component vectors Y_c, and Y_c * C_c^T is added to MEs at the end.
  //
  // Returns true iff at least one active branch wrote into MEs. When
  // `lazy_zero_me` is true, MEs is only zero-filled on the first write (so
  // non-contributing pairs avoid both zeroing and scanning MEs).
  template <typename TensorType, class TensorIdRange, class LabelsVec,
            class CGCs, class Racah9, class U3DB, class U4DB>
  inline bool accumulate_pair_tensors(
      const std::vector<TensorType>& tensors,
      const TensorIdRange& tensors2,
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
      double* MEs,
      bool lazy_zero_me = false,
      uint32_t gamma_run_id = std::numeric_limits<uint32_t>::max())
  {
    const size_t n_shells_u = ubra.gamma.size();
    const size_t me_size = bra_amax * bra_dim * ket_amax * ket_dim;
    assert(w_cache.y_touched.empty());
    w_cache.maybe_evict_c();

    const bool has_sst_ids = !tensor_shell_info.sst_ids.empty();
    std::atomic<RME_db::RMEFile*>* const sst_files =
        (tensor_shell_info.bound_rme_db == &RMEdb &&
         tensor_shell_info.bound_rme_epoch == RMEdb.epoch())
            ? tensor_shell_info.sst_files.get()
            : nullptr;
    if (has_sst_ids) single_rme_cache.sync_bound(&tensor_shell_info, RMEdb);

    const bool small_pq = (bra_dim * ket_dim <= WBlockCache::kDirectWMaxPQ);
    const size_t n_t2 = tensors2.size();
    uint8_t ubra_shells_buf[32];
    const uint8_t* ubra_shells_ptr = nullptr;
    if (n_shells_u > 0 && n_shells_u <= 32)
    {
      for (size_t s = 0; s < n_shells_u; ++s)
        ubra_shells_buf[s] = static_cast<uint8_t>(ubra.gamma[s].shell());
      ubra_shells_ptr = ubra_shells_buf;
    }
    const TensorUnifyMeta* const meta_arr =
        tensor_shell_info.unify_meta.empty()
            ? nullptr
            : tensor_shell_info.unify_meta.data();

    GammaRunCache* gr_ptr = nullptr;
    uint8_t* gr_state = nullptr;
    int8_t* gr_phases = nullptr;
    RmeStepView* gr_views = nullptr;
    double* gr_vac_ann2 = nullptr;
    uint8_t* gr_vac_ann2_ready = nullptr;
    uint32_t* gr_live_off = nullptr;
    uint32_t* gr_live_cnt = nullptr;
    if (gamma_run_id != std::numeric_limits<uint32_t>::max() &&
        n_shells_u > 0 && n_t2 > 0)
    {
      auto& gr = rme_scratch.gamma_run;
      gr.begin_run(gamma_run_id, n_t2, n_shells_u);
      gr.sync_live(n_t2, bra_lbl_id, ket_lbl_id, small_pq,
                   small_pq ? w_cache.w_epoch : w_cache.c_epoch);
      gr_ptr = &gr;
      gr_state = gr.state.data();
      gr_phases = gr.phases.data();
      gr_views = gr.views.data();
      gr_vac_ann2 = gr.vac_ann2.data();
      gr_vac_ann2_ready = gr.vac_ann2_ready.data();
      gr_live_off = gr.live_off.data();
      gr_live_cnt = gr.live_cnt.data();
    }

    // Small-column path: fold strengths into a compact flat-pool WEntry per
    // branch (built from CEntry) and stream MEs += phase * R * W^T directly.
    if (small_pq)
    {
      bool touched = false;
      struct StreamCtxW
      {
        WBlockCache* w_cache;
        const ActiveBranch* active;
        size_t bra_amax, bra_dim, ket_amax, ket_dim, me_size;
        double* MEs;
        bool lazy_zero_me;
        bool* touched;
      };

      auto on_branch_w = [](void* raw, size_t active_idx,
                            const RmeStepBuf& fin, int8_t phase,
                            const SpectatorMap* spec_map)
      {
        auto* ctx = static_cast<StreamCtxW*>(raw);
        if (!*ctx->touched)
        {
          if (ctx->lazy_zero_me) std::fill_n(ctx->MEs, ctx->me_size, 0.0);
          *ctx->touched = true;
        }
        WBlockCache& wc = *ctx->w_cache;
        const WEntry& W = wc.w_entries[ctx->active[active_idx].w_id];
        assert(fin.a0 * fin.rho * fin.eta == W.K);
        if (spec_map == nullptr)
        {
          assert(fin.af == ctx->bra_amax && fin.ai == ctx->ket_amax);
          wc.accumulate_block<true>(
              fin.data.data(), W.K,
              wc.w_cols_pool.data() + W.col_off,
              wc.w_data_pool.data() + W.data_off,
              W.col_cnt, ctx->bra_amax, ctx->bra_dim,
              ctx->ket_amax, ctx->ket_dim, ctx->MEs, phase);
        }
        else
        {
          assert(spec_map->bra_amax == ctx->bra_amax &&
                 spec_map->ket_amax == ctx->ket_amax);
          wc.accumulate_block_factored(
              fin.data.data(), W.K,
              wc.w_cols_pool.data() + W.col_off,
              wc.w_data_pool.data() + W.data_off,
              W.col_cnt, ctx->bra_dim, ctx->ket_dim,
              *spec_map, ctx->MEs, phase);
        }
      };

      for (size_t ti = 0; ti < n_t2; ++ti)
      {
        if (gr_state != nullptr && gr_state[ti] == GammaRunCache::kZero)
          continue;
        const auto tensor_id = tensors2[ti];
        const uint8_t fsh = meta_arr ? meta_arr[tensor_id].first_shell
                                     : tensor_shell_info.first_shell[tensor_id];
        if (fsh > max_first_shell) continue;

        const auto& tensor = tensors[tensor_id];
        uint32_t live_off = 0, live_cnt = 0;
        if (gr_live_cnt != nullptr &&
            gr_live_cnt[ti] != GammaRunCache::kUncachedLive)
        {
          live_cnt = gr_live_cnt[ti];
          if (live_cnt == 0) continue;
          live_off = gr_live_off[ti];
        }
        else
        {
          if (w_cache.maybe_evict_w() && gr_ptr != nullptr)
          {
            gr_ptr->sync_live(n_t2, bra_lbl_id, ket_lbl_id, true,
                              w_cache.w_epoch);
            gr_live_off = gr_ptr->live_off.data();
            gr_live_cnt = gr_ptr->live_cnt.data();
          }
#ifdef TIME_ASSEMBLY
          AsmScope _sw(g_asm_prof[ASM_TID].work);
#endif
          const WBlockCache::LiveSpan sp = w_cache.get_or_build_live_w_span(
              static_cast<uint32_t>(tensor_id), tensor, tensor_shell_info,
              bra_lbl_id, ket_lbl_id, bra_irr, ket_irr, bra_labels, bra_dim,
              ket_labels, ket_dim, cgcJ, ket_JJ, JJ_opt, bra_JJ, ket_MMT,
              MMT_opt, bra_MMT, cgcs, racah9, wigU3SO3db, wigU4SU2SU2db);
          live_off = sp.off;
          live_cnt = sp.cnt;
          if (gr_live_cnt != nullptr)
          {
            gr_live_off[ti] = live_off;
            gr_live_cnt[ti] = live_cnt;
          }
          if (live_cnt == 0) continue;
        }

        const std::span<const LiveBranch> live(
            w_cache.live_w_pool.data() + live_off, live_cnt);
        const uint32_t sh_mask = meta_arr ? meta_arr[tensor_id].shell_mask : 0u;
        const uint8_t* g0_ptr = meta_arr ? meta_arr[tensor_id].g0 : nullptr;

        ASM_TIC(_t_unify);
        const bool ok = uT_view.unify_live(tensor, ubra, uket, live,
                                           /*first_shell_checked=*/true,
                                           sh_mask, g0_ptr, ubra_shells_ptr);
        ASM_TOC(unify, _t_unify);
#ifdef SAM_ME_STATS
        w_cache.stats.tensors_visited++;
#endif
        if (!ok) continue;
#ifdef SAM_ME_STATS
        w_cache.stats.unify_ok++;
        w_cache.stats.branches += uT_view.n_branches();
        w_cache.stats.active += uT_view.active_branches.size();
#endif

        StreamCtxW sctx{&w_cache, uT_view.active_branches.data(),
                        bra_amax, bra_dim, ket_amax, ket_dim, me_size,
                        MEs, lazy_zero_me, &touched};
        const UnifiedShareGammas::SingleRmeBinding rme_binding{
            has_sst_ids ? (tensor_shell_info.sst_ids.data() +
                           tensor_shell_info.sst_id_offset[tensor_id])
                        : nullptr,
            sst_files,
            gr_state ? (gr_state + ti) : nullptr,
            gr_phases ? (gr_phases + ti) : nullptr,
            gr_views ? (gr_views + ti * n_shells_u) : nullptr,
            gr_vac_ann2,
            gr_vac_ann2_ready};
        ASM_TIC(_t_rme);
        uT_view.compute_RMEs_stream(
            ubra, uket, gelfand_labels, RMEdb,
            uT_view.active_branches.data(),
            uT_view.active_branches.size(),
            static_cast<UnifiedShareGammas::FactoredBranchCallback>(on_branch_w),
            &sctx, &single_rme_cache, &rme_scratch, &rme_binding);
        ASM_TOC(rme, _t_rme);
      }
      return touched;
    }

    // Large-column path: cache each branch's surviving component list once per
    // block, accumulate RMEs into Y_c, and contract Y_c * C_c^T once per pair.
    struct StreamCtx
    {
      WBlockCache* w_cache;
      const ActiveBranch* active;
    };

    auto on_branch = [](void* raw, size_t active_idx,
                        const RmeStepBuf& fin, int8_t phase,
                        const SpectatorMap* spec_map)
    {
      auto* ctx = static_cast<StreamCtx*>(raw);
      WBlockCache& wc = *ctx->w_cache;
      const auto [first, last] = wc.branch_items[ctx->active[active_idx].w_id];
      if (spec_map == nullptr)
      {
        for (uint32_t it = first; it < last; ++it)
          wc.accumulate_y(fin, phase, wc.items[it].c_id, wc.items[it].strengths);
      }
      else
      {
        for (uint32_t it = first; it < last; ++it)
          wc.accumulate_y_factored(fin, phase, wc.items[it].c_id,
                                   wc.items[it].strengths, *spec_map);
      }
    };

    for (size_t ti = 0; ti < n_t2; ++ti)
    {
      if (gr_state != nullptr && gr_state[ti] == GammaRunCache::kZero)
        continue;
      const auto tensor_id = tensors2[ti];
      const uint8_t fsh = meta_arr ? meta_arr[tensor_id].first_shell
                                   : tensor_shell_info.first_shell[tensor_id];
      if (fsh > max_first_shell) continue;
      const auto& tensor = tensors[tensor_id];

      uint32_t live_off = 0, live_cnt = 0;
      if (gr_live_cnt != nullptr &&
          gr_live_cnt[ti] != GammaRunCache::kUncachedLive)
      {
        live_cnt = gr_live_cnt[ti];
        if (live_cnt == 0) continue;
        live_off = gr_live_off[ti];
      }
      else
      {
#ifdef TIME_ASSEMBLY
        AsmScope _sw(g_asm_prof[ASM_TID].work);
#endif
        const WBlockCache::LiveSpan sp = w_cache.get_or_build_live_b_span(
            static_cast<uint32_t>(tensor_id), tensor, tensor_shell_info,
            bra_lbl_id, ket_lbl_id, bra_irr, ket_irr, bra_labels, bra_dim,
            ket_labels, ket_dim, cgcJ, ket_JJ, JJ_opt, bra_JJ, ket_MMT, MMT_opt,
            bra_MMT, cgcs, racah9, wigU3SO3db, wigU4SU2SU2db);
        live_off = sp.off;
        live_cnt = sp.cnt;
        if (gr_live_cnt != nullptr)
        {
          gr_live_off[ti] = live_off;
          gr_live_cnt[ti] = live_cnt;
        }
        if (live_cnt == 0) continue;
      }

      const std::span<const LiveBranch> live(
          w_cache.live_b_pool.data() + live_off, live_cnt);
      const uint32_t sh_mask = meta_arr ? meta_arr[tensor_id].shell_mask : 0u;
      const uint8_t* g0_ptr = meta_arr ? meta_arr[tensor_id].g0 : nullptr;

      ASM_TIC(_t_unify);
      const bool ok = uT_view.unify_live(tensor, ubra, uket, live,
                                         /*first_shell_checked=*/true,
                                         sh_mask, g0_ptr, ubra_shells_ptr);
      ASM_TOC(unify, _t_unify);
#ifdef SAM_ME_STATS
      w_cache.stats.tensors_visited++;
#endif
      if (!ok) continue;
#ifdef SAM_ME_STATS
      w_cache.stats.unify_ok++;
      w_cache.stats.branches += uT_view.n_branches();
      w_cache.stats.active += uT_view.active_branches.size();
#endif

      StreamCtx sctx{&w_cache, uT_view.active_branches.data()};
      const UnifiedShareGammas::SingleRmeBinding rme_binding{
          has_sst_ids ? (tensor_shell_info.sst_ids.data() +
                         tensor_shell_info.sst_id_offset[tensor_id])
                      : nullptr,
          sst_files,
          gr_state ? (gr_state + ti) : nullptr,
          gr_phases ? (gr_phases + ti) : nullptr,
          gr_views ? (gr_views + ti * n_shells_u) : nullptr,
          gr_vac_ann2,
          gr_vac_ann2_ready};

      ASM_TIC(_t_rme);
      uT_view.compute_RMEs_stream(
          ubra, uket, gelfand_labels, RMEdb,
          uT_view.active_branches.data(),
          uT_view.active_branches.size(),
          static_cast<UnifiedShareGammas::FactoredBranchCallback>(on_branch),
          &sctx, &single_rme_cache, &rme_scratch, &rme_binding);
      ASM_TOC(rme, _t_rme);
    }

    if (w_cache.y_touched.empty()) return false;
    if (lazy_zero_me) std::fill_n(MEs, me_size, 0.0);
    w_cache.flush_pair(bra_amax, bra_dim, ket_amax, ket_dim, MEs);
    return true;
  }
} // namespace U3xU4
