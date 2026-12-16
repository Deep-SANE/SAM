#pragma once

// Zero-copy view of a MultiShellTensor_ShareGammas_phys unified with an
// already-unified (bra, ket) basis irrep pair.
//
// In the hot matrix-element assembly loop, calling unify_tensor() directly
// allocates oGamma (copying SingleShellTensor objects and creating Identity
// tensors), allocates oOmega for every surviving coupling branch, and copies
// each branch's std::vector<labels_type> (bumping std::shared_ptr atomic
// refcounts across OpenMP threads).
//
// UnifiedShareGammas avoids all of that:
//   - each shell s in [0, n_shells) maps via gamma_idx[s] either to an active
//     tensor shell tensor->Gammas()[gamma_idx[s]] or to an implicit identity
//     shell (gamma_idx[s] == -1);
//   - active_prefix[s] counts active tensor shells in [0..s], which uniquely
//     determines the unified intermediate coupling oOmega[i] at step i:
//       * c == 0 (i + 1 < first_active): scalar identity [0,0,0][0,0,0,0]
//       * c == 1:                        Gamma[0] with rhomax = etamax = 1
//       * c >= 2, active shell i + 1:    orig_Omega[c - 2] (with its rhomax/etamax)
//       * c >= 2, identity shell i + 1:  orig_Omega[c - 2].u3u4() with rhomax = etamax = 1
//   - surviving_omega_idx stores the surviving indices into
//     tensor->Omegas_LLSSTTstrengths() (no copy of LLSSTTstrengths);
//   - rho_acbd / eta_acbd cache the u3::Rho / u4::Eta multiplicities checked
//     during unification so RME evaluation does not recompute them;
//   - all vectors live inside a reusable thread-local instance so capacities
//     stabilize after the first few calls (zero heap churn).

#include <array>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

#include <boost/container_hash/hash.hpp>
#include <boost/unordered/unordered_flat_map.hpp>

#include <RME.h>
#include <U3xU4ManyNucleonBasis.h>
#include <U3xU4MultiShellTensors.h>
#include <U3xU4MultiShellTensorsRME_contract.h>
#include <U3xU4MultiShellTensorsRME_u9cache.h>
#include <U3xU4SingleShellTensorsRME_Database.h>

namespace U3xU4
{
  // Per-thread flat-map cache for non-trivial single-shell RMEs, avoiding
  // shared_mutex / per-file mutex contention in RME_db::get_view during
  // OpenMP assembly. Stores compact 24-byte non-owning views directly into
  // RME_db's pointer-stable DoubleArena (zero double copies, zero per-entry
  // heap allocations). Instantiated inside #pragma omp parallel so pointers
  // remain valid until RMEdb.finalize() and memory frees on region exit.
  struct SingleRmeThreadCache
  {
    struct Key
    {
      SingleShellTensorKey tkey;
      uint64_t f_bits;
      uint64_t i_bits;
      bool operator==(const Key&) const = default;
    };

    struct KeyHash
    {
      size_t operator()(const Key& k) const noexcept
      {
        size_t h = SingleShellTensorKeyHash{}(k.tkey);
        boost::hash_combine(h, k.f_bits);
        boost::hash_combine(h, k.i_bits);
        return h;
      }
    };

    struct BoundKey
    {
      uint64_t f_bits;
      uint64_t i_bits;
      uint32_t sst_id;
      uint32_t pad = 0;
      bool operator==(const BoundKey&) const = default;
    };
    static_assert(sizeof(BoundKey) == 24);

    struct BoundKeyHash
    {
      using is_avalanching = void;

      size_t operator()(const BoundKey& k) const noexcept
      {
        const uint64_t h = rme_detail::mix64(
            k.f_bits ^ (uint64_t(k.sst_id) * 0x9e3779b97f4a7c15ULL));
        return static_cast<size_t>(rme_detail::mix64(h ^ k.i_bits));
      }
    };

    struct Entry
    {
      const double* data = nullptr;
      uint16_t af = 0, ai = 0, a0 = 0, rho = 0, eta = 0;
      uint8_t flags = 0;

      RmeStepView view() const noexcept
      {
        return {data, af, ai, a0, rho, eta, flags};
      }
    };
    static_assert(sizeof(Entry) == 24);

    boost::unordered_flat_map<Key, Entry, KeyHash> map;
    boost::unordered_flat_map<BoundKey, Entry, BoundKeyHash> bound_map;
    const void* bound_owner = nullptr;
    const RME_db* bound_db = nullptr;
    uint64_t bound_db_epoch = 0;

    void clear()
    {
      decltype(map){}.swap(map);
      decltype(bound_map){}.swap(bound_map);
      bound_owner = nullptr;
      bound_db = nullptr;
      bound_db_epoch = 0;
    }

    // Bind cache to a specific (TensorShellInfo owner, RME_db) generation;
    // drops stale entries automatically if reused across operators or after
    // RME_db::finalize().
    void sync_bound(const void* owner, const RME_db& RMEdb)
    {
      const uint64_t ep = RMEdb.epoch();
      if (bound_owner != owner || bound_db != &RMEdb || bound_db_epoch != ep)
      {
        bound_map.clear();
        bound_owner = owner;
        bound_db = &RMEdb;
        bound_db_epoch = ep;
      }
    }

    static uint64_t pack_gamma(const U3xU4::GammaElement& g)
    {
      return (uint64_t(uint8_t(g.lam())) << 48) |
             (uint64_t(uint8_t(g.mu()))  << 40) |
             (uint64_t(uint8_t(g.n33())) << 32) |
             (uint64_t(uint8_t(g.P1()))  << 24) |
             (uint64_t(uint8_t(g.P2()))  << 16) |
             (uint64_t(uint8_t(g.P3()))  << 8)  |
              uint64_t(uint8_t(g.n44()));
    }

#if defined(__GNUC__) || defined(__clang__)
    __attribute__((noinline))
#endif
    RmeStepView get_bound_miss(const BoundKey& key,
                               uint32_t sst_id,
                               std::atomic<RME_db::RMEFile*>* sst_files,
                               const U3xU4::SingleShellTensor& t,
                               const U3xU4::GammaElement& f,
                               const U3xU4::GammaElement& i,
                               const U3xU4::Table_gelfand& labels,
                               U3xU4::RME_db& RMEdb)
    {
      RmeDataView v;
      if (sst_files != nullptr)
      {
        RME_db::RMEFile* fp =
            sst_files[sst_id].load(std::memory_order_acquire);
        if (fp == nullptr)
        {
          fp = RMEdb.get_file_ptr(t);
          sst_files[sst_id].store(fp, std::memory_order_release);
        }
        v = RMEdb.get_view_from_file(fp, t, f, i, labels);
      }
      else
      {
        v = RMEdb.get_view(t, f, i, labels);
      }
      assert(!v.empty());
      constexpr size_t kMaxU16 = std::numeric_limits<uint16_t>::max();
      assert(v.af <= kMaxU16 && v.ai <= kMaxU16 && v.a0 <= kMaxU16 &&
             v.rho <= kMaxU16 && v.eta <= kMaxU16);
      const Entry e{v.data,
                    static_cast<uint16_t>(v.af),
                    static_cast<uint16_t>(v.ai),
                    static_cast<uint16_t>(v.a0),
                    static_cast<uint16_t>(v.rho),
                    static_cast<uint16_t>(v.eta),
                    static_cast<uint8_t>(RmeStepView::kPopulated |
                                         (v.is_zero ? RmeStepView::kZero : 0u))};
      bound_map.emplace(key, e);
      return e.view();
    }

    RmeStepView get_bound(uint32_t sst_id,
                          std::atomic<RME_db::RMEFile*>* sst_files,
                          const U3xU4::SingleShellTensor& t,
                          const U3xU4::GammaElement& f,
                          const U3xU4::GammaElement& i,
                          const U3xU4::Table_gelfand& labels,
                          U3xU4::RME_db& RMEdb)
    {
      const BoundKey key{pack_gamma(f), pack_gamma(i), sst_id, 0u};
      if (auto it = bound_map.find(key); it != bound_map.end())
        return it->second.view();
      return get_bound_miss(key, sst_id, sst_files, t, f, i, labels, RMEdb);
    }

    RmeStepView get(const U3xU4::SingleShellTensor& t,
                    const U3xU4::GammaElement& f,
                    const U3xU4::GammaElement& i,
                    const U3xU4::Table_gelfand& labels,
                    U3xU4::RME_db& RMEdb)
    {
      const Key key{t.structural_key(), pack_gamma(f), pack_gamma(i)};
      if (auto it = map.find(key); it != map.end()) return it->second.view();

      const RmeDataView v = RMEdb.get_view(t, f, i, labels);
      assert(!v.empty());
      constexpr size_t kMaxU16 = std::numeric_limits<uint16_t>::max();
      assert(v.af <= kMaxU16 && v.ai <= kMaxU16 && v.a0 <= kMaxU16 &&
             v.rho <= kMaxU16 && v.eta <= kMaxU16);
      const Entry e{v.data,
                    static_cast<uint16_t>(v.af),
                    static_cast<uint16_t>(v.ai),
                    static_cast<uint16_t>(v.a0),
                    static_cast<uint16_t>(v.rho),
                    static_cast<uint16_t>(v.eta),
                    static_cast<uint8_t>(RmeStepView::kPopulated |
                                         (v.is_zero ? RmeStepView::kZero : 0u))};
      map.emplace(key, e);
      return e.view();
    }
  };

  // Per-thread cache of single-shell RME views, zero-shell status, uncoupling
  // phase, and block-local LiveSpan handles reused across consecutive
  // (bra_id, ket_id) pairs sharing identical (bra.gamma, ket.gamma) and
  // tensors2 slice (same tset_id).
  // Every cached data pointer is either static (kOne, kSqrt2, kVacAnn1,
  // identity_matrix_ptr), run-local (vac_ann2), or pointer-stable in RME_db.
  struct GammaRunCache
  {
    static constexpr uint8_t kUnknown = 0;
    static constexpr uint8_t kValid   = 1;
    static constexpr uint8_t kZero    = 2;
    static constexpr uint32_t kUncachedLive = std::numeric_limits<uint32_t>::max();

    uint32_t cur_run_id = std::numeric_limits<uint32_t>::max();
    size_t n_shells = 0;
    std::vector<uint8_t> state;          // size = tensors2.size()
    std::vector<int8_t> phases;          // size = tensors2.size()
    std::vector<RmeStepView> views;      // size = tensors2.size() * n_shells
    std::vector<double> vac_ann2;        // per-shell scalar for (A_f=0, A_i=2)
    std::vector<uint8_t> vac_ann2_ready; // size = n_shells

    // Cached WBlockCache LiveSpan per tensor in tensors2, validated against
    // (bra_lbl_id, ket_lbl_id, small_pq, w_cache epoch).
    uint32_t live_bra_lbl = std::numeric_limits<uint32_t>::max();
    uint32_t live_ket_lbl = std::numeric_limits<uint32_t>::max();
    uint64_t live_epoch = 0;
    bool live_small_pq = false;
    std::vector<uint32_t> live_off;      // size = tensors2.size()
    std::vector<uint32_t> live_cnt;      // size = tensors2.size(), kUncachedLive

    void invalidate() noexcept
    {
      cur_run_id = std::numeric_limits<uint32_t>::max();
      live_epoch = 0;
    }

    void begin_run(uint32_t run_id, size_t n_tensors2, size_t ns)
    {
      if (run_id == cur_run_id && n_shells == ns && state.size() == n_tensors2)
        return;
      cur_run_id = run_id;
      n_shells = ns;
      state.assign(n_tensors2, kUnknown);
      if (phases.size() < n_tensors2) phases.resize(n_tensors2);
      const size_t need_views = n_tensors2 * ns;
      if (views.size() < need_views) views.resize(need_views);
      vac_ann2_ready.assign(ns, 0);
      if (vac_ann2.size() < ns) vac_ann2.resize(ns);
      // Force sync_live() to reset live_cnt once (avoiding double-assign).
      live_epoch = 0;
    }

    void sync_live(size_t n_tensors2, uint32_t bra_lbl, uint32_t ket_lbl,
                   bool small_pq, uint64_t epoch)
    {
      if (live_epoch == epoch && live_bra_lbl == bra_lbl &&
          live_ket_lbl == ket_lbl && live_small_pq == small_pq &&
          live_cnt.size() == n_tensors2)
        return;
      live_bra_lbl = bra_lbl;
      live_ket_lbl = ket_lbl;
      live_small_pq = small_pq;
      live_epoch = epoch;
      if (live_off.size() < n_tensors2) live_off.resize(n_tensors2);
      live_cnt.assign(n_tensors2, kUncachedLive);
    }

    void maybe_shrink()
    {
      if (views.capacity() > 16384)
      {
        std::vector<RmeStepView>{}.swap(views);
        std::vector<uint8_t>{}.swap(state);
        std::vector<int8_t>{}.swap(phases);
        std::vector<uint32_t>{}.swap(live_off);
        std::vector<uint32_t>{}.swap(live_cnt);
        cur_run_id = std::numeric_limits<uint32_t>::max();
        live_epoch = 0;
      }
    }

    void clear()
    {
      std::vector<uint8_t>{}.swap(state);
      std::vector<int8_t>{}.swap(phases);
      std::vector<RmeStepView>{}.swap(views);
      std::vector<double>{}.swap(vac_ann2);
      std::vector<uint8_t>{}.swap(vac_ann2_ready);
      std::vector<uint32_t>{}.swap(live_off);
      std::vector<uint32_t>{}.swap(live_cnt);
      cur_run_id = std::numeric_limits<uint32_t>::max();
      live_epoch = 0;
      n_shells = 0;
    }
  };

  // Exact row-major index map expanding a spectator-factored core RME block
  // fin[af_core x ai_core x K] into full [bra_amax x ket_amax x K]:
  // every nonzero entry sits at
  //   p_bra = core_f_off[cf] + spec_f_off[d],
  //   p_ket = core_i_off[ci] + spec_i_off[d]
  // for cf in [0, af_core), ci in [0, ai_core), d in [0, D), with value
  // fin(cf, ci, k). Never populated when D == 1 (spec_map == nullptr).
  struct SpectatorMap
  {
    size_t D = 1;
    size_t af_core = 0;
    size_t ai_core = 0;
    size_t bra_amax = 0;
    size_t ket_amax = 0;
    std::vector<uint32_t> core_f_off; // size = af_core
    std::vector<uint32_t> core_i_off; // size = ai_core
    std::vector<uint32_t> spec_f_off; // size = D
    std::vector<uint32_t> spec_i_off; // size = D

    void clear()
    {
      D = 1;
      af_core = ai_core = bra_amax = ket_amax = 0;
      std::vector<uint32_t>{}.swap(core_f_off);
      std::vector<uint32_t>{}.swap(core_i_off);
      std::vector<uint32_t>{}.swap(spec_f_off);
      std::vector<uint32_t>{}.swap(spec_i_off);
    }
  };

  // Explicit per-thread scratch & U9 caches for compute_RMEs_stream().
  // Instantiated on the stack inside #pragma omp parallel to avoid GCC macOS
  // emulated-TLS (__emutls_get_address) overhead and release memory on exit.
  struct RmeComputeScratch
  {
    std::vector<RmeStepBuf> single_bufs;
    std::vector<RmeStepBuf> prefix_bufs;
    std::vector<RmeStepView> single_views;
    std::vector<size_t> branch_order;
    rme_detail::RmeContractWorkspace ws;
    rme_detail::U3U9ThreadCache u3u9_cache;
    rme_detail::U4U9ThreadCache u4u9_cache;
    GammaRunCache gamma_run;
    SpectatorMap spec_map;

    void maybe_shrink()
    {
      ws.maybe_shrink();
      for (auto& b : single_bufs) b.maybe_shrink();
      for (auto& b : prefix_bufs) b.maybe_shrink();
    }

    void clear()
    {
      std::vector<RmeStepBuf>{}.swap(single_bufs);
      std::vector<RmeStepBuf>{}.swap(prefix_bufs);
      std::vector<RmeStepView>{}.swap(single_views);
      std::vector<size_t>{}.swap(branch_order);
      ws.clear();
      u3u9_cache.clear();
      u4u9_cache.clear();
      gamma_run.clear();
      spec_map.clear();
    }
  };

  // Selected surviving branch for streaming RME evaluation (post W pre-filter).
  struct ActiveBranch
  {
    uint32_t surviving_pos; // index into surviving_omega_idx / branch_rho_acbd
    uint32_t w_id;          // caller payload (e.g., WBlockCache entry index)
  };

  // Self-contained 32-byte block-local pre-validated branch entry cached once
  // per (term_bra, term_ket) block for (tensor_id, bra_lbl_id, ket_lbl_id):
  // terminal (rhomax, etamax) > 0 and non-empty WBlockCache handle are already
  // verified, and up to 3 Omega (lam, mu, P1, P2, P3) irreps + subtree skip
  // indices are stored inline so unify_live() Pass 4 streams sequentially
  // without dereferencing tensor.Omegas_LLSSTTstrengths() or omega_pool_.
  struct LiveBranch
  {
    uint32_t orig_idx;  // index into tensor.Omegas_LLSSTTstrengths() (0 for phys)
    uint32_t handle;    // w_id (small-pq) or b_id (large-pq)
    uint16_t rhomax;    // u3::Rho(ket_irr, terminal_irrep(orig_idx), bra_irr) > 0
    uint16_t etamax;    // u4::Eta(ket_irr, terminal_irrep(orig_idx), bra_irr) > 0
    uint16_t skip[2];   // next k' > k in span where om[0] (skip[0]) or
                        // om[0..1] (skip[1]) differs (exact when n_live <= 65535)
    uint8_t om[3][5];   // packed {lam, mu, P1, P2, P3} for Omega[0..min(n_om,3)-1]
    uint8_t n_om;       // Omega.size() (<= 3 => inline om[] is complete)
  };
  static_assert(sizeof(LiveBranch) == 32);

  struct UnifiedShareGammas
  {
    const SingleShellTensors* gammas_ptr = nullptr;
    const MultiShellTensor_ShareGammas_phys* share_tensor = nullptr;
    std::span<const OmegaElement> single_omega;
    size_t n_shells = 0;
    size_t first_active = 0;
    size_t first_dep_i = 0;
    size_t dep_stride = 0; // (n_shells - 1) - first_dep_i
    bool branches_sorted = false;

    // gamma_idx[s] >= 0 -> active shell orig_gammas()[gamma_idx[s]]
    // gamma_idx[s] == -1 -> spectator (identity) shell
    std::vector<int16_t> gamma_idx;
    // active_prefix[s] = number of active shells in [0..s]
    std::vector<uint16_t> active_prefix;

    // Surviving indices into tensor->Omegas_LLSSTTstrengths().
    std::vector<uint32_t> surviving_omega_idx;
    // Reusable scratch for W-filtered active branches during streaming assembly.
    std::vector<ActiveBranch> active_branches;

    // Precomputed u3::Rho(k_omega[i], oOmega[i], b_omega[i]) and
    // u4::Eta(k_omega[i], oOmega[i], b_omega[i]) for Omega-dependent steps
    // i in [first_dep_i, n_shells - 1), indexed as
    //   b * dep_stride + (i - first_dep_i).
    // Steps i < first_dep_i are identical across all branches and live in
    // base_rho_acbd[i] / base_eta_acbd[i] without per-branch copying.
    std::vector<uint16_t> rho_acbd;
    std::vector<uint16_t> eta_acbd;

    // Scratch buffers reused across unify() calls.
    std::vector<uint16_t> base_rho_acbd;
    std::vector<uint16_t> base_eta_acbd;
    std::vector<uint16_t> cur_rho_acbd;
    std::vector<uint16_t> cur_eta_acbd;

    bool empty() const { return surviving_omega_idx.empty(); }
    size_t n_branches() const { return surviving_omega_idx.size(); }

    uint16_t branch_rho_acbd(size_t b, size_t i) const
    {
      return (i < first_dep_i) ? base_rho_acbd[i]
                               : rho_acbd[b * dep_stride + (i - first_dep_i)];
    }

    uint16_t branch_eta_acbd(size_t b, size_t i) const
    {
      return (i < first_dep_i) ? base_eta_acbd[i]
                               : eta_acbd[b * dep_stride + (i - first_dep_i)];
    }

    bool is_identity_shell(size_t s) const { return gamma_idx[s] < 0; }

    const SingleShellTensors& orig_gammas() const { return *gammas_ptr; }

    std::span<const OmegaElement> orig_omega(uint32_t orig_omega_idx) const
    {
      return (share_tensor != nullptr)
          ? share_tensor->Omegas_LLSSTTstrengths()[orig_omega_idx].first
          : single_omega;
    }

    const SingleShellTensor& active_gamma(size_t s) const
    {
      assert(gamma_idx[s] >= 0);
      return orig_gammas()[static_cast<size_t>(gamma_idx[s])];
    }

    static const U3xU4::irrep& zero_irrep()
    {
      static const U3xU4::irrep kZero(u3::irrep{0, 0, 0},
                                      u4::irrep{0, 0, 0, 0});
      return kZero;
    }

    // Irrep of unified oGamma[s].
    const U3xU4::irrep& gamma_u3u4(size_t s) const
    {
      return is_identity_shell(s) ? zero_irrep() : active_gamma(s).u3u4();
    }

    // Irrep of unified oOmega[i] for original coupling branch orig_omega_idx.
    const U3xU4::irrep& omega_u3u4(uint32_t orig_omega_idx, size_t i) const
    {
      const uint16_t c = active_prefix[i + 1];
      if (c == 0) return zero_irrep();
      if (c == 1) return orig_gammas()[0].u3u4();
      return orig_omega(orig_omega_idx)[static_cast<size_t>(c - 2)].u3u4();
    }

    // Coupling multiplicity rhomax of unified oOmega[i].
    int omega_rhomax(uint32_t orig_omega_idx, size_t i) const
    {
      const uint16_t c = active_prefix[i + 1];
      if (c <= 1 || is_identity_shell(i + 1)) return 1;
      return orig_omega(orig_omega_idx)[static_cast<size_t>(c - 2)].rhomax();
    }

    // Coupling multiplicity etamax of unified oOmega[i].
    int omega_etamax(uint32_t orig_omega_idx, size_t i) const
    {
      const uint16_t c = active_prefix[i + 1];
      if (c <= 1 || is_identity_shell(i + 1)) return 1;
      return orig_omega(orig_omega_idx)[static_cast<size_t>(c - 2)].etamax();
    }

    // Terminal irrep of the unified tensor for branch orig_omega_idx.
    const U3xU4::irrep& terminal_irrep(uint32_t orig_omega_idx) const
    {
      const auto& om = orig_omega(orig_omega_idx);
      return om.empty() ? orig_gammas()[0].u3u4() : om.back().u3u4();
    }

    // Total tensor multiplicity alphamax (invariant under inserting identity
    // shells, since each inserted identity has rhomax = etamax = 1).
    size_t tensor_alphamax(uint32_t orig_omega_idx) const
    {
      return U3xU4::alphamax(orig_gammas(), orig_omega(orig_omega_idx));
    }

    // Unify T with an already-unified (bra, ket) irrep pair in place.
    // Returns true iff at least one coupling branch survives.
    // Set prevalidated = true when the caller already verified particle
    // conservation, spectator-shell equality, and single-shell Rho/Eta > 0
    // during prep (MatrixElements_*); skips redundant Pass 1/2 checks.
    // If branch_perm is provided (pre-sorted lexicographically by Omega),
    // branches are visited in that order so surviving_omega_idx is already
    // sorted for prefix sharing in compute_RMEs_stream().
    bool unify(const MultiShellTensor_ShareGammas_phys& T,
               const ManyNucleonBasis::Irrep& bra,
               const ManyNucleonBasis::Irrep& ket,
               bool prevalidated = false,
               const uint32_t* branch_perm = nullptr);

    bool unify(const MultiShellTensor_phys& T,
               const ManyNucleonBasis::Irrep& bra,
               const ManyNucleonBasis::Irrep& ket,
               bool prevalidated = false,
               const uint32_t* branch_perm = nullptr);

    // Pre-filtered unification against self-contained block-local LiveBranch
    // entries (sorted by branch_perm, with terminal rhomax/etamax > 0, inline
    // Omega irreps + skip targets, and non-empty WBlockCache handles).
    // When `shell_mask != 0`, `g0_irrep != nullptr`, and `ubra_shells != nullptr`,
    // Pass 1, Pass 3, and Pass 4 (for ng <= 4) avoid dereferencing tensor.Gammas()
    // and tensor.Omegas_LLSSTTstrengths() completely.
    bool unify_live(const MultiShellTensor_ShareGammas_phys& T,
                    const ManyNucleonBasis::Irrep& bra,
                    const ManyNucleonBasis::Irrep& ket,
                    std::span<const LiveBranch> live_branches,
                    bool first_shell_checked = true,
                    uint32_t shell_mask = 0,
                    const uint8_t* g0_irrep = nullptr,
                    const uint8_t* ubra_shells = nullptr);

    bool unify_live(const MultiShellTensor_phys& T,
                    const ManyNucleonBasis::Irrep& bra,
                    const ManyNucleonBasis::Irrep& ket,
                    std::span<const LiveBranch> live_branches,
                    bool first_shell_checked = true,
                    uint32_t shell_mask = 0,
                    const uint8_t* g0_irrep = nullptr,
                    const uint8_t* ubra_shells = nullptr);

    using BranchCallback = void (*)(void* ctx, size_t active_idx,
                                    const RmeStepBuf& fin, int8_t phase);

    // Factored streaming callback: when spectator multiplicity D == 1,
    // `spec_map` is nullptr and `fin` has full shape [bra_amax x ket_amax x K];
    // when D > 1, `fin` has core shape [af_core x ai_core x K] and `spec_map`
    // maps each (cf, ci, d) onto its exact (p_bra, p_ket) diagonal slot.
    using FactoredBranchCallback = void (*)(void* ctx, size_t active_idx,
                                            const RmeStepBuf& fin, int8_t phase,
                                            const SpectatorMap* spec_map);

    // Optional pre-bound dense SingleShellTensor IDs + lazy-atomic RMEFile*
    // table + gamma-run view/phase slot for one tensor in compute_RMEs_stream().
    struct SingleRmeBinding
    {
      const uint32_t* tensor_sst_ids = nullptr; // indexed by gamma_idx[s]
      std::atomic<RME_db::RMEFile*>* sst_files = nullptr; // indexed by sst_id
      uint8_t* run_state = nullptr;       // GammaRunCache::state[ti]
      int8_t* run_phase = nullptr;        // GammaRunCache::phases[ti]
      RmeStepView* run_views = nullptr;   // GammaRunCache::views + ti * n_shells
      double* vac_ann2 = nullptr;         // GammaRunCache::vac_ann2.data()
      uint8_t* vac_ann2_ready = nullptr;  // GammaRunCache::vac_ann2_ready.data()
    };

    // Stream spectator-factored RMEs for `active[0 .. n_active)` directly to
    // `on_branch` without materializing dense spectator identities.
    void compute_RMEs_stream(const ManyNucleonBasis::Irrep& bra,
                             const ManyNucleonBasis::Irrep& ket,
                             const U3xU4::Table_gelfand& labels,
                             U3xU4::RME_db& RMEdb,
                             const ActiveBranch* active,
                             size_t n_active,
                             FactoredBranchCallback on_branch,
                             void* ctx,
                             SingleRmeThreadCache* single_cache = nullptr,
                             RmeComputeScratch* scratch = nullptr,
                             const SingleRmeBinding* rme_binding = nullptr) const;

    // Backward-compatible unfactored streaming overload (expands D > 1 blocks
    // before invoking `on_branch`; zero extra cost when D == 1).
    void compute_RMEs_stream(const ManyNucleonBasis::Irrep& bra,
                             const ManyNucleonBasis::Irrep& ket,
                             const U3xU4::Table_gelfand& labels,
                             U3xU4::RME_db& RMEdb,
                             const ActiveBranch* active,
                             size_t n_active,
                             BranchCallback on_branch,
                             void* ctx,
                             SingleRmeThreadCache* single_cache = nullptr,
                             RmeComputeScratch* scratch = nullptr,
                             const SingleRmeBinding* rme_binding = nullptr) const;

    // Compute RMEs for all surviving branches into `out` (1-to-1 with
    // surviving_omega_idx). If `single_cache` is provided, non-trivial
    // single-shell RMEs are served from the thread-local flat cache.
    void compute_RMEs(const ManyNucleonBasis::Irrep& bra,
                      const ManyNucleonBasis::Irrep& ket,
                      const U3xU4::Table_gelfand& labels,
                      U3xU4::RME_db& RMEdb,
                      std::vector<sam::RME>& out,
                      SingleRmeThreadCache* single_cache = nullptr) const;
  };
} // namespace U3xU4
