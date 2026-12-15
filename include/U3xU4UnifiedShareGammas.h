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

    struct Entry
    {
      const double* data = nullptr;
      uint16_t af = 0, ai = 0, a0 = 0, rho = 0, eta = 0;

      RmeStepView view() const noexcept
      {
        return {data, af, ai, a0, rho, eta};
      }
    };

    boost::unordered_flat_map<Key, Entry, KeyHash> map;

    void clear() { decltype(map){}.swap(map); }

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
                    static_cast<uint16_t>(v.eta)};
      map.emplace(key, e);
      return e.view();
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
    }
  };

  // Selected surviving branch for streaming RME evaluation (post W pre-filter).
  struct ActiveBranch
  {
    uint32_t surviving_pos; // index into surviving_omega_idx / branch_rho_acbd
    uint32_t w_id;          // caller payload (e.g., WBlockCache entry index)
  };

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

    using BranchCallback = void (*)(void* ctx, size_t active_idx,
                                    const RmeStepBuf& fin, int8_t phase);

    // Stream RMEs for the selected subset `active[0 .. n_active)` directly to
    // `on_branch` without allocating sam::RME or copying fin.data.
    void compute_RMEs_stream(const ManyNucleonBasis::Irrep& bra,
                             const ManyNucleonBasis::Irrep& ket,
                             const U3xU4::Table_gelfand& labels,
                             U3xU4::RME_db& RMEdb,
                             const ActiveBranch* active,
                             size_t n_active,
                             BranchCallback on_branch,
                             void* ctx,
                             SingleRmeThreadCache* single_cache = nullptr,
                             RmeComputeScratch* scratch = nullptr) const;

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
