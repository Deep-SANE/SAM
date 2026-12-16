// Implementation of UnifiedShareGammas::unify() and compute_RMEs():
// zero-copy tensor unification + leading-spectator skip, Omega prefix sharing,
// per-thread single-shell RME caching, and factored GEMM RME contraction.

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include <U3xU4GammaOmega.h>
#include <U3xU4irrep.h>
#include <U3xU4ManyNucleonBasis.h>
#include <U3xU4MultiShellTensors.h>
#include <U3xU4MultiShellTensorsRME_contract.h>
#include <U3xU4MultiShellTensorsRME_u9cache.h>
#include <U3xU4SingleShellTensors.h>
#include <U3xU4UnifiedShareGammas.h>

#define FRONT_CREATE // same as lsu3shell
//#define REAR_CREATE

namespace U3xU4
{
  namespace
  {
    inline bool same_su3_su4(const U3xU4::irrep& a, const U3xU4::irrep& b)
    {
      return a.su3() == b.su3() &&
             a.P1() == b.P1() && a.P2() == b.P2() && a.P3() == b.P3();
    }

    // Uncoupling phase directly from a zero-copy UnifiedShareGammas view.
    int8_t uncoupling_phase(const UnifiedShareGammas& uT,
                            const ManyNucleonBasis::Irrep& bra,
                            const ManyNucleonBasis::Irrep& ket)
    {
      if (bra.omega.empty())
        return 1;

      auto shell_ops = [&](size_t s) -> int
      {
        if (uT.is_identity_shell(s)) return 0;
        const auto& G = uT.active_gamma(s);
        return G.num_ads() + G.num_ats();
      };

      int G1 = shell_ops(0),
          G2 = shell_ops(1),
          g1_ket = ket.gamma[0].particles(), g2_ket = ket.gamma[1].particles(),
          g1_bra = bra.gamma[0].particles(), g2_bra = bra.gamma[1].particles();

#ifdef FRONT_CREATE
      int phi = g1_ket * G2 + g2_bra * (G1 + g1_ket + g1_bra);
      int8_t phase = (phi % 2 == 0) ? 1 : -1;
#endif
#ifdef REAR_CREATE
      int phi = g2_bra * G1 + g1_ket * (G2 + g2_ket + g2_bra);
      int8_t phase = (phi % 2 == 0) ? 1 : -1;
#endif

      for (size_t i = 2; i < bra.gamma.size(); i++)
      {
        g1_bra += g2_bra;
        G1 += G2;
        g1_ket += g2_ket;

        g2_bra = bra.gamma[i].particles();
        G2 = shell_ops(i);
        g2_ket = ket.gamma[i].particles();

#ifdef FRONT_CREATE
        int phi = g1_ket * G2 + g2_bra * (G1 + g1_ket + g1_bra);
        phase *= (phi % 2 == 0) ? 1 : -1;
#endif
#ifdef REAR_CREATE
        int phi = g2_bra * G1 + g1_ket * (G2 + g2_ket + g2_bra);
        phase *= (phi % 2 == 0) ? 1 : -1;
#endif
      }

      assert((phase == 1) || (phase == -1));
      return phase;
    }
    template <class GetOmega>
    bool unify_impl(UnifiedShareGammas& u,
                    const SingleShellTensors& Gamma,
                    size_t n_branches_in,
                    GetOmega&& get_omega,
                    const ManyNucleonBasis::Irrep& bra,
                    const ManyNucleonBasis::Irrep& ket,
                    bool prevalidated,
                    const uint32_t* branch_perm)
    {
      const auto& b_gamma = bra.gamma;
      const auto& b_omega = bra.omega;
      const auto& k_gamma = ket.gamma;
      const auto& k_omega = ket.omega;

      assert(b_omega.size() + 1 == b_gamma.size());
      assert(k_omega.size() + 1 == k_gamma.size());
      assert(k_gamma.size() == b_gamma.size());

      const size_t ns = b_gamma.size();
      const size_t ng = Gamma.size();

      u.n_shells = ns;
      u.first_dep_i = 0;
      u.dep_stride = 0;
      u.branches_sorted = (branch_perm != nullptr);
      u.surviving_omega_idx.clear();
      u.rho_acbd.clear();
      u.eta_acbd.clear();

      if (ns == 0 || ng == 0 || ng > ns) return false;

      if (u.gamma_idx.size() < ns) u.gamma_idx.resize(ns);
      if (u.active_prefix.size() < ns) u.active_prefix.resize(ns);

      // Pass 1: match ascending shells. When !prevalidated, reject on any
      // spectator shell mismatch (b_gamma != k_gamma) or missing tensor shell.
      size_t i_Gamma = 0;
      u.first_active = ns;
      for (size_t s = 0; s < ns; ++s)
      {
        const int shell = b_gamma[s].shell();
        if (i_Gamma < ng && Gamma[i_Gamma].shell() == shell)
        {
          if (u.first_active == ns) u.first_active = s;
          u.gamma_idx[s] = static_cast<int16_t>(i_Gamma);
          ++i_Gamma;
        }
        else
        {
          if (!prevalidated && b_gamma[s] != k_gamma[s]) return false;
          u.gamma_idx[s] = -1;
        }
        u.active_prefix[s] = static_cast<uint16_t>(i_Gamma);
      }
      if (!prevalidated && i_Gamma != ng) return false;
      assert(i_Gamma == ng);

      // Pass 2: verify single-shell RME existence on active shells only
      // (skipped when MatrixElements_* prep already verified particles + Rho/Eta).
      if (!prevalidated)
      {
        for (size_t s = u.first_active; s < ns; ++s)
        {
          if (u.gamma_idx[s] >= 0)
          {
            if (!Gamma[static_cast<size_t>(u.gamma_idx[s])].RME_exist(b_gamma[s],
                                                                      k_gamma[s]))
              return false;
          }
        }
      }

      const size_t n_omega = b_omega.size(); // ns - 1
      if (n_branches_in == 0) return false;

      // Single-shell unified state: no inter-shell couplings to check.
      if (n_omega == 0)
      {
        u.surviving_omega_idx.reserve(n_branches_in);
        for (size_t k = 0; k < n_branches_in; ++k)
          u.surviving_omega_idx.push_back(
              (branch_perm != nullptr) ? branch_perm[k] : static_cast<uint32_t>(k));
        return true;
      }

      // Pass 3: check all Omega-independent coupling steps (where active_prefix
      // is 0 [identity] or 1 [Gamma[0]]) ONCE for all branches.
      if (u.base_rho_acbd.size() < n_omega) u.base_rho_acbd.resize(n_omega);
      if (u.base_eta_acbd.size() < n_omega) u.base_eta_acbd.resize(n_omega);
      size_t first_dep_i = n_omega;

      const auto& G0_u3 = Gamma[0].u3();
      const auto& G0_u4 = Gamma[0].u4();

      for (size_t i = 0; i < n_omega; ++i)
      {
        const uint16_t c = u.active_prefix[i + 1];
        if (c == 0)
        {
          // Unified oOmega[i] is scalar identity [0,0,0][0,0,0,0]:
          // Rho(k, 0, b) = delta_{su3(k),su3(b)}, Eta(k, 0, b) = delta_{su4(k),su4(b)}.
          if (!same_su3_su4(k_omega[i].u3u4(), b_omega[i].u3u4()))
            return false;
          u.base_rho_acbd[i] = 1;
          u.base_eta_acbd[i] = 1;
        }
        else if (c == 1)
        {
          const int rho = u3::Rho(k_omega[i].u3(), G0_u3, b_omega[i].u3());
          if (rho == 0) return false;
          const int eta = u4::Eta(k_omega[i].u4(), G0_u4, b_omega[i].u4());
          if (eta == 0) return false;
          u.base_rho_acbd[i] = static_cast<uint16_t>(rho);
          u.base_eta_acbd[i] = static_cast<uint16_t>(eta);
        }
        else
        {
          first_dep_i = i;
          break;
        }
      }

      u.first_dep_i = first_dep_i;
      const size_t dep_stride = n_omega - first_dep_i;
      u.dep_stride = dep_stride;

      // Single active shell (ng == 1): every step has c <= 1, so all branches
      // survive with identical multiplicities stored in base_rho_acbd/base_eta_acbd.
      if (dep_stride == 0)
      {
        u.surviving_omega_idx.reserve(n_branches_in);
        for (size_t k = 0; k < n_branches_in; ++k)
          u.surviving_omega_idx.push_back(
              (branch_perm != nullptr) ? branch_perm[k] : static_cast<uint32_t>(k));
        return true;
      }

      // Pass 4: check Omega-dependent steps i in [first_dep_i, n_omega), reusing
      // validated prefix multiplicities and short-circuiting repeated failures.
      if (u.cur_rho_acbd.size() < n_omega) u.cur_rho_acbd.resize(n_omega);
      if (u.cur_eta_acbd.size() < n_omega) u.cur_eta_acbd.resize(n_omega);

      std::span<const U3xU4::OmegaElement> prev_omega;
      bool has_prev_omega = false;
      size_t prev_valid_i = first_dep_i;

      size_t last_fail_m = 0;
      const U3xU4::irrep* last_fail_irr = nullptr;

      for (size_t k = 0; k < n_branches_in; ++k)
      {
        const uint32_t orig_idx =
            (branch_perm != nullptr) ? branch_perm[k] : static_cast<uint32_t>(k);
        const std::span<const U3xU4::OmegaElement> Omega = get_omega(orig_idx);
        assert(Omega.size() + 1 == ng);

        if (last_fail_irr != nullptr &&
            same_su3_su4(Omega[last_fail_m].u3u4(), *last_fail_irr))
          continue;

        size_t start_i = first_dep_i;
        if (has_prev_omega)
        {
          while (start_i < prev_valid_i)
          {
            const size_t m =
                static_cast<size_t>(u.active_prefix[start_i + 1] - 2);
            if (!same_su3_su4(Omega[m].u3u4(), prev_omega[m].u3u4())) break;
            ++start_i;
          }
        }

        bool couple = true;
        size_t i = start_i;
        for (; i < n_omega; ++i)
        {
          const size_t m = static_cast<size_t>(u.active_prefix[i + 1] - 2);
          const auto& o_irr = Omega[m];
          const int rho = u3::Rho(k_omega[i].u3(), o_irr.u3(), b_omega[i].u3());
          if (rho == 0)
          {
            couple = false;
            last_fail_m = m;
            last_fail_irr = &o_irr.u3u4();
            break;
          }
          const int eta = u4::Eta(k_omega[i].u4(), o_irr.u4(), b_omega[i].u4());
          if (eta == 0)
          {
            couple = false;
            last_fail_m = m;
            last_fail_irr = &o_irr.u3u4();
            break;
          }
          u.cur_rho_acbd[i] = static_cast<uint16_t>(rho);
          u.cur_eta_acbd[i] = static_cast<uint16_t>(eta);
        }

        prev_omega = Omega;
        has_prev_omega = true;
        prev_valid_i = i;

        if (couple)
        {
          u.surviving_omega_idx.push_back(orig_idx);
          const size_t old_sz = u.rho_acbd.size();
          u.rho_acbd.resize(old_sz + dep_stride);
          u.eta_acbd.resize(old_sz + dep_stride);
          std::memcpy(u.rho_acbd.data() + old_sz,
                      u.cur_rho_acbd.data() + first_dep_i,
                      dep_stride * sizeof(uint16_t));
          std::memcpy(u.eta_acbd.data() + old_sz,
                      u.cur_eta_acbd.data() + first_dep_i,
                      dep_stride * sizeof(uint16_t));
        }
      }

      return !u.surviving_omega_idx.empty();
    }

    // Build the exact row-major SpectatorMap expanding factored core indices
    // (cf, ci) and diagonal spectator index d in [0, D) onto full (p_bra, p_ket)
    // indices for any mix of leading, interior, and trailing passive shells.
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((noinline))
#endif
    void build_spectator_map(const UnifiedShareGammas& uT,
                             const ManyNucleonBasis::Irrep& bra,
                             const ManyNucleonBasis::Irrep& ket,
                             size_t P_lead, size_t D,
                             SpectatorMap& sm)
    {
      struct Axis
      {
        size_t df;
        size_t di;
        bool is_spec;
      };

      const size_t n_shells = uT.n_shells;
      const size_t first_active = uT.first_active;
      const size_t max_axes = 2 * n_shells;
      Axis axes_stack[128];
      std::vector<Axis> axes_heap;
      Axis* const axes = (max_axes <= 128)
                             ? axes_stack
                             : (axes_heap.resize(max_axes), axes_heap.data());
      size_t n_axes = 0;

      const size_t base_start_k = (first_active == 0) ? 1 : first_active;
      if (first_active == 0)
      {
        axes[n_axes++] = {static_cast<size_t>(bra.gamma[0].alphamax()),
                          static_cast<size_t>(ket.gamma[0].alphamax()),
                          false};
      }
      else
      {
        axes[n_axes++] = {P_lead, P_lead, true};
      }
      for (size_t k = base_start_k; k < n_shells; ++k)
      {
        axes[n_axes++] = {static_cast<size_t>(bra.gamma[k].alphamax()),
                          static_cast<size_t>(ket.gamma[k].alphamax()),
                          uT.is_identity_shell(k)};
        const size_t cf = static_cast<size_t>(bra.omega[k - 1].rhomax()) *
                          static_cast<size_t>(bra.omega[k - 1].etamax());
        const size_t ci = static_cast<size_t>(ket.omega[k - 1].rhomax()) *
                          static_cast<size_t>(ket.omega[k - 1].etamax());
        axes[n_axes++] = {cf, ci, false};
      }

      size_t af_core = 1, ai_core = 1;
      size_t bra_amax = 1, ket_amax = 1;
      for (size_t a = 0; a < n_axes; ++a)
      {
        bra_amax *= axes[a].df;
        ket_amax *= axes[a].di;
        if (!axes[a].is_spec)
        {
          af_core *= axes[a].df;
          ai_core *= axes[a].di;
        }
      }
      assert(af_core * D == bra_amax);
      assert(ai_core * D == ket_amax);

      sm.D = D;
      sm.af_core = af_core;
      sm.ai_core = ai_core;
      sm.bra_amax = bra_amax;
      sm.ket_amax = ket_amax;
      sm.core_f_off.resize(af_core);
      sm.core_i_off.resize(ai_core);
      sm.spec_f_off.resize(D);
      sm.spec_i_off.resize(D);
      uint32_t* const cf_off = sm.core_f_off.data();
      uint32_t* const ci_off = sm.core_i_off.data();
      uint32_t* const sf_off = sm.spec_f_off.data();
      uint32_t* const si_off = sm.spec_i_off.data();
      cf_off[0] = 0u;
      ci_off[0] = 0u;
      sf_off[0] = 0u;
      si_off[0] = 0u;

      size_t stride_f = 1, stride_i = 1;
      size_t cur_cf = 1, cur_ci = 1, cur_d = 1;
      for (size_t a = n_axes; a-- > 0;)
      {
        const size_t df = axes[a].df;
        const size_t di = axes[a].di;
        if (axes[a].is_spec)
        {
          if (df > 1)
          {
            for (size_t v = df - 1; v >= 1; --v)
            {
              const uint32_t add_f = static_cast<uint32_t>(v * stride_f);
              const uint32_t add_i = static_cast<uint32_t>(v * stride_i);
              uint32_t* const dst_f = sf_off + v * cur_d;
              uint32_t* const dst_i = si_off + v * cur_d;
              for (size_t j = 0; j < cur_d; ++j)
              {
                dst_f[j] = sf_off[j] + add_f;
                dst_i[j] = si_off[j] + add_i;
              }
            }
            cur_d *= df;
          }
        }
        else
        {
          if (df > 1)
          {
            for (size_t v = df - 1; v >= 1; --v)
            {
              const uint32_t add_f = static_cast<uint32_t>(v * stride_f);
              uint32_t* const dst_f = cf_off + v * cur_cf;
              for (size_t j = 0; j < cur_cf; ++j) dst_f[j] = cf_off[j] + add_f;
            }
            cur_cf *= df;
          }
          if (di > 1)
          {
            for (size_t v = di - 1; v >= 1; --v)
            {
              const uint32_t add_i = static_cast<uint32_t>(v * stride_i);
              uint32_t* const dst_i = ci_off + v * cur_ci;
              for (size_t j = 0; j < cur_ci; ++j) dst_i[j] = ci_off[j] + add_i;
            }
            cur_ci *= di;
          }
        }
        stride_f *= df;
        stride_i *= di;
      }
      assert(cur_d == D && cur_cf == af_core && cur_ci == ai_core);
    }
  } // namespace

  bool UnifiedShareGammas::unify(const MultiShellTensor_ShareGammas_phys& T,
                                 const ManyNucleonBasis::Irrep& bra,
                                 const ManyNucleonBasis::Irrep& ket,
                                 bool prevalidated,
                                 const uint32_t* branch_perm)
  {
    gammas_ptr = &T.Gammas();
    share_tensor = &T;
    single_omega = {};
    const auto& branches = T.Omegas_LLSSTTstrengths();
    return unify_impl(*this, T.Gammas(), branches.size(),
                      [&](size_t b) -> std::span<const OmegaElement>
                      { return branches[b].first; },
                      bra, ket, prevalidated, branch_perm);
  }

  bool UnifiedShareGammas::unify(const MultiShellTensor_phys& T,
                                 const ManyNucleonBasis::Irrep& bra,
                                 const ManyNucleonBasis::Irrep& ket,
                                 bool prevalidated,
                                 const uint32_t* branch_perm)
  {
    gammas_ptr = &T.Gammas();
    share_tensor = nullptr;
    single_omega = T.Omegas();
    return unify_impl(*this, T.Gammas(), 1,
                      [&](size_t) -> std::span<const OmegaElement>
                      { return T.Omegas(); },
                      bra, ket, prevalidated, branch_perm);
  }

  void UnifiedShareGammas::compute_RMEs_stream(
      const ManyNucleonBasis::Irrep& bra,
      const ManyNucleonBasis::Irrep& ket,
      const U3xU4::Table_gelfand& labels,
      U3xU4::RME_db& RMEdb,
      const ActiveBranch* active,
      size_t n_active,
      FactoredBranchCallback on_branch,
      void* ctx,
      SingleRmeThreadCache* single_cache,
      RmeComputeScratch* scratch,
      const SingleRmeBinding* rme_binding) const
  {
    assert(bra.gamma.size() == ket.gamma.size());
    assert(n_shells == ket.gamma.size());
    assert(bra.omega.size() == ket.omega.size());
    assert(ket.gamma.size() == ket.omega.size() + 1);

    if (n_active == 0) return;

    RmeComputeScratch* sc_ptr = scratch;
    if (sc_ptr == nullptr)
    {
      thread_local RmeComputeScratch tl_scratch;
      thread_local uint64_t tl_epoch = 0;
      const uint64_t ep = u9_cache_epoch();
      if (tl_epoch != ep)
      {
        tl_scratch.clear();
        tl_epoch = ep;
      }
      tl_scratch.u3u9_cache.sync();
      tl_scratch.u4u9_cache.sync();
      sc_ptr = &tl_scratch;
    }
    auto& sc = *sc_ptr;
    auto& single_bufs = sc.single_bufs;
    auto& prefix_bufs = sc.prefix_bufs;
    auto& single_views = sc.single_views;
    auto& branch_order = sc.branch_order;
    auto& ws = sc.ws;
    auto& u3u9_cache = sc.u3u9_cache;
    auto& u4u9_cache = sc.u4u9_cache;

    if (single_bufs.size() < n_shells) single_bufs.resize(n_shells);
    if (prefix_bufs.size() < n_shells) prefix_bufs.resize(n_shells);

    constexpr double kSqrt2 = 1.4142135623730950488016887242097;
    static const auto kVacAnn1 = []() {
      std::array<double, 32> tbl{};
      for (size_t n = 0; n < 32; ++n)
        tbl[n] = std::sqrt(2.0 * static_cast<double>(n + 1) *
                           static_cast<double>(n + 2));
      return tbl;
    }();
    static constexpr double kScalarOne = 1.0;
    const RmeStepView kScalarOneView{&kScalarOne, 1u, 1u, 1u, 1u, 1u,
                                     RmeStepView::kPopulated};

    uint8_t* const run_state =
        (rme_binding != nullptr) ? rme_binding->run_state : nullptr;
    RmeStepView* views_ptr = nullptr;
    int8_t phase = 1;

    if (run_state != nullptr && *run_state == GammaRunCache::kValid)
    {
      // Gamma-run fast path: reuse single-shell views & uncoupling phase
      // already resolved for this (bra.gamma, ket.gamma, tensor) run.
      views_ptr = rme_binding->run_views;
      phase = *rme_binding->run_phase;
    }
    else
    {
      if (run_state != nullptr)
      {
        views_ptr = rme_binding->run_views;
      }
      else
      {
        if (single_views.size() < n_shells) single_views.resize(n_shells);
        views_ptr = single_views.data();
      }
      bool cacheable = (run_state != nullptr);

      // Resolve all active single-shell RME views upfront (after WBlockCache
      // J/T pruning): if ANY active shell is identically zero, every Omega
      // branch vanishes, so skip uncoupling phase, passive/spectator setup,
      // all U3U9/U4U9 lookups, contractions, and on_branch emission.
      const uint32_t* const tensor_sst_ids =
          (rme_binding != nullptr) ? rme_binding->tensor_sst_ids : nullptr;
      std::atomic<RME_db::RMEFile*>* const sst_files =
          (rme_binding != nullptr) ? rme_binding->sst_files : nullptr;

      assert(!is_identity_shell(first_active));
      for (size_t s = first_active; s < n_shells; ++s)
      {
        if (is_identity_shell(s)) continue;
        const auto& f = bra.gamma[s];
        const auto& i = ket.gamma[s];
        const auto& T = active_gamma(s);
        const int A_f = f.particles();
        const int A_i = i.particles();

        // Analytical vacuum cases (matches RME_db::get special cases 3.1-3.4).
        if (A_f == 1 && A_i == 0)
        {
          static constexpr double kOne = 1.0;
          views_ptr[s] = {&kOne, 1u, 1u, 1u, 1u, 1u, RmeStepView::kPopulated};
        }
        else if (A_f == 0 && A_i == 1)
        {
          const size_t n = static_cast<size_t>(T.shell());
          if (n < kVacAnn1.size())
          {
            views_ptr[s] = {&kVacAnn1[n], 1u, 1u, 1u, 1u, 1u,
                            RmeStepView::kPopulated};
          }
          else
          {
            auto& sb = single_bufs[s];
            if (sb.data.empty()) sb.data.resize(1);
            sb.data[0] = std::sqrt(2.0 * (static_cast<double>(n) + 1.0) *
                                   (static_cast<double>(n) + 2.0));
            views_ptr[s] = {sb.data.data(), 1u, 1u, 1u, 1u, 1u,
                            RmeStepView::kPopulated};
            cacheable = false;
          }
        }
        else if (A_f == 2 && A_i == 0)
        {
          static constexpr double kValSqrt2 = kSqrt2;
          views_ptr[s] = {&kValSqrt2, 1u, 1u, 1u, 1u, 1u,
                          RmeStepView::kPopulated};
        }
        else if (A_f == 0 && A_i == 2)
        {
          if (rme_binding != nullptr && rme_binding->vac_ann2 != nullptr)
          {
            if (!rme_binding->vac_ann2_ready[s])
            {
              rme_binding->vac_ann2[s] =
                  -kSqrt2 * std::sqrt(static_cast<double>(i.dim()));
              rme_binding->vac_ann2_ready[s] = 1;
            }
            views_ptr[s] = {&rme_binding->vac_ann2[s], 1u, 1u, 1u, 1u, 1u,
                            RmeStepView::kPopulated};
          }
          else
          {
            auto& sb = single_bufs[s];
            if (sb.data.empty()) sb.data.resize(1);
            sb.data[0] = -kSqrt2 * std::sqrt(static_cast<double>(i.dim()));
            views_ptr[s] = {sb.data.data(), 1u, 1u, 1u, 1u, 1u,
                            RmeStepView::kPopulated};
            cacheable = false;
          }
        }
        else if (single_cache != nullptr)
        {
          // Pointer-stable zero-copy hit directly into RME_db DoubleArena.
          const RmeStepView sv =
              (tensor_sst_ids != nullptr)
                  ? single_cache->get_bound(
                        tensor_sst_ids[static_cast<size_t>(gamma_idx[s])],
                        sst_files, T, f, i, labels, RMEdb)
                  : single_cache->get(T, f, i, labels, RMEdb);
          if (sv.is_zero())
          {
            if (run_state != nullptr) *run_state = GammaRunCache::kZero;
            sc.maybe_shrink();
            return;
          }
          views_ptr[s] = sv;
        }
        else
        {
          // Pointer-stable zero-copy view directly into RME_db DoubleArena.
          const RmeDataView v = RMEdb.get_view(T, f, i, labels);
          assert(!v.empty());
          if (v.is_zero)
          {
            if (run_state != nullptr) *run_state = GammaRunCache::kZero;
            sc.maybe_shrink();
            return;
          }
          views_ptr[s] = {v.data,
                          static_cast<uint32_t>(v.af),
                          static_cast<uint32_t>(v.ai),
                          static_cast<uint32_t>(v.a0),
                          static_cast<uint32_t>(v.rho),
                          static_cast<uint32_t>(v.eta),
                          RmeStepView::kPopulated};
        }
      }

      phase = uncoupling_phase(*this, bra, ket);

      // Passive (identity) shells after first_active always contract as scalar
      // 1x1 views (their amax x amax diagonal multiplicity is factored into
      // SpectatorMap without ever materializing dense identity matrices).
      // Because kScalarOneView points to static storage, this is always
      // cacheable in GammaRunCache regardless of amax.
      for (size_t s = first_active + 1; s < n_shells; ++s)
      {
        if (!is_identity_shell(s)) continue;
        assert(bra.gamma[s] == ket.gamma[s]);
        views_ptr[s] = kScalarOneView;
      }

      if (cacheable)
      {
        *rme_binding->run_phase = phase;
        *run_state = GammaRunCache::kValid;
      }
    }

    // Factored spectator multiplicity:
    // Every leading shell s < first_active (and leading omega i + 1 < first_active)
    // and every passive shell s > first_active contracts as a 1x1 scalar
    // identity, shrinking every intermediate prefix tensor by D^2. When
    // D == 1 (the common fast path), spec_map_ptr stays nullptr with zero
    // extra overhead; when D > 1, build_spectator_map() maps core (cf, ci) and
    // diagonal spectator d in [0, D) onto exact full (p_bra, p_ket) indices.
    size_t P_lead = 1;
    if (first_active > 0)
    {
      for (size_t s = 0; s < first_active; ++s) P_lead *= bra.gamma[s].alphamax();
      for (size_t i = 0; i + 1 < first_active; ++i)
      {
        assert(bra.omega[i].rhomax() == ket.omega[i].rhomax());
        assert(bra.omega[i].etamax() == ket.omega[i].etamax());
        P_lead *= static_cast<size_t>(bra.omega[i].rhomax()) *
                  static_cast<size_t>(bra.omega[i].etamax());
      }
    }
    size_t D_spec = P_lead;
    for (size_t s = first_active + 1; s < n_shells; ++s)
    {
      if (is_identity_shell(s))
      {
        assert(bra.gamma[s].alphamax() == ket.gamma[s].alphamax());
        D_spec *= bra.gamma[s].alphamax();
      }
    }
    const SpectatorMap* spec_map_ptr = nullptr;
    if (D_spec > 1)
    {
      build_spectator_map(*this, bra, ket, P_lead, D_spec, sc.spec_map);
      spec_map_ptr = &sc.spec_map;
    }

    // When first_active == 0 and n_shells == 1, the k-loop executes zero
    // times, so stage shell 0 into prefix_bufs[0]. For n_shells > 1, shell 0
    // (or kScalarOneView when first_active > 0) is fed directly into step
    // k = base_start_k without touching prefix_bufs[first_active - 1].
    if (first_active == 0 && n_shells == 1)
    {
      const RmeStepView& s0_view = views_ptr[0];
      auto& p0 = prefix_bufs[0];
      p0.af = s0_view.af;
      p0.ai = s0_view.ai;
      p0.a0 = s0_view.a0;
      p0.rho = s0_view.rho;
      p0.eta = s0_view.eta;
      const size_t n0 = s0_view.len();
      double* d0 = rme_detail::ensure_buf(p0.data, n0);
      if (n0 > 0) std::memcpy(d0, s0_view.data, n0 * sizeof(double));
    }

    // When unify() did not receive a pre-sorted branch_perm, sort active
    // branches lexicographically by original Omega chain to maximize prefix reuse.
    const bool need_sort = (!branches_sorted && n_active > 2);
    if (need_sort)
    {
      branch_order.resize(n_active);
      for (size_t a = 0; a < n_active; ++a) branch_order[a] = a;
      std::sort(branch_order.begin(), branch_order.end(),
                [&](size_t aa, size_t ab)
      {
        const auto& oa =
            orig_omega(surviving_omega_idx[active[aa].surviving_pos]);
        const auto& ob =
            orig_omega(surviving_omega_idx[active[ab].surviving_pos]);
        for (size_t m = 0; m < oa.size(); ++m)
        {
          if (oa[m].u3u4() != ob[m].u3u4()) return oa[m].u3u4() < ob[m].u3u4();
          if (oa[m].rhomax() != ob[m].rhomax())
            return oa[m].rhomax() < ob[m].rhomax();
          if (oa[m].etamax() != ob[m].etamax())
            return oa[m].etamax() < ob[m].etamax();
        }
        return false;
      });
    }

    const size_t base_start_k = (first_active == 0) ? 1 : first_active;
    std::span<const U3xU4::OmegaElement> prev_omega;
    bool has_prev_omega = false;
    // Invariant when has_prev_omega: prefix_bufs[k] is valid for prev_omega
    // for all k in [base_start_k, prev_valid_k). When prev_aborted is true,
    // prev_omega vanished identically at step k = prev_valid_k (< n_shells).
    size_t prev_valid_k = base_start_k;
    bool prev_aborted = false;

    for (size_t idx = 0; idx < n_active; ++idx)
    {
      const size_t active_idx = need_sort ? branch_order[idx] : idx;
      const size_t b = active[active_idx].surviving_pos;
      const uint32_t orig_idx = surviving_omega_idx[b];
      const std::span<const U3xU4::OmegaElement> cur_omega = orig_omega(orig_idx);

      size_t start_k = base_start_k;
      if (has_prev_omega && n_shells > 1)
      {
        size_t diff_m = 0;
        while (diff_m < cur_omega.size() &&
               cur_omega[diff_m].u3u4() == prev_omega[diff_m].u3u4() &&
               cur_omega[diff_m].rhomax() == prev_omega[diff_m].rhomax() &&
               cur_omega[diff_m].etamax() == prev_omega[diff_m].etamax())
          ++diff_m;

        size_t k_reuse = first_active;
        while (k_reuse + 1 < n_shells &&
               static_cast<size_t>(active_prefix[k_reuse + 1]) <= diff_m + 1)
          ++k_reuse;
        const size_t omega_start_k = k_reuse + 1;

        // If the previous branch vanished at step prev_valid_k and this branch
        // has identical Omega couplings through prev_valid_k, it vanishes at
        // the exact same step without touching prefix_bufs or U9 caches.
        if (prev_aborted && omega_start_k > prev_valid_k) continue;

        // Never read past the last actually-written prefix buffer.
        start_k = std::min(omega_start_k, prev_valid_k);
      }

      bool aborted = false;
      size_t aborted_k = n_shells;
      for (size_t k = start_k; k < n_shells; ++k)
      {
        const RmeStepView& RMEsR = views_ptr[k];
        const RmeStepView RMEsL =
            (k == base_start_k)
                ? ((first_active == 0) ? views_ptr[0] : kScalarOneView)
                : RmeStepView(prefix_bufs[k - 1]);

        const U3xU4::irrep& A =
            (k > 1) ? ket.omega[k - 2].u3u4() : ket.gamma[0].u3u4();
        const U3xU4::irrep& B =
            (k > 1) ? omega_u3u4(orig_idx, k - 2) : gamma_u3u4(0);
        const U3xU4::irrep& AB =
            (k > 1) ? bra.omega[k - 2].u3u4() : bra.gamma[0].u3u4();

        const U3xU4::irrep& C = ket.gamma[k];
        const U3xU4::irrep& D = gamma_u3u4(k);
        const U3xU4::irrep& CD = bra.gamma[k];

        const U3xU4::irrep& AC = ket.omega[k - 1];
        const U3xU4::irrep& BD = omega_u3u4(orig_idx, k - 1);
        const U3xU4::irrep& ABCD = bra.omega[k - 1];

        const int rhoACmax = ket.omega[k - 1].rhomax();
        const int rhoBDmax = omega_rhomax(orig_idx, k - 1);
        const int rhoABCDmax = bra.omega[k - 1].rhomax();
        const int rhoABmax = static_cast<int>(RMEsL.rho);
        const int rhoCDmax = static_cast<int>(RMEsR.rho);
        const int rhoACBDmax = static_cast<int>(branch_rho_acbd(b, k - 1));

        const double* u3_ptr = rme_detail::fetch_U3U9(
            u3u9_cache, A.u3(), B.u3(), C.u3(), D.u3(), AB.u3(), CD.u3(),
            AC.u3(), BD.u3(), ABCD.u3(), rhoACmax, rhoBDmax,
            rhoABCDmax, rhoABmax, rhoCDmax, rhoACBDmax);
        if (u3_ptr == nullptr)
        {
          aborted = true;
          aborted_k = k;
          break;
        }

        const int etaACmax = ket.omega[k - 1].etamax();
        const int etaBDmax = omega_etamax(orig_idx, k - 1);
        const int etaABCDmax = bra.omega[k - 1].etamax();
        const int etaABmax = static_cast<int>(RMEsL.eta);
        const int etaCDmax = static_cast<int>(RMEsR.eta);
        const int etaACBDmax = static_cast<int>(branch_eta_acbd(b, k - 1));

        const double* u4_ptr = rme_detail::fetch_U4U9(
            u4u9_cache, A.u4(), B.u4(), C.u4(), D.u4(), AB.u4(), CD.u4(),
            AC.u4(), BD.u4(), ABCD.u4(), etaACmax, etaBDmax,
            etaABCDmax, etaABmax, etaCDmax, etaACBDmax);
        if (u4_ptr == nullptr)
        {
          aborted = true;
          aborted_k = k;
          break;
        }

        rme_detail::contract_rme_step(
            RMEsL, RMEsR, u3_ptr, u4_ptr,
            static_cast<size_t>(rhoACmax), static_cast<size_t>(rhoBDmax),
            static_cast<size_t>(rhoABCDmax), static_cast<size_t>(rhoACBDmax),
            static_cast<size_t>(etaACmax), static_cast<size_t>(etaBDmax),
            static_cast<size_t>(etaABCDmax), static_cast<size_t>(etaACBDmax),
            ws, prefix_bufs[k]);
      }

      prev_omega = cur_omega;
      has_prev_omega = true;
      prev_aborted = aborted;
      prev_valid_k = aborted ? aborted_k : n_shells;

      if (aborted) continue;

      const RmeStepBuf& fin = prefix_bufs[n_shells - 1];
      on_branch(ctx, active_idx, fin, phase, spec_map_ptr);
    }

    sc.maybe_shrink();
  }

  void UnifiedShareGammas::compute_RMEs_stream(
      const ManyNucleonBasis::Irrep& bra,
      const ManyNucleonBasis::Irrep& ket,
      const U3xU4::Table_gelfand& labels,
      U3xU4::RME_db& RMEdb,
      const ActiveBranch* active,
      size_t n_active,
      BranchCallback on_branch,
      void* ctx,
      SingleRmeThreadCache* single_cache,
      RmeComputeScratch* scratch,
      const SingleRmeBinding* rme_binding) const
  {
    struct ExpandCtx
    {
      BranchCallback user_cb;
      void* user_ctx;
      RmeStepBuf expanded;
    };
    ExpandCtx ectx{on_branch, ctx, {}};

    auto adapter = [](void* raw, size_t active_idx, const RmeStepBuf& fin,
                      int8_t phase, const SpectatorMap* spec_map)
    {
      auto* e = static_cast<ExpandCtx*>(raw);
      if (spec_map == nullptr)
      {
        e->user_cb(e->user_ctx, active_idx, fin, phase);
        return;
      }
      const SpectatorMap& sm = *spec_map;
      const size_t K = fin.a0 * fin.rho * fin.eta;
      const size_t n_full = sm.bra_amax * sm.ket_amax * K;
      auto& out = e->expanded;
      out.af = sm.bra_amax;
      out.ai = sm.ket_amax;
      out.a0 = fin.a0;
      out.rho = fin.rho;
      out.eta = fin.eta;
      double* const dst = rme_detail::ensure_buf(out.data, n_full);
      std::memset(dst, 0, n_full * sizeof(double));
      const double* const src = fin.data.data();
      const uint32_t* const cf_off = sm.core_f_off.data();
      const uint32_t* const ci_off = sm.core_i_off.data();
      const uint32_t* const sf_off = sm.spec_f_off.data();
      const uint32_t* const si_off = sm.spec_i_off.data();
      for (size_t cf = 0; cf < sm.af_core; ++cf)
      {
        const uint32_t base_f = cf_off[cf];
        for (size_t ci = 0; ci < sm.ai_core; ++ci)
        {
          const uint32_t base_i = ci_off[ci];
          const double* const r_row = src + (cf * sm.ai_core + ci) * K;
          for (size_t d = 0; d < sm.D; ++d)
          {
            const size_t p_bra = base_f + sf_off[d];
            const size_t p_ket = base_i + si_off[d];
            std::memcpy(dst + (p_bra * sm.ket_amax + p_ket) * K,
                        r_row, K * sizeof(double));
          }
        }
      }
      e->user_cb(e->user_ctx, active_idx, out, phase);
    };

    compute_RMEs_stream(
        bra, ket, labels, RMEdb, active, n_active,
        static_cast<FactoredBranchCallback>(adapter), &ectx,
        single_cache, scratch, rme_binding);
  }

  void UnifiedShareGammas::compute_RMEs(const ManyNucleonBasis::Irrep& bra,
                                        const ManyNucleonBasis::Irrep& ket,
                                        const U3xU4::Table_gelfand& labels,
                                        U3xU4::RME_db& RMEdb,
                                        std::vector<sam::RME>& out,
                                        SingleRmeThreadCache* single_cache) const
  {
    const size_t n_br = surviving_omega_idx.size();
    out.resize(n_br);
    if (n_br == 0) return;

    std::vector<ActiveBranch> all(n_br);
    for (size_t b = 0; b < n_br; ++b)
      all[b] = {static_cast<uint32_t>(b), 0u};

    struct CollectCtx
    {
      const UnifiedShareGammas* self;
      std::vector<sam::RME>* out;
      size_t bra_amax;
      size_t ket_amax;
    };
    CollectCtx cctx{this, &out, alphamax(bra.gamma, bra.omega),
                    alphamax(ket.gamma, ket.omega)};

    auto emit = [](void* raw, size_t b, const RmeStepBuf& fin, int8_t phase,
                   const SpectatorMap* spec_map)
    {
      auto* c = static_cast<CollectCtx*>(raw);
      assert(fin.a0 == c->self->tensor_alphamax(c->self->surviving_omega_idx[b]));
      if (spec_map == nullptr)
      {
        assert(fin.af == c->bra_amax);
        assert(fin.ai == c->ket_amax);
        const size_t n = fin.len();
        std::vector<double> rmes_out(n);
        if (phase == -1)
          for (size_t i = 0; i < n; ++i) rmes_out[i] = -fin.data[i];
        else
          std::memcpy(rmes_out.data(), fin.data.data(), n * sizeof(double));
        (*c->out)[b] = sam::RME(std::move(rmes_out), fin.af, fin.ai, fin.a0,
                                fin.rho, fin.eta);
        return;
      }

      const SpectatorMap& sm = *spec_map;
      assert(sm.bra_amax == c->bra_amax);
      assert(sm.ket_amax == c->ket_amax);
      assert(fin.af == sm.af_core && fin.ai == sm.ai_core);
      const size_t K = fin.a0 * fin.rho * fin.eta;
      const size_t n_full = sm.bra_amax * sm.ket_amax * K;
      std::vector<double> rmes_out(n_full, 0.0);
      const double* const src = fin.data.data();
      double* const dst = rmes_out.data();
      const uint32_t* const cf_off = sm.core_f_off.data();
      const uint32_t* const ci_off = sm.core_i_off.data();
      const uint32_t* const sf_off = sm.spec_f_off.data();
      const uint32_t* const si_off = sm.spec_i_off.data();
      if (phase == -1)
      {
        for (size_t cf = 0; cf < sm.af_core; ++cf)
        {
          const uint32_t base_f = cf_off[cf];
          for (size_t ci = 0; ci < sm.ai_core; ++ci)
          {
            const uint32_t base_i = ci_off[ci];
            const double* const r_row = src + (cf * sm.ai_core + ci) * K;
            for (size_t d = 0; d < sm.D; ++d)
            {
              const size_t p_bra = base_f + sf_off[d];
              const size_t p_ket = base_i + si_off[d];
              double* const out_row = dst + (p_bra * sm.ket_amax + p_ket) * K;
              for (size_t k = 0; k < K; ++k) out_row[k] = -r_row[k];
            }
          }
        }
      }
      else
      {
        for (size_t cf = 0; cf < sm.af_core; ++cf)
        {
          const uint32_t base_f = cf_off[cf];
          for (size_t ci = 0; ci < sm.ai_core; ++ci)
          {
            const uint32_t base_i = ci_off[ci];
            const double* const r_row = src + (cf * sm.ai_core + ci) * K;
            for (size_t d = 0; d < sm.D; ++d)
            {
              const size_t p_bra = base_f + sf_off[d];
              const size_t p_ket = base_i + si_off[d];
              std::memcpy(dst + (p_bra * sm.ket_amax + p_ket) * K,
                          r_row, K * sizeof(double));
            }
          }
        }
      }
      (*c->out)[b] = sam::RME(std::move(rmes_out), sm.bra_amax, sm.ket_amax,
                              fin.a0, fin.rho, fin.eta);
    };

    compute_RMEs_stream(
        bra, ket, labels, RMEdb, all.data(), n_br,
        static_cast<FactoredBranchCallback>(emit), &cctx, single_cache);

    // Fill any branches pruned due to an identically-zero single-shell RME or
    // zero U3U9/U4U9 recoupling block with exact-shaped zero sam::RMEs.
    const size_t n_omega = bra.omega.size();
    for (size_t b = 0; b < n_br; ++b)
    {
      if (!out[b].empty()) continue;
      const uint32_t orig_idx = surviving_omega_idx[b];
      const size_t a0 = tensor_alphamax(orig_idx);
      const size_t rho =
          (n_omega > 0)
              ? static_cast<size_t>(branch_rho_acbd(b, n_omega - 1))
              : static_cast<size_t>(u3::Rho(ket.gamma[0].u3(),
                                            terminal_irrep(orig_idx).u3(),
                                            bra.gamma[0].u3()));
      const size_t eta =
          (n_omega > 0)
              ? static_cast<size_t>(branch_eta_acbd(b, n_omega - 1))
              : static_cast<size_t>(u4::Eta(ket.gamma[0].u4(),
                                            terminal_irrep(orig_idx).u4(),
                                            bra.gamma[0].u4()));
      const size_t n = cctx.bra_amax * cctx.ket_amax * a0 * rho * eta;
      out[b] = sam::RME(std::vector<double>(n, 0.0), cctx.bra_amax,
                        cctx.ket_amax, a0, rho, eta);
    }
  }
} // namespace U3xU4
