// Implementation of UnifiedShareGammas::unify() and compute_RMEs():
// zero-copy tensor unification + leading-spectator skip, Omega prefix sharing,
// per-thread single-shell RME caching, and factored GEMM RME contraction.

#include <algorithm>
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
      BranchCallback on_branch,
      void* ctx,
      SingleRmeThreadCache* single_cache,
      RmeComputeScratch* scratch) const
  {
    assert(bra.gamma.size() == ket.gamma.size());
    assert(n_shells == ket.gamma.size());
    assert(bra.omega.size() == ket.omega.size());
    assert(ket.gamma.size() == ket.omega.size() + 1);

    if (n_active == 0) return;

    const auto phase = uncoupling_phase(*this, bra, ket);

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
    single_views.assign(n_shells, RmeStepView{});

    constexpr double kSqrt2 = 1.4142135623730950488016887242097;

    auto get_single = [&](size_t k) -> RmeStepView
    {
      if (single_views[k].data == nullptr)
      {
        const auto& f = bra.gamma[k];
        const auto& i = ket.gamma[k];
        if (is_identity_shell(k))
        {
          auto& sb = single_bufs[k];
          const size_t amax = f.alphamax();
          assert(f == i);
          sb.af = amax;
          sb.ai = amax;
          sb.a0 = 1;
          sb.rho = 1;
          sb.eta = 1;
          double* d = rme_detail::ensure_buf(sb.data, amax * amax);
          if (amax == 1)
          {
            d[0] = 1.0;
          }
          else
          {
            std::memset(d, 0, amax * amax * sizeof(double));
            for (size_t a = 0; a < amax; ++a) d[a * amax + a] = 1.0;
          }
          single_views[k] = sb;
        }
        else
        {
          const auto& T = active_gamma(k);
          const int A_f = f.particles();
          const int A_i = i.particles();

          // Analytical vacuum cases (matches RME_db::get special cases 3.1-3.4).
          if (A_f == 1 && A_i == 0)
          {
            auto& sb = single_bufs[k];
            sb.af = sb.ai = sb.a0 = sb.rho = sb.eta = 1;
            if (sb.data.empty()) sb.data.resize(1);
            sb.data[0] = 1.0;
            single_views[k] = sb;
          }
          else if (A_f == 0 && A_i == 1)
          {
            auto& sb = single_bufs[k];
            const double n = static_cast<double>(T.shell());
            sb.af = sb.ai = sb.a0 = sb.rho = sb.eta = 1;
            if (sb.data.empty()) sb.data.resize(1);
            sb.data[0] = std::sqrt(2.0 * (n + 1.0) * (n + 2.0));
            single_views[k] = sb;
          }
          else if (A_f == 2 && A_i == 0)
          {
            auto& sb = single_bufs[k];
            sb.af = sb.ai = sb.a0 = sb.rho = sb.eta = 1;
            if (sb.data.empty()) sb.data.resize(1);
            sb.data[0] = kSqrt2;
            single_views[k] = sb;
          }
          else if (A_f == 0 && A_i == 2)
          {
            auto& sb = single_bufs[k];
            sb.af = sb.ai = sb.a0 = sb.rho = sb.eta = 1;
            if (sb.data.empty()) sb.data.resize(1);
            sb.data[0] = -kSqrt2 * std::sqrt(static_cast<double>(i.dim()));
            single_views[k] = sb;
          }
          else if (single_cache != nullptr)
          {
            // Pointer-stable zero-copy hit directly into RME_db DoubleArena.
            single_views[k] = single_cache->get(T, f, i, labels, RMEdb);
          }
          else
          {
            // Pointer-stable zero-copy view directly into RME_db DoubleArena.
            const RmeDataView v = RMEdb.get_view(T, f, i, labels);
            assert(!v.empty());
            single_views[k] = {v.data, v.af, v.ai, v.a0, v.rho, v.eta};
          }
        }
      }
      return single_views[k];
    };

    // Leading spectator skip:
    // Every shell s < first_active is an identity operator with identical
    // bra/ket gammas and omegas, so the combined prefix RME across shells
    // [0 .. first_active - 1] is identically the P x P identity matrix.
    // When first_active == 0 and n_shells > 1, shell 0 is read directly via
    // s0_view without copying into prefix_bufs[0].
    RmeStepView s0_view{};
    if (first_active == 0)
    {
      s0_view = get_single(0);
      if (n_shells == 1)
      {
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
    }
    else
    {
      size_t P = 1;
      for (size_t s = 0; s < first_active; ++s) P *= bra.gamma[s].alphamax();
      for (size_t i = 0; i + 1 < first_active; ++i)
      {
        assert(bra.omega[i].rhomax() == ket.omega[i].rhomax());
        assert(bra.omega[i].etamax() == ket.omega[i].etamax());
        P *= static_cast<size_t>(bra.omega[i].rhomax()) *
             static_cast<size_t>(bra.omega[i].etamax());
      }
      auto& p = prefix_bufs[first_active - 1];
      p.af = P;
      p.ai = P;
      p.a0 = 1;
      p.rho = 1;
      p.eta = 1;
      double* d = rme_detail::ensure_buf(p.data, P * P);
      if (P == 1)
      {
        d[0] = 1.0;
      }
      else
      {
        std::memset(d, 0, P * P * sizeof(double));
        for (size_t a = 0; a < P; ++a) d[a * P + a] = 1.0;
      }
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

    std::span<const U3xU4::OmegaElement> prev_omega;
    bool has_prev_omega = false;

    for (size_t idx = 0; idx < n_active; ++idx)
    {
      const size_t active_idx = need_sort ? branch_order[idx] : idx;
      const size_t b = active[active_idx].surviving_pos;
      const uint32_t orig_idx = surviving_omega_idx[b];
      const std::span<const U3xU4::OmegaElement> cur_omega = orig_omega(orig_idx);

      size_t start_k = (first_active == 0) ? 1 : first_active;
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
        start_k = k_reuse + 1;
      }

      for (size_t k = start_k; k < n_shells; ++k)
      {
        const RmeStepView RMEsR = get_single(k);
        const RmeStepView RMEsL =
            (k == 1 && first_active == 0) ? s0_view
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

      const RmeStepBuf& fin = prefix_bufs[n_shells - 1];
      on_branch(ctx, active_idx, fin, phase);
    }

    sc.maybe_shrink();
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

    auto emit = [](void* raw, size_t b, const RmeStepBuf& fin, int8_t phase)
    {
      auto* c = static_cast<CollectCtx*>(raw);
      assert(fin.af == c->bra_amax);
      assert(fin.ai == c->ket_amax);
      assert(fin.a0 == c->self->tensor_alphamax(c->self->surviving_omega_idx[b]));
      const size_t n = fin.len();
      std::vector<double> rmes_out(n);
      if (phase == -1)
        for (size_t i = 0; i < n; ++i) rmes_out[i] = -fin.data[i];
      else
        std::memcpy(rmes_out.data(), fin.data.data(), n * sizeof(double));
      (*c->out)[b] = sam::RME(std::move(rmes_out), fin.af, fin.ai, fin.a0,
                              fin.rho, fin.eta);
    };

    compute_RMEs_stream(bra, ket, labels, RMEdb, all.data(), n_br,
                        emit, &cctx, single_cache);
  }
} // namespace U3xU4
