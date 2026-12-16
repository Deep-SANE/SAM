// Implementation of UnifiedShareGammas::unify() and compute_RMEs():
// zero-copy tensor unification + leading-spectator skip, Omega prefix sharing,
// per-thread single-shell RME caching, and factored GEMM RME contraction.

#include <algorithm>
#include <array>
#include <bit>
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

    inline bool same_om5(const uint8_t a[5], const uint8_t b[5]) noexcept
    {
      return a[0] == b[0] && a[1] == b[1] &&
             a[2] == b[2] && a[3] == b[3] && a[4] == b[4];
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

    template <class GetOmega>
    bool unify_live_impl(UnifiedShareGammas& u,
                         const SingleShellTensors& Gamma,
                         std::span<const LiveBranch> live_branches,
                         GetOmega&& get_omega,
                         const ManyNucleonBasis::Irrep& bra,
                         const ManyNucleonBasis::Irrep& ket,
                         bool first_shell_checked,
                         uint32_t shell_mask,
                         const uint8_t* g0_irrep,
                         const uint8_t* ubra_shells)
    {
      const auto& b_gamma = bra.gamma;
      const auto& b_omega = bra.omega;
      const auto& k_omega = ket.omega;

      const size_t ns = b_gamma.size();
      const size_t n_live = live_branches.size();

      u.n_shells = ns;
      u.branches_sorted = true;
      u.surviving_omega_idx.clear();
      u.active_branches.clear();
      u.rho_acbd.clear();
      u.eta_acbd.clear();

      if (n_live == 0 || ns == 0) return false;

      const bool use_mask = (shell_mask != 0 && ubra_shells != nullptr);
      const size_t ng = use_mask
          ? static_cast<size_t>(std::popcount(shell_mask))
          : Gamma.size();
      if (ng == 0 || ng > ns) return false;

      const size_t n_omega = b_omega.size(); // ns - 1
      if (u.gamma_idx.size() < ns) u.gamma_idx.resize(ns);
      if (u.active_prefix.size() < ns) u.active_prefix.resize(ns);
      int16_t* const gi = u.gamma_idx.data();
      uint16_t* const ap = u.active_prefix.data();

      size_t first_active = ns;
      size_t first_dep_i = n_omega;
      size_t i_Gamma = 0;

      // Pass 1: match ascending shells using precomputed shell_mask + ubra_shells
      // (zero reads of tensor.Gammas() in the hot path).
      if (use_mask)
      {
        for (size_t s = 0; s < ns; ++s)
        {
          const uint8_t sh = ubra_shells[s];
          if (sh < 32 && ((shell_mask >> sh) & 1u))
          {
            if (first_active == ns) first_active = s;
            gi[s] = static_cast<int16_t>(i_Gamma);
            ++i_Gamma;
            if (i_Gamma == 2 && s > 0) first_dep_i = s - 1;
          }
          else
          {
            gi[s] = -1;
          }
          ap[s] = static_cast<uint16_t>(i_Gamma);
        }
      }
      else
      {
        for (size_t s = 0; s < ns; ++s)
        {
          const int shell = b_gamma[s].shell();
          if (i_Gamma < ng && Gamma[i_Gamma].shell() == shell)
          {
            if (first_active == ns) first_active = s;
            gi[s] = static_cast<int16_t>(i_Gamma);
            ++i_Gamma;
            if (i_Gamma == 2 && s > 0) first_dep_i = s - 1;
          }
          else
          {
            gi[s] = -1;
          }
          ap[s] = static_cast<uint16_t>(i_Gamma);
        }
      }

      u.first_active = first_active;
      u.first_dep_i = first_dep_i;
      const size_t dep_stride = n_omega - first_dep_i;
      u.dep_stride = dep_stride;

      if (n_omega == 0)
      {
        u.surviving_omega_idx.resize(n_live);
        u.active_branches.resize(n_live);
        for (uint32_t k = 0; k < n_live; ++k)
        {
          u.surviving_omega_idx[k] = live_branches[k].orig_idx;
          u.active_branches[k] = {k, live_branches[k].handle};
        }
        return true;
      }

      // Pass 3: branch-free split into leading c == 0 steps [0, first_c1_i)
      // and c == 1 steps [first_c1_i, first_dep_i).
      if (u.base_rho_acbd.size() < n_omega) u.base_rho_acbd.resize(n_omega);
      if (u.base_eta_acbd.size() < n_omega) u.base_eta_acbd.resize(n_omega);
      uint16_t* const base_rho = u.base_rho_acbd.data();
      uint16_t* const base_eta = u.base_eta_acbd.data();

      const size_t first_c1_i = (first_active > 0) ? (first_active - 1) : 0;
      if (first_shell_checked)
      {
        for (size_t i = 0; i < first_c1_i; ++i)
        {
          base_rho[i] = 1;
          base_eta[i] = 1;
        }
      }
      else
      {
        for (size_t i = 0; i < first_c1_i; ++i)
        {
          if (!same_su3_su4(k_omega[i].u3u4(), b_omega[i].u3u4()))
            return false;
          base_rho[i] = 1;
          base_eta[i] = 1;
        }
      }

      const size_t c1_check_end = std::min(first_dep_i, n_omega - 1);
      if (first_c1_i < c1_check_end)
      {
        const int g0_lam = g0_irrep ? static_cast<int>(g0_irrep[0]) : Gamma[0].u3().lam();
        const int g0_mu  = g0_irrep ? static_cast<int>(g0_irrep[1]) : Gamma[0].u3().mu();
        const u4::irrep g0_u4 = g0_irrep
            ? u4::irrep(static_cast<utils::UInt8>(g0_irrep[2]),
                        static_cast<utils::UInt8>(g0_irrep[3]),
                        static_cast<utils::UInt8>(g0_irrep[4]))
            : Gamma[0].u4();
        for (size_t i = first_c1_i; i < c1_check_end; ++i)
        {
          const int rho = su3::Rho(k_omega[i].u3().lam(), k_omega[i].u3().mu(),
                                   g0_lam, g0_mu,
                                   b_omega[i].u3().lam(), b_omega[i].u3().mu());
          if (rho == 0) return false;
          const int eta = u4::Eta(k_omega[i].u4(), g0_u4, b_omega[i].u4());
          if (eta == 0) return false;
          base_rho[i] = static_cast<uint16_t>(rho);
          base_eta[i] = static_cast<uint16_t>(eta);
        }
      }

      // Single active shell (ng == 1): final step i == n_omega - 1 uses the
      // pre-validated terminal (rhomax, etamax) from live_branches[0].
      if (dep_stride == 0)
      {
        base_rho[n_omega - 1] = live_branches[0].rhomax;
        base_eta[n_omega - 1] = live_branches[0].etamax;
        u.surviving_omega_idx.resize(n_live);
        u.active_branches.resize(n_live);
        for (uint32_t k = 0; k < n_live; ++k)
        {
          u.surviving_omega_idx[k] = live_branches[k].orig_idx;
          u.active_branches[k] = {k, live_branches[k].handle};
        }
        return true;
      }

      // Fast path (dep_stride == 1): the only Omega-dependent step is the
      // terminal shell i == n_omega - 1, already pre-validated in live_branches.
      if (dep_stride == 1)
      {
        u.surviving_omega_idx.resize(n_live);
        u.active_branches.resize(n_live);
        u.rho_acbd.resize(n_live);
        u.eta_acbd.resize(n_live);
        uint32_t* const s_dst = u.surviving_omega_idx.data();
        ActiveBranch* const a_dst = u.active_branches.data();
        uint16_t* const r_dst = u.rho_acbd.data();
        uint16_t* const e_dst = u.eta_acbd.data();
        for (uint32_t k = 0; k < n_live; ++k)
        {
          const auto& lb = live_branches[k];
          s_dst[k] = lb.orig_idx;
          a_dst[k] = {k, lb.handle};
          r_dst[k] = lb.rhomax;
          e_dst[k] = lb.etamax;
        }
        return true;
      }

      const bool inline_om = (live_branches[0].n_om <= 3);
      const bool can_skip = (n_live <= 65535);

      // Fast path (dep_stride == 2): exactly ONE intermediate step
      // i == first_dep_i with m == ap[first_dep_i + 1] - 2 == 0.
      // Because live_branches[k..skip[0]) all share identical om[0], evaluate
      // Rho/Eta ONCE per om[0] group and either skip or bulk-emit the group.
      if (dep_stride == 2 && inline_om && can_skip)
      {
        const int k_lam = k_omega[first_dep_i].u3().lam();
        const int k_mu  = k_omega[first_dep_i].u3().mu();
        const int b_lam = b_omega[first_dep_i].u3().lam();
        const int b_mu  = b_omega[first_dep_i].u3().mu();
        const u4::irrep& k_u4 = k_omega[first_dep_i].u4();
        const u4::irrep& b_u4 = b_omega[first_dep_i].u4();

        for (size_t k = 0; k < n_live; )
        {
          const auto& lb = live_branches[k];
          const size_t next_k = lb.skip[0];
          const uint8_t* const o0 = lb.om[0];
          const int rho = su3::Rho(k_lam, k_mu, o0[0], o0[1], b_lam, b_mu);
          if (rho != 0)
          {
            const u4::irrep o4(static_cast<utils::UInt8>(o0[2]),
                               static_cast<utils::UInt8>(o0[3]),
                               static_cast<utils::UInt8>(o0[4]));
            const int eta = u4::Eta(k_u4, o4, b_u4);
            if (eta != 0)
            {
              const uint16_t rho16 = static_cast<uint16_t>(rho);
              const uint16_t eta16 = static_cast<uint16_t>(eta);
              const size_t cnt = next_k - k;
              const uint32_t pos0 =
                  static_cast<uint32_t>(u.surviving_omega_idx.size());
              const size_t old_sz = u.rho_acbd.size();
              u.surviving_omega_idx.resize(pos0 + cnt);
              u.active_branches.resize(pos0 + cnt);
              u.rho_acbd.resize(old_sz + 2 * cnt);
              u.eta_acbd.resize(old_sz + 2 * cnt);
              uint32_t* const s_dst = u.surviving_omega_idx.data() + pos0;
              ActiveBranch* const a_dst = u.active_branches.data() + pos0;
              uint16_t* const r_dst = u.rho_acbd.data() + old_sz;
              uint16_t* const e_dst = u.eta_acbd.data() + old_sz;
              for (size_t j = 0; j < cnt; ++j)
              {
                const auto& lbj = live_branches[k + j];
                s_dst[j] = lbj.orig_idx;
                a_dst[j] = {pos0 + static_cast<uint32_t>(j), lbj.handle};
                r_dst[2 * j]     = rho16;
                r_dst[2 * j + 1] = lbj.rhomax;
                e_dst[2 * j]     = eta16;
                e_dst[2 * j + 1] = lbj.etamax;
              }
            }
          }
          k = next_k;
        }
        return !u.active_branches.empty();
      }

      // Pass 4 (dep_stride >= 3, or dep_stride == 2 fallback): check
      // intermediate steps [first_dep_i, n_omega - 1) only; fill terminal
      // step n_omega - 1 from live_branches.
      const size_t check_end = n_omega - 1;
      if (u.cur_rho_acbd.size() < n_omega) u.cur_rho_acbd.resize(n_omega);
      if (u.cur_eta_acbd.size() < n_omega) u.cur_eta_acbd.resize(n_omega);

      if (inline_om)
      {
        const LiveBranch* prev_lb = nullptr;
        size_t prev_valid_i = first_dep_i;

        for (size_t k = 0; k < n_live; )
        {
          const auto& lb = live_branches[k];

          size_t start_i = first_dep_i;
          if (prev_lb != nullptr)
          {
            while (start_i < prev_valid_i)
            {
              const size_t m = static_cast<size_t>(ap[start_i + 1] - 2);
              if (!same_om5(lb.om[m], prev_lb->om[m])) break;
              ++start_i;
            }
          }

          bool couple = true;
          size_t fail_m = 0;
          size_t i = start_i;
          for (; i < check_end; ++i)
          {
            const size_t m = static_cast<size_t>(ap[i + 1] - 2);
            const uint8_t* const om = lb.om[m];
            const int rho = su3::Rho(k_omega[i].u3().lam(), k_omega[i].u3().mu(),
                                     om[0], om[1],
                                     b_omega[i].u3().lam(), b_omega[i].u3().mu());
            if (rho == 0)
            {
              couple = false;
              fail_m = m;
              break;
            }
            const u4::irrep o4(static_cast<utils::UInt8>(om[2]),
                               static_cast<utils::UInt8>(om[3]),
                               static_cast<utils::UInt8>(om[4]));
            const int eta = u4::Eta(k_omega[i].u4(), o4, b_omega[i].u4());
            if (eta == 0)
            {
              couple = false;
              fail_m = m;
              break;
            }
            u.cur_rho_acbd[i] = static_cast<uint16_t>(rho);
            u.cur_eta_acbd[i] = static_cast<uint16_t>(eta);
          }

          prev_lb = &lb;
          prev_valid_i = i;

          if (couple)
          {
            u.cur_rho_acbd[check_end] = lb.rhomax;
            u.cur_eta_acbd[check_end] = lb.etamax;

            const uint32_t pos =
                static_cast<uint32_t>(u.surviving_omega_idx.size());
            u.surviving_omega_idx.push_back(lb.orig_idx);
            u.active_branches.push_back({pos, lb.handle});
            const size_t old_sz = u.rho_acbd.size();
            u.rho_acbd.resize(old_sz + dep_stride);
            u.eta_acbd.resize(old_sz + dep_stride);
            std::memcpy(u.rho_acbd.data() + old_sz,
                        u.cur_rho_acbd.data() + first_dep_i,
                        dep_stride * sizeof(uint16_t));
            std::memcpy(u.eta_acbd.data() + old_sz,
                        u.cur_eta_acbd.data() + first_dep_i,
                        dep_stride * sizeof(uint16_t));
            ++k;
          }
          else if (can_skip && fail_m < 2)
          {
            k = lb.skip[fail_m];
          }
          else
          {
            ++k;
          }
        }
        return !u.active_branches.empty();
      }

      // Generic fallback for >4 active shells (Omega.size() > 3).
      std::span<const U3xU4::OmegaElement> prev_omega;
      bool has_prev_omega = false;
      size_t prev_valid_i = first_dep_i;
      size_t last_fail_m = 0;
      const U3xU4::irrep* last_fail_irr = nullptr;

      for (size_t k = 0; k < n_live; ++k)
      {
        const auto& lb = live_branches[k];
        const std::span<const U3xU4::OmegaElement> Omega =
            get_omega(lb.orig_idx);

        if (last_fail_irr != nullptr &&
            same_su3_su4(Omega[last_fail_m].u3u4(), *last_fail_irr))
          continue;

        size_t start_i = first_dep_i;
        if (has_prev_omega)
        {
          while (start_i < prev_valid_i)
          {
            const size_t m = static_cast<size_t>(ap[start_i + 1] - 2);
            if (!same_su3_su4(Omega[m].u3u4(), prev_omega[m].u3u4())) break;
            ++start_i;
          }
        }

        bool couple = true;
        size_t i = start_i;
        for (; i < check_end; ++i)
        {
          const size_t m = static_cast<size_t>(ap[i + 1] - 2);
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
          u.cur_rho_acbd[check_end] = lb.rhomax;
          u.cur_eta_acbd[check_end] = lb.etamax;
          const uint32_t pos =
              static_cast<uint32_t>(u.surviving_omega_idx.size());
          u.surviving_omega_idx.push_back(lb.orig_idx);
          u.active_branches.push_back({pos, lb.handle});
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

      return !u.active_branches.empty();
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

  bool UnifiedShareGammas::unify_live(const MultiShellTensor_ShareGammas_phys& T,
                                      const ManyNucleonBasis::Irrep& bra,
                                      const ManyNucleonBasis::Irrep& ket,
                                      std::span<const LiveBranch> live_branches,
                                      bool first_shell_checked,
                                      uint32_t shell_mask,
                                      const uint8_t* g0_irrep,
                                      const uint8_t* ubra_shells)
  {
    gammas_ptr = &T.Gammas();
    share_tensor = &T;
    single_omega = {};
    const auto& branches = T.Omegas_LLSSTTstrengths();
    return unify_live_impl(*this, T.Gammas(), live_branches,
                           [&](size_t b) -> std::span<const OmegaElement>
                           { return branches[b].first; },
                           bra, ket, first_shell_checked, shell_mask,
                           g0_irrep, ubra_shells);
  }

  bool UnifiedShareGammas::unify_live(const MultiShellTensor_phys& T,
                                      const ManyNucleonBasis::Irrep& bra,
                                      const ManyNucleonBasis::Irrep& ket,
                                      std::span<const LiveBranch> live_branches,
                                      bool first_shell_checked,
                                      uint32_t shell_mask,
                                      const uint8_t* g0_irrep,
                                      const uint8_t* ubra_shells)
  {
    gammas_ptr = &T.Gammas();
    share_tensor = nullptr;
    single_omega = T.Omegas();
    return unify_live_impl(*this, T.Gammas(), live_branches,
                           [&](size_t) -> std::span<const OmegaElement>
                           { return T.Omegas(); },
                           bra, ket, first_shell_checked, shell_mask,
                           g0_irrep, ubra_shells);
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
            if (ws.spiked) [[unlikely]] sc.maybe_shrink();
            return;
          }
          views_ptr[s] = sv;
        }
        else
        {
          // Pointer-stable zero-copy view directly into RME_db DoubleArena.
          const RmeDataView v = RMEdb.get_view(T, f, i, labels);
          if (v.is_zero)
          {
            if (run_state != nullptr) *run_state = GammaRunCache::kZero;
            if (ws.spiked) [[unlikely]] sc.maybe_shrink();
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
        P_lead *= static_cast<size_t>(bra.omega[i].rhomax()) *
                  static_cast<size_t>(bra.omega[i].etamax());
      }
    }
    size_t D_spec = P_lead;
    const int16_t* const gi_ptr = gamma_idx.data();
    const uint16_t* const ap_ptr = active_prefix.data();
    for (size_t s = first_active + 1; s < n_shells; ++s)
    {
      if (gi_ptr[s] < 0)
        D_spec *= bra.gamma[s].alphamax();
    }
    const SpectatorMap* spec_map_ptr = nullptr;
    if (D_spec > 1) [[unlikely]]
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
      double* d0 = rme_detail::ensure_buf(p0.data, n0, ws);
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

    // Hoist branch-invariant shell irreps and table pointers outside the
    // branch loop to eliminate redundant orig_omega()/gamma_u3u4() lookups.
    const U3xU4::irrep& zero_irr = zero_irrep();
    const auto& gammas_ref = *gammas_ptr;
    const U3xU4::irrep& G0_irr = gammas_ref[0].u3u4();
    const U3xU4::irrep& B0_irr =
        (gi_ptr[0] < 0) ? zero_irr : gammas_ref[static_cast<size_t>(gi_ptr[0])].u3u4();

    const size_t base_start_k = (first_active == 0) ? 1 : first_active;
    const U3xU4::irrep* D_stack[32];
    std::vector<const U3xU4::irrep*> D_heap;
    const U3xU4::irrep** const D_arr =
        (n_shells <= 32) ? D_stack : (D_heap.resize(n_shells), D_heap.data());
    for (size_t k = base_start_k; k < n_shells; ++k)
    {
      const int16_t gi = gi_ptr[k];
      D_arr[k] = (gi < 0) ? &zero_irr : &gammas_ref[static_cast<size_t>(gi)].u3u4();
    }

    const auto* const branches_ptr =
        (share_tensor != nullptr) ? share_tensor->Omegas_LLSSTTstrengths().data()
                                  : nullptr;
    const uint32_t* const surv_ptr = surviving_omega_idx.data();
    const uint16_t* const base_rho_ptr = base_rho_acbd.data();
    const uint16_t* const base_eta_ptr = base_eta_acbd.data();
    const uint16_t* const dep_rho_ptr = rho_acbd.data();
    const uint16_t* const dep_eta_ptr = eta_acbd.data();
    const auto* const b_gam = bra.gamma.data();
    const auto* const k_gam = ket.gamma.data();
    const auto* const b_om = bra.omega.data();
    const auto* const k_om = ket.omega.data();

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
      const uint32_t orig_idx = surv_ptr[b];
      const std::span<const U3xU4::OmegaElement> cur_omega =
          branches_ptr ? branches_ptr[orig_idx].first : single_omega;

      size_t start_k = base_start_k;
      if (has_prev_omega && n_shells > 1)
      {
        size_t diff_m = 0;
        const size_t om_sz = cur_omega.size();
        while (diff_m < om_sz &&
               cur_omega[diff_m].u3u4() == prev_omega[diff_m].u3u4() &&
               cur_omega[diff_m].rhomax() == prev_omega[diff_m].rhomax() &&
               cur_omega[diff_m].etamax() == prev_omega[diff_m].etamax())
          ++diff_m;

        size_t k_reuse = first_active;
        while (k_reuse + 1 < n_shells &&
               static_cast<size_t>(ap_ptr[k_reuse + 1]) <= diff_m + 1)
          ++k_reuse;
        const size_t omega_start_k = k_reuse + 1;

        // If the previous branch vanished at step prev_valid_k and this branch
        // has identical Omega couplings through prev_valid_k, it vanishes at
        // the exact same step without touching prefix_bufs or U9 caches.
        if (prev_aborted && omega_start_k > prev_valid_k) continue;

        // Never read past the last actually-written prefix buffer.
        start_k = std::min(omega_start_k, prev_valid_k);
      }

      const uint16_t* const br_rho = dep_rho_ptr + b * dep_stride;
      const uint16_t* const br_eta = dep_eta_ptr + b * dep_stride;
      const U3xU4::OmegaElement* const om_ptr = cur_omega.data();

      bool aborted = false;
      size_t aborted_k = n_shells;
      for (size_t k = start_k; k < n_shells; ++k)
      {
        const RmeStepView& RMEsR = views_ptr[k];
        const RmeStepView RMEsL =
            (k == base_start_k)
                ? ((first_active == 0) ? views_ptr[0] : kScalarOneView)
                : RmeStepView(prefix_bufs[k - 1]);

        const size_t km1 = k - 1;
        const U3xU4::irrep& A = (k > 1) ? k_om[k - 2].u3u4() : k_gam[0].u3u4();
        const U3xU4::irrep& AB = (k > 1) ? b_om[k - 2].u3u4() : b_gam[0].u3u4();
        const U3xU4::irrep& B = [&]() -> const U3xU4::irrep&
        {
          if (k == 1) return B0_irr;
          const uint16_t cp = ap_ptr[km1];
          if (cp == 0) return zero_irr;
          if (cp == 1) return G0_irr;
          return om_ptr[static_cast<size_t>(cp - 2)].u3u4();
        }();

        const U3xU4::irrep& C = k_gam[k];
        const U3xU4::irrep& D = *D_arr[k];
        const U3xU4::irrep& CD = b_gam[k];

        const auto& AC_el = k_om[km1];
        const auto& ABCD_el = b_om[km1];
        const U3xU4::irrep& AC = AC_el;
        const U3xU4::irrep& ABCD = ABCD_el;

        const uint16_t cc = ap_ptr[k];
        const U3xU4::irrep& BD =
            (cc == 0) ? zero_irr
                      : ((cc == 1) ? G0_irr
                                   : om_ptr[static_cast<size_t>(cc - 2)].u3u4());
        const bool is_id_k = (gi_ptr[k] < 0);
        const int rhoBDmax =
            (cc <= 1 || is_id_k) ? 1 : om_ptr[static_cast<size_t>(cc - 2)].rhomax();

        const int rhoACmax = AC_el.rhomax();
        const int rhoABCDmax = ABCD_el.rhomax();
        const int rhoABmax = static_cast<int>(RMEsL.rho);
        const int rhoCDmax = static_cast<int>(RMEsR.rho);
        const int rhoACBDmax = static_cast<int>(
            (km1 < first_dep_i) ? base_rho_ptr[km1]
                                : br_rho[km1 - first_dep_i]);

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

        const int etaACmax = AC_el.etamax();
        const int etaBDmax =
            (cc <= 1 || is_id_k) ? 1 : om_ptr[static_cast<size_t>(cc - 2)].etamax();
        const int etaABCDmax = ABCD_el.etamax();
        const int etaABmax = static_cast<int>(RMEsL.eta);
        const int etaCDmax = static_cast<int>(RMEsR.eta);
        const int etaACBDmax = static_cast<int>(
            (km1 < first_dep_i) ? base_eta_ptr[km1]
                                : br_eta[km1 - first_dep_i]);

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

    if (ws.spiked) [[unlikely]] sc.maybe_shrink();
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
