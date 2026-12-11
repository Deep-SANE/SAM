#include <algorithm>
#include <cstddef>
#include <memory>
#include <optional>
#include <vector>

#include <U3xU4GammaOmega.h>
#include <U3xU4irrep.h>
#include <U3xU4ManyNucleonBasis.h>
#include <U3xU4MultiShellTensors.h>
#include <U3xU4SingleShellTensors.h>
#include <U3xU4UnifiedShareGammas.h>

namespace U3xU4
{
  std::optional<MultiShellTensor>
  unify_tensor(const MultiShellTensor& T, const ManyNucleonBasis::Irrep& irrep)
  {
    // std::cout << "\nTensor before unifying: " << T << std::endl;

    // (1) setup:

    const auto& Gamma = T.Gammas();
    const auto& Omega = T.Omegas();

    // std::cout << "Before unifying Gamma:" << std::endl;
    // for (const auto& G : Gamma) std::cout << G << std::endl;

    assert(Omega.size() + 1 == Gamma.size());

    const auto& gamma = irrep.gamma;
    const auto& omega = irrep.omega;

    assert(omega.size() + 1 == gamma.size());

    // (2) check if unification is possible:

    if (Gamma.size() > gamma.size())
        return {};

    auto tensor_shells = extract_shells_from_gamma(Gamma);
    auto irrep_shells = extract_shells_from_gamma(gamma);

    for (auto shell : tensor_shells)
      if (std::ranges::find(irrep_shells, shell) == irrep_shells.end())
        return {};

    // (3) setup continued:

    U3xU4::SingleShellTensors oGamma;
    U3xU4::OmegaElements oOmega;

    oGamma.reserve(gamma.size());
    oOmega.reserve(omega.size());

    /*
    std::vector<uint8_t> added;
    added.reserve(gamma.size());
    */

    // (4) unify tensor gamma:

    size_t i_Gamma = 0;

    for (const auto& g : gamma)
    {
      auto shell = g.shell();

      if ((i_Gamma < Gamma.size()) && (Gamma[i_Gamma].shell() == shell))
      {
        // (1) there is a corresponding tensor Gamma element:
        oGamma.push_back(Gamma[i_Gamma]);

        // std::cout << "Gamma[i_Gamma]: " << Gamma[i_Gamma] << std::endl;
        // std::cout << "back of oGamma: " << oGamma.back() << std::endl;

        // added.push_back(false);
        i_Gamma++;
      }
      else
      {
        // (2) there is no corresponding tensor Gamma element:
        SingleShellTensor Identity(shell, 0, 0, {}, {},
                                   {{0, 0, 0}, {0, 0, 0, 0}}, 1, 1);
        oGamma.push_back(Identity);
        // added.push_back(true);
      }
    }

    assert(oGamma.size() == gamma.size());

    // std::cout << "After unifying Gamma:" << std::endl;
    // for (const auto& G : oGamma) std::cout << G << std::endl;

    // (5) reconstruct tensor omega:

    size_t i_Omega = 0;
/*
    if (oGamma.size() > 1)
    {
      // if (added[0] && added[1])
      if (oGamma[0].identity() && oGamma[1].identity())
        oOmega.emplace_back(1, u3::irrep{0, 0, 0}, 1, u4::irrep{0, 0, 0, 0});
      // else if (added[0])
      else if (oGamma[0].identity())
        oOmega.emplace_back(1, oGamma[1].u3(), 1, oGamma[1].u4());
      // else if (added[1])
      else if (oGamma[1].identity())
        oOmega.emplace_back(1, oGamma[0].u3(), 1, oGamma[0].u4());
      else
        oOmega.push_back(Omega[i_Omega++]);

      for (i_Gamma = 2; i_Gamma < oGamma.size(); i_Gamma++)
      {
        // if (added[i_Gamma])
        if (oGamma[i_Gamma].identity())
        {
          auto Oe = oOmega.back();
          oOmega.emplace_back(1, Oe.u3(), 1, Oe.u4());
        }
        else if (i_Omega == 0)
        {
          // if (added[0] && added[1])
          if (oGamma[0].identity() && oGamma[1].identity())
            oOmega.emplace_back(1, oGamma[i_Gamma].u3(), 1, oGamma[i_Gamma].u4());
          else
          {
            oOmega.emplace_back(Omega[i_Omega]);
            i_Omega++;
          }
        }
        else
        {
          // std::cout << i_Omega << std::endl;
          oOmega.push_back(Omega[i_Omega++]);
        }
      }
    }
*/

    if (oGamma.size() > 1)
    {
      size_t count_preceding_identities = 0;
      for (const auto& g : oGamma)
      {
        if (g.identity())
          count_preceding_identities++;
        else
          break;
      }

      if (count_preceding_identities >= 2)
      {
        for (size_t cnt = 0; cnt < count_preceding_identities - 1; cnt++)
          oOmega.emplace_back(1, u3::irrep{0, 0, 0}, 1, u4::irrep{0, 0, 0, 0});

        oOmega.emplace_back(1, oGamma[count_preceding_identities].u3(), 
                            1, oGamma[count_preceding_identities].u4());

        for (i_Gamma = count_preceding_identities + 1; 
             i_Gamma < oGamma.size(); i_Gamma++)
        {
          if (oGamma[i_Gamma].identity())
            oOmega.emplace_back(1, oOmega.back().u3(), 1, oOmega.back().u4());
          else
            oOmega.push_back(Omega[i_Omega++]);
        }
      }
      else
      {
        if (oGamma[0].identity())
          oOmega.emplace_back(1, oGamma[1].u3(), 1, oGamma[1].u4());
        else if (oGamma[1].identity())
          oOmega.emplace_back(1, oGamma[0].u3(), 1, oGamma[0].u4());
        else
          oOmega.push_back(Omega[i_Omega++]);

        for (i_Gamma = 2; i_Gamma < oGamma.size(); i_Gamma++)
        {
          if (oGamma[i_Gamma].identity())
            oOmega.emplace_back(1, oOmega.back().u3(), 1, oOmega.back().u4());
          else
            oOmega.push_back(Omega[i_Omega++]);
        }
      }
    }

    assert(oOmega.size() + 1 == oGamma.size());

    return std::optional<MultiShellTensor>(std::in_place, oGamma, oOmega);
  }

  namespace
  {
    inline bool same_su3_su4(const U3xU4::irrep& a, const U3xU4::irrep& b)
    {
      return a.su3() == b.su3() &&
             a.P1() == b.P1() && a.P2() == b.P2() && a.P3() == b.P3();
    }
  } // namespace

  bool UnifiedShareGammas::unify(const MultiShellTensor_ShareGammas_phys& T,
                                 const ManyNucleonBasis::Irrep& bra,
                                 const ManyNucleonBasis::Irrep& ket)
  {
    const auto& Gamma = T.Gammas();
    const auto& Omega_LLSSTTstrengths = T.Omegas_LLSSTTstrengths();

    const auto& b_gamma = bra.gamma;
    const auto& b_omega = bra.omega;
    const auto& k_gamma = ket.gamma;
    const auto& k_omega = ket.omega;

    assert(b_omega.size() + 1 == b_gamma.size());
    assert(k_omega.size() + 1 == k_gamma.size());
    assert(k_gamma.size() == b_gamma.size());

    const size_t ns = b_gamma.size();
    const size_t ng = Gamma.size();

    tensor = &T;
    n_shells = ns;
    surviving_omega_idx.clear();
    rho_acbd.clear();
    eta_acbd.clear();

    if (ns == 0 || ng == 0 || ng > ns) return false;

    gamma_idx.resize(ns);
    active_prefix.resize(ns);

    // Pass 1: match ascending shells and reject immediately on any spectator
    // shell mismatch (b_gamma != k_gamma) or missing tensor shell, before
    // paying for single-shell RME_exist (u3::Rho / u4::Eta).
    size_t i_Gamma = 0;
    first_active = ns;
    for (size_t s = 0; s < ns; ++s)
    {
      const int shell = b_gamma[s].shell();
      if (i_Gamma < ng && Gamma[i_Gamma].shell() == shell)
      {
        if (first_active == ns) first_active = s;
        gamma_idx[s] = static_cast<int16_t>(i_Gamma);
        ++i_Gamma;
      }
      else
      {
        if (b_gamma[s] != k_gamma[s]) return false;
        gamma_idx[s] = -1;
      }
      active_prefix[s] = static_cast<uint16_t>(i_Gamma);
    }
    if (i_Gamma != ng) return false;

    // Pass 2: verify single-shell RME existence on active shells only.
    for (size_t s = first_active; s < ns; ++s)
    {
      if (gamma_idx[s] >= 0)
      {
        if (!Gamma[static_cast<size_t>(gamma_idx[s])].RME_exist(b_gamma[s],
                                                                k_gamma[s]))
          return false;
      }
    }

    const size_t n_omega = b_omega.size(); // ns - 1
    const size_t n_branches_in = Omega_LLSSTTstrengths.size();
    if (n_branches_in == 0) return false;

    // Single-shell unified state: no inter-shell couplings to check.
    if (n_omega == 0)
    {
      surviving_omega_idx.reserve(n_branches_in);
      for (size_t b = 0; b < n_branches_in; ++b)
        surviving_omega_idx.push_back(static_cast<uint32_t>(b));
      return true;
    }

    // Pass 3: check all Omega-independent coupling steps (where active_prefix
    // is 0 [identity] or 1 [Gamma[0]]) ONCE for the whole ShareGammas tensor.
    base_rho_acbd.resize(n_omega);
    base_eta_acbd.resize(n_omega);
    size_t first_dep_i = n_omega;

    const auto& G0_u3 = Gamma[0].u3();
    const auto& G0_u4 = Gamma[0].u4();

    for (size_t i = 0; i < n_omega; ++i)
    {
      const uint16_t c = active_prefix[i + 1];
      if (c == 0)
      {
        // Unified oOmega[i] is the scalar identity [0,0,0][0,0,0,0]:
        // Rho(k, 0, b) = delta_{su3(k),su3(b)}, Eta(k, 0, b) = delta_{su4(k),su4(b)}.
        if (!same_su3_su4(k_omega[i].u3u4(), b_omega[i].u3u4()))
          return false;
        base_rho_acbd[i] = 1;
        base_eta_acbd[i] = 1;
      }
      else if (c == 1)
      {
        const int rho = u3::Rho(k_omega[i].u3(), G0_u3, b_omega[i].u3());
        if (rho == 0) return false;
        const int eta = u4::Eta(k_omega[i].u4(), G0_u4, b_omega[i].u4());
        if (eta == 0) return false;
        base_rho_acbd[i] = static_cast<uint16_t>(rho);
        base_eta_acbd[i] = static_cast<uint16_t>(eta);
      }
      else
      {
        first_dep_i = i;
        break;
      }
    }

    // Single active shell (ng == 1): every step has c <= 1, so all branches
    // survive with identical multiplicities.
    if (first_dep_i == n_omega)
    {
      surviving_omega_idx.reserve(n_branches_in);
      rho_acbd.reserve(n_branches_in * n_omega);
      eta_acbd.reserve(n_branches_in * n_omega);
      for (size_t b = 0; b < n_branches_in; ++b)
      {
        surviving_omega_idx.push_back(static_cast<uint32_t>(b));
        rho_acbd.insert(rho_acbd.end(), base_rho_acbd.begin(), base_rho_acbd.end());
        eta_acbd.insert(eta_acbd.end(), base_eta_acbd.begin(), base_eta_acbd.end());
      }
      return true;
    }

    // Pass 4: check Omega-dependent steps i in [first_dep_i, n_omega).
    // Adjacent branches in ShareGammas frequently share prefixes of Omega or
    // fail on the same intermediate irrep; reuse validated prefix results and
    // short-circuit on the last failing (index, irrep).
    cur_rho_acbd.resize(n_omega);
    cur_eta_acbd.resize(n_omega);

    const U3xU4::OmegaElements* prev_omega = nullptr;
    size_t prev_valid_i = first_dep_i;

    size_t last_fail_m = 0;
    const U3xU4::irrep* last_fail_irr = nullptr;

    for (size_t b = 0; b < n_branches_in; ++b)
    {
      const auto& Omega = Omega_LLSSTTstrengths[b].first;
      assert(Omega.size() + 1 == ng);

      if (last_fail_irr != nullptr &&
          same_su3_su4(Omega[last_fail_m].u3u4(), *last_fail_irr))
        continue;

      size_t start_i = first_dep_i;
      if (prev_omega != nullptr)
      {
        while (start_i < prev_valid_i)
        {
          const size_t m = static_cast<size_t>(active_prefix[start_i + 1] - 2);
          if (!same_su3_su4(Omega[m].u3u4(), (*prev_omega)[m].u3u4())) break;
          ++start_i;
        }
      }

      bool couple = true;
      size_t i = start_i;
      for (; i < n_omega; ++i)
      {
        const size_t m = static_cast<size_t>(active_prefix[i + 1] - 2);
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
        cur_rho_acbd[i] = static_cast<uint16_t>(rho);
        cur_eta_acbd[i] = static_cast<uint16_t>(eta);
      }

      prev_omega = &Omega;
      prev_valid_i = i;

      if (couple)
      {
        surviving_omega_idx.push_back(static_cast<uint32_t>(b));
        rho_acbd.insert(rho_acbd.end(),
                        base_rho_acbd.begin(),
                        base_rho_acbd.begin() + static_cast<std::ptrdiff_t>(first_dep_i));
        rho_acbd.insert(rho_acbd.end(),
                        cur_rho_acbd.begin() + static_cast<std::ptrdiff_t>(first_dep_i),
                        cur_rho_acbd.end());
        eta_acbd.insert(eta_acbd.end(),
                        base_eta_acbd.begin(),
                        base_eta_acbd.begin() + static_cast<std::ptrdiff_t>(first_dep_i));
        eta_acbd.insert(eta_acbd.end(),
                        cur_eta_acbd.begin() + static_cast<std::ptrdiff_t>(first_dep_i),
                        cur_eta_acbd.end());
      }
    }

    return !surviving_omega_idx.empty();
  }

  std::optional<MultiShellTensor_ShareGammas_phys> 
    unify_tensor(const MultiShellTensor_ShareGammas_phys& T, 
                 const ManyNucleonBasis::Irrep& bra,
                 const ManyNucleonBasis::Irrep& ket)
  {
    thread_local UnifiedShareGammas u;
    if (!u.unify(T, bra, ket)) return {};
    if (u.n_shells == 1) return T; // nothing has changed

    const auto& Gamma = T.Gammas();
    const auto& Omega_LLSSTTstrengths = T.Omegas_LLSSTTstrengths();
    const auto& b_gamma = bra.gamma;
    const size_t n_omega = bra.omega.size();

    U3xU4::SingleShellTensors oGamma;
    oGamma.reserve(u.n_shells);
    for (size_t s = 0; s < u.n_shells; ++s)
    {
      if (u.gamma_idx[s] >= 0)
        oGamma.push_back(Gamma[static_cast<size_t>(u.gamma_idx[s])]);
      else
        oGamma.emplace_back(b_gamma[s].shell(), 0, 0, U3xU4::irreps{},
                            U3xU4::irreps{},
                            U3xU4::irrep{{0, 0, 0}, {0, 0, 0, 0}}, 1, 1);
    }

    using labels_type = std::tuple<uint8_t,              // kappamax
                                   HO::qn_t,             // LL
                                   uint8_t,              // zetamax
                                   HO::qn_t,             // SS
                                   HO::qn_t,             // TT
                                   std::shared_ptr<std::vector<double>>>; // strengths

    std::vector<std::pair<U3xU4::OmegaElements,
                          std::vector<labels_type>>> oOmega_LLSSTTstrengths;
    oOmega_LLSSTTstrengths.reserve(u.n_branches());

    for (uint32_t orig_idx : u.surviving_omega_idx)
    {
      U3xU4::OmegaElements oOmega;
      oOmega.reserve(n_omega);
      for (size_t i = 0; i < n_omega; ++i)
      {
        const auto& irr = u.omega_u3u4(orig_idx, i);
        oOmega.emplace_back(u.omega_rhomax(orig_idx, i), irr.u3(),
                            u.omega_etamax(orig_idx, i), irr.u4());
      }
      oOmega_LLSSTTstrengths.push_back(
          {std::move(oOmega), Omega_LLSSTTstrengths[orig_idx].second});
    }

    return std::optional<MultiShellTensor_ShareGammas_phys>(std::in_place,
                std::move(oGamma), std::move(oOmega_LLSSTTstrengths),
                T.MMT(), T.JJ(), T.MMJ());
  }
} // namespace U3xU4
