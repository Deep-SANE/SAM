// Top-level driver, matrix-element providers, tree topology descriptors, and
// profile reporting for the 5-stage shell-quadruple J-scheme contraction
// engine declared in TwoBodyJSchemeExpand.h.
//
// Stage implementations are compartmentalized across:
//   - TwoBodyJSchemeExpand_u4.cpp    : Stage 0 path deduplication, isospin &
//                                      U(4) projection setup, accumulators
//   - TwoBodyJSchemeExpand_jj2ls.cpp : Step 1 (ME + recouple), Step 2 (jj->LS),
//                                      Step 3 (U(4) accumulation)
//   - TwoBodyJSchemeExpand_u3.cpp    : Step 4 (U(3)->SO(3) Eigen GEMMs) &
//                                      Step 5 (strength packing)

#include "TwoBodyJSchemeExpand_internal.h"

#include <array>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

// Match SAM's radial harmonic-oscillator wavefunction phase convention
// (positive as r -> +infinity; see SAM/src/HOmes.cpp and SAM/src/HObasics.cpp).
// NuHamil files use positive-at-origin wavefunctions, which differ by
// (-1)^(n_a^rad + n_b^rad + n_c^rad + n_d^rad).
#define POSITIVE_INFINITY

namespace JT
{
  namespace jscheme
  {
    namespace
    {
      // Un-normalize identical-orbit J-coupled pairs (matches HOmes.cpp) and
      // convert NuHamil positive-at-origin radial phase to SAM's convention.
      double finish_tbme_value(double val, uint16_t a, uint16_t b,
                               uint16_t c, uint16_t d,
                               int na, int nb, int nc, int nd)
      {
        const double norm_ab = (a == b) ? SQRT2 : 1.0;
        const double norm_cd = (c == d) ? SQRT2 : 1.0;
#ifdef POSITIVE_INFINITY
        const double phase = (((na + nb + nc + nd) & 1) == 0) ? 1.0 : -1.0;
        return phase * norm_ab * norm_cd * val;
#else
        return norm_ab * norm_cd * val;
#endif
      }

      void collect_surviving_tensors(
          const ShellQuadTask& task,
          std::vector<std::vector<detail::LLSSTTBlock>>& cand_blocks,
          const ExpandConfig& cfg,
          U3xU4::MultiShellTensors_phys& out_tensors,
          ProfileStats& stats)
      {
        for (std::size_t ic = 0; ic < task.candidates.size(); ++ic)
        {
          if (cand_blocks[ic].empty())
          {
            if (cfg.keep_empty) out_tensors.push_back(task.candidates[ic]);
            continue;
          }
          U3xU4::MultiShellTensor_phys t = task.candidates[ic];
          stats.n_surviving_lstt += cand_blocks[ic].size();
          t.setLLSSTTstrengths(std::move(cand_blocks[ic]));
          out_tensors.push_back(std::move(t));
          ++stats.n_surviving_tensors;
        }
      }

      void collect_surviving_tensors_move(
          ShellQuadTask& task,
          std::vector<std::vector<detail::LLSSTTBlock>>& cand_blocks,
          const ExpandConfig& cfg,
          U3xU4::MultiShellTensors_phys& out_tensors,
          ProfileStats& stats)
      {
        for (std::size_t ic = 0; ic < task.candidates.size(); ++ic)
        {
          if (cand_blocks[ic].empty())
          {
            if (cfg.keep_empty)
              out_tensors.push_back(std::move(task.candidates[ic]));
            continue;
          }
          U3xU4::MultiShellTensor_phys t = std::move(task.candidates[ic]);
          stats.n_surviving_lstt += cand_blocks[ic].size();
          t.setLLSSTTstrengths(std::move(cand_blocks[ic]));
          out_tensors.push_back(std::move(t));
          ++stats.n_surviving_tensors;
        }
      }
    } // namespace

    // -------------------------------------------------------------------------
    // Matrix-element providers
    // -------------------------------------------------------------------------

    OnTheFlyProvider::OnTheFlyProvider(std::string name, int hw)
        : name_(std::move(name)), hw_(hw)
    {}

    double OnTheFlyProvider::eval(int na, int lla, int jja, int mmta,
                                  int nb, int llb, int jjb, int mmtb,
                                  int nc, int llc, int jjc, int mmtc,
                                  int nd, int lld, int jjd, int mmtd,
                                  int JJab, int JJcd) const
    {
      if (JJab != JJcd) return 0.0;
      return on_the_fly_j_me(name_, hw_,
                             na, lla, jja, mmta, nb, llb, jjb, mmtb,
                             nc, llc, jjc, mmtc, nd, lld, jjd, mmtd, JJab);
    }

    ScalarTBMEProvider::ScalarTBMEProvider(const HO::TwBME_scalar& tbme,
                                           int /*max_shell*/)
        : tbme_(tbme)
    {}

    double ScalarTBMEProvider::eval(int ea, int lla, int jja, int mmta,
                                    int eb, int llb, int jjb, int mmtb,
                                    int ec, int llc, int jjc, int mmtc,
                                    int ed, int lld, int jjd, int mmtd,
                                    int JJab, int JJcd) const
    {
      // scalar interaction: J_ab == J_cd, M_Tab == M_Tcd, even parity
      if (JJab != JJcd) return 0.0;
      if (mmta + mmtb != mmtc + mmtd) return 0.0;

      const int la = lla / 2, lb = llb / 2, lc = llc / 2, ld = lld / 2;
      if (((la + lb + lc + ld) & 1) != 0) return 0.0;

      const int na = (ea - la) / 2, nb = (eb - lb) / 2;
      const int nc = (ec - lc) / 2, nd = (ed - ld) / 2;

      const auto& om = tbme_.orbits();
      const uint16_t a = om.getIndex(na, la, jja, mmta);
      const uint16_t b = om.getIndex(nb, lb, jjb, mmtb);
      const uint16_t c = om.getIndex(nc, lc, jjc, mmtc);
      const uint16_t d = om.getIndex(nd, ld, jjd, mmtd);

      // Pauli exclusion for two identical orbits in a J-coupled pair: J even
      if ((a == b && (JJab & 3) != 0) || (c == d && (JJab & 3) != 0))
        return 0.0;

      const double val =
          tbme_.getME(a, b, c, d, static_cast<HO::qn_t>(JJab / 2));
      if (val == 0.0) return 0.0;
      return finish_tbme_value(val, a, b, c, d, na, nb, nc, nd);
    }

    GeneralTBMEProvider::GeneralTBMEProvider(const HO::TwBME_general& tbme,
                                             int parity, int /*max_shell*/)
        : tbme_(tbme), parity_(parity)
    {}

    double GeneralTBMEProvider::eval(int ea, int lla, int jja, int mmta,
                                     int eb, int llb, int jjb, int mmtb,
                                     int ec, int llc, int jjc, int mmtc,
                                     int ed, int lld, int jjd, int mmtd,
                                     int JJab, int JJcd) const
    {
      const int la = lla / 2, lb = llb / 2, lc = llc / 2, ld = lld / 2;
      if (((la + lb + lc + ld + parity_) & 1) != 0) return 0.0;

      const int na = (ea - la) / 2, nb = (eb - lb) / 2;
      const int nc = (ec - lc) / 2, nd = (ed - ld) / 2;

      const auto& om = tbme_.orbits();
      const uint16_t a = om.getIndex(na, la, jja, mmta);
      const uint16_t b = om.getIndex(nb, lb, jjb, mmtb);
      const uint16_t c = om.getIndex(nc, lc, jjc, mmtc);
      const uint16_t d = om.getIndex(nd, ld, jjd, mmtd);

      if ((a == b && (JJab & 3) != 0) || (c == d && (JJcd & 3) != 0))
        return 0.0;

      const double val = tbme_.getME(a, b, c, d,
                                     static_cast<HO::qn_t>(JJab / 2),
                                     static_cast<HO::qn_t>(JJcd / 2));
      if (val == 0.0) return 0.0;
      return finish_tbme_value(val, a, b, c, d, na, nb, nc, nd);
    }

    // -------------------------------------------------------------------------
    // Tree topology and internal-irrep extraction
    // -------------------------------------------------------------------------

    TreeDesc describe_tree(const std::vector<std::array<int, 3>>& groups)
    {
      // All 8 ordered shell groupings of 4 operators map onto 5 binary trees:
      //   ng=1: (4[2ad+2at])              -> BALANCED    ((0,1)_A, (2,3)_B)_0
      //   ng=2: (2, 2)                    -> BALANCED    ((0,1)_A, (2,3)_B)_0
      //         (3[2ad+1at], 1)           -> LEFT_COMB   (((0,1)_A, 2)_B, 3)_0
      //         (3[1ad+2at], 1)           -> MID_PAIR    ((0, (1,2)_A)_B, 3)_0
      //         (1, 3[2ad+1at])           -> RIGHT_LEFT  (0, ((1,2)_A, 3)_B)_0
      //         (1, 3[1ad+2at])           -> RIGHT_RIGHT (0, (1, (2,3)_A)_B)_0
      //   ng=3: (2, 1, 1)                 -> LEFT_COMB   (((0,1)_A, 2)_B, 3)_0
      //         (1, 2, 1)                 -> MID_PAIR    ((0, (1,2)_A)_B, 3)_0
      //         (1, 1, 2)                 -> BALANCED    ((0,1)_A, (2,3)_B)_0
      //   ng=4: (1, 1, 1, 1)              -> LEFT_COMB   (((0,1)_A, 2)_B, 3)_0
      const std::size_t ng = groups.size();
      if (ng == 1)
        return {TreeType::BALANCED, true, 0, 1, 2, 3, true, true};

      if (ng == 2)
      {
        const int sz0 = groups[0][1] + groups[0][2];
        if (sz0 == 2)
          return {TreeType::BALANCED, true, 0, 1, 2, 3, true, true};
        if (sz0 == 3)
        {
          return (groups[0][1] == 2)
              ? TreeDesc{TreeType::LEFT_COMB, false, 0, 1, 2, 3, true, true}
              : TreeDesc{TreeType::MID_PAIR, false, 1, 2, 0, 3, false, true};
        }
        // sz0 == 1 => (1, 3)
        return (groups[1][1] == 2)
            ? TreeDesc{TreeType::RIGHT_LEFT, false, 1, 2, 3, 0, true, false}
            : TreeDesc{TreeType::RIGHT_RIGHT, false, 2, 3, 1, 0, false, false};
      }
      if (ng == 3)
      {
        const int sz0 = groups[0][1] + groups[0][2];
        const int sz1 = groups[1][1] + groups[1][2];
        if (sz0 == 2)
          return {TreeType::LEFT_COMB, false, 0, 1, 2, 3, true, true};
        if (sz1 == 2)
          return {TreeType::MID_PAIR, false, 1, 2, 0, 3, false, true};
        return {TreeType::BALANCED, true, 0, 1, 2, 3, true, true};
      }
      // ng == 4: (1, 1, 1, 1)
      return {TreeType::LEFT_COMB, false, 0, 1, 2, 3, true, true};
    }

    TensorTreeIrreps extract_tree_irreps(const U3xU4::SingleShellTensors& Gammas,
                                         const U3xU4::OmegaElements& Omegas)
    {
      auto make = [](const U3xU4::irrep& A, const U3xU4::irrep& B,
                     const U3xU4::irrep& R, int rho, int eta)
          -> TensorTreeIrreps {
        return {A.u3(), B.u3(), R.u3(), A.u4(), B.u4(), R.u4(), rho, eta};
      };

      const std::size_t ng = Gammas.size();
      if (ng == 1)
      {
        // (4): Omegas is empty; G0 couples (ad+ad)_A with (at+at)_B into G0.T()
        const auto& G0 = Gammas[0];
        return make(G0.Omega_ads().back(), G0.Omega_ats().back(), G0.T(),
                    G0.rho0max(), G0.eta0max());
      }
      if (ng == 2)
      {
        const auto& G0 = Gammas[0];
        const auto& G1 = Gammas[1];
        const auto& O0 = Omegas[0];
        const int sz0 = G0.num_ads() + G0.num_ats();
        if (sz0 == 2)
          return make(G0.T(), G1.T(), O0.u3u4(), O0.rhomax(), O0.etamax());
        if (sz0 == 3)
        {
          const auto& A = (G0.num_ads() == 2) ? G0.Omega_ads().back()
                                              : G0.Omega_ats().back();
          return make(A, G0.T(), O0.u3u4(), O0.rhomax(), O0.etamax());
        }
        // (1, 3)
        const auto& A = (G1.num_ads() == 2) ? G1.Omega_ads().back()
                                            : G1.Omega_ats().back();
        return make(A, G1.T(), O0.u3u4(), O0.rhomax(), O0.etamax());
      }
      if (ng == 3)
      {
        const auto& G0 = Gammas[0];
        const auto& G1 = Gammas[1];
        const auto& G2 = Gammas[2];
        const auto& O0 = Omegas[0];
        const auto& O1 = Omegas[1];
        const int sz0 = G0.num_ads() + G0.num_ats();
        const int sz1 = G1.num_ads() + G1.num_ats();
        if (sz0 == 2)
          return make(G0.T(), O0.u3u4(), O1.u3u4(), O1.rhomax(), O1.etamax());
        if (sz1 == 2)
          return make(G1.T(), O0.u3u4(), O1.u3u4(), O1.rhomax(), O1.etamax());
        return make(O0.u3u4(), G2.T(), O1.u3u4(), O1.rhomax(), O1.etamax());
      }
      // ng == 4: (1, 1, 1, 1)
      return make(Omegas[0].u3u4(), Omegas[1].u3u4(), Omegas[2].u3u4(),
                  Omegas[2].rhomax(), Omegas[2].etamax());
    }

    // -------------------------------------------------------------------------
    // Core 5-stage contraction pipeline for one sorted shell quadruple
    // -------------------------------------------------------------------------

    void process_shell_quad(const ShellQuadTask& task,
                            const JSchemeProvider& provider,
                            const ExpandConfig& cfg,
                            U3xU4::MultiShellTensors_phys& out_tensors,
                            ProfileStats& stats)
    {
      if (task.candidates.empty()) return;

      // Stage 0: deduplicate U(3) and U(4) internal coupling paths
      const detail::PathTables paths = detail::build_path_tables(task);

      // Stage 1/3 setup: isospin weights & U(4) -> SU(2)_S x SU(2)_T matrices
      const detail::U4StageData u4 =
          detail::build_u4_stage_data(task, paths, cfg, stats);
      if (u4.empty())
      {
        if (cfg.keep_empty)
          for (const auto& cand : task.candidates) out_tensors.push_back(cand);
        return;
      }

      // Allocate post-Step-3 orbital accumulators N_mat[iL][LA]
      detail::OrbitalAccumulators accum =
          detail::allocate_accumulators(task, u4);

      // Steps 1 + 2 + 3: J-scheme ME + recouple -> jj-to-LS -> U(4) project
      detail::accumulate_ls_u4(task, provider, cfg, u4, accum, stats);

      // Steps 4 + 5: U(3) -> SO(3) Eigen GEMMs & (LL, SS, TT) block packing
      auto cand_blocks = detail::contract_u3_and_pack(task, paths, u4, accum,
                                                      cfg, stats);

      collect_surviving_tensors(task, cand_blocks, cfg, out_tensors, stats);
    }

    void process_shell_quad(ShellQuadTask&& task,
                            const JSchemeProvider& provider,
                            const ExpandConfig& cfg,
                            U3xU4::MultiShellTensors_phys& out_tensors,
                            ProfileStats& stats)
    {
      if (task.candidates.empty()) return;

      const detail::PathTables paths = detail::build_path_tables(task);
      const detail::U4StageData u4 =
          detail::build_u4_stage_data(task, paths, cfg, stats);
      if (u4.empty())
      {
        if (cfg.keep_empty)
          for (auto& cand : task.candidates)
            out_tensors.push_back(std::move(cand));
        return;
      }

      detail::OrbitalAccumulators accum =
          detail::allocate_accumulators(task, u4);
      detail::accumulate_ls_u4(task, provider, cfg, u4, accum, stats);
      auto cand_blocks = detail::contract_u3_and_pack(task, paths, u4, accum,
                                                      cfg, stats);

      collect_surviving_tensors_move(task, cand_blocks, cfg, out_tensors, stats);
    }

    // -------------------------------------------------------------------------
    // Profile reporting
    // -------------------------------------------------------------------------

    void print_profile(std::ostream& os, const ProfileStats& stats,
                       double wall_total, double wall_enum, double wall_expand,
                       int mpi_rank)
    {
      const auto saved_flags = os.flags();
      const auto saved_prec = os.precision();

      const double t_sum = stats.t_step1_me_recouple + stats.t_step2_jj_to_ls +
                           stats.t_step3_u4 + stats.t_step4a_u3_lookup +
                           stats.t_step4b_u3_gemm + stats.t_step5_pack;
      auto pct = [&](double t) -> double {
        return (t_sum > 0.0) ? (100.0 * t / t_sum) : 0.0;
      };

      const std::string tag =
          (mpi_rank >= 0)
              ? ("[PROFILE rank " + std::to_string(mpi_rank) + "] ")
              : "[PROFILE] ";

      os << std::fixed << std::setprecision(3)
         << tag << "wall_total=" << wall_total << "s"
         << " (enum=" << wall_enum << "s, expand=" << wall_expand << "s)\n"
         << tag << "quads=" << stats.n_shell_quads
         << " candidates=" << stats.n_candidates
         << " kept=" << stats.n_surviving_tensors
         << " blocks=" << stats.n_surviving_lstt
         << " ME_calls=" << stats.n_me_calls
         << " wigU3_calls=" << stats.n_u3_lookups << "\n"
         << tag << "thread-sec:"
         << " S1(ME+recouple)=" << stats.t_step1_me_recouple << "s("
         << std::setprecision(1) << pct(stats.t_step1_me_recouple) << "%)"
         << std::setprecision(3)
         << " S2(jj->LS)=" << stats.t_step2_jj_to_ls << "s("
         << std::setprecision(1) << pct(stats.t_step2_jj_to_ls) << "%)"
         << std::setprecision(3)
         << " S3(U4)=" << stats.t_step3_u4 << "s("
         << std::setprecision(1) << pct(stats.t_step3_u4) << "%)"
         << std::setprecision(3)
         << " S4a(wigU3)=" << stats.t_step4a_u3_lookup << "s("
         << std::setprecision(1) << pct(stats.t_step4a_u3_lookup) << "%)"
         << std::setprecision(3)
         << " S4b(GEMM)=" << stats.t_step4b_u3_gemm << "s("
         << std::setprecision(1) << pct(stats.t_step4b_u3_gemm) << "%)"
         << std::setprecision(3)
         << " S5(pack)=" << stats.t_step5_pack << "s("
         << std::setprecision(1) << pct(stats.t_step5_pack) << "%)"
         << std::endl;

      os.flags(saved_flags);
      os.precision(saved_prec);
    }

  } // namespace jscheme
} // namespace JT
