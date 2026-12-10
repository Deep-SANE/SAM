// =============================================================================
// TwoBodyJSchemeExpand.cpp
//
// Implementation of the 5-stage shell-quadruple J-scheme contraction engine
// declared in TwoBodyJSchemeExpand.h.
// =============================================================================

#include <TwoBodyJSchemeExpand.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <tuple>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <U3SO3xU3SO3.h>
#include <U4SU2SU2xU4SU2SU2.h>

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
      // Lightweight wall-clock timer (works identically with or without OpenMP).
      double now_sec()
      {
        using clock = std::chrono::steady_clock;
        return std::chrono::duration<double>(clock::now().time_since_epoch())
            .count();
      }

      // Guard u3::Kappa(u3::irrep(lam, mu), L), which asserts (lam + mu - L) >= 0
      // inside u3lib/include/U3basis.h.
      int safe_u3_kappa(int lam, int mu, int L)
      {
        if (L < 0 || L > lam + mu) return 0;
        return u3::Kappa(u3::irrep(lam, mu), L);
      }

      // Compact keys for deduplicating internal U(3) and U(4) coupling paths
      // across all candidate tensors in a fixed shell quadruple.
      // Within a fixed shell quadruple and fixed node position, total oscillator
      // quanta and U(4) box counts are fixed, so normalized SU(3) (lam, mu) and
      // SU(4) (P1, P2, P3) uniquely identify each internal irrep.
      struct U3Key
      {
        int lam, mu;
        bool operator==(const U3Key& o) const = default;
        bool operator<(const U3Key& o) const
        {
          return std::tie(lam, mu) < std::tie(o.lam, o.mu);
        }
      };

      struct U3PathKey
      {
        U3Key A, B, R;
        bool operator==(const U3PathKey& o) const = default;
        bool operator<(const U3PathKey& o) const
        {
          return std::tie(A, B, R) < std::tie(o.A, o.B, o.R);
        }
      };

      struct U4Key
      {
        int P1, P2, P3;
        bool operator==(const U4Key& o) const = default;
        bool operator<(const U4Key& o) const
        {
          return std::tie(P1, P2, P3) < std::tie(o.P1, o.P2, o.P3);
        }
      };

      struct U4PathKey
      {
        U4Key A, B, R;
        bool operator==(const U4PathKey& o) const = default;
        bool operator<(const U4PathKey& o) const
        {
          return std::tie(A, B, R) < std::tie(o.A, o.B, o.R);
        }
      };

      // Valid spin-isospin intermediate coupling path along T_shell (doubled units).
      struct STPath
      {
        int SA, TA, SB, TB, S0, T0;
        int t_idx; // index into distinct (TA, TB, T0) triples
      };

      struct TTriple
      {
        int TA, TB, T0;
      };

      // Identifies one column of the post-U(4) matrix N_mat[iL][LA]:
      // a single (u4_path_idx, S0, T0, eta, z0) combination.
      struct U4ColInfo
      {
        int u4_path_idx;
        int S0, T0;
        int eta, z0;
        int etamax, zetamax;
      };

      // Valid combination of the remaining two orbital indices and L_B for a
      // given (L_0, L_A) pair:
      //   BALANCED: (il_2, il_3, L_B)
      //   COMB:     (il_iB, il_i0, L_B)
      struct RestTuple
      {
        int il_r1, il_r2, LB;
      };

      // Strength cutoffs matching MultiShellTensor_phys::setLLSSTTstrengths():
      // individual entries below kStrengthZeroTol are zeroed; a whole
      // (LL, SS, TT) block is kept iff its L1 norm exceeds kBlockKeepTol.
      constexpr double kStrengthZeroTol = 1e-10;
      constexpr double kBlockKeepTol = 1e-8;
      // Intermediate pruning threshold before U(3) lookups (3 orders of
      // magnitude below kStrengthZeroTol to guarantee zero false drops).
      constexpr double kPruneTol = 1e-13;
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
                             na, lla, jja, mmta,
                             nb, llb, jjb, mmtb,
                             nc, llc, jjc, mmtc,
                             nd, lld, jjd, mmtd, JJab);
    }

    ScalarTBMEProvider::ScalarTBMEProvider(const HO::TwBME_scalar& tbme,
                                           int max_shell)
        : tbme_(tbme), orbit_map_(max_shell, "NuHamil")
    {}

    double ScalarTBMEProvider::eval(int ea, int lla, int jja, int mmta,
                                    int eb, int llb, int jjb, int mmtb,
                                    int ec, int llc, int jjc, int mmtc,
                                    int ed, int lld, int jjd, int mmtd,
                                    int JJab, int JJcd) const
    {
      // Scalar interaction: J_ab == J_cd, M_Tab == M_Tcd, even parity.
      if (JJab != JJcd) return 0.0;
      if (mmta + mmtb != mmtc + mmtd) return 0.0;

      const int la = lla / 2, lb = llb / 2, lc = llc / 2, ld = lld / 2;
      if (((la + lb + lc + ld) & 1) != 0) return 0.0;

      const int na = (ea - la) / 2, nb = (eb - lb) / 2;
      const int nc = (ec - lc) / 2, nd = (ed - ld) / 2;

      const uint16_t a = orbit_map_.getIndex(na, la, jja, mmta);
      const uint16_t b = orbit_map_.getIndex(nb, lb, jjb, mmtb);
      const uint16_t c = orbit_map_.getIndex(nc, lc, jjc, mmtc);
      const uint16_t d = orbit_map_.getIndex(nd, ld, jjd, mmtd);

      // Pauli exclusion for two identical orbits in a J-coupled pair: J even.
      if ((a == b && (JJab & 3) != 0) || (c == d && (JJab & 3) != 0))
        return 0.0;

      const double val =
          tbme_.getME(a, b, c, d, static_cast<HO::qn_t>(JJab / 2));
      if (val == 0.0) return 0.0;

      // Un-normalize identical-orbit J-coupled pairs (matches HOmes.cpp:1054).
      const double norm_ab = (a == b) ? SQRT2 : 1.0;
      const double norm_cd = (c == d) ? SQRT2 : 1.0;
#ifdef POSITIVE_INFINITY
      const double phase = (((na + nb + nc + nd) & 1) == 0) ? 1.0 : -1.0;
      return phase * norm_ab * norm_cd * val;
#else
      return norm_ab * norm_cd * val;
#endif
    }

    GeneralTBMEProvider::GeneralTBMEProvider(const HO::TwBME_general& tbme,
                                             int parity, int max_shell)
        : tbme_(tbme), orbit_map_(max_shell, "NuHamil"), parity_(parity)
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

      const uint16_t a = orbit_map_.getIndex(na, la, jja, mmta);
      const uint16_t b = orbit_map_.getIndex(nb, lb, jjb, mmtb);
      const uint16_t c = orbit_map_.getIndex(nc, lc, jjc, mmtc);
      const uint16_t d = orbit_map_.getIndex(nd, ld, jjd, mmtd);

      if ((a == b && (JJab & 3) != 0) || (c == d && (JJcd & 3) != 0))
        return 0.0;

      const double val = tbme_.getME(a, b, c, d,
                                     static_cast<HO::qn_t>(JJab / 2),
                                     static_cast<HO::qn_t>(JJcd / 2));
      if (val == 0.0) return 0.0;

      // Note: the 1 / sqrt(2*J0 + 1) factor in TwBME_general::computeME is
      // combined with sqrt((2*Jab + 1) / (2*J0 + 1)) from the Wigner-Eckart
      // CGC into sqrt(2*Jab + 1) / (2*J0 + 1) in Step 1.
      const double norm_ab = (a == b) ? SQRT2 : 1.0;
      const double norm_cd = (c == d) ? SQRT2 : 1.0;
#ifdef POSITIVE_INFINITY
      const double phase = (((na + nb + nc + nd) & 1) == 0) ? 1.0 : -1.0;
      return phase * norm_ab * norm_cd * val;
#else
      return norm_ab * norm_cd * val;
#endif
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
      {
        return {TreeType::BALANCED, true, 0, 1, 2, 3, true, true};
      }
      if (ng == 2)
      {
        const int sz0 = groups[0][1] + groups[0][2];
        if (sz0 == 2)
          return {TreeType::BALANCED, true, 0, 1, 2, 3, true, true};
        if (sz0 == 3)
        {
          if (groups[0][1] == 2)
            return {TreeType::LEFT_COMB, false, 0, 1, 2, 3, true, true};
          else
            return {TreeType::MID_PAIR, false, 1, 2, 0, 3, false, true};
        }
        // sz0 == 1 => (1, 3)
        if (groups[1][1] == 2)
          return {TreeType::RIGHT_LEFT, false, 1, 2, 3, 0, true, false};
        else
          return {TreeType::RIGHT_RIGHT, false, 2, 3, 1, 0, false, false};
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
        // (4): Omegas is empty; G0 couples (ad+ad)_A with (at+at)_B into G0.T().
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
        if (sz0 == 2) // (2, 2)
          return make(G0.T(), G1.T(), O0.u3u4(), O0.rhomax(), O0.etamax());
        if (sz0 == 3) // (3, 1)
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
        if (sz0 == 2) // (2, 1, 1)
          return make(G0.T(), O0.u3u4(), O1.u3u4(), O1.rhomax(), O1.etamax());
        if (sz1 == 2) // (1, 2, 1)
          return make(G1.T(), O0.u3u4(), O1.u3u4(), O1.rhomax(), O1.etamax());
        // (1, 1, 2)
        return make(O0.u3u4(), G2.T(), O1.u3u4(), O1.rhomax(), O1.etamax());
      }
      // ng == 4: (1, 1, 1, 1)
      return make(Omegas[0].u3u4(), Omegas[1].u3u4(), Omegas[2].u3u4(),
                  Omegas[2].rhomax(), Omegas[2].etamax());
    }

    // -------------------------------------------------------------------------
    // Core 5-stage contraction for one sorted shell quadruple
    // -------------------------------------------------------------------------

    void process_shell_quad(const ShellQuadTask& task,
                            const JSchemeProvider& provider,
                            const ExpandConfig& cfg,
                            U3xU4::MultiShellTensors_phys& out_tensors,
                            ProfileStats& stats)
    {
      if (task.candidates.empty()) return;

      // Helper for SAM_EXPAND_DISCOVERY: when keep_empty is true, emit every
      // candidate even if an early selection check prunes the whole shell quad.
      auto emit_empty_if_requested = [&]() {
        if (!cfg.keep_empty) return;
        for (const auto& cand : task.candidates) out_tensors.push_back(cand);
      };

      auto& F9 = utils::fanos();
      auto& wigU3 = u3::wigU3SO3db();
      auto& wigU4 = u4::wigU4SU2SU2db();

      const TreeDesc& td = task.tree;
      const int JJ0 = cfg.JJ0;
      const int MMT0 = cfg.MMT0;
      const auto& sh = task.shells;
      const auto& abcd = task.abcd;
      const int a = abcd[0], b = abcd[1], c = abcd[2], d = abcd[3];

      // =======================================================================
      // STAGE 0: Deduplicate U(3) and U(4) internal coupling paths across all
      //          candidates in this shell quadruple.
      // =======================================================================
      std::map<U3PathKey, int> u3_path_map;
      std::vector<U3PathKey> u3_paths;
      std::vector<int> u3_rhomax;

      std::map<U4PathKey, int> u4_path_map;
      std::vector<U4PathKey> u4_paths;
      std::vector<int> u4_etamax;

      std::vector<int> cand_u3_idx(task.candidates.size());
      std::vector<int> cand_u4_idx(task.candidates.size());

      for (std::size_t ic = 0; ic < task.candidates.size(); ++ic)
      {
        const auto& ir = task.cand_irreps[ic];
        const U3PathKey k3{{ir.wA.lam(), ir.wA.mu()},
                           {ir.wB.lam(), ir.wB.mu()},
                           {ir.w0.lam(), ir.w0.mu()}};
        auto [it3, ins3] =
            u3_path_map.emplace(k3, static_cast<int>(u3_paths.size()));
        if (ins3)
        {
          u3_paths.push_back(k3);
          u3_rhomax.push_back(ir.rhomax);
        }
        cand_u3_idx[ic] = it3->second;

        const U4PathKey k4{{ir.gA.P1(), ir.gA.P2(), ir.gA.P3()},
                           {ir.gB.P1(), ir.gB.P2(), ir.gB.P3()},
                           {ir.g0.P1(), ir.g0.P2(), ir.g0.P3()}};
        auto [it4, ins4] =
            u4_path_map.emplace(k4, static_cast<int>(u4_paths.size()));
        if (ins4)
        {
          u4_paths.push_back(k4);
          u4_etamax.push_back(ir.etamax);
        }
        cand_u4_idx[ic] = it4->second;
      }

      // =======================================================================
      // PRECOMPUTE ISOSPIN WEIGHTS AND U(4) PROJECTION MATRICES C_U4_L0
      // =======================================================================
      const double t_u4_setup0 = now_sec();

      // Enumerate all 4-nucleon tensor isospin projections (m~_t0..m~_t3) in
      // {-1, +1} summing to MMT0. Creation slots keep m_t = m~_t; annihilation
      // slots c and d conjugate to m_t = -m~_t with the l-independent part of
      // the annihilation conjugation phase (-1)^(n_c + n_d + 1 + (m~_tc+m~_td)/2).
      // (When ADD_SU3LIB_PHASE_U3SO3 is NOT defined, the remaining radial-node
      // factor (-1)^(((n_c - l_c) + (n_d - l_d))/2) is applied inside the
      // orbital loop below.)
      struct MMTCase
      {
        std::array<int, 4> mt_tilde;
        std::array<int, 4> mt_op; // {mmt_a, mmt_b, mmt_c, mmt_d}
        double ann_phase;
      };
      std::vector<MMTCase> mmt_cases;
      for (int m0 : {-1, 1})
      {
        for (int m1 : {-1, 1})
        {
          for (int m2 : {-1, 1})
          {
            const int m3 = MMT0 - m0 - m1 - m2;
            if (m3 != -1 && m3 != 1) continue;
            const std::array<int, 4> mt = {m0, m1, m2, m3};
            const std::array<int, 4> op = {mt[a], mt[b], -mt[c], -mt[d]};
            const int exp_ann = sh[c] + sh[d] + 1 + (mt[c] + mt[d]) / 2;
            const double ph = ((exp_ann & 1) == 0) ? 1.0 : -1.0;
            mmt_cases.push_back({mt, op, ph});
          }
        }
      }

      // Determine allowed terminal orbital angular momenta L0. Since four
      // spin-1/2 nucleons have S0 in {0, 1, 2} (doubled: {0, 2, 4}), triangle
      // inequality |2*L0 - S0| <= JJ0 <= 2*L0 + S0 implies L0 <= (JJ0 + 4)/2.
      const int L0_max = (JJ0 + 4) / 2;
      std::vector<int> allowed_L0s;
      for (int L0 = 0; L0 <= L0_max; ++L0)
      {
        if (cfg.select_LL && !cfg.select_LL(2 * L0)) continue;
        bool ok_S0 = false;
        for (int S0 : {0, 2, 4})
        {
          if (cfg.select_SS && !cfg.select_SS(S0)) continue;
          if (u2::mult(2 * L0, S0, JJ0))
          {
            ok_S0 = true;
            break;
          }
        }
        if (ok_S0) allowed_L0s.push_back(L0);
      }
      if (allowed_L0s.empty())
      {
        emit_empty_if_requested();
        return;
      }

      // Enumerate all valid spin-isospin paths (SA, TA, SB, TB, S0, T0) along
      // T_shell and collect their distinct isospin triples (TA, TB, T0).
      // (At most 10 distinct isospin triples exist for four spin-1/2 particles.)
      std::vector<TTriple> t_triples;
      std::map<std::tuple<int, int, int>, int> t_triple_map;
      std::vector<STPath> st_paths;

      auto get_t_idx = [&](int TA, int TB, int T0) -> int {
        const auto key = std::make_tuple(TA, TB, T0);
        auto [it, ins] =
            t_triple_map.emplace(key, static_cast<int>(t_triples.size()));
        if (ins) t_triples.push_back({TA, TB, T0});
        return it->second;
      };

      const std::array<int, 2> stA_vals = {0, 2};
      const std::array<int, 2> stB_vals =
          td.balanced ? std::array<int, 2>{0, 2} : std::array<int, 2>{1, 3};

      for (int SA : stA_vals)
      {
        for (int TA : stA_vals)
        {
          for (int SB : stB_vals)
          {
            if (!td.balanced && !u2::mult(SA, 1, SB)) continue;
            for (int TB : stB_vals)
            {
              if (!td.balanced && !u2::mult(TA, 1, TB)) continue;
              for (int S0 : {0, 2, 4})
              {
                if (cfg.select_SS && !cfg.select_SS(S0)) continue;
                if (td.balanced ? !u2::mult(SA, SB, S0) : !u2::mult(SB, 1, S0))
                  continue;

                bool has_L0 = false;
                for (int L0 : allowed_L0s)
                {
                  if (u2::mult(2 * L0, S0, JJ0))
                  {
                    has_L0 = true;
                    break;
                  }
                }
                if (!has_L0) continue;

                for (int T0 : {0, 2, 4})
                {
                  if (cfg.TT_filter >= 0 && T0 != cfg.TT_filter) continue;
                  if (T0 < std::abs(MMT0)) continue;
                  if (td.balanced ? !u2::mult(TA, TB, T0)
                                  : !u2::mult(TB, 1, T0))
                    continue;
                  const int tid = get_t_idx(TA, TB, T0);
                  st_paths.push_back({SA, TA, SB, TB, S0, T0, tid});
                }
              }
            }
          }
        }
      }

      if (st_paths.empty())
      {
        emit_empty_if_requested();
        return;
      }

      const int n_t = static_cast<int>(t_triples.size());
      const int n_st = static_cast<int>(st_paths.size());
      assert(n_t <= 12);

      // T_weight[t_idx][m_idx] = ann_phase * tree_isospin_cgc(TA, TB, T0; m~_t)
      std::vector<std::vector<double>> T_weight(
          n_t, std::vector<double>(mmt_cases.size(), 0.0));
      for (int ti = 0; ti < n_t; ++ti)
      {
        const auto& tr = t_triples[ti];
        for (std::size_t mi = 0; mi < mmt_cases.size(); ++mi)
        {
          T_weight[ti][mi] =
              mmt_cases[mi].ann_phase *
              tree_isospin_cgc(td.type, tr.TA, tr.TB, tr.T0, MMT0,
                               mmt_cases[mi].mt_tilde);
        }
      }

      // Fundamental U(4) irreps on leaves: a+ => (1,0,0) [4], a~ => (0,0,1) [4bar].
      auto leaf_u4 = [&](int slot) -> U4Key {
        return task.is_ad[slot] ? U4Key{1, 0, 0} : U4Key{0, 0, 1};
      };

      // Build the spin-isospin -> U(4) projection matrix across all deduplicated
      // U(4) paths. Each column corresponds to one (u4_path_idx, S0, T0, eta, z0)
      // and stores the product of the 3 U(4) -> SU(2)_S x SU(2)_T Wigner
      // coefficients summed over internal multiplicity labels (z_A, z_B).
      std::vector<U4ColInfo> all_u4_cols;
      std::vector<std::vector<double>> all_u4_rows;

      for (int i4 = 0; i4 < static_cast<int>(u4_paths.size()); ++i4)
      {
        const auto& p4 = u4_paths[i4];
        const int etamax = u4_etamax[i4];
        const u4::irrep irr0(p4.R.P1, p4.R.P2, p4.R.P3);
        const auto pv4s0 = u4::physicalBasis(irr0);

        for (const auto& pv0 : pv4s0)
        {
          const int S0 = pv0.SS(), T0 = pv0.TT(), zeta0 = pv0.zeta();
          if (cfg.select_SS && !cfg.select_SS(S0)) continue;
          if (cfg.TT_filter >= 0 && T0 != cfg.TT_filter) continue;
          if (T0 < std::abs(MMT0)) continue;

          bool has_L0 = false;
          for (int L0 : allowed_L0s)
          {
            if (u2::mult(2 * L0, S0, JJ0))
            {
              has_L0 = true;
              break;
            }
          }
          if (!has_L0) continue;

          std::vector<std::vector<double>> block(
              etamax * zeta0, std::vector<double>(n_st, 0.0));
          bool any_nz = false;

          const U4Key uA1 = leaf_u4(td.iA1);
          const U4Key uA2 = leaf_u4(td.iA2);

          for (int ist = 0; ist < n_st; ++ist)
          {
            const auto& st = st_paths[ist];
            if (st.S0 != S0 || st.T0 != T0) continue;

            // Node A: (iA1, iA2) -> gA
            const auto cA = wigU4.get_U4SU2SU2(
                uA1.P1, uA1.P2, uA1.P3, 1, 1,
                uA2.P1, uA2.P2, uA2.P3, 1, 1,
                p4.A.P1, p4.A.P2, p4.A.P3, st.SA, st.TA);
            if (cA.empty()) continue;

            const int zA_max =
                u4::Zeta(u4::irrep(p4.A.P1, p4.A.P2, p4.A.P3), st.SA, st.TA);
            const int zB_max =
                u4::Zeta(u4::irrep(p4.B.P1, p4.B.P2, p4.B.P3), st.SB, st.TB);
            if (zA_max == 0 || zB_max == 0) continue;

            if (td.balanced)
            {
              const U4Key u2 = leaf_u4(2);
              const U4Key u3 = leaf_u4(3);
              const auto cB = wigU4.get_U4SU2SU2(
                  u2.P1, u2.P2, u2.P3, 1, 1,
                  u3.P1, u3.P2, u3.P3, 1, 1,
                  p4.B.P1, p4.B.P2, p4.B.P3, st.SB, st.TB);
              if (cB.empty()) continue;

              const auto c0 = wigU4.get_U4SU2SU2(
                  p4.A.P1, p4.A.P2, p4.A.P3, st.SA, st.TA,
                  p4.B.P1, p4.B.P2, p4.B.P3, st.SB, st.TB,
                  p4.R.P1, p4.R.P2, p4.R.P3, S0, T0);
              if (c0.empty()) continue;

              for (int eta = 0; eta < etamax; ++eta)
              {
                for (int z0 = 0; z0 < zeta0; ++z0)
                {
                  double acc = 0.0;
                  for (int zA = 0; zA < zA_max; ++zA)
                    for (int zB = 0; zB < zB_max; ++zB)
                      acc += cA(0, 0, zA, 0) * cB(0, 0, zB, 0) *
                             c0(zA, zB, z0, eta);
                  if (acc != 0.0)
                  {
                    block[eta * zeta0 + z0][ist] = acc;
                    any_nz = true;
                  }
                }
              }
            }
            else
            {
              // COMB tree: Node B couples (gA, leaf iB) or (leaf iB, gA);
              // Root 0 couples (gB, leaf i0) or (leaf i0, gB).
              const U4Key uB = leaf_u4(td.iB);
              const U4Key u0 = leaf_u4(td.i0);

              const auto cB = td.B_A_is_left
                  ? wigU4.get_U4SU2SU2(
                        p4.A.P1, p4.A.P2, p4.A.P3, st.SA, st.TA,
                        uB.P1, uB.P2, uB.P3, 1, 1,
                        p4.B.P1, p4.B.P2, p4.B.P3, st.SB, st.TB)
                  : wigU4.get_U4SU2SU2(
                        uB.P1, uB.P2, uB.P3, 1, 1,
                        p4.A.P1, p4.A.P2, p4.A.P3, st.SA, st.TA,
                        p4.B.P1, p4.B.P2, p4.B.P3, st.SB, st.TB);
              if (cB.empty()) continue;

              const auto c0 = td.root_B_is_left
                  ? wigU4.get_U4SU2SU2(
                        p4.B.P1, p4.B.P2, p4.B.P3, st.SB, st.TB,
                        u0.P1, u0.P2, u0.P3, 1, 1,
                        p4.R.P1, p4.R.P2, p4.R.P3, S0, T0)
                  : wigU4.get_U4SU2SU2(
                        u0.P1, u0.P2, u0.P3, 1, 1,
                        p4.B.P1, p4.B.P2, p4.B.P3, st.SB, st.TB,
                        p4.R.P1, p4.R.P2, p4.R.P3, S0, T0);
              if (c0.empty()) continue;

              for (int eta = 0; eta < etamax; ++eta)
              {
                for (int z0 = 0; z0 < zeta0; ++z0)
                {
                  double acc = 0.0;
                  for (int zA = 0; zA < zA_max; ++zA)
                  {
                    for (int zB = 0; zB < zB_max; ++zB)
                    {
                      const double vB = td.B_A_is_left ? cB(zA, 0, zB, 0)
                                                       : cB(0, zA, zB, 0);
                      const double v0 = td.root_B_is_left ? c0(zB, 0, z0, eta)
                                                          : c0(0, zB, z0, eta);
                      acc += cA(0, 0, zA, 0) * vB * v0;
                    }
                  }
                  if (acc != 0.0)
                  {
                    block[eta * zeta0 + z0][ist] = acc;
                    any_nz = true;
                  }
                }
              }
            }
          }

          if (!any_nz) continue;
          for (int eta = 0; eta < etamax; ++eta)
          {
            for (int z0 = 0; z0 < zeta0; ++z0)
            {
              all_u4_cols.push_back({i4, S0, T0, eta, z0, etamax, zeta0});
              all_u4_rows.push_back(std::move(block[eta * zeta0 + z0]));
            }
          }
        }
      }

      if (all_u4_cols.empty())
      {
        emit_empty_if_requested();
        return;
      }

      // Partition U(4) columns by compatible L0 (via |2*L0 - S0| <= JJ0 <= 2*L0 + S0)
      // into dense projection matrices C_U4_L0[iL] of shape (n_st x n_cols_L0).
      const int n_L0 = static_cast<int>(allowed_L0s.size());
      std::vector<std::vector<int>> L0_col_ids(n_L0);
      std::vector<Eigen::MatrixXd> C_U4_L0(n_L0);
      for (int iL = 0; iL < n_L0; ++iL)
      {
        const int L0 = allowed_L0s[iL];
        for (int ic = 0; ic < static_cast<int>(all_u4_cols.size()); ++ic)
        {
          if (u2::mult(2 * L0, all_u4_cols[ic].S0, JJ0))
            L0_col_ids[iL].push_back(ic);
        }

        const int nc = static_cast<int>(L0_col_ids[iL].size());
        C_U4_L0[iL].resize(n_st, nc);
        for (int c_loc = 0; c_loc < nc; ++c_loc)
        {
          const auto& row = all_u4_rows[L0_col_ids[iL][c_loc]];
          for (int ist = 0; ist < n_st; ++ist)
            C_U4_L0[iL](ist, c_loc) = row[ist];
        }
      }
      stats.t_step3_u4 += now_sec() - t_u4_setup0;

      // =======================================================================
      // ALLOCATE POST-STEP-3 ACCUMULATORS N_mat[iL][LA]
      //
      // N_mat[iL][LA] has shape:
      //   rows = (il_A1 * nA2 + il_A2)      (the two leaves feeding Node A)
      //   cols = (rest_idx * n_cols_L0 + c) (all triangle-allowed (il_R1,il_R2,LB)
      //                                      packed densely x U(4) columns)
      // This layout feeds directly into Stage 4.1's GEMM: N1[LA] = W_A[LA] * M_act.
      // =======================================================================
      std::array<std::vector<int>, 4> l_vals;
      for (int r = 0; r < 4; ++r)
        for (int l = sh[r] % 2; l <= sh[r]; l += 2) l_vals[r].push_back(l);

      const int LA_max = sh[td.iA1] + sh[td.iA2];
      const int LB_max =
          td.balanced ? (sh[2] + sh[3]) : (LA_max + sh[td.iB]);

      const int nA1 = static_cast<int>(l_vals[td.iA1].size());
      const int nA2 = static_cast<int>(l_vals[td.iA2].size());
      // Remaining two leaf slots outside Node A:
      //   BALANCED: r1 = 2, r2 = 3        (they couple to Node B)
      //   COMB:     r1 = iB, r2 = i0      (r1 joins A at Node B; r2 joins B at Root)
      const int r1_slot = td.balanced ? 2 : td.iB;
      const int r2_slot = td.balanced ? 3 : td.i0;
      const int nR1 = static_cast<int>(l_vals[r1_slot].size());
      const int nR2 = static_cast<int>(l_vals[r2_slot].size());

      std::vector<std::vector<std::vector<RestTuple>>> rest_list(
          n_L0, std::vector<std::vector<RestTuple>>(LA_max + 1));
      std::vector<std::vector<std::vector<int>>> rest_lookup(
          n_L0, std::vector<std::vector<int>>(LA_max + 1));
      std::vector<std::vector<Eigen::MatrixXd>> N_mat(
          n_L0, std::vector<Eigen::MatrixXd>(LA_max + 1));

      const int rest_stride = LB_max + 1;
      for (int iL = 0; iL < n_L0; ++iL)
      {
        const int L0 = allowed_L0s[iL];
        const int nc = static_cast<int>(L0_col_ids[iL].size());
        if (nc == 0) continue;

        for (int LA = 0; LA <= LA_max; ++LA)
        {
          bool any_A = false;
          for (int l1 : l_vals[td.iA1])
          {
            for (int l2 : l_vals[td.iA2])
            {
              if (std::abs(l1 - l2) <= LA && LA <= l1 + l2)
              {
                any_A = true;
                break;
              }
            }
            if (any_A) break;
          }
          if (!any_A) continue;

          auto& rl = rest_list[iL][LA];
          auto& lu = rest_lookup[iL][LA];
          lu.assign(nR1 * nR2 * rest_stride, -1);

          for (int ir1 = 0; ir1 < nR1; ++ir1)
          {
            const int lr1 = l_vals[r1_slot][ir1];
            for (int ir2 = 0; ir2 < nR2; ++ir2)
            {
              const int lr2 = l_vals[r2_slot][ir2];
              int LB_lo, LB_hi;
              if (td.balanced)
              {
                LB_lo = std::max(std::abs(lr1 - lr2), std::abs(LA - L0));
                LB_hi = std::min(lr1 + lr2, LA + L0);
              }
              else
              {
                LB_lo = std::max(std::abs(LA - lr1), std::abs(lr2 - L0));
                LB_hi = std::min(LA + lr1, lr2 + L0);
              }
              for (int LB = LB_lo; LB <= LB_hi; ++LB)
              {
                const int key = (ir1 * nR2 + ir2) * rest_stride + LB;
                lu[key] = static_cast<int>(rl.size());
                rl.push_back({ir1, ir2, LB});
              }
            }
          }
          if (!rl.empty())
            N_mat[iL][LA].setZero(nA1 * nA2,
                                  static_cast<int>(rl.size()) * nc);
        }
      }

      // =======================================================================
      // STEPS 1 + 2 + 3: Loop over parity-allowed orbital quadruples (l0..l3)
      // =======================================================================
      Eigen::RowVectorXd M_st(n_st);

      for (int il0 = 0; il0 < static_cast<int>(l_vals[0].size()); ++il0)
      {
        const int l0 = l_vals[0][il0];
        for (int il1 = 0; il1 < static_cast<int>(l_vals[1].size()); ++il1)
        {
          const int l1 = l_vals[1][il1];
          for (int il2 = 0; il2 < static_cast<int>(l_vals[2].size()); ++il2)
          {
            const int l2 = l_vals[2][il2];
            for (int il3 = 0; il3 < static_cast<int>(l_vals[3].size()); ++il3)
            {
              const int l3 = l_vals[3][il3];
              if (((l0 + l1 + l2 + l3 + cfg.parity) & 1) != 0) continue;

              const std::array<int, 4> l_arr = {l0, l1, l2, l3};
              const std::array<int, 4> il_arr = {il0, il1, il2, il3};
              const std::array<int, 4> ll_arr = {2 * l0, 2 * l1, 2 * l2, 2 * l3};

#ifdef ADD_SU3LIB_PHASE_U3SO3
              const double l_ann_phase = 1.0;
#else
              // Without ADD_SU3LIB_PHASE_U3SO3, at_phys::turnToAnnihilation()
              // uses (n + l + 1 - jj - mmj - mmt) / 2 instead of
              // (2n + 1 - jj - mmj - mmt) / 2, which shifts the sum phi_c + phi_d
              // by -((n_c - l_c) + (n_d - l_d)) / 2 (an exact integer).
              const int radial_diff =
                  ((sh[c] - l_arr[c]) + (sh[d] - l_arr[d])) / 2;
              const double l_ann_phase = ((radial_diff & 1) == 0) ? 1.0 : -1.0;
#endif

              // Allowed spin-orbit j values per slot: j = l +/- 1/2 (doubled).
              std::array<std::array<int, 2>, 4> j_list;
              std::array<int, 4> j_cnt;
              for (int r = 0; r < 4; ++r)
              {
                if (l_arr[r] == 0)
                {
                  j_list[r][0] = 1;
                  j_cnt[r] = 1;
                }
                else
                {
                  j_list[r][0] = 2 * l_arr[r] - 1;
                  j_list[r][1] = 2 * l_arr[r] + 1;
                  j_cnt[r] = 2;
                }
              }

              const int lA1 = l_arr[td.iA1], lA2 = l_arr[td.iA2];
              const int lR1 = l_arr[r1_slot], lR2 = l_arr[r2_slot];
              const int LA_lo = std::abs(lA1 - lA2);
              const int LA_hi = lA1 + lA2;
              const int row_A = il_arr[td.iA1] * nA2 + il_arr[td.iA2];

              // ---------------------------------------------------------------
              // STEP 1: Evaluate J-coupled MEs, contract over m~_t into t_idx,
              //         and recouple ((a,b)_Jab, (c,d)_Jcd)_J0 -> (J_A, J_B)_J0.
              // ---------------------------------------------------------------
              const double t1_0 = now_sec();

              const int JJA_lo = std::max(0, 2 * LA_lo - 2);
              const int JJA_hi = 2 * LA_hi + 2;
              const int n_JJA = (JJA_hi - JJA_lo) / 2 + 1;

              int JJB_lo_all, JJB_hi_all;
              if (td.balanced)
              {
                JJB_lo_all = std::max(0, 2 * std::abs(lR1 - lR2) - 2);
                JJB_hi_all = 2 * (lR1 + lR2) + 2;
              }
              else
              {
                // Root couples (JB, j_i0) -> JJ0, bounding JJB tightly.
                const int ji0_lo = j_list[td.i0][0];
                const int ji0_hi = j_list[td.i0][j_cnt[td.i0] - 1];
                JJB_lo_all = std::max(1, ji0_lo - JJ0);
                JJB_hi_all = ji0_hi + JJ0;
              }
              // BALANCED has integer J_B (2*J_B even); COMB has half-integer J_B (odd).
              const int JJB_par = td.balanced ? 0 : 1;
              if ((JJB_lo_all & 1) != JJB_par) ++JJB_lo_all;
              if ((JJB_hi_all & 1) != JJB_par) --JJB_hi_all;
              if (JJB_lo_all > JJB_hi_all) continue;
              const int n_JJB = (JJB_hi_all - JJB_lo_all) / 2 + 1;

              // Flat buffer W_buf indexed by (ijA1, ijA2, ijR1, ijR2, iJA, iJB, ti).
              const int nJ1 = j_cnt[td.iA1], nJ2 = j_cnt[td.iA2];
              const int nJR1 = j_cnt[r1_slot], nJR2 = j_cnt[r2_slot];
              const int W_stride_JB = n_t;
              const int W_stride_JA = n_JJB * W_stride_JB;
              const int W_stride_jR2 = n_JJA * W_stride_JA;
              const int W_stride_jR1 = nJR2 * W_stride_jR2;
              const int W_stride_jA2 = nJR1 * W_stride_jR1;
              const int W_stride_jA1 = nJ2 * W_stride_jA2;
              std::vector<double> W_buf(nJ1 * W_stride_jA1, 0.0);
              bool any_W_nz = false;

              std::array<int, 4> jj_arr;
              for (int ijA1 = 0; ijA1 < nJ1; ++ijA1)
              {
                jj_arr[td.iA1] = j_list[td.iA1][ijA1];
                for (int ijA2 = 0; ijA2 < nJ2; ++ijA2)
                {
                  jj_arr[td.iA2] = j_list[td.iA2][ijA2];
                  const int jA_lo_j =
                      std::abs(jj_arr[td.iA1] - jj_arr[td.iA2]);
                  const int jA_hi_j = jj_arr[td.iA1] + jj_arr[td.iA2];

                  for (int ijR1 = 0; ijR1 < nJR1; ++ijR1)
                  {
                    jj_arr[r1_slot] = j_list[r1_slot][ijR1];
                    for (int ijR2 = 0; ijR2 < nJR2; ++ijR2)
                    {
                      jj_arr[r2_slot] = j_list[r2_slot][ijR2];

                      const int Jab_lo = std::abs(jj_arr[a] - jj_arr[b]);
                      const int Jab_hi = jj_arr[a] + jj_arr[b];
                      const int Jcd_lo = std::abs(jj_arr[c] - jj_arr[d]);
                      const int Jcd_hi = jj_arr[c] + jj_arr[d];

                      struct VTEntry
                      {
                        int JJab, JJcd;
                        std::array<double, 12> vt;
                      };
                      std::vector<VTEntry> vt_list;

                      for (int JJab = Jab_lo; JJab <= Jab_hi; JJab += 2)
                      {
                        const int cd_lo =
                            std::max(Jcd_lo, std::abs(JJab - JJ0));
                        const int cd_hi = std::min(Jcd_hi, JJab + JJ0);

                        // Universal J-weight derived in TwoBodyJSchemeRecoupling.h:
                        //   shell_factor * l_ann_phase * sqrt(2*Jab + 1) / (2*J0 + 1)
                        const double j_pref =
                            task.shell_factor * l_ann_phase *
                            std::sqrt(static_cast<double>(JJab + 1)) /
                            static_cast<double>(JJ0 + 1);

                        for (int JJcd = cd_lo; JJcd <= cd_hi; JJcd += 2)
                        {
                          std::array<double, 12> vt{};
                          bool any_mt = false;
                          for (std::size_t mi = 0; mi < mmt_cases.size(); ++mi)
                          {
                            const auto& mt_op = mmt_cases[mi].mt_op;
                            ++stats.n_me_calls;
                            const double me = provider.eval(
                                sh[a], ll_arr[a], jj_arr[a], mt_op[0],
                                sh[b], ll_arr[b], jj_arr[b], mt_op[1],
                                sh[c], ll_arr[c], jj_arr[c], mt_op[2],
                                sh[d], ll_arr[d], jj_arr[d], mt_op[3],
                                JJab, JJcd);
                            if (me == 0.0) continue;
                            const double scaled = j_pref * me;
                            for (int ti = 0; ti < n_t; ++ti)
                            {
                              const double tw = T_weight[ti][mi];
                              if (tw != 0.0)
                              {
                                vt[ti] += tw * scaled;
                                any_mt = true;
                              }
                            }
                          }
                          if (any_mt) vt_list.push_back({JJab, JJcd, vt});
                        }
                      }

                      if (vt_list.empty()) continue;

                      // Recouple pair-of-pairs (JJab, JJcd) -> tree (JJA, JJB).
                      const int base_j =
                          ijA1 * W_stride_jA1 + ijA2 * W_stride_jA2 +
                          ijR1 * W_stride_jR1 + ijR2 * W_stride_jR2;

                      for (int JJA = jA_lo_j; JJA <= jA_hi_j; JJA += 2)
                      {
                        const int iJA = (JJA - JJA_lo) / 2;
                        int jB_lo_j, jB_hi_j;
                        if (td.balanced)
                        {
                          jB_lo_j = std::max(std::abs(jj_arr[2] - jj_arr[3]),
                                             std::abs(JJA - JJ0));
                          jB_hi_j =
                              std::min(jj_arr[2] + jj_arr[3], JJA + JJ0);
                        }
                        else
                        {
                          jB_lo_j = std::max(std::abs(JJA - jj_arr[td.iB]),
                                             std::abs(jj_arr[td.i0] - JJ0));
                          jB_hi_j = std::min(JJA + jj_arr[td.iB],
                                             jj_arr[td.i0] + JJ0);
                        }
                        for (int JJB = jB_lo_j; JJB <= jB_hi_j; JJB += 2)
                        {
                          const int iJB = (JJB - JJB_lo_all) / 2;
                          double* dst = &W_buf[base_j + iJA * W_stride_JA +
                                               iJB * W_stride_JB];
                          for (const auto& e : vt_list)
                          {
                            const double rec = recouple_pp_to_tree(
                                td.type, abcd, jj_arr, JJA, JJB,
                                e.JJab, e.JJcd, JJ0);
                            if (rec == 0.0) continue;
                            for (int ti = 0; ti < n_t; ++ti)
                              dst[ti] += rec * e.vt[ti];
                            any_W_nz = true;
                          }
                        }
                      }
                    }
                  }
                }
              }
              stats.t_step1_me_recouple += now_sec() - t1_0;
              if (!any_W_nz) continue;

              // ---------------------------------------------------------------
              // STEP 2 (jj -> LS) + STEP 3 (U(4) projection into N_mat[iL][LA])
              // ---------------------------------------------------------------
              const double t2_0 = now_sec();

              // Stage 2.1: Contract Node A (jA1, jA2; JJA) -> (LA, SA, JJA)
              //            via unitary 9j F(2*lA1, 2*lA2, 2*LA; 1, 1, SA; jA1, jA2, JJA).
              const int n_LA_loc = LA_hi - LA_lo + 1;
              // T1 layout: (iLA, iSA, iJA, ijR1, ijR2, iJB, ti)
              const int T1_st_JB = n_t;
              const int T1_st_jR2 = n_JJB * T1_st_JB;
              const int T1_st_jR1 = nJR2 * T1_st_jR2;
              const int T1_st_JA = nJR1 * T1_st_jR1;
              const int T1_st_SA = n_JJA * T1_st_JA;
              const int T1_st_LA = 2 * T1_st_SA;
              std::vector<double> T1(n_LA_loc * T1_st_LA, 0.0);

              for (int LA = LA_lo; LA <= LA_hi; ++LA)
              {
                const int iLA = LA - LA_lo;
                for (int iSA = 0; iSA < 2; ++iSA)
                {
                  const int SA = 2 * iSA;
                  const int JA_lo_s = std::abs(2 * LA - SA);
                  const int JA_hi_s = 2 * LA + SA;
                  for (int JJA = JA_lo_s; JJA <= JA_hi_s; JJA += 2)
                  {
                    if (JJA < JJA_lo || JJA > JJA_hi) continue;
                    const int iJA = (JJA - JJA_lo) / 2;
                    double* dst_base = &T1[iLA * T1_st_LA + iSA * T1_st_SA +
                                           iJA * T1_st_JA];

                    for (int ijA1 = 0; ijA1 < nJ1; ++ijA1)
                    {
                      const int jA1 = j_list[td.iA1][ijA1];
                      for (int ijA2 = 0; ijA2 < nJ2; ++ijA2)
                      {
                        const int jA2 = j_list[td.iA2][ijA2];
                        const double fA = F9.get({2 * lA1, 2 * lA2, 2 * LA,
                                                  1, 1, SA,
                                                  jA1, jA2, JJA});
                        if (fA == 0.0) continue;

                        const int w_off_A = ijA1 * W_stride_jA1 +
                                            ijA2 * W_stride_jA2 +
                                            iJA * W_stride_JA;
                        for (int ijR1 = 0; ijR1 < nJR1; ++ijR1)
                        {
                          for (int ijR2 = 0; ijR2 < nJR2; ++ijR2)
                          {
                            const double* src =
                                &W_buf[w_off_A + ijR1 * W_stride_jR1 +
                                       ijR2 * W_stride_jR2];
                            double* dst =
                                dst_base + ijR1 * T1_st_jR1 + ijR2 * T1_st_jR2;
                            const int n_elem = n_JJB * n_t;
                            for (int q = 0; q < n_elem; ++q)
                              dst[q] += fA * src[q];
                          }
                        }
                      }
                    }
                  }
                }
              }

              if (td.balanced)
              {
                // Stage 2.2 (BALANCED): Contract Node B (j2, j3; JJB) -> (LB, SB, JJB)
                const int LB_lo_b = std::abs(lR1 - lR2);
                const int LB_hi_b = lR1 + lR2;
                const int n_LB_loc = LB_hi_b - LB_lo_b + 1;

                // T2 layout: (iLA, iSA, iJA, iLB, iSB, iJB, ti)
                const int T2_st_JB = n_t;
                const int T2_st_SB = n_JJB * T2_st_JB;
                const int T2_st_LB = 2 * T2_st_SB;
                const int T2_st_JA = n_LB_loc * T2_st_LB;
                const int T2_st_SA = n_JJA * T2_st_JA;
                const int T2_st_LA = 2 * T2_st_SA;
                std::vector<double> T2(n_LA_loc * T2_st_LA, 0.0);

                for (int LB = LB_lo_b; LB <= LB_hi_b; ++LB)
                {
                  const int iLB = LB - LB_lo_b;
                  for (int iSB = 0; iSB < 2; ++iSB)
                  {
                    const int SB = 2 * iSB;
                    const int JB_lo_s = std::abs(2 * LB - SB);
                    const int JB_hi_s = 2 * LB + SB;
                    for (int JJB = JB_lo_s; JJB <= JB_hi_s; JJB += 2)
                    {
                      if (JJB < JJB_lo_all || JJB > JJB_hi_all) continue;
                      const int iJB = (JJB - JJB_lo_all) / 2;

                      for (int ijR1 = 0; ijR1 < nJR1; ++ijR1)
                      {
                        const int j2 = j_list[2][ijR1];
                        for (int ijR2 = 0; ijR2 < nJR2; ++ijR2)
                        {
                          const int j3 = j_list[3][ijR2];
                          const double fB = F9.get({2 * lR1, 2 * lR2, 2 * LB,
                                                    1, 1, SB,
                                                    j2, j3, JJB});
                          if (fB == 0.0) continue;

                          const int t1_tail = ijR1 * T1_st_jR1 +
                                              ijR2 * T1_st_jR2 +
                                              iJB * T1_st_JB;
                          const int t2_tail = iLB * T2_st_LB + iSB * T2_st_SB +
                                              iJB * T2_st_JB;

                          for (int iLA = 0; iLA < n_LA_loc; ++iLA)
                          {
                            for (int iSA = 0; iSA < 2; ++iSA)
                            {
                              for (int iJA = 0; iJA < n_JJA; ++iJA)
                              {
                                const double* src =
                                    &T1[iLA * T1_st_LA + iSA * T1_st_SA +
                                        iJA * T1_st_JA + t1_tail];
                                double* dst =
                                    &T2[iLA * T2_st_LA + iSA * T2_st_SA +
                                        iJA * T2_st_JA + t2_tail];
                                for (int ti = 0; ti < n_t; ++ti)
                                  dst[ti] += fB * src[ti];
                              }
                            }
                          }
                        }
                      }
                    }
                  }
                }

                // Stage 2.3 (BALANCED): Root (JJA, JJB) -> (L0, S0, JJ0) + Step 3
                const double t3_0 = now_sec();
                stats.t_step2_jj_to_ls += t3_0 - t2_0;

                for (int iL = 0; iL < n_L0; ++iL)
                {
                  const int L0 = allowed_L0s[iL];
                  const int nc = static_cast<int>(L0_col_ids[iL].size());
                  if (nc == 0) continue;

                  for (int LA = LA_lo; LA <= LA_hi; ++LA)
                  {
                    if (N_mat[iL][LA].size() == 0) continue;
                    const int iLA = LA - LA_lo;
                    const int LB_lo = std::max(LB_lo_b, std::abs(LA - L0));
                    const int LB_hi = std::min(LB_hi_b, LA + L0);

                    for (int LB = LB_lo; LB <= LB_hi; ++LB)
                    {
                      const int rkey =
                          (il_arr[r1_slot] * nR2 + il_arr[r2_slot]) *
                              rest_stride +
                          LB;
                      const int r_idx = rest_lookup[iL][LA][rkey];
                      if (r_idx < 0) continue;
                      const int iLB = LB - LB_lo_b;

                      M_st.setZero();
                      bool any_M = false;

                      for (int ist = 0; ist < n_st; ++ist)
                      {
                        const auto& st = st_paths[ist];
                        if (!u2::mult(2 * L0, st.S0, JJ0)) continue;
                        const int iSA = st.SA / 2;
                        const int iSB = st.SB / 2;

                        const int JA_lo_s =
                            std::max(JJA_lo, std::abs(2 * LA - st.SA));
                        const int JA_hi_s = std::min(JJA_hi, 2 * LA + st.SA);
                        const int JB_lo_s =
                            std::max(JJB_lo_all, std::abs(2 * LB - st.SB));
                        const int JB_hi_s =
                            std::min(JJB_hi_all, 2 * LB + st.SB);

                        double val = 0.0;
                        for (int JJA = JA_lo_s; JJA <= JA_hi_s; JJA += 2)
                        {
                          const int iJA = (JJA - JJA_lo) / 2;
                          const int jb_lo =
                              std::max(JB_lo_s, std::abs(JJA - JJ0));
                          const int jb_hi = std::min(JB_hi_s, JJA + JJ0);
                          for (int JJB = jb_lo; JJB <= jb_hi; JJB += 2)
                          {
                            const int iJB = (JJB - JJB_lo_all) / 2;
                            const double t2v =
                                T2[iLA * T2_st_LA + iSA * T2_st_SA +
                                   iJA * T2_st_JA + iLB * T2_st_LB +
                                   iSB * T2_st_SB + iJB * T2_st_JB + st.t_idx];
                            if (t2v == 0.0) continue;
                            const double f0 = F9.get({2 * LA, 2 * LB, 2 * L0,
                                                      st.SA, st.SB, st.S0,
                                                      JJA, JJB, JJ0});
                            val += f0 * t2v;
                          }
                        }
                        if (val != 0.0)
                        {
                          M_st(ist) = val;
                          any_M = true;
                        }
                      }

                      if (any_M)
                      {
                        N_mat[iL][LA].block(row_A, r_idx * nc, 1, nc).noalias() +=
                            M_st * C_U4_L0[iL];
                      }
                    }
                  }
                }
                stats.t_step3_u4 += now_sec() - t3_0;
              }
              else
              {
                // Stage 2.2 (COMB): Contract Node B (JJA, j_iB; JJB) -> (LB, SB, JJB)
                // Only LB with |LB - l_i0| <= L0_max can couple to any allowed L0.
                const int LB_lo_c = std::max(0, lR2 - L0_max);
                const int LB_hi_c = std::min(LB_max, lR2 + L0_max);
                if (LB_lo_c > LB_hi_c)
                {
                  stats.t_step2_jj_to_ls += now_sec() - t2_0;
                  continue;
                }
                const int n_LB_loc = LB_hi_c - LB_lo_c + 1;

                // T2 layout: (iLA, iSA, iLB, iSB, iJB, ijR2, ti)
                const int T2_st_jR2 = n_t;
                const int T2_st_JB = nJR2 * T2_st_jR2;
                const int T2_st_SB = n_JJB * T2_st_JB;
                const int T2_st_LB = 2 * T2_st_SB;
                const int T2_st_SA = n_LB_loc * T2_st_LB;
                const int T2_st_LA = 2 * T2_st_SA;
                std::vector<double> T2(n_LA_loc * T2_st_LA, 0.0);

                for (int LA = LA_lo; LA <= LA_hi; ++LA)
                {
                  const int iLA = LA - LA_lo;
                  const int lb_lo = std::max(LB_lo_c, std::abs(LA - lR1));
                  const int lb_hi = std::min(LB_hi_c, LA + lR1);
                  for (int LB = lb_lo; LB <= lb_hi; ++LB)
                  {
                    const int iLB = LB - LB_lo_c;
                    for (int iSA = 0; iSA < 2; ++iSA)
                    {
                      const int SA = 2 * iSA;
                      const int JA_lo_s =
                          std::max(JJA_lo, std::abs(2 * LA - SA));
                      const int JA_hi_s = std::min(JJA_hi, 2 * LA + SA);
                      for (int iSB = 0; iSB < 2; ++iSB)
                      {
                        const int SB = 2 * iSB + 1; // doubled 1/2 or 3/2
                        if (!u2::mult(SA, 1, SB)) continue;
                        const int JB_lo_s =
                            std::max(JJB_lo_all, std::abs(2 * LB - SB));
                        const int JB_hi_s = std::min(JJB_hi_all, 2 * LB + SB);

                        for (int JJB = JB_lo_s; JJB <= JB_hi_s; JJB += 2)
                        {
                          const int iJB = (JJB - JJB_lo_all) / 2;
                          double* dst_base =
                              &T2[iLA * T2_st_LA + iSA * T2_st_SA +
                                  iLB * T2_st_LB + iSB * T2_st_SB +
                                  iJB * T2_st_JB];

                          for (int JJA = JA_lo_s; JJA <= JA_hi_s; JJA += 2)
                          {
                            const int iJA = (JJA - JJA_lo) / 2;
                            for (int ijR1 = 0; ijR1 < nJR1; ++ijR1)
                            {
                              const int jB = j_list[td.iB][ijR1];
                              if (!u2::mult(JJA, jB, JJB)) continue;

                              // Respect left/right child order at Node B.
                              const double fB = td.B_A_is_left
                                  ? F9.get({2 * LA, 2 * lR1, 2 * LB,
                                            SA, 1, SB,
                                            JJA, jB, JJB})
                                  : F9.get({2 * lR1, 2 * LA, 2 * LB,
                                            1, SA, SB,
                                            jB, JJA, JJB});
                              if (fB == 0.0) continue;

                              const int t1_base =
                                  iLA * T1_st_LA + iSA * T1_st_SA +
                                  iJA * T1_st_JA + ijR1 * T1_st_jR1;
                              for (int ijR2 = 0; ijR2 < nJR2; ++ijR2)
                              {
                                const double* src =
                                    &T1[t1_base + ijR2 * T1_st_jR2 +
                                        iJB * T1_st_JB];
                                double* dst = dst_base + ijR2 * T2_st_jR2;
                                for (int ti = 0; ti < n_t; ++ti)
                                  dst[ti] += fB * src[ti];
                              }
                            }
                          }
                        }
                      }
                    }
                  }
                }

                // Stage 2.3 (COMB): Root (JJB, j_i0) -> (L0, S0, JJ0) + Step 3
                const double t3_0 = now_sec();
                stats.t_step2_jj_to_ls += t3_0 - t2_0;

                for (int iL = 0; iL < n_L0; ++iL)
                {
                  const int L0 = allowed_L0s[iL];
                  const int nc = static_cast<int>(L0_col_ids[iL].size());
                  if (nc == 0) continue;

                  for (int LA = LA_lo; LA <= LA_hi; ++LA)
                  {
                    if (N_mat[iL][LA].size() == 0) continue;
                    const int iLA = LA - LA_lo;
                    const int lb_lo = std::max({LB_lo_c, std::abs(LA - lR1),
                                                std::abs(lR2 - L0)});
                    const int lb_hi =
                        std::min({LB_hi_c, LA + lR1, lR2 + L0});

                    for (int LB = lb_lo; LB <= lb_hi; ++LB)
                    {
                      const int rkey =
                          (il_arr[r1_slot] * nR2 + il_arr[r2_slot]) *
                              rest_stride +
                          LB;
                      const int r_idx = rest_lookup[iL][LA][rkey];
                      if (r_idx < 0) continue;
                      const int iLB = LB - LB_lo_c;

                      M_st.setZero();
                      bool any_M = false;

                      for (int ist = 0; ist < n_st; ++ist)
                      {
                        const auto& st = st_paths[ist];
                        if (!u2::mult(2 * L0, st.S0, JJ0)) continue;
                        const int iSA = st.SA / 2;
                        const int iSB = (st.SB - 1) / 2;

                        const int JB_lo_s =
                            std::max(JJB_lo_all, std::abs(2 * LB - st.SB));
                        const int JB_hi_s =
                            std::min(JJB_hi_all, 2 * LB + st.SB);

                        double val = 0.0;
                        for (int JJB = JB_lo_s; JJB <= JB_hi_s; JJB += 2)
                        {
                          const int iJB = (JJB - JJB_lo_all) / 2;
                          for (int ijR2 = 0; ijR2 < nJR2; ++ijR2)
                          {
                            const int j0 = j_list[td.i0][ijR2];
                            if (!u2::mult(JJB, j0, JJ0)) continue;
                            const double t2v =
                                T2[iLA * T2_st_LA + iSA * T2_st_SA +
                                   iLB * T2_st_LB + iSB * T2_st_SB +
                                   iJB * T2_st_JB + ijR2 * T2_st_jR2 +
                                   st.t_idx];
                            if (t2v == 0.0) continue;
                            // Respect left/right child order at Root 0.
                            const double f0 = td.root_B_is_left
                                ? F9.get({2 * LB, 2 * lR2, 2 * L0,
                                          st.SB, 1, st.S0,
                                          JJB, j0, JJ0})
                                : F9.get({2 * lR2, 2 * LB, 2 * L0,
                                          1, st.SB, st.S0,
                                          j0, JJB, JJ0});
                            val += f0 * t2v;
                          }
                        }
                        if (val != 0.0)
                        {
                          M_st(ist) = val;
                          any_M = true;
                        }
                      }

                      if (any_M)
                      {
                        N_mat[iL][LA].block(row_A, r_idx * nc, 1, nc).noalias() +=
                            M_st * C_U4_L0[iL];
                      }
                    }
                  }
                }
                stats.t_step3_u4 += now_sec() - t3_0;
              }
            }
          }
        }
      }

      // =======================================================================
      // STEP 4: Sequential U(3) -> SO(3) Tree Contraction with Eigen GEMMs
      // =======================================================================
      auto leaf_u3 = [&](int slot) -> U3Key {
        return task.is_ad[slot] ? U3Key{sh[slot], 0} : U3Key{0, sh[slot]};
      };

      // Surviving (kappa0, LL0, zeta0, SS0, TT0, strengths) blocks per candidate.
      using LLSSTTBlock = std::tuple<uint8_t, HO::qn_t, uint8_t, HO::qn_t,
                                     HO::qn_t, std::vector<double>>;
      std::vector<std::vector<LLSSTTBlock>> cand_blocks(task.candidates.size());

      // Within a fixed shell quadruple, (u3_path_idx, u4_path_idx) uniquely
      // identifies each candidate MultiShellTensor_phys.
      std::map<std::pair<int, int>, int> pair_to_cand;
      for (std::size_t ic = 0; ic < task.candidates.size(); ++ic)
      {
        auto [it, inserted] = pair_to_cand.emplace(
            std::make_pair(cand_u3_idx[ic], cand_u4_idx[ic]),
            static_cast<int>(ic));
        assert(inserted);
      }

      // Deduplicate intermediate U(3) irreps w_A and w_B across u3_paths.
      std::vector<U3Key> unique_A;
      std::map<U3Key, int> A_to_id;
      for (const auto& p3 : u3_paths)
      {
        if (A_to_id.emplace(p3.A, static_cast<int>(unique_A.size())).second)
          unique_A.push_back(p3.A);
      }

      std::vector<U3Key> unique_B_all;
      std::map<U3Key, int> B_to_id;
      for (const auto& p3 : u3_paths)
      {
        if (B_to_id.emplace(p3.B, static_cast<int>(unique_B_all.size())).second)
          unique_B_all.push_back(p3.B);
      }

      // Map iA -> list of paired iB, and (iA, iB) -> list of u3_path indices.
      std::vector<std::vector<int>> A_to_Bs(unique_A.size());
      std::map<std::pair<int, int>, std::vector<int>> AB_to_u3paths;
      for (int ip = 0; ip < static_cast<int>(u3_paths.size()); ++ip)
      {
        const int iA = A_to_id[u3_paths[ip].A];
        const int iB = B_to_id[u3_paths[ip].B];
        auto& vec = AB_to_u3paths[{iA, iB}];
        if (vec.empty()) A_to_Bs[iA].push_back(iB);
        vec.push_back(ip);
      }

      const U3Key uA1 = leaf_u3(td.iA1);
      const U3Key uA2 = leaf_u3(td.iA2);
      const U3Key uR1 = leaf_u3(r1_slot);
      const U3Key uR2 = leaf_u3(r2_slot);

      // Hoisted L0-independent Node A Wigner matrices W_A[LA] (all trees).
      // Built lazily the first time some L0 has nonzero data at LA, then reused
      // across all remaining L0 values (avoids redundant wigU3SO3db lookups).
      struct AKSlot
      {
        int iA, kA, kappaA;
      };
      std::vector<std::vector<AKSlot>> ak_list(LA_max + 1);
      std::vector<std::vector<int>> iA_ak_off(
          LA_max + 1, std::vector<int>(unique_A.size(), -1));
      std::vector<Eigen::MatrixXd> W_A_cache(LA_max + 1);
      std::vector<uint8_t> W_A_built(LA_max + 1, 0);

      // Hoisted L0-independent Node B Wigner matrices W_B[LB] (BALANCED trees).
      // Built lazily the first time some (L0, LA) has a nonzero slice at LB.
      struct BKSlot
      {
        int iB, kB, kappaB;
      };
      std::vector<std::vector<BKSlot>> bk_list;
      std::vector<std::vector<int>> iB_bk_off;
      std::vector<Eigen::MatrixXd> W_B_cache;
      std::vector<uint8_t> W_B_built;
      if (td.balanced)
      {
        bk_list.resize(LB_max + 1);
        iB_bk_off.assign(LB_max + 1,
                         std::vector<int>(unique_B_all.size(), -1));
        W_B_cache.resize(LB_max + 1);
        W_B_built.assign(LB_max + 1, 0);
      }

      for (int iL = 0; iL < n_L0; ++iL)
      {
        const int L0 = allowed_L0s[iL];
        const int nc_all = static_cast<int>(L0_col_ids[iL].size());
        if (nc_all == 0) continue;

        // Prune identically zero U(4) columns before any U(3) lookup or GEMM.
        std::vector<int> act_cols;
        act_cols.reserve(nc_all);
        if (cfg.prune_zeros)
        {
          std::vector<uint8_t> col_nz(nc_all, 0);
          for (int LA = 0; LA <= LA_max; ++LA)
          {
            const auto& M = N_mat[iL][LA];
            if (M.size() == 0) continue;
            const int n_rest = static_cast<int>(rest_list[iL][LA].size());
            for (int r = 0; r < n_rest; ++r)
            {
              for (int c_loc = 0; c_loc < nc_all; ++c_loc)
              {
                if (col_nz[c_loc]) continue;
                if (M.col(r * nc_all + c_loc).lpNorm<Eigen::Infinity>() >
                    kPruneTol)
                  col_nz[c_loc] = 1;
              }
            }
          }
          for (int c_loc = 0; c_loc < nc_all; ++c_loc)
            if (col_nz[c_loc]) act_cols.push_back(c_loc);
        }
        else
        {
          act_cols.resize(nc_all);
          std::iota(act_cols.begin(), act_cols.end(), 0);
        }

        if (act_cols.empty()) continue;
        const int C_act = static_cast<int>(act_cols.size());

        // Group active columns by (u4_path_idx, S0, T0) for fast Step 5 scatter.
        struct U4Group
        {
          int u4_path_idx, S0, T0, etamax, zetamax;
          std::vector<std::tuple<int, int, int>> entries; // (ca, eta, z0)
        };
        std::vector<U4Group> u4_groups;
        std::map<std::tuple<int, int, int>, int> u4g_map;
        for (int ca = 0; ca < C_act; ++ca)
        {
          const auto& info = all_u4_cols[L0_col_ids[iL][act_cols[ca]]];
          const auto key = std::make_tuple(info.u4_path_idx, info.S0, info.T0);
          auto [it, ins] =
              u4g_map.emplace(key, static_cast<int>(u4_groups.size()));
          if (ins)
          {
            u4_groups.push_back({info.u4_path_idx, info.S0, info.T0,
                                 info.etamax, info.zetamax, {}});
          }
          u4_groups[it->second].entries.emplace_back(ca, info.eta, info.z0);
        }

        // ---- Stage 4.1: Node A contraction (lA1, lA2) -> (iA, LA, kA) ----
        // N1[LA] has shape (n_ak) x (n_rest * C_act).
        std::vector<Eigen::MatrixXd> N1(LA_max + 1);

        for (int LA = 0; LA <= LA_max; ++LA)
        {
          const auto& M_full = N_mat[iL][LA];
          if (M_full.size() == 0) continue;
          const int n_rest = static_cast<int>(rest_list[iL][LA].size());

          Eigen::MatrixXd M_act;
          if (C_act == nc_all)
          {
            M_act = M_full;
          }
          else
          {
            M_act.resize(nA1 * nA2, n_rest * C_act);
            for (int r = 0; r < n_rest; ++r)
              for (int ca = 0; ca < C_act; ++ca)
                M_act.col(r * C_act + ca) =
                    M_full.col(r * nc_all + act_cols[ca]);
          }
          if (cfg.prune_zeros && M_act.lpNorm<Eigen::Infinity>() <= kPruneTol)
            continue;

          // Lazily construct W_A_cache[LA] once across all L0 values.
          if (!W_A_built[LA])
          {
            const double t4a_0 = now_sec();
            W_A_built[LA] = 1;

            for (int iA = 0; iA < static_cast<int>(unique_A.size()); ++iA)
            {
              const int kA_max =
                  safe_u3_kappa(unique_A[iA].lam, unique_A[iA].mu, LA);
              if (kA_max == 0) continue;
              iA_ak_off[LA][iA] = static_cast<int>(ak_list[LA].size());
              for (int kA = 0; kA < kA_max; ++kA)
                ak_list[LA].push_back({iA, kA, kA_max});
            }

            const int n_ak = static_cast<int>(ak_list[LA].size());
            if (n_ak > 0)
            {
              W_A_cache[LA] = Eigen::MatrixXd::Zero(n_ak, nA1 * nA2);
              for (int iA = 0; iA < static_cast<int>(unique_A.size()); ++iA)
              {
                const int off = iA_ak_off[LA][iA];
                if (off < 0) continue;
                const auto& wA = unique_A[iA];
                const int kA_max = ak_list[LA][off].kappaA;
                for (int ia1 = 0; ia1 < nA1; ++ia1)
                {
                  const int la1 = l_vals[td.iA1][ia1];
                  for (int ia2 = 0; ia2 < nA2; ++ia2)
                  {
                    const int la2 = l_vals[td.iA2][ia2];
                    if (std::abs(la1 - la2) > LA || LA > la1 + la2) continue;
                    ++stats.n_u3_lookups;
                    const auto cU3 = wigU3.get_U3SO3(
                        uA1.lam, uA1.mu, la1, uA2.lam, uA2.mu, la2,
                        wA.lam, wA.mu, LA);
                    if (cU3.empty()) continue;
                    const int col_l = ia1 * nA2 + ia2;
                    for (int kA = 0; kA < kA_max; ++kA)
                      W_A_cache[LA](off + kA, col_l) = cU3(0, 0, kA, 0);
                  }
                }
              }
            }
            stats.t_step4a_u3_lookup += now_sec() - t4a_0;
          }

          if (W_A_cache[LA].size() == 0) continue;

          const double t4b_0 = now_sec();
          N1[LA].noalias() = W_A_cache[LA] * M_act;
          stats.t_step4b_u3_gemm += now_sec() - t4b_0;
        }

        // =====================================================================
        // STEP 5 helper: Scatter root matrix S_mat ((rhomax*kappa0) x C_act)
        // into SAM's MultiShellTensor_phys strength layout:
        //   idx = ((rho * etamax + eta) * kappa0 + k0) * zetamax + z0
        // =====================================================================
        auto scatter_S = [&](int u3_pidx, int kappa0, int rhomax,
                             const Eigen::MatrixXd& S_mat) {
          const double t5_0 = now_sec();
          for (const auto& grp : u4_groups)
          {
            auto itc = pair_to_cand.find({u3_pidx, grp.u4_path_idx});
            if (itc == pair_to_cand.end()) continue;
            const int ic = itc->second;
            const int etamax = grp.etamax;
            const int zetamax = grp.zetamax;
            std::vector<double> strengths(rhomax * etamax * kappa0 * zetamax,
                                          0.0);

            double norm = 0.0;
            for (const auto& [ca, eta, z0] : grp.entries)
            {
              for (int rho = 0; rho < rhomax; ++rho)
              {
                for (int k0 = 0; k0 < kappa0; ++k0)
                {
                  double v = S_mat(rho * kappa0 + k0, ca);
                  if (std::fabs(v) < kStrengthZeroTol) v = 0.0;
                  const int idx =
                      ((rho * etamax + eta) * kappa0 + k0) * zetamax + z0;
                  strengths[idx] = v;
                  norm += std::fabs(v);
                }
              }
            }
            if (std::fabs(norm) > kBlockKeepTol)
            {
              cand_blocks[ic].emplace_back(
                  static_cast<uint8_t>(kappa0),
                  static_cast<HO::qn_t>(2 * L0),
                  static_cast<uint8_t>(zetamax),
                  static_cast<HO::qn_t>(grp.S0),
                  static_cast<HO::qn_t>(grp.T0),
                  std::move(strengths));
            }
          }
          stats.t_step5_pack += now_sec() - t5_0;
        };

        // ---- Stages 4.2 & 4.3: Topology-specific Node B + Root 0 ----
        if (td.balanced)
        {
          // Stage 4.2 (BALANCED): Contract (l2, l3) -> (iB, kB) into
          // N2_bal[(LA, LB)] of shape (n_bk) x (n_ak * C_act).
          std::map<std::pair<int, int>, Eigen::MatrixXd> N2_bal;

          for (int LA = 0; LA <= LA_max; ++LA)
          {
            if (N1[LA].size() == 0) continue;
            const int n_ak = static_cast<int>(ak_list[LA].size());
            const int LB_lo = std::max(0, LA - L0);
            const int LB_hi = std::min(LB_max, LA + L0);
            for (int LB = LB_lo; LB <= LB_hi; ++LB)
            {
              // Gather N1[LA] slice at fixed LB into (nR1*nR2) x (n_ak * C_act).
              const double t4b_gather0 = now_sec();
              Eigen::MatrixXd slice =
                  Eigen::MatrixXd::Zero(nR1 * nR2, n_ak * C_act);
              bool any_s = false;
              for (int ir1 = 0; ir1 < nR1; ++ir1)
              {
                for (int ir2 = 0; ir2 < nR2; ++ir2)
                {
                  const int rkey = (ir1 * nR2 + ir2) * rest_stride + LB;
                  const int r_idx = rest_lookup[iL][LA][rkey];
                  if (r_idx < 0) continue;
                  const int row_l = ir1 * nR2 + ir2;
                  for (int ak = 0; ak < n_ak; ++ak)
                  {
                    for (int ca = 0; ca < C_act; ++ca)
                    {
                      const double v = N1[LA](ak, r_idx * C_act + ca);
                      if (v != 0.0)
                      {
                        slice(row_l, ak * C_act + ca) = v;
                        any_s = true;
                      }
                    }
                  }
                }
              }
              stats.t_step4b_u3_gemm += now_sec() - t4b_gather0;
              if (!any_s) continue;

              // Lazily construct W_B_cache[LB] once across all (L0, LA).
              if (!W_B_built[LB])
              {
                const double t4a_0 = now_sec();
                W_B_built[LB] = 1;

                for (int iB = 0; iB < static_cast<int>(unique_B_all.size());
                     ++iB)
                {
                  const int kB_max = safe_u3_kappa(unique_B_all[iB].lam,
                                                   unique_B_all[iB].mu, LB);
                  if (kB_max == 0) continue;
                  iB_bk_off[LB][iB] = static_cast<int>(bk_list[LB].size());
                  for (int kB = 0; kB < kB_max; ++kB)
                    bk_list[LB].push_back({iB, kB, kB_max});
                }

                const int n_bk = static_cast<int>(bk_list[LB].size());
                if (n_bk > 0)
                {
                  W_B_cache[LB] = Eigen::MatrixXd::Zero(n_bk, nR1 * nR2);
                  for (int iB = 0; iB < static_cast<int>(unique_B_all.size());
                       ++iB)
                  {
                    const int off = iB_bk_off[LB][iB];
                    if (off < 0) continue;
                    const auto& wB = unique_B_all[iB];
                    const int kB_max = bk_list[LB][off].kappaB;
                    for (int ir1 = 0; ir1 < nR1; ++ir1)
                    {
                      const int lr1 = l_vals[2][ir1];
                      for (int ir2 = 0; ir2 < nR2; ++ir2)
                      {
                        const int lr2 = l_vals[3][ir2];
                        if (std::abs(lr1 - lr2) > LB || LB > lr1 + lr2)
                          continue;
                        ++stats.n_u3_lookups;
                        const auto cU3 = wigU3.get_U3SO3(
                            uR1.lam, uR1.mu, lr1, uR2.lam, uR2.mu, lr2,
                            wB.lam, wB.mu, LB);
                        if (cU3.empty()) continue;
                        const int col_l = ir1 * nR2 + ir2;
                        for (int kB = 0; kB < kB_max; ++kB)
                          W_B_cache[LB](off + kB, col_l) = cU3(0, 0, kB, 0);
                      }
                    }
                  }
                }
                stats.t_step4a_u3_lookup += now_sec() - t4a_0;
              }

              if (W_B_cache[LB].size() == 0) continue;

              const double t4b_0 = now_sec();
              Eigen::MatrixXd prod = W_B_cache[LB] * slice;
              stats.t_step4b_u3_gemm += now_sec() - t4b_0;

              if (!cfg.prune_zeros ||
                  prod.lpNorm<Eigen::Infinity>() > kPruneTol)
                N2_bal.emplace(std::make_pair(LA, LB), std::move(prod));
            }
          }

          // Stage 4.3 (BALANCED): Root contraction (wA, wB) -> w0
          for (const auto& [ab_key, pids] : AB_to_u3paths)
          {
            const int iA = ab_key.first;
            const int iB = ab_key.second;
            const auto& wA = unique_A[iA];
            const auto& wB = unique_B_all[iB];

            struct ABRow
            {
              int LA, LB, kA, kB;
            };
            std::vector<ABRow> ab_rows;
            for (const auto& [lalb, mat] : N2_bal)
            {
              const int LA = lalb.first, LB = lalb.second;
              const int offA = iA_ak_off[LA][iA];
              const int offB = iB_bk_off[LB][iB];
              if (offA < 0 || offB < 0) continue;
              const int kA_max = ak_list[LA][offA].kappaA;
              const int kB_max = bk_list[LB][offB].kappaB;
              for (int kA = 0; kA < kA_max; ++kA)
                for (int kB = 0; kB < kB_max; ++kB)
                  ab_rows.push_back({LA, LB, kA, kB});
            }
            if (ab_rows.empty()) continue;

            Eigen::MatrixXd M_AB(ab_rows.size(), C_act);
            for (std::size_t rr = 0; rr < ab_rows.size(); ++rr)
            {
              const auto& r = ab_rows[rr];
              const auto& mat = N2_bal.at({r.LA, r.LB});
              const int ak = iA_ak_off[r.LA][iA] + r.kA;
              const int bk = iB_bk_off[r.LB][iB] + r.kB;
              M_AB.row(rr) = mat.block(bk, ak * C_act, 1, C_act);
            }
            if (cfg.prune_zeros && M_AB.lpNorm<Eigen::Infinity>() <= kPruneTol)
              continue;

            // Group rows by (LA, LB) so get_U3SO3 is called once per (LA, LB).
            struct LALBBlock
            {
              int LA, LB, kA_max, kB_max, row_off;
            };
            std::vector<LALBBlock> lalb_blocks;
            for (std::size_t rr = 0; rr < ab_rows.size();)
            {
              const int LA = ab_rows[rr].LA, LB = ab_rows[rr].LB;
              const int kA_max = ak_list[LA][iA_ak_off[LA][iA]].kappaA;
              const int kB_max = bk_list[LB][iB_bk_off[LB][iB]].kappaB;
              lalb_blocks.push_back(
                  {LA, LB, kA_max, kB_max, static_cast<int>(rr)});
              rr += static_cast<std::size_t>(kA_max * kB_max);
            }

            for (int pid : pids)
            {
              const auto& w0 = u3_paths[pid].R;
              const int kappa0 = safe_u3_kappa(w0.lam, w0.mu, L0);
              if (kappa0 == 0) continue;
              const int rhomax = u3_rhomax[pid];

              const double t4a_0 = now_sec();
              Eigen::MatrixXd W_0 =
                  Eigen::MatrixXd::Zero(rhomax * kappa0, ab_rows.size());
              bool any_W0 = false;
              for (const auto& blk : lalb_blocks)
              {
                ++stats.n_u3_lookups;
                const auto cU3 = wigU3.get_U3SO3(
                    wA.lam, wA.mu, blk.LA, wB.lam, wB.mu, blk.LB,
                    w0.lam, w0.mu, L0);
                if (cU3.empty()) continue;
                any_W0 = true;
                for (int kA = 0; kA < blk.kA_max; ++kA)
                {
                  for (int kB = 0; kB < blk.kB_max; ++kB)
                  {
                    const int col_ab = blk.row_off + kA * blk.kB_max + kB;
                    for (int rho = 0; rho < rhomax; ++rho)
                      for (int k0 = 0; k0 < kappa0; ++k0)
                        W_0(rho * kappa0 + k0, col_ab) = cU3(kA, kB, k0, rho);
                  }
                }
              }
              const double t4b_0 = now_sec();
              stats.t_step4a_u3_lookup += t4b_0 - t4a_0;
              if (!any_W0) continue;

              Eigen::MatrixXd S_mat = W_0 * M_AB;
              stats.t_step4b_u3_gemm += now_sec() - t4b_0;

              scatter_S(pid, kappa0, rhomax, S_mat);
            }
          }
        }
        else
        {
          // ---- COMB Topology: Node B then Root 0 ----
          // Only LB values within |LB - l_i0| <= L0 can reach L0 at the root.
          const int LB_lo_L0 = std::max(0, l_vals[td.i0].front() - L0);
          const int LB_hi_L0 = std::min(LB_max, l_vals[td.i0].back() + L0);

          for (int iA = 0; iA < static_cast<int>(unique_A.size()); ++iA)
          {
            const auto& wA = unique_A[iA];
            const auto& Bs = A_to_Bs[iA];
            if (Bs.empty()) continue;

            struct BRow
            {
              int LB, kB, ir2;
            };
            std::vector<std::vector<BRow>> B_rows(Bs.size());
            std::vector<std::vector<Eigen::RowVectorXd>> B_data(Bs.size());

            // Stage 4.2 (COMB): Contract (wA, LA, kA) x (uR1, l_iB) -> (wB, LB, kB)
            for (int LB = LB_lo_L0; LB <= LB_hi_L0; ++LB)
            {
              std::vector<int> valid_ir2;
              for (int ir2 = 0; ir2 < nR2; ++ir2)
                if (std::abs(LB - l_vals[td.i0][ir2]) <= L0)
                  valid_ir2.push_back(ir2);
              if (valid_ir2.empty()) continue;

              struct InputSlot
              {
                int LA, kA, kA_max, ir1;
              };
              std::vector<InputSlot> in_slots;
              struct LAIR1Block
              {
                int LA, kA_max, ir1, off;
              };
              std::vector<LAIR1Block> in_blocks;

              for (int LA = 0; LA <= LA_max; ++LA)
              {
                if (N1[LA].size() == 0) continue;
                const int offA = iA_ak_off[LA][iA];
                if (offA < 0) continue;
                const int kA_max = ak_list[LA][offA].kappaA;
                for (int ir1 = 0; ir1 < nR1; ++ir1)
                {
                  const int lr1 = l_vals[td.iB][ir1];
                  if (std::abs(LA - lr1) > LB || LB > LA + lr1) continue;
                  in_blocks.push_back(
                      {LA, kA_max, ir1, static_cast<int>(in_slots.size())});
                  for (int kA = 0; kA < kA_max; ++kA)
                    in_slots.push_back({LA, kA, kA_max, ir1});
                }
              }
              if (in_slots.empty()) continue;

              const int n_ir2 = static_cast<int>(valid_ir2.size());
              Eigen::MatrixXd N1_sub =
                  Eigen::MatrixXd::Zero(in_slots.size(), n_ir2 * C_act);
              for (std::size_t s = 0; s < in_slots.size(); ++s)
              {
                const auto& sl = in_slots[s];
                const int ak = iA_ak_off[sl.LA][iA] + sl.kA;
                for (int j2 = 0; j2 < n_ir2; ++j2)
                {
                  const int ir2 = valid_ir2[j2];
                  const int rkey = (sl.ir1 * nR2 + ir2) * rest_stride + LB;
                  const int r_idx = rest_lookup[iL][sl.LA][rkey];
                  if (r_idx < 0) continue;
                  N1_sub.block(s, j2 * C_act, 1, C_act) =
                      N1[sl.LA].block(ak, r_idx * C_act, 1, C_act);
                }
              }
              if (cfg.prune_zeros &&
                  N1_sub.lpNorm<Eigen::Infinity>() <= kPruneTol)
                continue;

              for (std::size_t jb = 0; jb < Bs.size(); ++jb)
              {
                const int iB = Bs[jb];
                const auto& wB = unique_B_all[iB];
                const int kappaB = safe_u3_kappa(wB.lam, wB.mu, LB);
                if (kappaB == 0) continue;

                const double t4a_0 = now_sec();
                Eigen::MatrixXd W_B =
                    Eigen::MatrixXd::Zero(kappaB, in_slots.size());
                bool any_WB = false;
                for (const auto& blk : in_blocks)
                {
                  const int lr1 = l_vals[td.iB][blk.ir1];
                  ++stats.n_u3_lookups;
                  const auto cU3 = td.B_A_is_left
                      ? wigU3.get_U3SO3(wA.lam, wA.mu, blk.LA,
                                        uR1.lam, uR1.mu, lr1,
                                        wB.lam, wB.mu, LB)
                      : wigU3.get_U3SO3(uR1.lam, uR1.mu, lr1,
                                        wA.lam, wA.mu, blk.LA,
                                        wB.lam, wB.mu, LB);
                  if (cU3.empty()) continue;
                  any_WB = true;
                  for (int kA = 0; kA < blk.kA_max; ++kA)
                  {
                    for (int kB = 0; kB < kappaB; ++kB)
                    {
                      W_B(kB, blk.off + kA) = td.B_A_is_left
                                                  ? cU3(kA, 0, kB, 0)
                                                  : cU3(0, kA, kB, 0);
                    }
                  }
                }
                const double t4b_0 = now_sec();
                stats.t_step4a_u3_lookup += t4b_0 - t4a_0;
                if (!any_WB) continue;

                Eigen::MatrixXd N2_B = W_B * N1_sub; // kappaB x (n_ir2 * C_act)
                stats.t_step4b_u3_gemm += now_sec() - t4b_0;

                if (cfg.prune_zeros &&
                    N2_B.lpNorm<Eigen::Infinity>() <= kPruneTol)
                  continue;

                for (int j2 = 0; j2 < n_ir2; ++j2)
                {
                  const int ir2 = valid_ir2[j2];
                  for (int kB = 0; kB < kappaB; ++kB)
                  {
                    B_rows[jb].push_back({LB, kB, ir2});
                    B_data[jb].push_back(
                        N2_B.block(kB, j2 * C_act, 1, C_act));
                  }
                }
              }
            }

            // Stage 4.3 (COMB): Root contraction (wB, LB) x (uR2, l_i0) -> (w0, L0)
            for (std::size_t jb = 0; jb < Bs.size(); ++jb)
            {
              if (B_rows[jb].empty()) continue;
              const int iB = Bs[jb];
              const auto& wB = unique_B_all[iB];
              const auto& pids = AB_to_u3paths.at({iA, iB});

              const int n_br = static_cast<int>(B_rows[jb].size());
              Eigen::MatrixXd M_AB(n_br, C_act);
              for (int rr = 0; rr < n_br; ++rr) M_AB.row(rr) = B_data[jb][rr];
              if (cfg.prune_zeros &&
                  M_AB.lpNorm<Eigen::Infinity>() <= kPruneTol)
                continue;

              // Group consecutive rows sharing (LB, ir2) for one U(3) lookup each.
              struct LBIR2Block
              {
                int LB, ir2, kB_max, off;
              };
              std::vector<LBIR2Block> root_blocks;
              for (int rr = 0; rr < n_br;)
              {
                const int LB = B_rows[jb][rr].LB;
                const int ir2 = B_rows[jb][rr].ir2;
                int cnt = 0;
                while (rr + cnt < n_br && B_rows[jb][rr + cnt].LB == LB &&
                       B_rows[jb][rr + cnt].ir2 == ir2)
                  ++cnt;
                root_blocks.push_back({LB, ir2, cnt, rr});
                rr += cnt;
              }

              for (int pid : pids)
              {
                const auto& w0 = u3_paths[pid].R;
                const int kappa0 = safe_u3_kappa(w0.lam, w0.mu, L0);
                if (kappa0 == 0) continue;
                const int rhomax = u3_rhomax[pid];

                const double t4a_0 = now_sec();
                Eigen::MatrixXd W_0 =
                    Eigen::MatrixXd::Zero(rhomax * kappa0, n_br);
                bool any_W0 = false;
                for (const auto& blk : root_blocks)
                {
                  const int lr2 = l_vals[td.i0][blk.ir2];
                  ++stats.n_u3_lookups;
                  const auto cU3 = td.root_B_is_left
                      ? wigU3.get_U3SO3(wB.lam, wB.mu, blk.LB,
                                        uR2.lam, uR2.mu, lr2,
                                        w0.lam, w0.mu, L0)
                      : wigU3.get_U3SO3(uR2.lam, uR2.mu, lr2,
                                        wB.lam, wB.mu, blk.LB,
                                        w0.lam, w0.mu, L0);
                  if (cU3.empty()) continue;
                  any_W0 = true;
                  for (int kB = 0; kB < blk.kB_max; ++kB)
                  {
                    for (int rho = 0; rho < rhomax; ++rho)
                    {
                      for (int k0 = 0; k0 < kappa0; ++k0)
                      {
                        W_0(rho * kappa0 + k0, blk.off + kB) =
                            td.root_B_is_left ? cU3(kB, 0, k0, rho)
                                              : cU3(0, kB, k0, rho);
                      }
                    }
                  }
                }
                const double t4b_0 = now_sec();
                stats.t_step4a_u3_lookup += t4b_0 - t4a_0;
                if (!any_W0) continue;

                Eigen::MatrixXd S_mat = W_0 * M_AB;
                stats.t_step4b_u3_gemm += now_sec() - t4b_0;

                scatter_S(pid, kappa0, rhomax, S_mat);
              }
            }
          }
        }
      }

      // =======================================================================
      // COLLECT SURVIVING TENSORS FROM THIS SHELL QUADRUPLE
      // =======================================================================
      for (std::size_t ic = 0; ic < task.candidates.size(); ++ic)
      {
        if (cand_blocks[ic].empty())
        {
          if (cfg.keep_empty) out_tensors.push_back(task.candidates[ic]);
          continue;
        }
        U3xU4::MultiShellTensor_phys t = task.candidates[ic];
        stats.n_surviving_lstt += cand_blocks[ic].size();
        t.setLLSSTTstrengths(cand_blocks[ic]);
        out_tensors.push_back(std::move(t));
        ++stats.n_surviving_tensors;
      }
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
