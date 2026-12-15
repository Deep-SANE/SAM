// Stage 0 (U(3)/U(4) path deduplication), spin-isospin & U(4) projection
// matrix setup, and post-Step-3 orbital accumulator allocation.

#include "TwoBodyJSchemeExpand_internal.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <map>
#include <tuple>
#include <utility>

#include <U4SU2SU2xU4SU2SU2.h>

namespace JT
{
  namespace jscheme
  {
    namespace detail
    {
      namespace
      {
        // Enumerate all 4-nucleon tensor isospin projections (m~_t0..m~_t3) in
        // {-1, +1} summing to MMT0. Creation slots keep m_t = m~_t; annihilation
        // slots c and d conjugate to m_t = -m~_t with the l-independent part of
        // the annihilation phase (-1)^(n_c + n_d + 1 + (m~_tc + m~_td)/2).
        std::vector<MMTCase> enumerate_mmt_cases(const ShellQuadTask& task,
                                                 int MMT0)
        {
          const auto& sh = task.shells;
          const int a = task.abcd[0], b = task.abcd[1];
          const int c = task.abcd[2], d = task.abcd[3];

          std::vector<MMTCase> cases;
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
                cases.push_back({mt, op, ph});
              }
            }
          }
          return cases;
        }

        // Terminal orbital angular momenta L0 compatible with S0 in {0, 1, 2}
        // (doubled: {0, 2, 4}) and total rank JJ0, subject to selection hooks.
        std::vector<int> enumerate_allowed_L0s(const ExpandConfig& cfg,
                                               int L0_max)
        {
          std::vector<int> L0s;
          for (int L0 = 0; L0 <= L0_max; ++L0)
          {
            if (cfg.select_LL && !cfg.select_LL(2 * L0)) continue;
            for (int S0 : {0, 2, 4})
            {
              if (cfg.select_SS && !cfg.select_SS(S0)) continue;
              if (u2::mult(2 * L0, S0, cfg.JJ0))
              {
                L0s.push_back(L0);
                break;
              }
            }
          }
          return L0s;
        }

        // True if some allowed L0 couples with S0 to total rank JJ0.
        bool S0_matches_any_L0(const std::vector<int>& allowed_L0s, int S0,
                               int JJ0)
        {
          for (int L0 : allowed_L0s)
            if (u2::mult(2 * L0, S0, JJ0)) return true;
          return false;
        }

        // Enumerate valid spin-isospin paths (SA, TA, SB, TB, S0, T0) along
        // T_shell and deduplicate their isospin triples (TA, TB, T0).
        void enumerate_st_paths(const TreeDesc& td,
                                const std::vector<int>& allowed_L0s,
                                const ExpandConfig& cfg,
                                std::vector<TTriple>& t_triples,
                                std::vector<STPath>& st_paths)
        {
          std::map<std::tuple<int, int, int>, int> t_map;
          auto get_t_idx = [&](int TA, int TB, int T0) -> int {
            auto [it, ins] = t_map.emplace(std::make_tuple(TA, TB, T0),
                                           static_cast<int>(t_triples.size()));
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
                    if (td.balanced ? !u2::mult(SA, SB, S0)
                                    : !u2::mult(SB, 1, S0))
                      continue;
                    if (!S0_matches_any_L0(allowed_L0s, S0, cfg.JJ0)) continue;

                    for (int T0 : {0, 2, 4})
                    {
                      if (cfg.TT_filter >= 0 && T0 != cfg.TT_filter) continue;
                      if (T0 < std::abs(cfg.MMT0)) continue;
                      if (td.balanced ? !u2::mult(TA, TB, T0)
                                      : !u2::mult(TB, 1, T0))
                        continue;
                      st_paths.push_back(
                          {SA, TA, SB, TB, S0, T0, get_t_idx(TA, TB, T0)});
                    }
                  }
                }
              }
            }
          }
          assert(t_triples.size() <= 12);
        }

        // Compute the product of the 3 U(4) -> SU(2)_S x SU(2)_T Wigner
        // coefficients along T_shell (summed over internal multiplicities
        // zA, zB) for one (u4_path, S0, T0) block. Returns true if nonzero.
        bool compute_u4_tree_block(const ShellQuadTask& task,
                                   const U4PathKey& p4, int etamax,
                                   int S0, int T0, int zeta0,
                                   const std::vector<STPath>& st_paths,
                                   std::vector<std::vector<double>>& block)
        {
          auto& wigU4 = u4::wigU4SU2SU2db();
          const TreeDesc& td = task.tree;
          const int n_st = static_cast<int>(st_paths.size());
          const U4Key uA1 = leaf_u4(task, td.iA1);
          const U4Key uA2 = leaf_u4(task, td.iA2);

          block.assign(etamax * zeta0, std::vector<double>(n_st, 0.0));
          bool any_nz = false;

          for (int ist = 0; ist < n_st; ++ist)
          {
            const auto& st = st_paths[ist];
            if (st.S0 != S0 || st.T0 != T0) continue;

            // Node A: (leaf iA1, leaf iA2) -> gA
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

            // Node B and Root 0 depend on tree topology (BALANCED vs COMB)
            const U4Key uR1 = leaf_u4(task, td.balanced ? 2 : td.iB);
            const U4Key uR2 = leaf_u4(task, td.balanced ? 3 : td.i0);

            const auto cB = td.balanced
                ? wigU4.get_U4SU2SU2(uR1.P1, uR1.P2, uR1.P3, 1, 1,
                                     uR2.P1, uR2.P2, uR2.P3, 1, 1,
                                     p4.B.P1, p4.B.P2, p4.B.P3, st.SB, st.TB)
                : (td.B_A_is_left
                       ? wigU4.get_U4SU2SU2(
                             p4.A.P1, p4.A.P2, p4.A.P3, st.SA, st.TA,
                             uR1.P1, uR1.P2, uR1.P3, 1, 1,
                             p4.B.P1, p4.B.P2, p4.B.P3, st.SB, st.TB)
                       : wigU4.get_U4SU2SU2(
                             uR1.P1, uR1.P2, uR1.P3, 1, 1,
                             p4.A.P1, p4.A.P2, p4.A.P3, st.SA, st.TA,
                             p4.B.P1, p4.B.P2, p4.B.P3, st.SB, st.TB));
            if (cB.empty()) continue;

            const auto c0 = td.balanced
                ? wigU4.get_U4SU2SU2(p4.A.P1, p4.A.P2, p4.A.P3, st.SA, st.TA,
                                     p4.B.P1, p4.B.P2, p4.B.P3, st.SB, st.TB,
                                     p4.R.P1, p4.R.P2, p4.R.P3, S0, T0)
                : (td.root_B_is_left
                       ? wigU4.get_U4SU2SU2(
                             p4.B.P1, p4.B.P2, p4.B.P3, st.SB, st.TB,
                             uR2.P1, uR2.P2, uR2.P3, 1, 1,
                             p4.R.P1, p4.R.P2, p4.R.P3, S0, T0)
                       : wigU4.get_U4SU2SU2(
                             uR2.P1, uR2.P2, uR2.P3, 1, 1,
                             p4.B.P1, p4.B.P2, p4.B.P3, st.SB, st.TB,
                             p4.R.P1, p4.R.P2, p4.R.P3, S0, T0));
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
                    const double vB = td.balanced
                        ? cB(0, 0, zB, 0)
                        : (td.B_A_is_left ? cB(zA, 0, zB, 0)
                                          : cB(0, zA, zB, 0));
                    const double v0 = td.balanced
                        ? c0(zA, zB, z0, eta)
                        : (td.root_B_is_left ? c0(zB, 0, z0, eta)
                                             : c0(0, zB, z0, eta));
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
          return any_nz;
        }
      } // namespace

      PathTables build_path_tables(const ShellQuadTask& task)
      {
        PathTables pt;
        std::map<U3PathKey, int> u3_map;
        std::map<U4PathKey, int> u4_map;

        const std::size_t n_cand = task.candidates.size();
        pt.cand_u3_idx.resize(n_cand);
        pt.cand_u4_idx.resize(n_cand);

        for (std::size_t ic = 0; ic < n_cand; ++ic)
        {
          const auto& ir = task.cand_irreps[ic];
          const U3PathKey k3{{ir.wA.lam(), ir.wA.mu()},
                             {ir.wB.lam(), ir.wB.mu()},
                             {ir.w0.lam(), ir.w0.mu()}};
          auto [it3, ins3] =
              u3_map.emplace(k3, static_cast<int>(pt.u3_paths.size()));
          if (ins3)
          {
            pt.u3_paths.push_back(k3);
            pt.u3_rhomax.push_back(ir.rhomax);
          }
          pt.cand_u3_idx[ic] = it3->second;

          const U4PathKey k4{{ir.gA.P1(), ir.gA.P2(), ir.gA.P3()},
                             {ir.gB.P1(), ir.gB.P2(), ir.gB.P3()},
                             {ir.g0.P1(), ir.g0.P2(), ir.g0.P3()}};
          auto [it4, ins4] =
              u4_map.emplace(k4, static_cast<int>(pt.u4_paths.size()));
          if (ins4)
          {
            pt.u4_paths.push_back(k4);
            pt.u4_etamax.push_back(ir.etamax);
          }
          pt.cand_u4_idx[ic] = it4->second;
        }

        pt.n_u4 = static_cast<int>(pt.u4_paths.size());
        pt.pair_to_cand.assign(pt.u3_paths.size() * pt.u4_paths.size(), -1);
        for (std::size_t ic = 0; ic < n_cand; ++ic)
        {
          const std::size_t idx =
              static_cast<std::size_t>(pt.cand_u3_idx[ic]) * pt.n_u4 +
              pt.cand_u4_idx[ic];
          assert(pt.pair_to_cand[idx] == -1);
          pt.pair_to_cand[idx] = static_cast<int>(ic);
        }
        return pt;
      }

      U4StageData build_u4_stage_data(const ShellQuadTask& task,
                                      const PathTables& paths,
                                      const ExpandConfig& cfg,
                                      ProfileStats& stats)
      {
        const double t0 = now_sec();
        U4StageData u4;

        u4.L0_max = (cfg.JJ0 + 4) / 2;
        u4.mmt_cases = enumerate_mmt_cases(task, cfg.MMT0);
        u4.allowed_L0s = enumerate_allowed_L0s(cfg, u4.L0_max);
        if (u4.allowed_L0s.empty())
        {
          stats.t_step3_u4 += now_sec() - t0;
          return u4;
        }

        enumerate_st_paths(task.tree, u4.allowed_L0s, cfg, u4.t_triples,
                           u4.st_paths);
        if (u4.st_paths.empty())
        {
          stats.t_step3_u4 += now_sec() - t0;
          return u4;
        }

        // precompute tree isospin CGC weights T_weight[t_idx][m_idx]
        const int n_t = static_cast<int>(u4.t_triples.size());
        u4.T_weight.assign(n_t, std::vector<double>(u4.mmt_cases.size(), 0.0));
        for (int ti = 0; ti < n_t; ++ti)
        {
          const auto& tr = u4.t_triples[ti];
          for (std::size_t mi = 0; mi < u4.mmt_cases.size(); ++mi)
          {
            u4.T_weight[ti][mi] =
                u4.mmt_cases[mi].ann_phase *
                tree_isospin_cgc(task.tree.type, tr.TA, tr.TB, tr.T0,
                                 cfg.MMT0, u4.mmt_cases[mi].mt_tilde);
          }
        }

        // assemble all nonzero U(4) projection columns across deduplicated paths
        std::vector<std::vector<double>> all_u4_rows;
        std::vector<std::vector<double>> block;
        for (int i4 = 0; i4 < static_cast<int>(paths.u4_paths.size()); ++i4)
        {
          const auto& p4 = paths.u4_paths[i4];
          const int etamax = paths.u4_etamax[i4];
          const u4::irrep irr0(p4.R.P1, p4.R.P2, p4.R.P3);

          for (const auto& pv0 : u4::physicalBasis(irr0))
          {
            const int S0 = pv0.SS(), T0 = pv0.TT(), zeta0 = pv0.zeta();
            if (cfg.select_SS && !cfg.select_SS(S0)) continue;
            if (cfg.TT_filter >= 0 && T0 != cfg.TT_filter) continue;
            if (T0 < std::abs(cfg.MMT0)) continue;
            if (!S0_matches_any_L0(u4.allowed_L0s, S0, cfg.JJ0)) continue;

            if (!compute_u4_tree_block(task, p4, etamax, S0, T0, zeta0,
                                       u4.st_paths, block))
              continue;

            for (int eta = 0; eta < etamax; ++eta)
            {
              for (int z0 = 0; z0 < zeta0; ++z0)
              {
                u4.all_u4_cols.push_back({i4, S0, T0, eta, z0, etamax, zeta0});
                all_u4_rows.push_back(std::move(block[eta * zeta0 + z0]));
              }
            }
          }
        }

        if (u4.all_u4_cols.empty())
        {
          stats.t_step3_u4 += now_sec() - t0;
          return u4;
        }

        // partition U(4) columns by compatible L0 into dense C_U4_L0[iL]
        const int n_L0 = static_cast<int>(u4.allowed_L0s.size());
        const int n_st = static_cast<int>(u4.st_paths.size());
        u4.L0_col_ids.resize(n_L0);
        u4.C_U4_L0.resize(n_L0);
        for (int iL = 0; iL < n_L0; ++iL)
        {
          const int L0 = u4.allowed_L0s[iL];
          for (int ic = 0; ic < static_cast<int>(u4.all_u4_cols.size()); ++ic)
          {
            if (u2::mult(2 * L0, u4.all_u4_cols[ic].S0, cfg.JJ0))
              u4.L0_col_ids[iL].push_back(ic);
          }

          const int nc = static_cast<int>(u4.L0_col_ids[iL].size());
          u4.C_U4_L0[iL].resize(n_st, nc);
          for (int c_loc = 0; c_loc < nc; ++c_loc)
          {
            const auto& row = all_u4_rows[u4.L0_col_ids[iL][c_loc]];
            for (int ist = 0; ist < n_st; ++ist)
              u4.C_U4_L0[iL](ist, c_loc) = row[ist];
          }
        }

        stats.t_step3_u4 += now_sec() - t0;
        return u4;
      }

      OrbitalAccumulators allocate_accumulators(const ShellQuadTask& task,
                                                const U4StageData& u4)
      {
        const TreeDesc& td = task.tree;
        const auto& sh = task.shells;
        OrbitalAccumulators acc;

        for (int r = 0; r < 4; ++r)
          for (int l = sh[r] % 2; l <= sh[r]; l += 2) acc.l_vals[r].push_back(l);

        acc.LA_max = sh[td.iA1] + sh[td.iA2];
        acc.LB_max = td.balanced ? (sh[2] + sh[3]) : (acc.LA_max + sh[td.iB]);
        acc.r1_slot = td.balanced ? 2 : td.iB;
        acc.r2_slot = td.balanced ? 3 : td.i0;
        acc.nA1 = static_cast<int>(acc.l_vals[td.iA1].size());
        acc.nA2 = static_cast<int>(acc.l_vals[td.iA2].size());
        acc.nR1 = static_cast<int>(acc.l_vals[acc.r1_slot].size());
        acc.nR2 = static_cast<int>(acc.l_vals[acc.r2_slot].size());
        acc.rest_stride = acc.LB_max + 1;

        const int n_L0 = static_cast<int>(u4.allowed_L0s.size());
        acc.rest_list.assign(n_L0,
                             std::vector<std::vector<RestTuple>>(acc.LA_max + 1));
        acc.rest_lookup.assign(n_L0,
                               std::vector<std::vector<int>>(acc.LA_max + 1));
        acc.N_mat.assign(n_L0, std::vector<Eigen::MatrixXd>(acc.LA_max + 1));

        auto pair_allows_LA = [&](int LA) {
          for (int l1 : acc.l_vals[td.iA1])
            for (int l2 : acc.l_vals[td.iA2])
              if (std::abs(l1 - l2) <= LA && LA <= l1 + l2) return true;
          return false;
        };

        for (int iL = 0; iL < n_L0; ++iL)
        {
          const int L0 = u4.allowed_L0s[iL];
          const int nc = static_cast<int>(u4.L0_col_ids[iL].size());
          if (nc == 0) continue;

          for (int LA = 0; LA <= acc.LA_max; ++LA)
          {
            if (!pair_allows_LA(LA)) continue;

            auto& rl = acc.rest_list[iL][LA];
            auto& lu = acc.rest_lookup[iL][LA];
            lu.assign(acc.nR1 * acc.nR2 * acc.rest_stride, -1);

            for (int ir1 = 0; ir1 < acc.nR1; ++ir1)
            {
              const int lr1 = acc.l_vals[acc.r1_slot][ir1];
              for (int ir2 = 0; ir2 < acc.nR2; ++ir2)
              {
                const int lr2 = acc.l_vals[acc.r2_slot][ir2];
                const int LB_lo = td.balanced
                    ? std::max(std::abs(lr1 - lr2), std::abs(LA - L0))
                    : std::max(std::abs(LA - lr1), std::abs(lr2 - L0));
                const int LB_hi = td.balanced
                    ? std::min(lr1 + lr2, LA + L0)
                    : std::min(LA + lr1, lr2 + L0);
                for (int LB = LB_lo; LB <= LB_hi; ++LB)
                {
                  const int key = (ir1 * acc.nR2 + ir2) * acc.rest_stride + LB;
                  lu[key] = static_cast<int>(rl.size());
                  rl.push_back({ir1, ir2, LB});
                }
              }
            }
            if (!rl.empty())
              acc.N_mat[iL][LA].setZero(acc.nA1 * acc.nA2,
                                        static_cast<int>(rl.size()) * nc);
          }
        }
        return acc;
      }

    } // namespace detail
  } // namespace jscheme
} // namespace JT
