// Step 4 (sequential U(3) -> SO(3) tree contraction via Eigen GEMMs) and
// Step 5 (scattering root strength matrices into SAM's (LL, SS, TT) blocks).

#include "TwoBodyJSchemeExpand_internal.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <tuple>
#include <utility>
#include <vector>

#include <U3SO3xU3SO3.h>

namespace JT
{
  namespace jscheme
  {
    namespace detail
    {
      namespace
      {
        // Deduplicated intermediate U(3) irreps (wA, wB) and flat adjacency tables.
        struct U3TopologyIndex
        {
          std::vector<U3Key> unique_A;
          std::vector<U3Key> unique_B;
          std::vector<std::vector<int>> A_to_Bs;
          int n_B = 0;
          std::vector<int> ab_to_group; // iA * n_B + iB -> index in ab_pids or -1
          std::vector<std::pair<int, int>> ab_keys;
          std::vector<std::vector<int>> ab_pids;

          const std::vector<int>& pids_for(int iA, int iB) const
          {
            return ab_pids[ab_to_group[static_cast<std::size_t>(iA) * n_B + iB]];
          }
        };

        U3TopologyIndex build_u3_topology_index(const PathTables& paths)
        {
          U3TopologyIndex idx;
          std::map<U3Key, int> A_map, B_map;

          for (const auto& p3 : paths.u3_paths)
          {
            if (A_map.emplace(p3.A, static_cast<int>(idx.unique_A.size())).second)
              idx.unique_A.push_back(p3.A);
            if (B_map.emplace(p3.B, static_cast<int>(idx.unique_B.size())).second)
              idx.unique_B.push_back(p3.B);
          }

          idx.n_B = static_cast<int>(idx.unique_B.size());
          idx.A_to_Bs.resize(idx.unique_A.size());
          idx.ab_to_group.assign(idx.unique_A.size() * idx.unique_B.size(), -1);
          for (int ip = 0; ip < static_cast<int>(paths.u3_paths.size()); ++ip)
          {
            const int iA = A_map[paths.u3_paths[ip].A];
            const int iB = B_map[paths.u3_paths[ip].B];
            const std::size_t flat = static_cast<std::size_t>(iA) * idx.n_B + iB;
            int grp = idx.ab_to_group[flat];
            if (grp < 0)
            {
              grp = static_cast<int>(idx.ab_pids.size());
              idx.ab_to_group[flat] = grp;
              idx.A_to_Bs[iA].push_back(iB);
              idx.ab_keys.emplace_back(iA, iB);
              idx.ab_pids.emplace_back();
            }
            idx.ab_pids[grp].push_back(ip);
          }
          return idx;
        }

        // Hoisted L0-independent Wigner-matrix cache for any two-leaf node
        // (u1, l1) x (u2, l2) -> (w_i, kappa, L). Used for Node A on all trees
        // and for Node B on BALANCED trees.
        struct LeafPairU3Cache
        {
          struct Slot
          {
            int irrep_idx, k, k_max;
          };

          std::vector<std::vector<Slot>> slots;
          std::vector<std::vector<int>> irrep_off;
          std::vector<Eigen::MatrixXd> W;
          std::vector<uint8_t> built;

          LeafPairU3Cache(int L_max, std::size_t n_irreps)
              : slots(L_max + 1),
                irrep_off(L_max + 1, std::vector<int>(n_irreps, -1)),
                W(L_max + 1),
                built(L_max + 1, 0)
          {}

          void ensure_built(int L, const std::vector<U3Key>& irreps,
                            U3Key u1, U3Key u2,
                            const std::vector<int>& l1s,
                            const std::vector<int>& l2s,
                            ProfileStats& stats)
          {
            if (built[L]) return;
            const double t0 = now_sec();
            built[L] = 1;

            auto& wigU3 = u3::wigU3SO3db();
            const int n1 = static_cast<int>(l1s.size());
            const int n2 = static_cast<int>(l2s.size());

            for (int ii = 0; ii < static_cast<int>(irreps.size()); ++ii)
            {
              const int km = safe_u3_kappa(irreps[ii].lam, irreps[ii].mu, L);
              if (km == 0) continue;
              irrep_off[L][ii] = static_cast<int>(slots[L].size());
              for (int k = 0; k < km; ++k) slots[L].push_back({ii, k, km});
            }

            const int n_rows = static_cast<int>(slots[L].size());
            if (n_rows > 0)
            {
              W[L] = Eigen::MatrixXd::Zero(n_rows, n1 * n2);
              for (int ii = 0; ii < static_cast<int>(irreps.size()); ++ii)
              {
                const int off = irrep_off[L][ii];
                if (off < 0) continue;
                const auto& w = irreps[ii];
                const int km = slots[L][off].k_max;
                for (int i1 = 0; i1 < n1; ++i1)
                {
                  const int l1 = l1s[i1];
                  for (int i2 = 0; i2 < n2; ++i2)
                  {
                    const int l2 = l2s[i2];
                    if (std::abs(l1 - l2) > L || L > l1 + l2) continue;
                    ++stats.n_u3_lookups;
                    const auto cU3 = wigU3.get_U3SO3(u1.lam, u1.mu, l1,
                                                     u2.lam, u2.mu, l2,
                                                     w.lam, w.mu, L);
                    if (cU3.empty()) continue;
                    const int col = i1 * n2 + i2;
                    for (int k = 0; k < km; ++k)
                      W[L](off + k, col) = cU3(0, 0, k, 0);
                  }
                }
              }
            }
            stats.t_step4a_u3_lookup += now_sec() - t0;
          }
        };

        // Active U(4) columns at one L0 grouped by (u4_path_idx, S0, T0) for
        // fast Step 5 scattering.
        struct U4Group
        {
          int u4_path_idx, S0, T0, etamax, zetamax;
          std::vector<std::tuple<int, int, int>> entries; // (ca, eta, z0)
        };

        // Prune identically zero U(4) columns before any U(3) lookup or GEMM.
        std::vector<int> find_active_u4_cols(const OrbitalAccumulators& acc,
                                             int iL, int nc_all,
                                             bool prune_zeros)
        {
          std::vector<int> act;
          if (!prune_zeros)
          {
            act.resize(nc_all);
            std::iota(act.begin(), act.end(), 0);
            return act;
          }

          std::vector<uint8_t> col_nz(nc_all, 0);
          for (int LA = 0; LA <= acc.LA_max; ++LA)
          {
            const auto& M = acc.N_mat[iL][LA];
            if (M.size() == 0) continue;
            const int n_rest = static_cast<int>(acc.rest_list[iL][LA].size());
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
          act.reserve(nc_all);
          for (int c_loc = 0; c_loc < nc_all; ++c_loc)
            if (col_nz[c_loc]) act.push_back(c_loc);
          return act;
        }

        std::vector<U4Group> group_active_u4_cols(const U4StageData& u4, int iL,
                                                  const std::vector<int>& act)
        {
          std::vector<U4Group> groups;
          std::map<std::tuple<int, int, int>, int> gmap;
          for (int ca = 0; ca < static_cast<int>(act.size()); ++ca)
          {
            const auto& info = u4.all_u4_cols[u4.L0_col_ids[iL][act[ca]]];
            const auto key = std::make_tuple(info.u4_path_idx, info.S0, info.T0);
            auto [it, ins] =
                gmap.emplace(key, static_cast<int>(groups.size()));
            if (ins)
            {
              groups.push_back({info.u4_path_idx, info.S0, info.T0,
                                info.etamax, info.zetamax, {}});
            }
            groups[it->second].entries.emplace_back(ca, info.eta, info.z0);
          }
          return groups;
        }

        // Step 5: scatter root matrix S_mat ((rhomax*kappa0) x C_act) into
        // SAM's MultiShellTensor_phys strength layout:
        //   idx = ((rho * etamax + eta) * kappa0 + k0) * zetamax + z0
        void scatter_root_strengths(
            int L0, int u3_pidx, int kappa0, int rhomax,
            const Eigen::MatrixXd& S_mat,
            const std::vector<U4Group>& u4_groups,
            const PathTables& paths,
            std::vector<std::vector<LLSSTTBlock>>& cand_blocks,
            ProfileStats& stats)
        {
          const double t0 = now_sec();
          for (const auto& grp : u4_groups)
          {
            const int ic = paths.find_cand(u3_pidx, grp.u4_path_idx);
            if (ic < 0) continue;

            std::vector<double> strengths(
                rhomax * grp.etamax * kappa0 * grp.zetamax, 0.0);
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
                      ((rho * grp.etamax + eta) * kappa0 + k0) * grp.zetamax +
                      z0;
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
                  static_cast<uint8_t>(grp.zetamax),
                  static_cast<HO::qn_t>(grp.S0),
                  static_cast<HO::qn_t>(grp.T0),
                  std::move(strengths));
            }
          }
          stats.t_step5_pack += now_sec() - t0;
        }

        // Stage 4.1 (all trees): Node A GEMM (lA1, lA2) -> (iA, LA, kA).
        // N1[LA] has shape (n_ak) x (n_rest * C_act).
        std::vector<Eigen::MatrixXd>
        contract_nodeA_u3(const ShellQuadTask& task,
                          const OrbitalAccumulators& acc,
                          const U3TopologyIndex& topo,
                          const ExpandConfig& cfg,
                          int iL, int nc_all,
                          const std::vector<int>& act_cols,
                          LeafPairU3Cache& cacheA,
                          ProfileStats& stats)
        {
          const TreeDesc& td = task.tree;
          const U3Key uA1 = leaf_u3(task, td.iA1);
          const U3Key uA2 = leaf_u3(task, td.iA2);
          const int C_act = static_cast<int>(act_cols.size());

          std::vector<Eigen::MatrixXd> N1(acc.LA_max + 1);
          for (int LA = 0; LA <= acc.LA_max; ++LA)
          {
            const auto& M_full = acc.N_mat[iL][LA];
            if (M_full.size() == 0) continue;
            const int n_rest = static_cast<int>(acc.rest_list[iL][LA].size());

            const Eigen::MatrixXd* M_ptr = &M_full;
            Eigen::MatrixXd M_act;
            if (C_act != nc_all)
            {
              M_act.resize(acc.nA1 * acc.nA2, n_rest * C_act);
              for (int r = 0; r < n_rest; ++r)
                for (int ca = 0; ca < C_act; ++ca)
                  M_act.col(r * C_act + ca) =
                      M_full.col(r * nc_all + act_cols[ca]);
              M_ptr = &M_act;
            }
            const Eigen::MatrixXd& M_use = *M_ptr;
            if (cfg.prune_zeros && M_use.lpNorm<Eigen::Infinity>() <= kPruneTol)
              continue;

            cacheA.ensure_built(LA, topo.unique_A, uA1, uA2,
                                acc.l_vals[td.iA1], acc.l_vals[td.iA2], stats);
            if (cacheA.W[LA].size() == 0) continue;

            const double t4b_0 = now_sec();
            N1[LA].noalias() = cacheA.W[LA] * M_use;
            stats.t_step4b_u3_gemm += now_sec() - t4b_0;
          }
          return N1;
        }

        // Stages 4.2 + 4.3 + Step 5 for BALANCED trees: ((0,1)_A, (2,3)_B)_0.
        void contract_balanced_u3(
            const ShellQuadTask& task, const PathTables& paths,
            const OrbitalAccumulators& acc, const U3TopologyIndex& topo,
            const ExpandConfig& cfg, int iL, int L0, int C_act,
            const std::vector<U4Group>& u4_groups,
            std::vector<Eigen::MatrixXd>& N1,
            const LeafPairU3Cache& cacheA, LeafPairU3Cache& cacheB,
            std::vector<std::vector<LLSSTTBlock>>& cand_blocks,
            ProfileStats& stats)
        {
          auto& wigU3 = u3::wigU3SO3db();
          const U3Key uR1 = leaf_u3(task, acc.r1_slot);
          const U3Key uR2 = leaf_u3(task, acc.r2_slot);

          // Stage 4.2: contract (l2, l3) -> (iB, kB) into flat-indexed
          // N2_bal[LA * n_LB_all + LB] of shape (n_bk) x (n_ak * C_act).
          const int n_LB_all = acc.LB_max + 1;
          std::vector<Eigen::MatrixXd> N2_bal(
              static_cast<std::size_t>(acc.LA_max + 1) * n_LB_all);
          std::vector<std::pair<int, int>> active_lalb;
          Eigen::MatrixXd slice;

          for (int LA = 0; LA <= acc.LA_max; ++LA)
          {
            if (N1[LA].size() == 0) continue;
            const int n_ak = static_cast<int>(cacheA.slots[LA].size());
            const int LB_lo = std::max(0, LA - L0);
            const int LB_hi = std::min(acc.LB_max, LA + L0);

            for (int LB = LB_lo; LB <= LB_hi; ++LB)
            {
              const double t_g0 = now_sec();
              slice.setZero(acc.nR1 * acc.nR2, n_ak * C_act);
              bool any_s = false;
              for (int ir1 = 0; ir1 < acc.nR1; ++ir1)
              {
                for (int ir2 = 0; ir2 < acc.nR2; ++ir2)
                {
                  const int r_idx = acc.find_rest(iL, LA, ir1, ir2, LB);
                  if (r_idx < 0) continue;
                  const int row_l = ir1 * acc.nR2 + ir2;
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
              stats.t_step4b_u3_gemm += now_sec() - t_g0;
              if (!any_s) continue;

              cacheB.ensure_built(LB, topo.unique_B, uR1, uR2,
                                  acc.l_vals[2], acc.l_vals[3], stats);
              if (cacheB.W[LB].size() == 0) continue;

              const double t4b_0 = now_sec();
              Eigen::MatrixXd prod = cacheB.W[LB] * slice;
              stats.t_step4b_u3_gemm += now_sec() - t4b_0;
              if (!cfg.prune_zeros ||
                  prod.lpNorm<Eigen::Infinity>() > kPruneTol)
              {
                N2_bal[static_cast<std::size_t>(LA) * n_LB_all + LB] =
                    std::move(prod);
                active_lalb.emplace_back(LA, LB);
              }
            }
          }

          // N1 and slice are no longer needed once Stage 4.2 finishes.
          std::vector<Eigen::MatrixXd>().swap(N1);
          slice.resize(0, 0);

          // Stage 4.3: Root contraction (wA, wB) -> w0
          for (std::size_t g = 0; g < topo.ab_keys.size(); ++g)
          {
            const int iA = topo.ab_keys[g].first;
            const int iB = topo.ab_keys[g].second;
            const auto& pids = topo.ab_pids[g];
            const auto& wA = topo.unique_A[iA];
            const auto& wB = topo.unique_B[iB];

            struct ABRow { int LA, LB, kA, kB; };
            struct LALBBlock { int LA, LB, kA_max, kB_max, row_off; };
            std::vector<ABRow> ab_rows;
            std::vector<LALBBlock> lalb_blocks;

            for (const auto& [LA, LB] : active_lalb)
            {
              const int offA = cacheA.irrep_off[LA][iA];
              const int offB = cacheB.irrep_off[LB][iB];
              if (offA < 0 || offB < 0) continue;
              const int kA_max = cacheA.slots[LA][offA].k_max;
              const int kB_max = cacheB.slots[LB][offB].k_max;
              lalb_blocks.push_back(
                  {LA, LB, kA_max, kB_max, static_cast<int>(ab_rows.size())});
              for (int kA = 0; kA < kA_max; ++kA)
                for (int kB = 0; kB < kB_max; ++kB)
                  ab_rows.push_back({LA, LB, kA, kB});
            }
            if (ab_rows.empty()) continue;

            Eigen::MatrixXd M_AB(ab_rows.size(), C_act);
            for (std::size_t rr = 0; rr < ab_rows.size(); ++rr)
            {
              const auto& r = ab_rows[rr];
              const auto& mat =
                  N2_bal[static_cast<std::size_t>(r.LA) * n_LB_all + r.LB];
              const int ak = cacheA.irrep_off[r.LA][iA] + r.kA;
              const int bk = cacheB.irrep_off[r.LB][iB] + r.kB;
              M_AB.row(rr) = mat.block(bk, ak * C_act, 1, C_act);
            }
            if (cfg.prune_zeros && M_AB.lpNorm<Eigen::Infinity>() <= kPruneTol)
              continue;

            for (int pid : pids)
            {
              const auto& w0 = paths.u3_paths[pid].R;
              const int kappa0 = safe_u3_kappa(w0.lam, w0.mu, L0);
              if (kappa0 == 0) continue;
              const int rhomax = paths.u3_rhomax[pid];

              const double t4a_0 = now_sec();
              Eigen::MatrixXd W_0 =
                  Eigen::MatrixXd::Zero(rhomax * kappa0, ab_rows.size());
              bool any_W0 = false;
              for (const auto& blk : lalb_blocks)
              {
                ++stats.n_u3_lookups;
                const auto cU3 = wigU3.get_U3SO3(wA.lam, wA.mu, blk.LA,
                                                 wB.lam, wB.mu, blk.LB,
                                                 w0.lam, w0.mu, L0);
                if (cU3.empty()) continue;
                any_W0 = true;
                for (int kA = 0; kA < blk.kA_max; ++kA)
                {
                  for (int kB = 0; kB < blk.kB_max; ++kB)
                  {
                    const int col = blk.row_off + kA * blk.kB_max + kB;
                    for (int rho = 0; rho < rhomax; ++rho)
                      for (int k0 = 0; k0 < kappa0; ++k0)
                        W_0(rho * kappa0 + k0, col) = cU3(kA, kB, k0, rho);
                  }
                }
              }
              const double t4b_0 = now_sec();
              stats.t_step4a_u3_lookup += t4b_0 - t4a_0;
              if (!any_W0) continue;

              Eigen::MatrixXd S_mat = W_0 * M_AB;
              stats.t_step4b_u3_gemm += now_sec() - t4b_0;
              scatter_root_strengths(L0, pid, kappa0, rhomax, S_mat,
                                     u4_groups, paths, cand_blocks, stats);
            }
          }
        }

        // Stages 4.2 + 4.3 + Step 5 for COMB trees: (((A, iB)_B), i0)_0.
        void contract_comb_u3(
            const ShellQuadTask& task, const PathTables& paths,
            const OrbitalAccumulators& acc, const U3TopologyIndex& topo,
            const ExpandConfig& cfg, int iL, int L0, int C_act,
            const std::vector<U4Group>& u4_groups,
            const std::vector<Eigen::MatrixXd>& N1,
            const LeafPairU3Cache& cacheA,
            std::vector<std::vector<LLSSTTBlock>>& cand_blocks,
            ProfileStats& stats)
        {
          auto& wigU3 = u3::wigU3SO3db();
          const TreeDesc& td = task.tree;
          const U3Key uR1 = leaf_u3(task, acc.r1_slot);
          const U3Key uR2 = leaf_u3(task, acc.r2_slot);
          const int LB_lo_L0 = std::max(0, acc.l_vals[td.i0].front() - L0);
          const int LB_hi_L0 = std::min(acc.LB_max, acc.l_vals[td.i0].back() + L0);

          for (int iA = 0; iA < static_cast<int>(topo.unique_A.size()); ++iA)
          {
            const auto& wA = topo.unique_A[iA];
            const auto& Bs = topo.A_to_Bs[iA];
            if (Bs.empty()) continue;

            struct BRow { int LB, kB, ir2; };
            std::vector<std::vector<BRow>> B_rows(Bs.size());
            // Flat row-major storage per jb: avoids per-row Eigen::RowVectorXd
            // heap allocations and wraps zero-copy into Eigen::Map in Stage 4.3.
            std::vector<std::vector<double>> B_data(Bs.size());

            // Stage 4.2: contract (wA, LA, kA) x (uR1, l_iB) -> (wB, LB, kB)
            for (int LB = LB_lo_L0; LB <= LB_hi_L0; ++LB)
            {
              std::vector<int> valid_ir2;
              for (int ir2 = 0; ir2 < acc.nR2; ++ir2)
                if (std::abs(LB - acc.l_vals[td.i0][ir2]) <= L0)
                  valid_ir2.push_back(ir2);
              if (valid_ir2.empty()) continue;

              struct InputSlot { int LA, kA, ir1; };
              struct LAIR1Block { int LA, kA_max, ir1, off; };
              std::vector<InputSlot> in_slots;
              std::vector<LAIR1Block> in_blocks;

              for (int LA = 0; LA <= acc.LA_max; ++LA)
              {
                if (N1[LA].size() == 0) continue;
                const int offA = cacheA.irrep_off[LA][iA];
                if (offA < 0) continue;
                const int kA_max = cacheA.slots[LA][offA].k_max;
                for (int ir1 = 0; ir1 < acc.nR1; ++ir1)
                {
                  const int lr1 = acc.l_vals[td.iB][ir1];
                  if (std::abs(LA - lr1) > LB || LB > LA + lr1) continue;
                  in_blocks.push_back(
                      {LA, kA_max, ir1, static_cast<int>(in_slots.size())});
                  for (int kA = 0; kA < kA_max; ++kA)
                    in_slots.push_back({LA, kA, ir1});
                }
              }
              if (in_slots.empty()) continue;

              const int n_ir2 = static_cast<int>(valid_ir2.size());
              Eigen::MatrixXd N1_sub =
                  Eigen::MatrixXd::Zero(in_slots.size(), n_ir2 * C_act);
              for (std::size_t s = 0; s < in_slots.size(); ++s)
              {
                const auto& sl = in_slots[s];
                const int ak = cacheA.irrep_off[sl.LA][iA] + sl.kA;
                for (int j2 = 0; j2 < n_ir2; ++j2)
                {
                  const int r_idx =
                      acc.find_rest(iL, sl.LA, sl.ir1, valid_ir2[j2], LB);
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
                const auto& wB = topo.unique_B[iB];
                const int kappaB = safe_u3_kappa(wB.lam, wB.mu, LB);
                if (kappaB == 0) continue;

                const double t4a_0 = now_sec();
                Eigen::MatrixXd W_B =
                    Eigen::MatrixXd::Zero(kappaB, in_slots.size());
                bool any_WB = false;
                for (const auto& blk : in_blocks)
                {
                  const int lr1 = acc.l_vals[td.iB][blk.ir1];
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
                  for (int kB = 0; kB < kappaB; ++kB)
                  {
                    B_rows[jb].push_back({LB, kB, valid_ir2[j2]});
                    auto& dst = B_data[jb];
                    const std::size_t off = dst.size();
                    dst.resize(off + static_cast<std::size_t>(C_act));
                    for (int ca = 0; ca < C_act; ++ca)
                      dst[off + ca] = N2_B(kB, j2 * C_act + ca);
                  }
                }
              }
            }

            // Stage 4.3: Root contraction (wB, LB) x (uR2, l_i0) -> (w0, L0)
            using RowMatXd =
                Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
            for (std::size_t jb = 0; jb < Bs.size(); ++jb)
            {
              if (B_rows[jb].empty()) continue;
              const int iB = Bs[jb];
              const auto& wB = topo.unique_B[iB];
              const auto& pids = topo.pids_for(iA, iB);

              const int n_br = static_cast<int>(B_rows[jb].size());
              Eigen::Map<const RowMatXd> M_AB(B_data[jb].data(), n_br, C_act);
              if (cfg.prune_zeros &&
                  M_AB.lpNorm<Eigen::Infinity>() <= kPruneTol)
              {
                std::vector<double>().swap(B_data[jb]);
                std::vector<BRow>().swap(B_rows[jb]);
                continue;
              }

              // group consecutive rows sharing (LB, ir2) for one U(3) lookup each
              struct LBIR2Block { int LB, ir2, kB_max, off; };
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
                const auto& w0 = paths.u3_paths[pid].R;
                const int kappa0 = safe_u3_kappa(w0.lam, w0.mu, L0);
                if (kappa0 == 0) continue;
                const int rhomax = paths.u3_rhomax[pid];

                const double t4a_0 = now_sec();
                Eigen::MatrixXd W_0 =
                    Eigen::MatrixXd::Zero(rhomax * kappa0, n_br);
                bool any_W0 = false;
                for (const auto& blk : root_blocks)
                {
                  const int lr2 = acc.l_vals[td.i0][blk.ir2];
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
                scatter_root_strengths(L0, pid, kappa0, rhomax, S_mat,
                                       u4_groups, paths, cand_blocks, stats);
              }
              std::vector<double>().swap(B_data[jb]);
              std::vector<BRow>().swap(B_rows[jb]);
            }
          }
        }
      } // namespace

      std::vector<std::vector<LLSSTTBlock>>
      contract_u3_and_pack(const ShellQuadTask& task,
                           const PathTables& paths,
                           const U4StageData& u4,
                           OrbitalAccumulators& accum,
                           const ExpandConfig& cfg,
                           ProfileStats& stats)
      {
        std::vector<std::vector<LLSSTTBlock>> cand_blocks(
            task.candidates.size());

        const U3TopologyIndex topo = build_u3_topology_index(paths);
        LeafPairU3Cache cacheA(accum.LA_max, topo.unique_A.size());
        LeafPairU3Cache cacheB(task.tree.balanced ? accum.LB_max : 0,
                               task.tree.balanced ? topo.unique_B.size() : 0);

        const int n_L0 = static_cast<int>(u4.allowed_L0s.size());
        for (int iL = 0; iL < n_L0; ++iL)
        {
          const int L0 = u4.allowed_L0s[iL];
          const int nc_all = static_cast<int>(u4.L0_col_ids[iL].size());
          if (nc_all == 0) continue;

          const auto act_cols =
              find_active_u4_cols(accum, iL, nc_all, cfg.prune_zeros);
          if (act_cols.empty())
          {
            std::vector<Eigen::MatrixXd>().swap(accum.N_mat[iL]);
            continue;
          }

          const auto u4_groups = group_active_u4_cols(u4, iL, act_cols);
          const int C_act = static_cast<int>(act_cols.size());

          // Stage 4.1: Node A contraction (shared across all trees)
          auto N1 = contract_nodeA_u3(task, accum, topo, cfg, iL, nc_all,
                                      act_cols, cacheA, stats);

          // accum.N_mat[iL] is dead once Stage 4.1 produces N1.
          std::vector<Eigen::MatrixXd>().swap(accum.N_mat[iL]);

          // Stages 4.2 + 4.3 + Step 5: topology-specific Node B and Root 0
          if (task.tree.balanced)
          {
            contract_balanced_u3(task, paths, accum, topo, cfg, iL, L0, C_act,
                                 u4_groups, N1, cacheA, cacheB, cand_blocks,
                                 stats);
          }
          else
          {
            contract_comb_u3(task, paths, accum, topo, cfg, iL, L0, C_act,
                             u4_groups, N1, cacheA, cand_blocks, stats);
          }
        }
        return cand_blocks;
      }

    } // namespace detail
  } // namespace jscheme
} // namespace JT
