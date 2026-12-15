// Steps 1, 2, and 3 for one shell quadruple:
//   Step 1: evaluate J-scheme MEs, contract over m~_t into isospin triples, and
//           recouple ((a,b)_Jab, (c,d)_Jcd)_J0 -> tree-coupled (J_A, J_B)_J0.
//   Step 2: sequential jj -> LS unitary 9j contractions along T_shell.
//   Step 3: project spin-isospin paths onto U(4) columns inside N_mat[iL][LA].

#include "TwoBodyJSchemeExpand_internal.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace JT
{
  namespace jscheme
  {
    namespace detail
    {
      namespace
      {
        // Per-orbital-quadruple (l0, l1, l2, l3) geometry and J-index ranges.
        struct OrbitalQuad
        {
          std::array<int, 4> l_arr, il_arr, ll_arr;
          std::array<std::array<int, 2>, 4> j_list;
          std::array<int, 4> j_cnt;
          double l_ann_phase = 1.0;

          int lA1 = 0, lA2 = 0, lR1 = 0, lR2 = 0;
          int LA_lo = 0, LA_hi = 0, n_LA_loc = 0, row_A = 0;
          int nJ1 = 0, nJ2 = 0, nJR1 = 0, nJR2 = 0;
          int JJA_lo = 0, JJA_hi = 0, n_JJA = 0;
          int JJB_lo = 0, JJB_hi = 0, n_JJB = 0;
          bool valid = false;
        };

        OrbitalQuad make_orbital_quad(const ShellQuadTask& task,
                                      const ExpandConfig& cfg,
                                      const OrbitalAccumulators& acc,
                                      const std::array<int, 4>& il_arr)
        {
          const TreeDesc& td = task.tree;
          OrbitalQuad q;
          q.il_arr = il_arr;
          for (int r = 0; r < 4; ++r)
          {
            q.l_arr[r] = acc.l_vals[r][il_arr[r]];
            q.ll_arr[r] = 2 * q.l_arr[r];
            if (q.l_arr[r] == 0)
            {
              q.j_list[r][0] = 1;
              q.j_cnt[r] = 1;
            }
            else
            {
              q.j_list[r][0] = 2 * q.l_arr[r] - 1;
              q.j_list[r][1] = 2 * q.l_arr[r] + 1;
              q.j_cnt[r] = 2;
            }
          }

#ifdef ADD_SU3LIB_PHASE_U3SO3
          q.l_ann_phase = 1.0;
#else
          // Without ADD_SU3LIB_PHASE_U3SO3, at_phys::turnToAnnihilation()
          // shifts phi_c + phi_d by -((n_c - l_c) + (n_d - l_d)) / 2.
          const int c = task.abcd[2], d = task.abcd[3];
          const int radial_diff =
              ((sh[c] - q.l_arr[c]) + (sh[d] - q.l_arr[d])) / 2;
          q.l_ann_phase = ((radial_diff & 1) == 0) ? 1.0 : -1.0;
#endif

          q.lA1 = q.l_arr[td.iA1];
          q.lA2 = q.l_arr[td.iA2];
          q.lR1 = q.l_arr[acc.r1_slot];
          q.lR2 = q.l_arr[acc.r2_slot];
          q.LA_lo = std::abs(q.lA1 - q.lA2);
          q.LA_hi = q.lA1 + q.lA2;
          q.n_LA_loc = q.LA_hi - q.LA_lo + 1;
          q.row_A = il_arr[td.iA1] * acc.nA2 + il_arr[td.iA2];

          q.nJ1 = q.j_cnt[td.iA1];
          q.nJ2 = q.j_cnt[td.iA2];
          q.nJR1 = q.j_cnt[acc.r1_slot];
          q.nJR2 = q.j_cnt[acc.r2_slot];

          q.JJA_lo = std::max(0, 2 * q.LA_lo - 2);
          q.JJA_hi = 2 * q.LA_hi + 2;
          q.n_JJA = (q.JJA_hi - q.JJA_lo) / 2 + 1;

          if (td.balanced)
          {
            q.JJB_lo = std::max(0, 2 * std::abs(q.lR1 - q.lR2) - 2);
            q.JJB_hi = 2 * (q.lR1 + q.lR2) + 2;
          }
          else
          {
            // Root couples (JB, j_i0) -> JJ0, bounding JJB tightly.
            const int ji0_lo = q.j_list[td.i0][0];
            const int ji0_hi = q.j_list[td.i0][q.j_cnt[td.i0] - 1];
            q.JJB_lo = std::max(1, ji0_lo - cfg.JJ0);
            q.JJB_hi = ji0_hi + cfg.JJ0;
          }
          // BALANCED has integer J_B (2*J_B even); COMB has half-integer (odd).
          const int JJB_par = td.balanced ? 0 : 1;
          if ((q.JJB_lo & 1) != JJB_par) ++q.JJB_lo;
          if ((q.JJB_hi & 1) != JJB_par) --q.JJB_hi;
          if (q.JJB_lo > q.JJB_hi) return q;

          q.n_JJB = (q.JJB_hi - q.JJB_lo) / 2 + 1;
          q.valid = true;
          return q;
        }

        // Compact 4-state index for (SA, JJA) at fixed orbital LA (also used
        // for (SB, JJB) at fixed LB on BALANCED trees):
        //   slot 0: S = 0, J = 2*L
        //   slot 1: S = 2, J = 2*L - 2  (L >= 1)
        //   slot 2: S = 2, J = 2*L      (L >= 1)
        //   slot 3: S = 2, J = 2*L + 2
        inline int sja_slot(int L, int S, int JJ)
        {
          if (S == 0) return (JJ == 2 * L) ? 0 : -1;
          const int d = (JJ - (2 * L - 2)) / 2;
          if (d < 0 || d > 2 || JJ < std::abs(2 * L - 2)) return -1;
          return 1 + d;
        }

        struct VTEntry
        {
          int JJab, JJcd;
          std::array<double, 12> vt;
        };

        // Typed reusable multi-index buffers (reused across the 4-fold l-loop).
        // WBuffer layout: (ijA1, ijA2, ijR1, ijR2, iJA, iJB_slot, ti)
        // For BALANCED trees, |JJB - JJA| <= JJ0 (both even), so iJB_slot =
        // (JJB - (JJA - JJ0)) / 2 in [0, JJ0] (1 slot for scalar JJ0=0!).
        // For COMB trees, iJB_slot = (JJB - q.JJB_lo) / 2 in [0, q.n_JJB).
        struct WBuffer
        {
          int n_JB_slots = 0;
          int st_JB = 0, st_JA = 0, st_jR2 = 0, st_jR1 = 0, st_jA2 = 0, st_jA1 = 0;
          std::vector<double> data;

          void reset(const OrbitalQuad& q, int n_jb, int n_t)
          {
            n_JB_slots = n_jb;
            st_JB = n_t;
            st_JA = n_JB_slots * st_JB;
            st_jR2 = q.n_JJA * st_JA;
            st_jR1 = q.nJR2 * st_jR2;
            st_jA2 = q.nJR1 * st_jR1;
            st_jA1 = q.nJ2 * st_jA2;
            data.assign(static_cast<std::size_t>(q.nJ1) * st_jA1, 0.0);
          }

          double* at(int ijA1, int ijA2, int ijR1, int ijR2, int iJA, int iJB_slot)
          {
            return &data[ijA1 * st_jA1 + ijA2 * st_jA2 + ijR1 * st_jR1 +
                         ijR2 * st_jR2 + iJA * st_JA + iJB_slot * st_JB];
          }

          const double* at_ja(int ijA1, int ijA2, int ijR1, int ijR2,
                              int iJA) const
          {
            return &data[ijA1 * st_jA1 + ijA2 * st_jA2 + ijR1 * st_jR1 +
                         ijR2 * st_jR2 + iJA * st_JA];
          }
        };

        // T1Buffer layout: (iLA, isja [0..3], ijR1, ijR2, iJB_slot, ti)
        // Replaces 2*n_JJA with the at-most-4 valid (SA, JJA) states per LA,
        // and uses compact iJB_slot (128x-450x smaller for BALANCED trees).
        struct T1Buffer
        {
          int n_JB_slots = 0;
          int st_JB = 0, st_jR2 = 0, st_jR1 = 0, st_sja = 0, st_LA = 0;
          std::vector<double> data;

          void reset(const OrbitalQuad& q, int n_jb, int n_t)
          {
            n_JB_slots = n_jb;
            st_JB = n_t;
            st_jR2 = n_JB_slots * st_JB;
            st_jR1 = q.nJR2 * st_jR2;
            st_sja = q.nJR1 * st_jR1;
            st_LA = 4 * st_sja;
            data.assign(static_cast<std::size_t>(q.n_LA_loc) * st_LA, 0.0);
          }

          double* at_jr(int iLA, int isja, int ijR1, int ijR2)
          {
            return &data[iLA * st_LA + isja * st_sja +
                         ijR1 * st_jR1 + ijR2 * st_jR2];
          }

          const double* at_jb(int iLA, int isja, int ijR1, int ijR2,
                              int iJB_slot) const
          {
            return &data[iLA * st_LA + isja * st_sja +
                         ijR1 * st_jR1 + ijR2 * st_jR2 + iJB_slot * st_JB];
          }
        };

        // T2Balanced layout: (iLA, isja [0..3], idLB [0..2*L0_max], isjb [0..3], ti)
        // Restricts to |LB - LA| <= L0_max and the 4 (S, J) states at each node
        // (137x-1305x smaller than dense (iLA, iSA, iJA, iLB, iSB, iJB, ti)).
        struct T2Balanced
        {
          int st_sjb = 0, st_dLB = 0, st_sja = 0, st_LA = 0;
          std::vector<double> data;

          void reset(const OrbitalQuad& q, int L0_max, int n_t)
          {
            const int n_dLB = 2 * L0_max + 1;
            st_sjb = n_t;
            st_dLB = 4 * st_sjb;
            st_sja = n_dLB * st_dLB;
            st_LA = 4 * st_sja;
            data.assign(static_cast<std::size_t>(q.n_LA_loc) * st_LA, 0.0);
          }

          double* at(int iLA, int isja, int idLB, int isjb)
          {
            return &data[iLA * st_LA + isja * st_sja +
                         idLB * st_dLB + isjb * st_sjb];
          }
        };

        // T2Comb layout: (iLA, iSA, iLB, iSB, iJB, ijR2, ti)
        struct T2Comb
        {
          int st_jR2 = 0, st_JB = 0, st_SB = 0, st_LB = 0, st_SA = 0, st_LA = 0;
          std::vector<double> data;

          void reset(const OrbitalQuad& q, int n_LB_loc, int n_t)
          {
            st_jR2 = n_t;
            st_JB = q.nJR2 * st_jR2;
            st_SB = q.n_JJB * st_JB;
            st_LB = 2 * st_SB;
            st_SA = n_LB_loc * st_LB;
            st_LA = 2 * st_SA;
            data.assign(static_cast<std::size_t>(q.n_LA_loc) * st_LA, 0.0);
          }

          double* at(int iLA, int iSA, int iLB, int iSB, int iJB, int ijR2)
          {
            return &data[iLA * st_LA + iSA * st_SA + iLB * st_LB +
                         iSB * st_SB + iJB * st_JB + ijR2 * st_jR2];
          }
        };

        // Step 1: evaluate J-coupled MEs, contract over m~_t into t_idx, and
        // recouple ((a,b)_Jab, (c,d)_Jcd)_J0 -> tree-coupled (J_A, J_B)_J0.
        bool eval_and_recouple_step1(const ShellQuadTask& task,
                                     const JSchemeProvider& provider,
                                     const ExpandConfig& cfg,
                                     const U4StageData& u4,
                                     const OrbitalAccumulators& acc,
                                     const OrbitalQuad& q,
                                     WBuffer& W,
                                     std::vector<VTEntry>& vt_list,
                                     ProfileStats& stats)
        {
          const double t1_0 = now_sec();
          const TreeDesc& td = task.tree;
          const auto& sh = task.shells;
          const auto& abcd = task.abcd;
          const int a = abcd[0], b = abcd[1], c = abcd[2], d = abcd[3];
          const int JJ0 = cfg.JJ0;
          const int n_t = static_cast<int>(u4.t_triples.size());
          bool any_nz = false;

          std::array<int, 4> jj_arr;

          for (int ijA1 = 0; ijA1 < q.nJ1; ++ijA1)
          {
            jj_arr[td.iA1] = q.j_list[td.iA1][ijA1];
            for (int ijA2 = 0; ijA2 < q.nJ2; ++ijA2)
            {
              jj_arr[td.iA2] = q.j_list[td.iA2][ijA2];
              const int jA_lo = std::abs(jj_arr[td.iA1] - jj_arr[td.iA2]);
              const int jA_hi = jj_arr[td.iA1] + jj_arr[td.iA2];

              for (int ijR1 = 0; ijR1 < q.nJR1; ++ijR1)
              {
                jj_arr[acc.r1_slot] = q.j_list[acc.r1_slot][ijR1];
                for (int ijR2 = 0; ijR2 < q.nJR2; ++ijR2)
                {
                  jj_arr[acc.r2_slot] = q.j_list[acc.r2_slot][ijR2];

                  const int Jab_lo = std::abs(jj_arr[a] - jj_arr[b]);
                  const int Jab_hi = jj_arr[a] + jj_arr[b];
                  const int Jcd_lo = std::abs(jj_arr[c] - jj_arr[d]);
                  const int Jcd_hi = jj_arr[c] + jj_arr[d];

                  vt_list.clear();
                  for (int JJab = Jab_lo; JJab <= Jab_hi; JJab += 2)
                  {
                    const int cd_lo = std::max(Jcd_lo, std::abs(JJab - JJ0));
                    const int cd_hi = std::min(Jcd_hi, JJab + JJ0);
                    // universal J-weight: shell_factor * l_ann_phase *
                    //   sqrt(2*Jab + 1) / (2*J0 + 1)
                    const double j_pref =
                        task.shell_factor * q.l_ann_phase *
                        std::sqrt(static_cast<double>(JJab + 1)) /
                        static_cast<double>(JJ0 + 1);

                    for (int JJcd = cd_lo; JJcd <= cd_hi; JJcd += 2)
                    {
                      std::array<double, 12> vt{};
                      bool any_mt = false;
                      for (std::size_t mi = 0; mi < u4.mmt_cases.size(); ++mi)
                      {
                        const auto& mt_op = u4.mmt_cases[mi].mt_op;
                        ++stats.n_me_calls;
                        const double me = provider.eval(
                            sh[a], q.ll_arr[a], jj_arr[a], mt_op[0],
                            sh[b], q.ll_arr[b], jj_arr[b], mt_op[1],
                            sh[c], q.ll_arr[c], jj_arr[c], mt_op[2],
                            sh[d], q.ll_arr[d], jj_arr[d], mt_op[3],
                            JJab, JJcd);
                        if (me == 0.0) continue;
                        const double scaled = j_pref * me;
                        for (int ti = 0; ti < n_t; ++ti)
                        {
                          const double tw = u4.T_weight[ti][mi];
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

                  // recouple pair-of-pairs (JJab, JJcd) -> tree (JJA, JJB)
                  for (int JJA = jA_lo; JJA <= jA_hi; JJA += 2)
                  {
                    const int iJA = (JJA - q.JJA_lo) / 2;
                    const int jB_lo = td.balanced
                        ? std::max(std::abs(jj_arr[2] - jj_arr[3]),
                                   std::abs(JJA - JJ0))
                        : std::max(std::abs(JJA - jj_arr[td.iB]),
                                   std::abs(jj_arr[td.i0] - JJ0));
                    const int jB_hi = td.balanced
                        ? std::min(jj_arr[2] + jj_arr[3], JJA + JJ0)
                        : std::min(JJA + jj_arr[td.iB], jj_arr[td.i0] + JJ0);

                    for (int JJB = jB_lo; JJB <= jB_hi; JJB += 2)
                    {
                      const int iJB_slot = td.balanced
                          ? ((JJB - (JJA - JJ0)) / 2)
                          : ((JJB - q.JJB_lo) / 2);
                      assert(iJB_slot >= 0 && iJB_slot < W.n_JB_slots);
                      double* dst = W.at(ijA1, ijA2, ijR1, ijR2, iJA, iJB_slot);
                      for (const auto& e : vt_list)
                      {
                        const double rec = recouple_pp_to_tree(
                            td.type, abcd, jj_arr, JJA, JJB,
                            e.JJab, e.JJcd, JJ0);
                        if (rec == 0.0) continue;
                        for (int ti = 0; ti < n_t; ++ti)
                          dst[ti] += rec * e.vt[ti];
                        any_nz = true;
                      }
                    }
                  }
                }
              }
            }
          }

          stats.t_step1_me_recouple += now_sec() - t1_0;
          return any_nz;
        }

        // Stage 2.1: Contract Node A (jA1, jA2; JJA) -> (LA, SA, JJA)
        // via unitary 9j F(2*lA1, 2*lA2, 2*LA; 1, 1, SA; jA1, jA2, JJA).
        void contract_nodeA_jj2ls(const TreeDesc& td, const OrbitalQuad& q,
                                  int n_t, const WBuffer& W, T1Buffer& T1)
        {
          auto& F9 = utils::fanos();
          const int n_elem = W.n_JB_slots * n_t;

          for (int LA = q.LA_lo; LA <= q.LA_hi; ++LA)
          {
            const int iLA = LA - q.LA_lo;
            for (int iSA = 0; iSA < 2; ++iSA)
            {
              const int SA = 2 * iSA;
              const int JA_lo = std::max(q.JJA_lo, std::abs(2 * LA - SA));
              const int JA_hi = std::min(q.JJA_hi, 2 * LA + SA);
              for (int JJA = JA_lo; JJA <= JA_hi; JJA += 2)
              {
                const int iJA = (JJA - q.JJA_lo) / 2;
                const int isja = sja_slot(LA, SA, JJA);
                assert(isja >= 0 && isja < 4);
                for (int ijA1 = 0; ijA1 < q.nJ1; ++ijA1)
                {
                  const int jA1 = q.j_list[td.iA1][ijA1];
                  for (int ijA2 = 0; ijA2 < q.nJ2; ++ijA2)
                  {
                    const int jA2 = q.j_list[td.iA2][ijA2];
                    const double fA = F9.get({2 * q.lA1, 2 * q.lA2, 2 * LA,
                                              1, 1, SA, jA1, jA2, JJA});
                    if (fA == 0.0) continue;

                    for (int ijR1 = 0; ijR1 < q.nJR1; ++ijR1)
                    {
                      for (int ijR2 = 0; ijR2 < q.nJR2; ++ijR2)
                      {
                        const double* src = W.at_ja(ijA1, ijA2, ijR1, ijR2, iJA);
                        double* dst = T1.at_jr(iLA, isja, ijR1, ijR2);
                        for (int k = 0; k < n_elem; ++k) dst[k] += fA * src[k];
                      }
                    }
                  }
                }
              }
            }
          }
        }

        // Stages 2.2 + 2.3 + Step 3 for BALANCED trees: ((0,1)_A, (2,3)_B)_0.
        void contract_balanced_jj2ls_u4(const ExpandConfig& cfg,
                                        const U4StageData& u4,
                                        const OrbitalQuad& q,
                                        const T1Buffer& T1,
                                        T2Balanced& T2,
                                        OrbitalAccumulators& acc,
                                        Eigen::RowVectorXd& M_st,
                                        double t2_0,
                                        ProfileStats& stats)
        {
          auto& F9 = utils::fanos();
          const int n_t = static_cast<int>(u4.t_triples.size());
          const int n_st = static_cast<int>(u4.st_paths.size());
          const int LB_lo_b = std::abs(q.lR1 - q.lR2);
          const int LB_hi_b = q.lR1 + q.lR2;

          // Stage 2.2: Node B (j2, j3; JJB) -> (LB, SB, JJB)
          // Only (LA, SA, JJA) satisfying |LA - LB| <= L0_max and
          // |JJA - JJB| <= JJ0 can reach Stage 2.3.
          T2.reset(q, u4.L0_max, n_t);
          for (int LB = LB_lo_b; LB <= LB_hi_b; ++LB)
          {
            const int LA_s_lo = std::max(q.LA_lo, LB - u4.L0_max);
            const int LA_s_hi = std::min(q.LA_hi, LB + u4.L0_max);
            if (LA_s_lo > LA_s_hi) continue;

            for (int iSB = 0; iSB < 2; ++iSB)
            {
              const int SB = 2 * iSB;
              const int JB_lo = std::max(q.JJB_lo, std::abs(2 * LB - SB));
              const int JB_hi = std::min(q.JJB_hi, 2 * LB + SB);
              for (int JJB = JB_lo; JJB <= JB_hi; JJB += 2)
              {
                const int isjb = sja_slot(LB, SB, JJB);
                assert(isjb >= 0 && isjb < 4);
                for (int ijR1 = 0; ijR1 < q.nJR1; ++ijR1)
                {
                  const int j2 = q.j_list[2][ijR1];
                  for (int ijR2 = 0; ijR2 < q.nJR2; ++ijR2)
                  {
                    const int j3 = q.j_list[3][ijR2];
                    const double fB = F9.get({2 * q.lR1, 2 * q.lR2, 2 * LB,
                                              1, 1, SB, j2, j3, JJB});
                    if (fB == 0.0) continue;

                    for (int LA = LA_s_lo; LA <= LA_s_hi; ++LA)
                    {
                      const int iLA = LA - q.LA_lo;
                      const int idLB = LB - (LA - u4.L0_max);
                      for (int iSA = 0; iSA < 2; ++iSA)
                      {
                        const int SA = 2 * iSA;
                        const int ja_lo = std::max(
                            {q.JJA_lo, std::abs(2 * LA - SA),
                             std::abs(JJB - cfg.JJ0)});
                        const int ja_hi = std::min(
                            {q.JJA_hi, 2 * LA + SA, JJB + cfg.JJ0});
                        for (int JJA = ja_lo; JJA <= ja_hi; JJA += 2)
                        {
                          const int isja = sja_slot(LA, SA, JJA);
                          const int iJB_slot = (JJB - (JJA - cfg.JJ0)) / 2;
                          assert(isja >= 0 && isja < 4);
                          assert(iJB_slot >= 0 && iJB_slot < T1.n_JB_slots);
                          const double* src =
                              T1.at_jb(iLA, isja, ijR1, ijR2, iJB_slot);
                          double* dst = T2.at(iLA, isja, idLB, isjb);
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

          // Stage 2.3 + Step 3: Root (JJA, JJB) -> (L0, S0, JJ0) & U(4) project
          const double t3_0 = now_sec();
          stats.t_step2_jj_to_ls += t3_0 - t2_0;

          const int n_L0 = static_cast<int>(u4.allowed_L0s.size());
          for (int iL = 0; iL < n_L0; ++iL)
          {
            const int L0 = u4.allowed_L0s[iL];
            const int nc = static_cast<int>(u4.L0_col_ids[iL].size());
            if (nc == 0) continue;

            for (int LA = q.LA_lo; LA <= q.LA_hi; ++LA)
            {
              if (acc.N_mat[iL][LA].size() == 0) continue;
              const int iLA = LA - q.LA_lo;
              const int LB_lo = std::max(LB_lo_b, std::abs(LA - L0));
              const int LB_hi = std::min(LB_hi_b, LA + L0);

              for (int LB = LB_lo; LB <= LB_hi; ++LB)
              {
                const int r_idx = acc.find_rest(
                    iL, LA, q.il_arr[acc.r1_slot], q.il_arr[acc.r2_slot], LB);
                if (r_idx < 0) continue;
                const int idLB = LB - (LA - u4.L0_max);

                M_st.setZero();
                bool any_M = false;
                for (int ist = 0; ist < n_st; ++ist)
                {
                  const auto& st = u4.st_paths[ist];
                  if (!u2::mult(2 * L0, st.S0, cfg.JJ0)) continue;
                  const int JA_lo = std::max(q.JJA_lo, std::abs(2 * LA - st.SA));
                  const int JA_hi = std::min(q.JJA_hi, 2 * LA + st.SA);
                  const int JB_lo_s = std::max(q.JJB_lo, std::abs(2 * LB - st.SB));
                  const int JB_hi_s = std::min(q.JJB_hi, 2 * LB + st.SB);

                  double val = 0.0;
                  for (int JJA = JA_lo; JJA <= JA_hi; JJA += 2)
                  {
                    const int isja = sja_slot(LA, st.SA, JJA);
                    const int jb_lo = std::max(JB_lo_s, std::abs(JJA - cfg.JJ0));
                    const int jb_hi = std::min(JB_hi_s, JJA + cfg.JJ0);
                    for (int JJB = jb_lo; JJB <= jb_hi; JJB += 2)
                    {
                      const int isjb = sja_slot(LB, st.SB, JJB);
                      const double t2v =
                          T2.at(iLA, isja, idLB, isjb)[st.t_idx];
                      if (t2v == 0.0) continue;
                      val += F9.get({2 * LA, 2 * LB, 2 * L0, st.SA, st.SB,
                                     st.S0, JJA, JJB, cfg.JJ0}) *
                             t2v;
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
                  acc.N_mat[iL][LA].block(q.row_A, r_idx * nc, 1, nc).noalias() +=
                      M_st * u4.C_U4_L0[iL];
                }
              }
            }
          }
          stats.t_step3_u4 += now_sec() - t3_0;
        }

        // Stages 2.2 + 2.3 + Step 3 for COMB trees: (((A, iB)_B), i0)_0.
        void contract_comb_jj2ls_u4(const TreeDesc& td,
                                    const ExpandConfig& cfg,
                                    const U4StageData& u4,
                                    const OrbitalQuad& q,
                                    const T1Buffer& T1,
                                    T2Comb& T2,
                                    OrbitalAccumulators& acc,
                                    Eigen::RowVectorXd& M_st,
                                    double t2_0,
                                    ProfileStats& stats)
        {
          auto& F9 = utils::fanos();
          const int n_t = static_cast<int>(u4.t_triples.size());
          const int n_st = static_cast<int>(u4.st_paths.size());

          // only LB within |LB - l_i0| <= L0_max can reach an allowed L0
          const int LB_lo_c = std::max(0, q.lR2 - u4.L0_max);
          const int LB_hi_c = std::min(acc.LB_max, q.lR2 + u4.L0_max);
          if (LB_lo_c > LB_hi_c)
          {
            stats.t_step2_jj_to_ls += now_sec() - t2_0;
            return;
          }

          // Stage 2.2: Node B (JJA, j_iB; JJB) -> (LB, SB, JJB)
          T2.reset(q, LB_hi_c - LB_lo_c + 1, n_t);
          for (int LA = q.LA_lo; LA <= q.LA_hi; ++LA)
          {
            const int iLA = LA - q.LA_lo;
            const int lb_lo = std::max(LB_lo_c, std::abs(LA - q.lR1));
            const int lb_hi = std::min(LB_hi_c, LA + q.lR1);
            for (int LB = lb_lo; LB <= lb_hi; ++LB)
            {
              const int iLB = LB - LB_lo_c;
              for (int iSA = 0; iSA < 2; ++iSA)
              {
                const int SA = 2 * iSA;
                const int JA_lo = std::max(q.JJA_lo, std::abs(2 * LA - SA));
                const int JA_hi = std::min(q.JJA_hi, 2 * LA + SA);
                for (int iSB = 0; iSB < 2; ++iSB)
                {
                  const int SB = 2 * iSB + 1; // doubled 1/2 or 3/2
                  if (!u2::mult(SA, 1, SB)) continue;
                  const int JB_lo = std::max(q.JJB_lo, std::abs(2 * LB - SB));
                  const int JB_hi = std::min(q.JJB_hi, 2 * LB + SB);

                  for (int JJB = JB_lo; JJB <= JB_hi; JJB += 2)
                  {
                    const int iJB = (JJB - q.JJB_lo) / 2;
                    for (int JJA = JA_lo; JJA <= JA_hi; JJA += 2)
                    {
                      const int isja = sja_slot(LA, SA, JJA);
                      assert(isja >= 0 && isja < 4);
                      for (int ijR1 = 0; ijR1 < q.nJR1; ++ijR1)
                      {
                        const int jB = q.j_list[td.iB][ijR1];
                        if (!u2::mult(JJA, jB, JJB)) continue;
                        const double fB = td.B_A_is_left
                            ? F9.get({2 * LA, 2 * q.lR1, 2 * LB,
                                      SA, 1, SB, JJA, jB, JJB})
                            : F9.get({2 * q.lR1, 2 * LA, 2 * LB,
                                      1, SA, SB, jB, JJA, JJB});
                        if (fB == 0.0) continue;

                        for (int ijR2 = 0; ijR2 < q.nJR2; ++ijR2)
                        {
                          const double* src =
                              T1.at_jb(iLA, isja, ijR1, ijR2, iJB);
                          double* dst = T2.at(iLA, iSA, iLB, iSB, iJB, ijR2);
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

          // Stage 2.3 + Step 3: Root (JJB, j_i0) -> (L0, S0, JJ0) & U(4) project
          const double t3_0 = now_sec();
          stats.t_step2_jj_to_ls += t3_0 - t2_0;

          const int n_L0 = static_cast<int>(u4.allowed_L0s.size());
          for (int iL = 0; iL < n_L0; ++iL)
          {
            const int L0 = u4.allowed_L0s[iL];
            const int nc = static_cast<int>(u4.L0_col_ids[iL].size());
            if (nc == 0) continue;

            for (int LA = q.LA_lo; LA <= q.LA_hi; ++LA)
            {
              if (acc.N_mat[iL][LA].size() == 0) continue;
              const int iLA = LA - q.LA_lo;
              const int lb_lo =
                  std::max({LB_lo_c, std::abs(LA - q.lR1), std::abs(q.lR2 - L0)});
              const int lb_hi =
                  std::min({LB_hi_c, LA + q.lR1, q.lR2 + L0});

              for (int LB = lb_lo; LB <= lb_hi; ++LB)
              {
                const int r_idx = acc.find_rest(
                    iL, LA, q.il_arr[acc.r1_slot], q.il_arr[acc.r2_slot], LB);
                if (r_idx < 0) continue;
                const int iLB = LB - LB_lo_c;

                M_st.setZero();
                bool any_M = false;
                for (int ist = 0; ist < n_st; ++ist)
                {
                  const auto& st = u4.st_paths[ist];
                  if (!u2::mult(2 * L0, st.S0, cfg.JJ0)) continue;
                  const int iSA = st.SA / 2, iSB = (st.SB - 1) / 2;
                  const int JB_lo = std::max(q.JJB_lo, std::abs(2 * LB - st.SB));
                  const int JB_hi = std::min(q.JJB_hi, 2 * LB + st.SB);

                  double val = 0.0;
                  for (int JJB = JB_lo; JJB <= JB_hi; JJB += 2)
                  {
                    const int iJB = (JJB - q.JJB_lo) / 2;
                    for (int ijR2 = 0; ijR2 < q.nJR2; ++ijR2)
                    {
                      const int j0 = q.j_list[td.i0][ijR2];
                      if (!u2::mult(JJB, j0, cfg.JJ0)) continue;
                      const double t2v =
                          T2.at(iLA, iSA, iLB, iSB, iJB, ijR2)[st.t_idx];
                      if (t2v == 0.0) continue;
                      const double f0 = td.root_B_is_left
                          ? F9.get({2 * LB, 2 * q.lR2, 2 * L0,
                                    st.SB, 1, st.S0, JJB, j0, cfg.JJ0})
                          : F9.get({2 * q.lR2, 2 * LB, 2 * L0,
                                    1, st.SB, st.S0, j0, JJB, cfg.JJ0});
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
                  acc.N_mat[iL][LA].block(q.row_A, r_idx * nc, 1, nc).noalias() +=
                      M_st * u4.C_U4_L0[iL];
                }
              }
            }
          }
          stats.t_step3_u4 += now_sec() - t3_0;
        }
      } // namespace

      void accumulate_ls_u4(const ShellQuadTask& task,
                            const JSchemeProvider& provider,
                            const ExpandConfig& cfg,
                            const U4StageData& u4,
                            OrbitalAccumulators& accum,
                            ProfileStats& stats)
      {
        assert((cfg.JJ0 & 1) == 0);
        const int n_t = static_cast<int>(u4.t_triples.size());
        Eigen::RowVectorXd M_st(static_cast<int>(u4.st_paths.size()));

        // Hoist reusable scratch buffers outside the 4-fold l-loop.
        WBuffer W;
        T1Buffer T1;
        T2Balanced T2_bal;
        T2Comb T2_comb;
        std::vector<VTEntry> vt_list;

        const auto& lv = accum.l_vals;
        for (int il0 = 0; il0 < static_cast<int>(lv[0].size()); ++il0)
        {
          for (int il1 = 0; il1 < static_cast<int>(lv[1].size()); ++il1)
          {
            for (int il2 = 0; il2 < static_cast<int>(lv[2].size()); ++il2)
            {
              for (int il3 = 0; il3 < static_cast<int>(lv[3].size()); ++il3)
              {
                const int l_sum = lv[0][il0] + lv[1][il1] +
                                  lv[2][il2] + lv[3][il3] + cfg.parity;
                if ((l_sum & 1) != 0) continue;

                const OrbitalQuad q =
                    make_orbital_quad(task, cfg, accum, {il0, il1, il2, il3});
                if (!q.valid) continue;

                const int n_jb = task.tree.balanced ? (cfg.JJ0 + 1) : q.n_JJB;
                W.reset(q, n_jb, n_t);
                if (!eval_and_recouple_step1(task, provider, cfg, u4, accum, q,
                                             W, vt_list, stats))
                  continue;

                const double t2_0 = now_sec();
                T1.reset(q, n_jb, n_t);
                contract_nodeA_jj2ls(task.tree, q, n_t, W, T1);

                if (task.tree.balanced)
                {
                  contract_balanced_jj2ls_u4(cfg, u4, q, T1, T2_bal, accum,
                                             M_st, t2_0, stats);
                }
                else
                {
                  contract_comb_jj2ls_u4(task.tree, cfg, u4, q, T1, T2_comb,
                                         accum, M_st, t2_0, stats);
                }
              }
            }
          }
        }
      }

    } // namespace detail
  } // namespace jscheme
} // namespace JT
