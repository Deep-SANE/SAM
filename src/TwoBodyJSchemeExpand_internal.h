// Private internal data structures and stage entry points shared across the
// TwoBodyJSchemeExpand_*.cpp translation units. Not part of the public API.

#pragma once

#include <TwoBodyJSchemeExpand.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <map>
#include <tuple>
#include <utility>
#include <vector>

#include <Eigen/Dense>

// Pull in u3lib's phase-convention macro (ADD_SU3LIB_PHASE_U3SO3, defined in
// U3SO3_to_U3U2U1.h via U3SO3xU3SO3.h) so every stage sees the same convention.
#include <U3SO3xU3SO3.h>

namespace JT
{
  namespace jscheme
  {
    namespace detail
    {
      // strength cutoffs matching MultiShellTensor_phys::setLLSSTTstrengths():
      // entries below kStrengthZeroTol are zeroed; a (LL, SS, TT) block is kept
      // iff its L1 norm exceeds kBlockKeepTol.
      constexpr double kStrengthZeroTol = 1e-10;
      constexpr double kBlockKeepTol = 1e-8;
      // intermediate pruning threshold before U(3) lookups (3 orders of
      // magnitude below kStrengthZeroTol so no surviving block is ever dropped)
      constexpr double kPruneTol = 1e-13;

      // lightweight wall-clock timer (works with or without OpenMP)
      inline double now_sec()
      {
        using clock = std::chrono::steady_clock;
        return std::chrono::duration<double>(clock::now().time_since_epoch())
            .count();
      }

      // guard u3::Kappa(u3::irrep(lam, mu), L), which asserts lam + mu >= L
      inline int safe_u3_kappa(int lam, int mu, int L)
      {
        if (L < 0 || L > lam + mu) return 0;
        return u3::Kappa(u3::irrep(lam, mu), L);
      }

      // compact keys for deduplicating internal U(3) and U(4) coupling paths
      // within a fixed shell quadruple (total oscillator quanta and U(4) box
      // counts are fixed at each node, so SU(3)/(SU(4) labels suffice)
      struct U3Key
      {
        int lam, mu;
        auto operator<=>(const U3Key&) const = default;
      };

      struct U3PathKey
      {
        U3Key A, B, R;
        auto operator<=>(const U3PathKey&) const = default;
      };

      struct U4Key
      {
        int P1, P2, P3;
        auto operator<=>(const U4Key&) const = default;
      };

      struct U4PathKey
      {
        U4Key A, B, R;
        auto operator<=>(const U4PathKey&) const = default;
      };

      // fundamental U(3) irrep on leaf slot: a+ => (n, 0), a~ => (0, n)
      inline U3Key leaf_u3(const ShellQuadTask& task, int slot)
      {
        return task.is_ad[slot] ? U3Key{task.shells[slot], 0}
                                : U3Key{0, task.shells[slot]};
      }

      // fundamental U(4) irrep on leaf slot: a+ => [4]=(1,0,0), a~ => [4bar]=(0,0,1)
      inline U4Key leaf_u4(const ShellQuadTask& task, int slot)
      {
        return task.is_ad[slot] ? U4Key{1, 0, 0} : U4Key{0, 0, 1};
      }

      // -----------------------------------------------------------------------
      // Stage 0 output: deduplicated U(3) and U(4) paths across all candidates
      // -----------------------------------------------------------------------
      struct PathTables
      {
        std::vector<U3PathKey> u3_paths;
        std::vector<int> u3_rhomax;

        std::vector<U4PathKey> u4_paths;
        std::vector<int> u4_etamax;

        std::vector<int> cand_u3_idx;
        std::vector<int> cand_u4_idx;

        // within one shell quadruple, (u3_path_idx, u4_path_idx) is unique;
        // flat dense table indexed by (u3_idx * n_u4 + u4_idx), -1 if absent.
        int n_u4 = 0;
        std::vector<int> pair_to_cand;

        int find_cand(int i3, int i4) const
        {
          return pair_to_cand[static_cast<std::size_t>(i3) * n_u4 + i4];
        }
      };

      // -----------------------------------------------------------------------
      // Stage 1/3 setup: isospin weights and U(4) -> SU(2)_S x SU(2)_T matrices
      // -----------------------------------------------------------------------
      struct MMTCase
      {
        std::array<int, 4> mt_tilde; // tensor isospin projections in {-1, +1}
        std::array<int, 4> mt_op;    // {mmt_a, mmt_b, mmt_c, mmt_d} for ME lookup
        double ann_phase;            // l-independent annihilation phase
      };

      struct TTriple
      {
        int TA, TB, T0;
      };

      // valid spin-isospin coupling path along T_shell (doubled units)
      struct STPath
      {
        int SA, TA, SB, TB, S0, T0;
        int t_idx; // index into U4StageData::t_triples
      };

      // one column of the post-U(4) matrix N_mat[iL][LA]
      struct U4ColInfo
      {
        int u4_path_idx;
        int S0, T0;
        int eta, z0;
        int etamax, zetamax;
      };

      struct U4StageData
      {
        int L0_max = 0;
        std::vector<int> allowed_L0s;
        std::vector<MMTCase> mmt_cases;
        std::vector<TTriple> t_triples;
        std::vector<STPath> st_paths;

        // T_weight[t_idx][m_idx] = ann_phase * tree_isospin_cgc(TA,TB,T0; m~_t)
        std::vector<std::vector<double>> T_weight;

        // all nonzero (u4_path, S0, T0, eta, z0) columns, partitioned by L0
        std::vector<U4ColInfo> all_u4_cols;
        std::vector<std::vector<int>> L0_col_ids;
        std::vector<Eigen::MatrixXd> C_U4_L0; // shape (n_st x n_cols_L0)

        bool empty() const
        {
          return allowed_L0s.empty() || st_paths.empty() || all_u4_cols.empty();
        }
      };

      // -----------------------------------------------------------------------
      // Post-Step-3 orbital accumulators feeding Stage 4's Eigen GEMMs
      // -----------------------------------------------------------------------
      struct RestTuple
      {
        int il_r1, il_r2, LB;
      };

      struct OrbitalAccumulators
      {
        std::array<std::vector<int>, 4> l_vals;
        int LA_max = 0;
        int LB_max = 0;
        // remaining two leaves outside Node A:
        //   BALANCED: r1 = 2, r2 = 3
        //   COMB:     r1 = iB (joins A at Node B), r2 = i0 (joins B at Root)
        int r1_slot = 0;
        int r2_slot = 0;
        int nA1 = 0, nA2 = 0, nR1 = 0, nR2 = 0;
        int rest_stride = 0;

        std::vector<std::vector<std::vector<RestTuple>>> rest_list;
        std::vector<std::vector<std::vector<int>>> rest_lookup;
        // N_mat[iL][LA] has shape (nA1 * nA2) x (n_rest * n_cols_L0)
        std::vector<std::vector<Eigen::MatrixXd>> N_mat;

        int find_rest(int iL, int LA, int ir1, int ir2, int LB) const
        {
          const int key = (ir1 * nR2 + ir2) * rest_stride + LB;
          return rest_lookup[iL][LA][key];
        }
      };

      using LLSSTTBlock = std::tuple<uint8_t, HO::qn_t, uint8_t, HO::qn_t,
                                     HO::qn_t, std::vector<double>>;

      // -----------------------------------------------------------------------
      // Pipeline stage entry points
      // -----------------------------------------------------------------------

      // TwoBodyJSchemeExpand_u4.cpp
      PathTables build_path_tables(const ShellQuadTask& task);

      U4StageData build_u4_stage_data(const ShellQuadTask& task,
                                      const PathTables& paths,
                                      const ExpandConfig& cfg,
                                      ProfileStats& stats);

      OrbitalAccumulators allocate_accumulators(const ShellQuadTask& task,
                                                const U4StageData& u4);

      // TwoBodyJSchemeExpand_jj2ls.cpp
      void accumulate_ls_u4(const ShellQuadTask& task,
                            const JSchemeProvider& provider,
                            const ExpandConfig& cfg,
                            const U4StageData& u4,
                            OrbitalAccumulators& accum,
                            ProfileStats& stats);

      // TwoBodyJSchemeExpand_u3.cpp
      std::vector<std::vector<LLSSTTBlock>>
      contract_u3_and_pack(const ShellQuadTask& task,
                           const PathTables& paths,
                           const U4StageData& u4,
                           OrbitalAccumulators& accum,
                           const ExpandConfig& cfg,
                           ProfileStats& stats);

    } // namespace detail
  } // namespace jscheme
} // namespace JT
