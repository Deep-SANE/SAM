#pragma once

// =============================================================================
// TwoBodyJSchemeExpand.h
//
// Five-stage shell-quadruple J-scheme contraction engine for expanding a
// JT::TwoBodyOperator into U(3) x U(4) MultiShellTensor_phys tensors.
//
// -----------------------------------------------------------------------------
// ALGORITHM OVERVIEW (processed once per sorted shell quadruple (n0,n1,n2,n3))
// -----------------------------------------------------------------------------
//
// All candidate tensors sharing the same sorted shell quadruple share the exact
// same binary coupling tree T_shell, the same single-particle shells, and the
// same two-body matrix elements. Grouping candidates by shell quadruple and
// deduplicating their internal U(3) and U(4) paths (A, B, R) eliminates every
// m-scheme loop and every decomp_phys lookup:
//
//   Step 1 (J-scheme ME + tree recoupling + isospin contraction):
//     For each parity-allowed orbital quadruple (l0, l1, l2, l3) and each
//     spin-orbit quadruple (j0, j1, j2, j3), evaluate the antisymmetrized
//     J-coupled matrix elements V_AS^(Jab, Jcd)(a, b; c, d), contract over the
//     allowed isospin projections m~_t into tree-isospin triples (TA, TB, T0),
//     and recouple ((j_a j_b)_Jab, (j_c j_d)_Jcd)_J0 onto the shell-ordered
//     tree (J_A, J_B)_J0 via recouple_pp_to_tree().
//
//   Step 2 (Sequential jj -> LS transformation along the binary tree):
//     Transform the 4-leaf jj-coupled array W(j0..j3; J_A, J_B; t) into LS
//     coupling in three sequential unitary Fano 9j contractions:
//       Stage 2.1: Node A  (j_A1, j_A2; J_A) -> (L_A, S_A, J_A)
//       Stage 2.2: Node B  (balanced: (j2, j3; J_B) -> (L_B, S_B, J_B);
//                           comb:     (J_A, j_B; J_B) -> (L_B, S_B, J_B))
//       Stage 2.3: Root 0  -> (L_0, S_0, J_0)
//
//   Step 3 (U(4) projection onto deduplicated U(4) paths):
//     Precompute the spin-isospin-to-U(4) projection matrix C_U4(L_0) using
//     u4::wigU4SU2SU2db(), and project each (L_0, L_A, L_B, l_R1, l_R2) slice
//     in a single dense vector-matrix product into N_mat[iL][LA].
//
//   Step 4 (Sequential U(3) -> SO(3) tree contraction via Eigen GEMMs):
//     Contract the orbital indices (l0, l1, l2, l3) along the same 3-node tree
//     using u3::wigU3SO3db():
//       Stage 4.1: Node A  (l_A1, l_A2) -> (w_A, k_A)   [W_A cached across L_0]
//       Stage 4.2: Node B  -> (w_B, k_B)                [W_B cached for BALANCED]
//       Stage 4.3: Root 0  -> (w_0, rho, k_0)
//
//   Step 5 (Scatter & cutoff into MultiShellTensor_phys):
//     Unpack strengths into SAM's canonical 4D layout
//       idx = ((rho * etamax + eta) * kappamax + kappa) * zetamax + zeta,
//     zero entries with |s| < 1e-10, and keep each (LL, SS, TT) block iff its
//     L1 norm exceeds 1e-8 (matching MultiShellTensor_phys::setLLSSTTstrengths).
// =============================================================================

#include <array>
#include <cstddef>
#include <functional>
#include <iosfwd>
#include <string>
#include <vector>

#include <HOmes.h>
#include <HOorbits.h>
#include <TwoBodyJSchemeRecoupling.h>
#include <U3xU4MultiShellTensors.h>
#include <U3xU4SingleShellTensors.h>

namespace JT
{
  namespace jscheme
  {
    // Per-stage timing (thread-seconds summed across OpenMP threads) and work
    // counters, printed when SAM_EXPAND_PROFILE is set.
    struct ProfileStats
    {
      double t_step1_me_recouple = 0.0;
      double t_step2_jj_to_ls = 0.0;
      double t_step3_u4 = 0.0;
      double t_step4a_u3_lookup = 0.0;
      double t_step4b_u3_gemm = 0.0;
      double t_step5_pack = 0.0;

      std::size_t n_shell_quads = 0;
      std::size_t n_candidates = 0;
      std::size_t n_surviving_tensors = 0;
      std::size_t n_surviving_lstt = 0;
      std::size_t n_u3_lookups = 0;
      std::size_t n_me_calls = 0;

      ProfileStats& operator+=(const ProfileStats& other)
      {
        t_step1_me_recouple += other.t_step1_me_recouple;
        t_step2_jj_to_ls += other.t_step2_jj_to_ls;
        t_step3_u4 += other.t_step3_u4;
        t_step4a_u3_lookup += other.t_step4a_u3_lookup;
        t_step4b_u3_gemm += other.t_step4b_u3_gemm;
        t_step5_pack += other.t_step5_pack;

        n_shell_quads += other.n_shell_quads;
        n_candidates += other.n_candidates;
        n_surviving_tensors += other.n_surviving_tensors;
        n_surviving_lstt += other.n_surviving_lstt;
        n_u3_lookups += other.n_u3_lookups;
        n_me_calls += other.n_me_calls;
        return *this;
      }
    };

    // Operator quantum numbers and selection callbacks passed to
    // process_shell_quad(). All angular momenta (JJ0, MMJ0, TT_filter, MMT0,
    // LL, SS) use SAM's doubled integer convention (2J, 2M_J, 2T, 2M_T, 2L, 2S).
    struct ExpandConfig
    {
      int JJ0 = 0;
      int MMJ0 = 0;
      int TT_filter = -1; // -1 => all T0 allowed; >= 0 => keep only T0 == TT_filter
      int MMT0 = 0;
      int parity = 0;     // 0 = even, 1 = odd
      bool prune_zeros = true;
      bool keep_empty = false; // emit empty-strength candidates (for SAM_EXPAND_DISCOVERY)

      // Optional filters corresponding to TwoBodyOperator::LLselection / SSselection.
      // Empty std::function means accept all values.
      std::function<bool(int)> select_LL;
      std::function<bool(int)> select_SS;
    };

    // Abstract J-scheme antisymmetrized two-body matrix element provider.
    //
    // Convention:
    //   - `na, nb, nc, nd` are HO shell numbers e = 2*n_rad + l.
    //   - `lla..lld`, `jja..jjd`, `mmta..mmtd`, `JJab`, `JJcd` are doubled.
    //   - Returns V_AS^(JJab, JJcd)(a, b; c, d) WITHOUT the 1/4 second-
    //     quantization factor and WITHOUT the 1/sqrt(2*J0 + 1) factor from
    //     TwBME_general::computeME (both are applied once in Step 1 via
    //     shell_factor = (count / 4.0) * phase[0] and sqrt(2*Jab + 1)/(2*J0 + 1)).
    class JSchemeProvider
    {
    public:
      virtual ~JSchemeProvider() = default;
      virtual double eval(int na, int lla, int jja, int mmta,
                          int nb, int llb, int jjb, int mmtb,
                          int nc, int llc, int jjc, int mmtc,
                          int nd, int lld, int jjd, int mmtd,
                          int JJab, int JJcd) const = 0;
    };

    // Provider for SAM's 5 on-the-fly scalar operators:
    // "Kinetic", "Rrel", "CoMNumberOp", "L.L", "L.S".
    class OnTheFlyProvider final : public JSchemeProvider
    {
    private:
      std::string name_;
      int hw_;

    public:
      OnTheFlyProvider(std::string name, int hw);

      double eval(int na, int lla, int jja, int mmta,
                  int nb, int llb, int jjb, int mmtb,
                  int nc, int llc, int jjc, int mmtc,
                  int nd, int lld, int jjd, int mmtd,
                  int JJab, int JJcd) const override;
    };

    // Provider reading J-coupled matrix elements directly from HO::TwBME_scalar
    // (nuclear potentials and scalar NO2B interactions) without touching the
    // m-scheme cache. Applies SAM's identical-orbit SQRT2 un-normalization and
    // POSITIVE_INFINITY radial phase (-1)^(n_a^rad + n_b^rad + n_c^rad + n_d^rad).
    class ScalarTBMEProvider final : public JSchemeProvider
    {
    private:
      const HO::TwBME_scalar& tbme_;

    public:
      ScalarTBMEProvider(const HO::TwBME_scalar& tbme, int max_shell);

      double eval(int ea, int lla, int jja, int mmta,
                  int eb, int llb, int jjb, int mmtb,
                  int ec, int llc, int jjc, int mmtc,
                  int ed, int lld, int jjd, int mmtd,
                  int JJab, int JJcd) const override;
    };

    // Provider reading J-coupled reduced matrix elements directly from
    // HO::TwBME_general (general rank-(J0, T0, parity) two-body operators such
    // as Gamow-Teller transitions) without touching the m-scheme cache.
    class GeneralTBMEProvider final : public JSchemeProvider
    {
    private:
      const HO::TwBME_general& tbme_;
      int parity_;

    public:
      GeneralTBMEProvider(const HO::TwBME_general& tbme,
                          int parity, int max_shell);

      double eval(int ea, int lla, int jja, int mmta,
                  int eb, int llb, int jjb, int mmtb,
                  int ec, int llc, int jjc, int mmtc,
                  int ed, int lld, int jjd, int mmtd,
                  int JJab, int JJcd) const override;
    };

    // Unified structural descriptor for all 5 binary coupling trees on sorted
    // leaf slots (0, 1, 2, 3):
    //   - BALANCED: A = (0, 1), B = (2, 3), Root = (A, B).
    //   - COMB:     A = (iA1, iA2),
    //               B = (A, iB) if B_A_is_left else (iB, A),
    //               Root = (B, i0) if root_B_is_left else (i0, B).
    struct TreeDesc
    {
      TreeType type = TreeType::LEFT_COMB;
      bool balanced = false;
      int iA1 = 0;
      int iA2 = 1;
      int iB = 2;
      int i0 = 3;
      bool B_A_is_left = true;
      bool root_B_is_left = true;
    };

    // The 3 internal U(3) x U(4) irreps (Node A, Node B, Root 0) and root
    // outer multiplicities (rhomax, etamax) extracted from a candidate
    // two-body MultiShellTensor_phys.
    //
    // By Pieri's rule, leaves of a 2-body tensor carry symmetric irreps (n,0)
    // or (0,n) in U(3) and fundamental irreps (1,0,0) or (0,0,1) in U(4), so
    // only the root coupling can have outer multiplicity > 1 (rhomax or etamax).
    struct TensorTreeIrreps
    {
      u3::irrep wA;
      u3::irrep wB;
      u3::irrep w0;
      u4::irrep gA;
      u4::irrep gB;
      u4::irrep g0;
      int rhomax = 1;
      int etamax = 1;
    };

    // Work unit representing one sorted shell quadruple and all candidate
    // MultiShellTensor_phys objects that belong to it (and passed selection).
    struct ShellQuadTask
    {
      std::array<int, 4> sorted_ns{}; // signed 1-based shells from sort_shells()
      std::array<int, 4> shells{};    // 0-based HO shell numbers n_r >= 0
      std::array<bool, 4> is_ad{};    // true = creation (a+), false = annihilation (a)
      std::array<int, 4> abcd{};      // {p[0], p[1], p[3], p[2]} where p = inverse[0]
      double shell_factor = 0.0;      // (inverse.size() / 4.0) * phase[0]
      TreeDesc tree{};
      std::vector<U3xU4::MultiShellTensor_phys> candidates;
      std::vector<TensorTreeIrreps> cand_irreps;
    };

    // Map the same-shell grouping returned by TwoBodyOperator::group_same_shell
    // (each element is {shell, num_ads, num_ats}) onto its exact binary tree.
    TreeDesc describe_tree(const std::vector<std::array<int, 3>>& groups);

    // Extract the 3 internal U(3) x U(4) irreps (A, B, Root) and root outer
    // multiplicities (rhomax, etamax) from any 2-body (Gammas, Omegas) path.
    TensorTreeIrreps extract_tree_irreps(const U3xU4::SingleShellTensors& Gammas,
                                         const U3xU4::OmegaElements& Omegas);

    // Execute Steps 1-5 on one ShellQuadTask, appending all surviving tensors
    // (and empty candidates if cfg.keep_empty is true) to `out_tensors` and
    // accumulating timing/work counters into `stats`.
    //
    // Thread-safety: safe to call concurrently from OpenMP threads provided
    // sam::initialize_thread() has been called and each thread writes to its
    // own `out_tensors` and `stats`.
    void process_shell_quad(const ShellQuadTask& task,
                            const JSchemeProvider& provider,
                            const ExpandConfig& cfg,
                            U3xU4::MultiShellTensors_phys& out_tensors,
                            ProfileStats& stats);

    // Move-consuming overload: avoids deep-copying surviving MultiShellTensor_phys
    // candidates out of `task.candidates`.
    void process_shell_quad(ShellQuadTask&& task,
                            const JSchemeProvider& provider,
                            const ExpandConfig& cfg,
                            U3xU4::MultiShellTensors_phys& out_tensors,
                            ProfileStats& stats);

    // Print a concise per-stage profile summary (invoked when SAM_EXPAND_PROFILE
    // is set). If mpi_rank >= 0, prefixes the output with the rank number.
    void print_profile(std::ostream& os, const ProfileStats& stats,
                       double wall_total, double wall_enum, double wall_expand,
                       int mpi_rank = -1);

  } // namespace jscheme
} // namespace JT
