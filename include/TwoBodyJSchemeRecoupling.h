#pragma once

// =============================================================================
// TwoBodyJSchemeRecoupling.h
//
// Exact SU(2)_J and SU(2)_T recoupling building blocks for expanding a
// two-body operator into shell-ordered U(3) x U(4) multi-shell tensors
// WITHOUT ever expanding into the m-scheme single-particle basis.
//
// -----------------------------------------------------------------------------
// MATHEMATICAL SUMMARY (why every m_j sum and every m_j-dependent phase
// vanishes identically)
// -----------------------------------------------------------------------------
//
// 1. Operator normal ordering and shell-sorting permutation
//    A two-body operator in second quantization is
//      O = (1/4) sum_{a,b,c,d} <a b | O | c d>_AS  a+_a a+_b a_d a_c,
//    where indices (0, 1, 2, 3) in the original order are (a+, a+, a, a), and
//    the ket is passed in normal order (c = orig[3], d = orig[2]).
//
//    SAM sorts the four shells into non-decreasing shell order (with a+ before
//    a within the same shell) via TwoBodyOperator::sort_shells(). For a given
//    sorted quadruple, GenerateAllCombinationsHOShells() collects all original
//    shell tuples that sort to it, along with their inverse permutations
//    p = inverse[k] and fermionic permutation signs phase[k]. Because the
//    antisymmetrized two-body matrix element changes sign under a <-> b or
//    c <-> d while phase[k] also flips sign, all inverse.size() terms in the
//    sum are identically equal. The entire permutation sum therefore reduces
//    to a single evaluation on p = inverse[0] with slot indices
//      a = p[0],  b = p[1]   (creation slots in sorted order),
//      c = p[3],  d = p[2]   (annihilation slots, ket normal order),
//    multiplied by the overall factor
//      shell_factor = (inverse.size() / 4.0) * phase[0].
//
// 2. Annihilation tensor conjugation (at_phys::turnToAnnihilation)
//    Inside the U(3) x U(4) tensor coupling, each of the four sorted slots
//    carries tensor magnetic projections (m~_j, m~_t). Creation slots keep
//    (m_j, m_t) = (m~_j, m~_t); annihilation slots c and d are converted to
//    physical annihilation operators by flipping signs
//      m_j = -m~_j,   m_t = -m~_t
//    and multiplying by the phase (SAM/src/U3xU4Annihilators.cpp):
//      Under ADD_SU3LIB_PHASE_U3SO3:
//        phi_s = (2 * n_s + 1 - jj_s - mm~j_s - mm~t_s) / 2
//      Without ADD_SU3LIB_PHASE_U3SO3:
//        phi_s = (n_s + l_s + 1 - jj_s - mm~j_s - mm~t_s) / 2
//    (Here SAM's doubled notation is used: jj = 2j, mm~j = 2 m~_j, mm~t = 2 m~_t.)
//    Summing phi_c + phi_d over the two annihilation slots separates cleanly
//    into integer exponents:
//      (-1)^(phi_c + phi_d) = (-1)^(n_c + n_d + 1 + (mm~t_c + mm~t_d)/2)
//                             * (-1)^(j_c + j_d) * (-1)^(m~_c + m~_d)
//    (with n_c + n_d replaced by (n_c + l_c + n_d + l_d)/2 if
//    ADD_SU3LIB_PHASE_U3SO3 is not defined).
//
// 3. Exact cancellation of all m_j sums (both scalar J_0 = 0 and general J_0)
//    A general rank-(J_0, M_0) two-body matrix element expands into J-coupled
//    matrix elements as (see HO::TwBME_general::computeME in HOmes.cpp):
//      <a b | O^(J_0, M_0) | c d>
//        = (1 / sqrt(2 J_0 + 1)) * sum_{J_ab, J_cd}
//            C^{J_ab, M_ab}_{j_a m_a, j_b m_b}
//          * C^{J_cd, M_cd}_{j_c m_c, j_d m_d}
//          * C^{J_ab, M_ab}_{J_cd, M_cd, J_0, M_0}
//          * V_eff^{J_ab, J_cd}(a, b; c, d),
//    where M_ab = m~_a + m~_b, M_cd = -(m~_c + m~_d) = -M~_cd, and
//    M_0 = M_ab - M_cd = M~_ab + M~_cd.
//    Apply two exact Condon-Shortley CGC identities:
//      (i)  Flip ket projections:
//             C^{J_cd, -M~_cd}_{j_c, -m~_c, j_d, -m~_d}
//               = (-1)^(j_c + j_d - J_cd) * C^{J_cd, M~_cd}_{j_c m~_c, j_d m~_d}
//      (ii) Move J_ab and J_0 in the Wigner-Eckart CGC:
//             C^{J_ab, M~_ab}_{J_cd, -M~_cd, J_0, M_0}
//               = (-1)^(J_cd + M~_cd) * sqrt((2 J_ab + 1) / (2 J_0 + 1))
//                 * C^{J_0, M_0}_{J_ab, M~_ab, J_cd, M~_cd}.
//    Multiply the three phases from (2), (i), and (ii):
//      (-1)^(j_c + j_d + M~_cd) * (-1)^(j_c + j_d - J_cd) * (-1)^(J_cd + M~_cd)
//        = (-1)^(2 (j_c + j_d) + 2 M~_cd) = +1   (exact, since j_c+j_d, M~_cd in Z).
//    Combining the (1 / sqrt(2 J_0 + 1)) normalization in TwBME_general with
//    sqrt((2 J_ab + 1) / (2 J_0 + 1)) gives the universal J-weight
//      sqrt(2 J_ab + 1) / (2 J_0 + 1)
//    (which reduces to sqrt(2 J_ab + 1) for scalar operators J_0 = 0).
//    What remains of the 4-fold sum over (m~_0, m~_1, m~_2, m~_3) is the
//    M_0-independent orthonormal 4-spin tree-recoupling overlap
//      R = < T_shell(j_0, j_1, j_2, j_3; J_A, J_B) J_0
//          | ((j_a j_b)_{J_ab}, (j_c j_d)_{J_cd}) J_0 >.
//
// 4. The 5 binary coupling trees of U3xU4::MultiShellTensor_phys
//    All 8 ordered partitions of 4 operators into shells map onto 5 binary
//    trees on sorted leaves (0, 1, 2, 3), each with internal nodes A, B, and
//    root 0:
//
//      Tree 0  LEFT_COMB   : (((0, 1)_A, 2)_B, 3)_0   (1,1,1,1), (2,1,1), (3[2ad+1at],1)
//      Tree 1  BALANCED    : ((0, 1)_A, (2, 3)_B)_0   (4), (2,2), (1,1,2)
//      Tree 2  MID_PAIR    : ((0, (1, 2)_A)_B, 3)_0   (1,2,1), (3[1ad+2at],1)
//      Tree 3  RIGHT_LEFT  : (0, ((1, 2)_A, 3)_B)_0   (1,3[2ad+1at])
//      Tree 4  RIGHT_RIGHT : (0, (1, (2, 3)_A)_B)_0   (1,3[1ad+2at])
//
//    Every overlap R between any of the 5 trees and any pair-of-pairs ket
//    ((a, b)_Jab, (c, d)_Jcd)_J0 evaluates in closed form with ZERO
//    intermediate sums (at most two Racah 6j symbols or one Fano 9j symbol).
// =============================================================================

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

#include <HObasics.h>
#include <so3Coeffs/SO3_CGC.h>
#include <so3Coeffs/SO3_Fano.h>
#include <so3Coeffs/SO3_Racah.h>

namespace JT
{
  namespace jscheme
  {
    // The 5 binary coupling trees produced on sorted slots (0, 1, 2, 3).
    enum class TreeType : int
    {
      LEFT_COMB = 0,   // (((0, 1)_A, 2)_B, 3)_0
      BALANCED = 1,    // ((0, 1)_A, (2, 3)_B)_0
      MID_PAIR = 2,    // ((0, (1, 2)_A)_B, 3)_0
      RIGHT_LEFT = 3,  // (0, ((1, 2)_A, 3)_B)_0
      RIGHT_RIGHT = 4  // (0, (1, (2, 3)_A)_B)_0
    };

    // Exact phase (-1)^(twice_k / 2), where twice_k = 2 * integer is even.
    // Note: bitmasking works identically for negative integers in two's
    // complement because (-2) & 3 == 2 != 0 and (-4) & 3 == 0.
    inline double phase_half(int twice_k)
    {
      assert((twice_k & 1) == 0);
      return ((twice_k & 3) == 0) ? 1.0 : -1.0;
    }

    // Closed-form SU(2) 4-spin tree-recoupling overlap:
    //   < T_shell(j0, j1, j2, j3; J_A, J_B) J_0
    //   | ((j_a j_b)_{J_ab}, (j_c j_d)_{J_cd}) J_0 >.
    //
    // Conventions:
    //   - All angular momenta are in SAM doubled units (jj = 2j, JJ = 2J).
    //   - `abcd` = {a, b, c, d} is a permutation of {0, 1, 2, 3}.
    //   - Unitary Racah U(j1, j2, J, j3; J12, J23) from utils::racahs():
    //       < ((j1, j2)_{J12}, j3) J | (j1, (j2, j3)_{J23}) J >.
    //   - Unitary Fano F(j1, j2, J12, j3, j4, J34, J13, J24, J) from
    //     utils::fanos():
    //       < ((j1, j2)_{J12}, (j3, j4)_{J34}) J
    //       | ((j1, j3)_{J13}, (j2, j4)_{J24}) J >.
    //   - Pair swap phase: |(j2, j1)_J> = (-1)^(j1 + j2 - J) |(j1, j2)_J>.
    inline double recouple_pp_to_tree(TreeType tree,
                                      const std::array<int, 4>& abcd,
                                      const std::array<int, 4>& jj,
                                      int JJA, int JJB,
                                      int JJab, int JJcd, int JJ0)
    {
      auto& U = utils::racahs();
      auto& F = utils::fanos();

      const int a = abcd[0], b = abcd[1], c = abcd[2], d = abcd[3];

      // Step 1: Canonicalize the target ket |((a, b)_JJab, (c, d)_JJcd) JJ0>
      // into one of the three canonical balanced kets:
      //   v1 == 1 (P01_23): |((0, 1)_X, (2, 3)_Y) JJ0>
      //   v1 == 2 (P02_13): |((0, 2)_X, (1, 3)_Y) JJ0>
      //   v1 == 3 (P03_12): |((0, 3)_X, (1, 2)_Y) JJ0>
      // accumulating the exact swap sign `ket_sign`.
      double ket_sign = 1.0;

      int u1 = a, v1 = b;
      if (u1 > v1)
      {
        std::swap(u1, v1);
        ket_sign *= phase_half(jj[a] + jj[b] - JJab);
      }

      int u2 = c, v2 = d;
      if (u2 > v2)
      {
        std::swap(u2, v2);
        ket_sign *= phase_half(jj[c] + jj[d] - JJcd);
      }

      int X = JJab, Y = JJcd;
      if (u1 > u2)
      {
        // Put the pair containing leaf 0 first.
        std::swap(u1, u2);
        std::swap(v1, v2);
        std::swap(X, Y);
        ket_sign *= phase_half(JJab + JJcd - JJ0);
      }

      assert(u1 == 0);
      const int j0 = jj[0], j1 = jj[1], j2 = jj[2], j3 = jj[3];

      // Step 2: Evaluate < BraTree(JJA, JJB) | CanonKet(X, Y) > directly.
      // Because every comb-vs-balanced overlap graph contains two triangles,
      // every case reduces to at most two 6j symbols (or one 9j for balanced).
      double val = 0.0;
      switch (tree)
      {
        case TreeType::BALANCED:
          // Bra: ((0, 1)_A, (2, 3)_B)_0
          if (v1 == 1)
          {
            // Identical tree topology -> Kronecker delta.
            val = (JJA == X && JJB == Y && u2::mult(j0, j1, JJA) &&
                   u2::mult(j2, j3, JJB) && u2::mult(JJA, JJB, JJ0))
                      ? 1.0
                      : 0.0;
          }
          else if (v1 == 2)
          {
            // ((0,1)_A, (2,3)_B)_0 -> ((0,2)_X, (1,3)_Y)_0: single Fano 9j.
            val = F.get({j0, j1, JJA, j2, j3, JJB, X, Y, JJ0});
          }
          else // v1 == 3
          {
            // Swap (2,3)_B -> (3,2)_B gives (-1)^(j2+j3-B), then single 9j.
            val = phase_half(j2 + j3 - JJB) *
                  F.get({j0, j1, JJA, j3, j2, JJB, X, Y, JJ0});
          }
          break;

        case TreeType::LEFT_COMB:
          // Bra: (((0, 1)_A, 2)_B, 3)_0
          if (v1 == 1)
          {
            // ((A, 2)_B, 3)_0 -> (A, (2, 3)_Y)_0 with A == X.
            if (JJA == X && u2::mult(j0, j1, JJA))
              val = U.get({JJA, j2, JJ0, j3, JJB, Y});
          }
          else if (v1 == 2)
          {
            // (((0,1)_A, 2)_B, 3)
            //   --swap(0,1)-->   (((1,0)_A, 2)_B, 3)        phase (j0+j1-A)
            //   --U(1,0,B,2)-->  ((1, (0,2)_X)_B, 3)
            //   --swap(1,X)-->   (((0,2)_X, 1)_B, 3)        phase (j1+X-B)
            //   --U(X,1,0,3)-->  ((0,2)_X, (1,3)_Y)
            const double u1_val = U.get({j1, j0, JJB, j2, JJA, X});
            if (u1_val != 0.0)
            {
              const double u2_val = U.get({X, j1, JJ0, j3, JJB, Y});
              val = phase_half((j0 + j1 - JJA) + (j1 + X - JJB)) *
                    u1_val * u2_val;
            }
          }
          else // v1 == 3
          {
            // (((0,1)_A, 2)_B, 3)
            //   --U(0,1,B,2)-->  ((0, (1,2)_Y)_B, 3)
            //   --swap(0,Y)-->   (((1,2)_Y, 0)_B, 3)        phase (j0+Y-B)
            //   --U(Y,0,0,3)-->  ((1,2)_Y, (0,3)_X)
            //   --swap(Y,X)-->   ((0,3)_X, (1,2)_Y)         phase (X+Y-J0)
            const double u1_val = U.get({j0, j1, JJB, j2, JJA, Y});
            if (u1_val != 0.0)
            {
              const double u2_val = U.get({Y, j0, JJ0, j3, JJB, X});
              val = phase_half((j0 + Y - JJB) + (X + Y - JJ0)) *
                    u1_val * u2_val;
            }
          }
          break;

        case TreeType::MID_PAIR:
          // Bra: ((0, (1, 2)_A)_B, 3)_0
          if (v1 == 1)
          {
            // ((0, (1,2)_A)_B, 3)
            //   --U(0,1,B,2)-->  (((0,1)_X, 2)_B, 3)
            //   --U(X,2,0,3)-->  ((0,1)_X, (2,3)_Y)
            const double u1_val = U.get({j0, j1, JJB, j2, X, JJA});
            if (u1_val != 0.0)
              val = u1_val * U.get({X, j2, JJ0, j3, JJB, Y});
          }
          else if (v1 == 2)
          {
            // ((0, (1,2)_A)_B, 3)
            //   --swap(1,2)-->   ((0, (2,1)_A)_B, 3)        phase (j1+j2-A)
            //   --U(0,2,B,1)-->  (((0,2)_X, 1)_B, 3)
            //   --U(X,1,0,3)-->  ((0,2)_X, (1,3)_Y)
            const double u1_val = U.get({j0, j2, JJB, j1, X, JJA});
            if (u1_val != 0.0)
            {
              const double u2_val = U.get({X, j1, JJ0, j3, JJB, Y});
              val = phase_half(j1 + j2 - JJA) * u1_val * u2_val;
            }
          }
          else // v1 == 3
          {
            // ((0, (1,2)_A)_B, 3) with A == Y:
            //   --swap(0,A)-->   (((1,2)_A, 0)_B, 3)        phase (j0+A-B)
            //   --U(A,0,0,3)-->  ((1,2)_A, (0,3)_X)
            //   --swap(A,X)-->   ((0,3)_X, (1,2)_A)         phase (X+Y-J0)
            if (JJA == Y && u2::mult(j1, j2, JJA))
            {
              val = phase_half((j0 + JJA - JJB) + (X + Y - JJ0)) *
                    U.get({Y, j0, JJ0, j3, JJB, X});
            }
          }
          break;

        case TreeType::RIGHT_LEFT:
          // Bra: (0, ((1, 2)_A, 3)_B)_0
          if (v1 == 1)
          {
            // (0, ((1,2)_A, 3)_B)
            //   --U(1,2,B,3)-->  (0, (1, (2,3)_Y)_B)
            //   --U(0,1,0,Y)-->  ((0,1)_X, (2,3)_Y)
            const double u1_val = U.get({j1, j2, JJB, j3, JJA, Y});
            if (u1_val != 0.0)
              val = u1_val * U.get({j0, j1, JJ0, Y, X, JJB});
          }
          else if (v1 == 2)
          {
            // (0, ((1,2)_A, 3)_B)
            //   --swap(1,2)-->   (0, ((2,1)_A, 3)_B)        phase (j1+j2-A)
            //   --U(2,1,B,3)-->  (0, (2, (1,3)_Y)_B)
            //   --U(0,2,0,Y)-->  ((0,2)_X, (1,3)_Y)
            const double u1_val = U.get({j2, j1, JJB, j3, JJA, Y});
            if (u1_val != 0.0)
            {
              const double u2_val = U.get({j0, j2, JJ0, Y, X, JJB});
              val = phase_half(j1 + j2 - JJA) * u1_val * u2_val;
            }
          }
          else // v1 == 3
          {
            // (0, ((1,2)_A, 3)_B) with A == Y:
            //   --swap(A,3)-->   (0, (3, (1,2)_A)_B)        phase (A+j3-B)
            //   --U(0,3,0,A)-->  ((0,3)_X, (1,2)_A)
            if (JJA == Y && u2::mult(j1, j2, JJA))
            {
              val = phase_half(JJA + j3 - JJB) *
                    U.get({j0, j3, JJ0, Y, X, JJB});
            }
          }
          break;

        case TreeType::RIGHT_RIGHT:
          // Bra: (0, (1, (2, 3)_A)_B)_0
          if (v1 == 1)
          {
            // (0, (1, A)_B)_0 -> ((0, 1)_X, A)_0 with A == Y.
            if (JJA == Y && u2::mult(j2, j3, JJA))
              val = U.get({j0, j1, JJ0, Y, X, JJB});
          }
          else if (v1 == 2)
          {
            // (0, (1, (2,3)_A)_B)
            //   --swap(2,3)-->   (0, (1, (3,2)_A)_B)        phase (j2+j3-A)
            //   --U(1,3,B,2)-->  (0, ((1,3)_Y, 2)_B)
            //   --swap(Y,2)-->   (0, (2, (1,3)_Y)_B)        phase (Y+j2-B)
            //   --U(0,2,0,Y)-->  ((0,2)_X, (1,3)_Y)
            const double u1_val = U.get({j1, j3, JJB, j2, Y, JJA});
            if (u1_val != 0.0)
            {
              const double u2_val = U.get({j0, j2, JJ0, Y, X, JJB});
              val = phase_half((j2 + j3 - JJA) + (Y + j2 - JJB)) *
                    u1_val * u2_val;
            }
          }
          else // v1 == 3
          {
            // (0, (1, (2,3)_A)_B)
            //   --U(1,2,B,3)-->  (0, ((1,2)_Y, 3)_B)
            //   --swap(Y,3)-->   (0, (3, (1,2)_Y)_B)        phase (Y+j3-B)
            //   --U(0,3,0,Y)-->  ((0,3)_X, (1,2)_Y)
            const double u1_val = U.get({j1, j2, JJB, j3, Y, JJA});
            if (u1_val != 0.0)
            {
              const double u2_val = U.get({j0, j3, JJ0, Y, X, JJB});
              val = phase_half(Y + j3 - JJB) * u1_val * u2_val;
            }
          }
          break;
      }

      return ket_sign * val;
    }

    // Product of the 3 isospin Clebsch-Gordan coefficients along T_shell for
    // four spin-1/2 (2t = 1) leaves carrying tensor projections m[0..3] with
    // m[0] + m[1] + m[2] + m[3] == MMT0 (all values doubled).
    inline double tree_isospin_cgc(TreeType tree,
                                   int TA, int TB, int T0, int MMT0,
                                   const std::array<int, 4>& m)
    {
      auto& cg = utils::cgcs();
      const int m0 = m[0], m1 = m[1], m2 = m[2], m3 = m[3];
      if (m0 + m1 + m2 + m3 != MMT0) return 0.0;

      switch (tree)
      {
        case TreeType::LEFT_COMB:
        {
          const int mA = m0 + m1, mB = mA + m2;
          if (std::abs(mA) > TA || std::abs(mB) > TB) return 0.0;
          return cg.get({1, 1, TA, m0, m1, mA}) *
                 cg.get({TA, 1, TB, mA, m2, mB}) *
                 cg.get({TB, 1, T0, mB, m3, MMT0});
        }
        case TreeType::BALANCED:
        {
          const int mA = m0 + m1, mB = m2 + m3;
          if (std::abs(mA) > TA || std::abs(mB) > TB) return 0.0;
          return cg.get({1, 1, TA, m0, m1, mA}) *
                 cg.get({1, 1, TB, m2, m3, mB}) *
                 cg.get({TA, TB, T0, mA, mB, MMT0});
        }
        case TreeType::MID_PAIR:
        {
          const int mA = m1 + m2, mB = m0 + mA;
          if (std::abs(mA) > TA || std::abs(mB) > TB) return 0.0;
          return cg.get({1, 1, TA, m1, m2, mA}) *
                 cg.get({1, TA, TB, m0, mA, mB}) *
                 cg.get({TB, 1, T0, mB, m3, MMT0});
        }
        case TreeType::RIGHT_LEFT:
        {
          const int mA = m1 + m2, mB = mA + m3;
          if (std::abs(mA) > TA || std::abs(mB) > TB) return 0.0;
          return cg.get({1, 1, TA, m1, m2, mA}) *
                 cg.get({TA, 1, TB, mA, m3, mB}) *
                 cg.get({1, TB, T0, m0, mB, MMT0});
        }
        case TreeType::RIGHT_RIGHT:
        {
          const int mA = m2 + m3, mB = m1 + mA;
          if (std::abs(mA) > TA || std::abs(mB) > TB) return 0.0;
          return cg.get({1, 1, TA, m2, m3, mA}) *
                 cg.get({1, TA, TB, m1, mA, mB}) *
                 cg.get({1, TB, T0, m0, mB, MMT0});
        }
      }
      return 0.0;
    }

    // Exact J-coupled kernel S^J(ja, jb; jc, jd) of the rank-1 scalar dot
    // product appearing in all 5 on-the-fly two-body operators
    // (TwoBodyOperatorJT_ME.cpp):
    //   sum_{mu = -1}^{1} (-1)^mu C^{ja ma}_{jc mc, 1 mu} C^{jb mb}_{jd md, 1 -mu}
    //     = sum_J C^{J M}_{ja ma, jb mb} C^{J M}_{jc mc, jd md} S^J(ja, jb; jc, jd).
    //
    // Derivation: writing (-1)^mu = -sqrt(3) * C^{0 0}_{1 mu, 1 -mu} turns the
    // contraction into the unitary 9j recoupling
    //   < ((jc, 1)_{ja}, (jd, 1)_{jb}) J | ((jc, jd)_J, (1, 1)_0) J >,
    // so S^J(ja, jb; jc, jd) = -sqrt(3) * F(jc, 1, ja; jd, 1, jb; J, 0, J).
    inline double rank1_dot_j_kernel(int jja, int jjb, int jjc, int jjd, int JJ)
    {
      static const double neg_sqrt3 = -std::sqrt(3.0);
      return neg_sqrt3 *
             utils::fanos().get({jjc, 2, jja, jjd, 2, jjb, JJ, 0, JJ});
    }

    // Orbital/radial prefactor F(a, b; c, d) for SAM's 5 on-the-fly scalar
    // two-body operators (mirrors TwoBodyOperator::sphericalME verbatim,
    // without the isospin deltas and rank-1 m-scheme CGC sum).
    inline double on_the_fly_radial_factor(const std::string& name, int hw,
                                           int na, int lla, int jja,
                                           int nb, int llb, int jjb,
                                           int nc, int llc, int jjc,
                                           int nd, int lld, int jjd)
    {
      if (name == "Kinetic")
      {
        // p_1 . p_2 ~ (b+_1 - b-_1) . (b+_2 - b-_2)
        const double ac = HO::bosonCreatorRME(na, lla, jja, nc, llc, jjc) -
                          HO::bosonAnnihilatorRME(na, lla, jja, nc, llc, jjc);
        if (ac == 0.0) return 0.0;
        const double bd = HO::bosonCreatorRME(nb, llb, jjb, nd, lld, jjd) -
                          HO::bosonAnnihilatorRME(nb, llb, jjb, nd, lld, jjd);
        return 0.5 * static_cast<double>(hw) * ac * bd;
      }
      if (name == "Rrel")
      {
        // r_1 . r_2 ~ (b+_1 + b-_1) . (b+_2 + b-_2)
        const double ac = HO::bosonCreatorRME(na, lla, jja, nc, llc, jjc) +
                          HO::bosonAnnihilatorRME(na, lla, jja, nc, llc, jjc);
        if (ac == 0.0) return 0.0;
        const double bd = HO::bosonCreatorRME(nb, llb, jjb, nd, lld, jjd) +
                          HO::bosonAnnihilatorRME(nb, llb, jjb, nd, lld, jjd);
        return HO::oscilatorLength2(hw, -1) * ac * bd;
      }
      if (name == "CoMNumberOp")
      {
        return HO::bosonCreatorRME(na, lla, jja, nc, llc, jjc) *
                   HO::bosonAnnihilatorRME(nb, llb, jjb, nd, lld, jjd) +
               HO::bosonAnnihilatorRME(na, lla, jja, nc, llc, jjc) *
                   HO::bosonCreatorRME(nb, llb, jjb, nd, lld, jjd);
      }
      if (name == "L.L")
      {
        if (na != nc || nb != nd || lla != llc || llb != lld) return 0.0;
        auto& racah = utils::racahs();
        const double phase =
            ((jja + jjb + jjc + jjd) / 2 % 2 == 0) ? 1.0 : -1.0;
        const double factor =
            std::sqrt(llc * (llc + 2.0) * lld * (lld + 2.0)) / 4.0;
        const double U1 = racah.get({llc, 1, 2, jja, jjc, llc});
        const double U2 = racah.get({lld, 1, 2, jjb, jjd, lld});
        return 2.0 * phase * factor * U1 * U2;
      }
      if (name == "L.S")
      {
        if (na != nc || nb != nd || lla != llc || llb != lld) return 0.0;
        auto& racah = utils::racahs();
        const double U1 = racah.get({llc, 1, 2, jja, jjc, llc});
        const double U2 = racah.get({1, lld, 2, jjb, jjd, 1});
        const double U3 = racah.get({lld, 1, 2, jjb, jjd, lld});
        const double U4 = racah.get({1, llc, 2, jja, jjc, 1});
        const double phase12 = ((jja - jjc) / 2 % 2 == 0) ? 1.0 : -1.0;
        const double phase34 = ((jjb - jjd) / 2 % 2 == 0) ? 1.0 : -1.0;
        const double factor =
            phase12 * std::sqrt(llc * (llc + 2.0) / 4.0) * U1 * U2 +
            phase34 * std::sqrt(lld * (lld + 2.0) / 4.0) * U3 * U4;
        return std::sqrt(0.75) * factor;
      }
      throw std::invalid_argument(
          "On-the-fly J-scheme ME not implemented for operator: " + name);
    }

    // Exact antisymmetrized J-coupled matrix element V_AS^J(a, b; c, d) for
    // SAM's on-the-fly scalar operators:
    //   V_AS^J(a,b;c,d) = delta(mta,mtc)*delta(mtb,mtd) * F(a,b;c,d) * S^J(ja,jb;jc,jd)
    //                   - delta(mta,mtd)*delta(mtb,mtc) * (-1)^(jc+jd-J)
    //                     * F(a,b;d,c) * S^J(ja,jb;jd,jc).
    //
    // Note: intentionally omits the 1/4 factor present in sphericalME_AS()
    // because the J-scheme driver applies shell_factor = (count / 4.0) * phase[0]
    // uniformly to all operators (on-the-fly, TwBME_scalar, and TwBME_general).
    inline double on_the_fly_j_me(const std::string& name, int hw,
                                  int na, int lla, int jja, int mmta,
                                  int nb, int llb, int jjb, int mmtb,
                                  int nc, int llc, int jjc, int mmtc,
                                  int nd, int lld, int jjd, int mmtd,
                                  int JJ)
    {
      double val = 0.0;
      if (mmta == mmtc && mmtb == mmtd)
      {
        const double f_dir = on_the_fly_radial_factor(
            name, hw, na, lla, jja, nb, llb, jjb, nc, llc, jjc, nd, lld, jjd);
        if (f_dir != 0.0)
          val += f_dir * rank1_dot_j_kernel(jja, jjb, jjc, jjd, JJ);
      }
      if (mmta == mmtd && mmtb == mmtc)
      {
        const double f_ex = on_the_fly_radial_factor(
            name, hw, na, lla, jja, nb, llb, jjb, nd, lld, jjd, nc, llc, jjc);
        if (f_ex != 0.0)
          val -= phase_half(jjc + jjd - JJ) * f_ex *
                 rank1_dot_j_kernel(jja, jjb, jjd, jjc, JJ);
      }
      return val;
    }

  } // namespace jscheme
} // namespace JT
