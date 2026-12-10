// Regression tests for the J-scheme two-body operator tensor expansion
// (TwoBodyJSchemeRecoupling.h, TwoBodyJSchemeExpand.{h,cpp}, and the rewritten
// expand_new / expand_exist / expand_new_MPI / expand_exist_MPI paths):
//
//   1. Exactness of recouple_pp_to_tree() against brute-force 4-fold m_j CGC
//      summation across all 5 binary coupling trees x all 24 permutations x
//      J0 in {0, 1, 2}.
//   2. Exactness of on_the_fly_j_me() against direct m-scheme rank-1 dot
//      product evaluation for all 5 on-the-fly operators (Kinetic, Rrel,
//      CoMNumberOp, L.L, L.S).
//   3. Exact tensor-by-tensor and strength-by-strength agreement of J-scheme
//      expand_new() against legacy m-scheme expand_old() on Kinetic (L=S=0)
//      and L.S (L=S=1) at maxShell = 3.
//   4. Incremental expand_exist(2, 2, ...) at maxShell = 4 matching a fresh
//      expand_new() at maxShell = 4 (Kinetic and L.S).
//   5. Hybrid MPI+OpenMP expand_new_MPI() (maxShell = 2) followed by
//      expand_exist_MPI(..., 2, 2) (maxShell = 4) matching expand_new() at
//      maxShell = 4 (Kinetic and L.S).

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <map>
#include <numeric>
#include <string>
#include <tuple>
#include <vector>

#include <so3Coeffs/SO3_CGC.h>

#include <TwoBodyJSchemeRecoupling.h>
#include <TwoBodyOperatorJT.h>
#include <sam.h>

#include "expansion_checksum.h"
#include "test_helpers.h"

namespace
{
  // Brute-force 4-fold m_j sum for the exact tree-recoupling overlap
  //   < T_shell(j0, j1, j2, j3; J_A, J_B) J_0
  //   | ((j_a j_b)_{J_ab}, (j_c j_d)_{J_cd}) J_0 >.
  double brute_force_recouple(JT::jscheme::TreeType tree,
                              const std::array<int, 4>& abcd,
                              const std::array<int, 4>& jj,
                              int JJA, int JJB,
                              int JJab, int JJcd, int JJ0)
  {
    auto& cg = utils::cgcs();
    const int a = abcd[0], b = abcd[1], c = abcd[2], d = abcd[3];
    // Choose M0 = 0 (overlap is independent of M0 by Wigner-Eckart).
    const int M0 = 0;

    double sum = 0.0;
    for (int m0 = -jj[0]; m0 <= jj[0]; m0 += 2)
    {
      for (int m1 = -jj[1]; m1 <= jj[1]; m1 += 2)
      {
        for (int m2 = -jj[2]; m2 <= jj[2]; m2 += 2)
        {
          const int m3 = M0 - m0 - m1 - m2;
          if (std::abs(m3) > jj[3]) continue;
          const std::array<int, 4> m = {m0, m1, m2, m3};

          const int mab = m[a] + m[b];
          const int mcd = m[c] + m[d];
          if (std::abs(mab) > JJab || std::abs(mcd) > JJcd) continue;

          const double ket = cg.get({jj[a], jj[b], JJab, m[a], m[b], mab}) *
                             cg.get({jj[c], jj[d], JJcd, m[c], m[d], mcd}) *
                             cg.get({JJab, JJcd, JJ0, mab, mcd, M0});
          if (ket == 0.0) continue;

          double bra = 0.0;
          switch (tree)
          {
            case JT::jscheme::TreeType::LEFT_COMB:
            {
              const int mA = m0 + m1, mB = mA + m2;
              if (std::abs(mA) <= JJA && std::abs(mB) <= JJB)
              {
                bra = cg.get({jj[0], jj[1], JJA, m0, m1, mA}) *
                      cg.get({JJA, jj[2], JJB, mA, m2, mB}) *
                      cg.get({JJB, jj[3], JJ0, mB, m3, M0});
              }
              break;
            }
            case JT::jscheme::TreeType::BALANCED:
            {
              const int mA = m0 + m1, mB = m2 + m3;
              if (std::abs(mA) <= JJA && std::abs(mB) <= JJB)
              {
                bra = cg.get({jj[0], jj[1], JJA, m0, m1, mA}) *
                      cg.get({jj[2], jj[3], JJB, m2, m3, mB}) *
                      cg.get({JJA, JJB, JJ0, mA, mB, M0});
              }
              break;
            }
            case JT::jscheme::TreeType::MID_PAIR:
            {
              const int mA = m1 + m2, mB = m0 + mA;
              if (std::abs(mA) <= JJA && std::abs(mB) <= JJB)
              {
                bra = cg.get({jj[1], jj[2], JJA, m1, m2, mA}) *
                      cg.get({jj[0], JJA, JJB, m0, mA, mB}) *
                      cg.get({JJB, jj[3], JJ0, mB, m3, M0});
              }
              break;
            }
            case JT::jscheme::TreeType::RIGHT_LEFT:
            {
              const int mA = m1 + m2, mB = mA + m3;
              if (std::abs(mA) <= JJA && std::abs(mB) <= JJB)
              {
                bra = cg.get({jj[1], jj[2], JJA, m1, m2, mA}) *
                      cg.get({JJA, jj[3], JJB, mA, m3, mB}) *
                      cg.get({jj[0], JJB, JJ0, m0, mB, M0});
              }
              break;
            }
            case JT::jscheme::TreeType::RIGHT_RIGHT:
            {
              const int mA = m2 + m3, mB = m1 + mA;
              if (std::abs(mA) <= JJA && std::abs(mB) <= JJB)
              {
                bra = cg.get({jj[2], jj[3], JJA, m2, m3, mA}) *
                      cg.get({jj[1], JJA, JJB, m1, mA, mB}) *
                      cg.get({jj[0], JJB, JJ0, m0, mB, M0});
              }
              break;
            }
          }
          sum += bra * ket;
        }
      }
    }
    return sum;
  }

  // Direct m-scheme antisymmetrized matrix element for SAM's 5 on-the-fly
  // operators (without the 1/4 factor), mirroring TwoBodyOperator::sphericalME_AS.
  double direct_on_the_fly_mscheme(const std::string& name, int hw,
                                   int na, int lla, int jja, int mmja, int mmta,
                                   int nb, int llb, int jjb, int mmjb, int mmtb,
                                   int nc, int llc, int jjc, int mmjc, int mmtc,
                                   int nd, int lld, int jjd, int mmjd, int mmtd)
  {
    auto& cg = utils::cgcs();
    auto eval_unsym = [&](int n1, int ll1, int jj1, int mj1, int mt1,
                          int n2, int ll2, int jj2, int mj2, int mt2,
                          int n3, int ll3, int jj3, int mj3, int mt3,
                          int n4, int ll4, int jj4, int mj4, int mt4) -> double {
      if (mt1 != mt3 || mt2 != mt4) return 0.0;
      const double f = JT::jscheme::on_the_fly_radial_factor(
          name, hw, n1, ll1, jj1, n2, ll2, jj2, n3, ll3, jj3, n4, ll4, jj4);
      if (f == 0.0) return 0.0;
      double dot = 0.0;
      for (int mu : {-2, 0, 2})
      {
        const double ph = (mu == 0) ? 1.0 : -1.0;
        dot += ph * cg.get({jj3, 2, jj1, mj3, mu, mj1}) *
               cg.get({jj4, 2, jj2, mj4, -mu, mj2});
      }
      return f * dot;
    };

    return eval_unsym(na, lla, jja, mmja, mmta, nb, llb, jjb, mmjb, mmtb,
                      nc, llc, jjc, mmjc, mmtc, nd, lld, jjd, mmjd, mmtd) -
           eval_unsym(na, lla, jja, mmja, mmta, nb, llb, jjb, mmjb, mmtb,
                      nd, lld, jjd, mmjd, mmtd, nc, llc, jjc, mmjc, mmtc);
  }

  // Canonical string key identifying one (Gammas, Omegas, LL, SS, TT) block,
  // allowing exact comparison between MultiShellTensor_phys and legacy
  // TwoBodyMultiShellTensor regardless of tensor order.
  std::string block_key(const U3xU4::SingleShellTensors& Gammas,
                        const U3xU4::irreps& omega_irreps,
                        int LL, int SS, int TT)
  {
    std::ostringstream os;
    for (const auto& G : Gammas)
    {
      os << "G(" << G.shell() << "," << G.num_ads() << "," << G.num_ats()
         << "," << G.lam() << "," << G.mu() << "," << G.P1() << "," << G.P2()
         << "," << G.P3();
      for (const auto& oa : G.Omega_ads())
        os << "a" << oa.lam() << "." << oa.mu() << "." << oa.P1() << "."
           << oa.P2() << "." << oa.P3();
      for (const auto& ob : G.Omega_ats())
        os << "b" << ob.lam() << "." << ob.mu() << "." << ob.P1() << "."
           << ob.P2() << "." << ob.P3();
      os << ")";
    }
    for (const auto& O : omega_irreps)
    {
      os << "O(" << O.lam() << "," << O.mu() << "," << O.P1() << "," << O.P2()
         << "," << O.P3() << ")";
    }
    os << "|L" << LL << "S" << SS << "T" << TT;
    return os.str();
  }

  struct OpBundle
  {
    HO::Table_nljmjmt HO_labels;
    U3xU4::Table_gelfand gelfand_labels;
    JT::TwoBodyOperator op;

    OpBundle(const std::string& name, int hw, int Nmax, int maxShell)
        : HO_labels(maxShell),
          gelfand_labels(maxShell),
          op(name, hw, Nmax, 0, maxShell, HO_labels, gelfand_labels)
    {}
  };
} // namespace

int main(int argc, char* argv[])
{
  sam::initialize(&argc, &argv);
  test::Suite suite;

  // ---------------------------------------------------------------------------
  // 1. SU(2) 4-spin tree recoupling vs brute-force 4-fold m_j sum
  // ---------------------------------------------------------------------------
  suite.run("recouple_pp_to_tree: 5 trees x 24 perms x J0 in {0,1,2}", [&] {
    const std::array<int, 4> jj = {1, 3, 5, 3}; // j = 1/2, 3/2, 5/2, 3/2
    std::array<int, 4> perm = {0, 1, 2, 3};
    int n_checks = 0;
    double max_err = 0.0;

    do
    {
      const int a = perm[0], b = perm[1], c = perm[2], d = perm[3];
      for (int JJ0 : {0, 2, 4})
      {
        for (int t = 0; t < 5; ++t)
        {
          const auto tree = static_cast<JT::jscheme::TreeType>(t);
          const bool balanced = (tree == JT::jscheme::TreeType::BALANCED);

          // Determine valid (JJA, JJB) bounds for this tree
          int jA1 = 0, jA2 = 1, jB_leaf = 2, j0_leaf = 3;
          if (tree == JT::jscheme::TreeType::MID_PAIR)
            { jA1 = 1; jA2 = 2; jB_leaf = 0; j0_leaf = 3; }
          else if (tree == JT::jscheme::TreeType::RIGHT_LEFT)
            { jA1 = 1; jA2 = 2; jB_leaf = 3; j0_leaf = 0; }
          else if (tree == JT::jscheme::TreeType::RIGHT_RIGHT)
            { jA1 = 2; jA2 = 3; jB_leaf = 1; j0_leaf = 0; }

          for (int JJA = std::abs(jj[jA1] - jj[jA2]);
               JJA <= jj[jA1] + jj[jA2]; JJA += 2)
          {
            const int JJB_lo = balanced
                ? std::max(std::abs(jj[2] - jj[3]), std::abs(JJA - JJ0))
                : std::max(std::abs(JJA - jj[jB_leaf]),
                           std::abs(jj[j0_leaf] - JJ0));
            const int JJB_hi = balanced
                ? std::min(jj[2] + jj[3], JJA + JJ0)
                : std::min(JJA + jj[jB_leaf], jj[j0_leaf] + JJ0);

            for (int JJB = JJB_lo; JJB <= JJB_hi; JJB += 2)
            {
              for (int JJab = std::abs(jj[a] - jj[b]);
                   JJab <= jj[a] + jj[b]; JJab += 2)
              {
                const int Jcd_lo =
                    std::max(std::abs(jj[c] - jj[d]), std::abs(JJab - JJ0));
                const int Jcd_hi = std::min(jj[c] + jj[d], JJab + JJ0);
                for (int JJcd = Jcd_lo; JJcd <= Jcd_hi; JJcd += 2)
                {
                  const double analytic = JT::jscheme::recouple_pp_to_tree(
                      tree, perm, jj, JJA, JJB, JJab, JJcd, JJ0);
                  const double numeric = brute_force_recouple(
                      tree, perm, jj, JJA, JJB, JJab, JJcd, JJ0);
                  const double err = std::fabs(analytic - numeric);
                  max_err = std::max(max_err, err);
                  ++n_checks;
                  test::near(analytic, numeric, "tree recoupling mismatch",
                             1e-13, 1e-13);
                }
              }
            }
          }
        }
      }
    } while (std::next_permutation(perm.begin(), perm.end()));

    test::require(n_checks > 9000,
                  "expected >9000 recoupling checks, ran " +
                      std::to_string(n_checks));
    std::cout << "  verified " << n_checks << " overlaps (max_err=" << max_err
              << ")\n";
  });

  // ---------------------------------------------------------------------------
  // 2. On-the-fly J-scheme kernels vs direct m-scheme rank-1 dot product
  // ---------------------------------------------------------------------------
  suite.run("on_the_fly_j_me: all 5 scalar operators vs m-scheme", [&] {
    auto& cg = utils::cgcs();
    struct Orbit
    {
      int n, ll, jj, mmt;
    };
    std::vector<Orbit> orbits;
    for (int n = 0; n <= 2; ++n)
      for (int l = n % 2; l <= n; l += 2)
        for (int jj = std::abs(2 * l - 1); jj <= 2 * l + 1; jj += 2)
          for (int mmt : {-1, 1}) orbits.push_back({n, 2 * l, jj, mmt});

    const std::vector<std::string> ops = {
        "Kinetic", "Rrel", "CoMNumberOp", "L.L", "L.S"};

    int n_checks = 0;
    double max_err = 0.0;
    for (const auto& name : ops)
    {
      for (std::size_t ia = 0; ia < orbits.size(); ++ia)
      {
        const auto& A = orbits[ia];
        for (std::size_t ib = ia; ib < orbits.size(); ++ib)
        {
          const auto& B = orbits[ib];
          for (std::size_t ic = 0; ic < orbits.size(); ++ic)
          {
            const auto& C = orbits[ic];
            for (std::size_t id = ic; id < orbits.size(); ++id)
            {
              const auto& D = orbits[id];
              if (A.mmt + B.mmt != C.mmt + D.mmt) continue;
              if (((A.n + B.n - C.n - D.n) & 1) != 0) continue;

              // Pick representative valid m_j values with M_ab = M_cd.
              const int mja = A.jj;
              const int mjb = -B.jj;
              const int M = mja + mjb;
              const int mjc = C.jj;
              const int mjd = M - mjc;
              if (std::abs(mjd) > D.jj) continue;

              // Reconstruct m-scheme ME from on_the_fly_j_me(JJ)
              double from_j = 0.0;
              const int J_lo =
                  std::max(std::abs(A.jj - B.jj), std::abs(C.jj - D.jj));
              const int J_hi = std::min(A.jj + B.jj, C.jj + D.jj);
              for (int JJ = J_lo; JJ <= J_hi; JJ += 2)
              {
                if (std::abs(M) > JJ) continue;
                const double vj = JT::jscheme::on_the_fly_j_me(
                    name, 20, A.n, A.ll, A.jj, A.mmt, B.n, B.ll, B.jj, B.mmt,
                    C.n, C.ll, C.jj, C.mmt, D.n, D.ll, D.jj, D.mmt, JJ);
                from_j += cg.get({A.jj, B.jj, JJ, mja, mjb, M}) *
                          cg.get({C.jj, D.jj, JJ, mjc, mjd, M}) * vj;
              }

              const double direct = direct_on_the_fly_mscheme(
                  name, 20, A.n, A.ll, A.jj, mja, A.mmt, B.n, B.ll, B.jj, mjb,
                  B.mmt, C.n, C.ll, C.jj, mjc, C.mmt, D.n, D.ll, D.jj, mjd,
                  D.mmt);
              max_err = std::max(max_err, std::fabs(from_j - direct));
              ++n_checks;
              test::near(from_j, direct, name + " J-kernel mismatch",
                         1e-12, 1e-12);
            }
          }
        }
      }
    }
    test::require(n_checks > 2000,
                  "expected >2000 J-kernel checks, ran " +
                      std::to_string(n_checks));
    std::cout << "  verified " << n_checks << " MEs across 5 operators"
              << " (max_err=" << max_err << ")\n";
  });

  // ---------------------------------------------------------------------------
  // 3. Full J-scheme expand_new() vs legacy m-scheme expand_old() at maxShell=3
  // ---------------------------------------------------------------------------
  for (const std::string& name : {"Kinetic", "L.S"})
  {
    suite.run(name + ": J-scheme expand_new() matches legacy m-scheme "
                     "expand_old() at maxShell 3",
              [&] {
      OpBundle b(name, 20, 3, 3);
      const auto new_tensors = b.op.expand_new();
      const auto old_tensors = b.op.expand_old();

      // Index legacy m-scheme tensors by (Gammas, Omegas, LL, SS, TT).
      std::map<std::string, std::vector<double>> old_map;
      for (const auto& t : old_tensors)
      {
        const std::string key =
            block_key(t.Gammas(), t.Omegas(), t.LL(), t.SS(), t.TT());
        old_map[key] = t.coeffs();
      }

      // Every surviving block in expand_new() must appear in expand_old() with
      // identical strength vector to machine precision.
      std::size_t n_blocks_checked = 0;
      double max_err = 0.0;
      for (const auto& t : new_tensors)
      {
        U3xU4::irreps omega_irreps;
        omega_irreps.reserve(t.Omegas().size());
        for (const auto& O : t.Omegas()) omega_irreps.push_back(O.u3u4());

        for (const auto& [k, LL, z, SS, TT, strengths] : t.LLSSTTstrengths())
        {
          const std::string key =
              block_key(t.Gammas(), omega_irreps, LL, SS, TT);
          auto it = old_map.find(key);
          test::require(it != old_map.end(),
                        "block from expand_new() missing in expand_old(): " +
                            key);
          test::require(it->second.size() == strengths.size(),
                        "strength vector size mismatch for " + key);
          for (std::size_t i = 0; i < strengths.size(); ++i)
          {
            max_err = std::max(max_err, std::fabs(strengths[i] - it->second[i]));
            test::near(strengths[i], it->second[i],
                       "strength mismatch in " + key, 1e-11, 1e-12);
          }
          ++n_blocks_checked;
        }
      }
      test::require(n_blocks_checked > 0, "expected nonzero blocks");
      std::cout << "  matched " << new_tensors.size() << " tensors ("
                << n_blocks_checked << " blocks, max_err=" << max_err << ")\n";
    });
  }

  // ---------------------------------------------------------------------------
  // 4. Incremental expand_exist(2, 2, ...) vs fresh expand_new() at maxShell=4
  // ---------------------------------------------------------------------------
  for (const std::string& name : {"Kinetic", "L.S"})
  {
    suite.run(name + ": expand_exist(2->4) matches fresh expand_new(4)", [&] {
      OpBundle b4(name, 20, 4, 4);
      const auto ref4 = b4.op.expand_new();

      OpBundle b2(name, 20, 2, 2);
      auto grown = b2.op.expand_new();
      b4.op.expand_exist(2, 2, grown);

      test::require(grown.size() == ref4.size(),
                    "tensor count mismatch: got " +
                        std::to_string(grown.size()) + ", expected " +
                        std::to_string(ref4.size()));
      test::near(test::checksum(grown), test::checksum(ref4),
                 "checksum mismatch", 1e-11, 1e-13);
    });
  }

  // ---------------------------------------------------------------------------
  // 5. MPI paths: expand_new_MPI(2) + expand_exist_MPI(2->4) vs expand_new(4)
  // ---------------------------------------------------------------------------
  for (const std::string& name : {"Kinetic", "L.S"})
  {
    suite.run(name + ": expand_new_MPI(2) + expand_exist_MPI(2->4) matches "
                     "expand_new(4)",
              [&] {
      OpBundle b4(name, 20, 4, 4);
      const auto ref4 = b4.op.expand_new();

      const std::string dir = b4.op.dirname() + "/Expansion";
      int mpi_rank = 0;
#ifdef USE_MPI
      MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
#endif
      if (mpi_rank == 0) std::filesystem::create_directories(dir);
#ifdef USE_MPI
      MPI_Barrier(MPI_COMM_WORLD);
#endif
      const std::string mpi_file = dir + "/" + name + "_mpi_test";

      OpBundle b2(name, 20, 2, 2);
      const auto mpi2 = b2.op.expand_new_MPI(mpi_file);
      const auto ref2 = b2.op.expand_new();
      test::require(mpi2.size() == ref2.size(),
                    "maxShell 2 MPI count mismatch");
      test::near(test::checksum(mpi2), test::checksum(ref2),
                 "maxShell 2 MPI checksum mismatch", 1e-11, 1e-13);

      b4.op.expand_exist_MPI(mpi_file, 2, 2);
      const auto loaded4 = b4.op.readBinary_MPI(mpi_file);

      test::require(loaded4.size() == ref4.size(),
                    "maxShell 4 MPI count mismatch: got " +
                        std::to_string(loaded4.size()) + ", expected " +
                        std::to_string(ref4.size()));
      test::near(test::checksum(loaded4), test::checksum(ref4),
                 "maxShell 4 MPI checksum mismatch", 1e-11, 1e-13);
    });
  }

  sam::finalize();
  return suite.result();
}
