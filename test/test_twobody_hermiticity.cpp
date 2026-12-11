// Regression test for Hermitian conjugation symmetry in the J-scheme two-body
// operator tensor expansion (TwoBodyJSchemeExpand.{h,cpp}).
//
// In production, TwoBodyOperator::expand_new() keeps only lower-triangle
// tensors (!is_upper_triangle_only()), so a tensor T and its Hermitian
// conjugate T' are never both present in the same expansion. A subtle phase or
// nullspace sign bug at high shells (such as the Jan 2026 sign flips in
// Kinetic_hw20 and Rrel_hw20 for shells n = 3..7) can therefore go unnoticed
// by small-Nmax spectrum tests.
//
// This test invokes JT::jscheme::process_shell_quad() directly with BOTH
// conjugate orientations retained (bypassing is_upper_triangle_only()) on the
// five on-the-fly scalar Hermitian operators (no TBME files needed):
//   1. Kinetic     at maxShell = 10 (covers all n <= 10 shift +/-2 & dd != 0)
//   2. Rrel        at maxShell = 10
//   3. CoMNumberOp at maxShell = 10
//   4. L.L         at maxShell = 6  (includes rho0 > 1 outer multiplicity)
//   5. L.S         at maxShell = 6  (L = S = 1, u4 = 15, rho0 > 1)
//
// For every conjugate pair (T, T'):
//   - rho0 == 1, eta0 == 1: checks exact sign rule a(T') = (-1)^phi a(T), where
//       phi = [lam0 != mu0](lam0 + mu0 + L) + P1(0)
//           + sum_i [lam_i + mu_i + n_i * k_i + P1(i) + P2(i) + k_i*(k_i-1)/2].
//   - rho0 > 1: checks exact Euclidean norm preservation ||a(T')|| == ||a(T)||.
//
// Finally, verifies that TwoBodyOperator::expand_new() matches the exact
// !is_upper_triangle_only() subset of the full both-shifts expansion on
// Kinetic and CoMNumberOp at maxShell = 6.

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>
#include <omp.h>

#include <TwoBodyJSchemeExpand.h>
#include <TwoBodyOperatorJT.h>
#include <sam.h>

#include "expansion_checksum.h"
#include "test_helpers.h"

namespace
{
  struct ShellKey
  {
    int shell, ads, ats;
    std::vector<std::array<int, 5>> om_ads, om_ats;
    std::array<int, 5> irr;
    int rho0, eta0;
    auto operator<=>(const ShellKey&) const = default;
  };

  struct TensorKey
  {
    std::vector<ShellKey> gammas;
    std::vector<std::tuple<std::array<int, 5>, int, int>> omegas;
    auto operator<=>(const TensorKey&) const = default;
  };

  std::array<int, 5> irr5(const U3xU4::irrep& r)
  {
    return {r.lam(), r.mu(), r.P1(), r.P2(), r.P3()};
  }

  std::array<int, 5> conj5(const std::array<int, 5>& r)
  {
    return {r[1], r[0], r[4], r[3], r[2]};
  }

  TensorKey make_key(const U3xU4::MultiShellTensor_phys& t)
  {
    TensorKey k;
    for (const auto& G : t.Gammas())
    {
      ShellKey sk{G.shell(), G.num_ads(), G.num_ats(), {}, {},
                  irr5(G.u3u4()), G.rho0max(), G.eta0max()};
      for (const auto& x : G.Omega_ads()) sk.om_ads.push_back(irr5(x));
      for (const auto& x : G.Omega_ats()) sk.om_ats.push_back(irr5(x));
      k.gammas.push_back(std::move(sk));
    }
    for (const auto& O : t.Omegas())
      k.omegas.emplace_back(irr5(O.u3u4()), O.rhomax(), O.etamax());
    return k;
  }

  TensorKey conjugate_key(const TensorKey& k)
  {
    TensorKey c;
    for (const auto& g : k.gammas)
    {
      ShellKey sg{g.shell, g.ats, g.ads, {}, {},
                  conj5(g.irr), g.rho0, g.eta0};
      for (const auto& x : g.om_ats) sg.om_ads.push_back(conj5(x));
      for (const auto& x : g.om_ads) sg.om_ats.push_back(conj5(x));
      c.gammas.push_back(std::move(sg));
    }
    for (const auto& [ir, r, e] : k.omegas)
      c.omegas.emplace_back(conj5(ir), r, e);
    return c;
  }

  int conjugation_phase(const U3xU4::MultiShellTensor_phys& t, int LL)
  {
    const auto& last = t.getLastIrrep();
    int phi = 0;
    if (last.lam() != last.mu()) phi += last.lam() + last.mu() + LL / 2;
    phi += last.P1();
    for (const auto& G : t.Gammas())
    {
      const int ni = G.shell();
      const int ki = G.num_ads() + G.num_ats();
      phi += G.lam() + G.mu() + ni * ki + G.P1() + G.P2() + ki * (ki - 1) / 2;
    }
    return phi;
  }

  std::tuple<std::array<int, 4>, std::vector<int>, int>
  sort_shells(const std::array<int, 4>& original)
  {
    std::vector<int> idx = {0, 1, 2, 3};
    std::sort(idx.begin(), idx.end(), [&](int i, int j) {
      return std::abs(original[i]) < std::abs(original[j]);
    });
    std::array<int, 4> sorted{};
    std::vector<int> inv(4);
    for (int i = 0; i < 4; ++i)
    {
      sorted[i] = original[idx[i]];
      inv[idx[i]] = i;
    }
    int sign = 1;
    std::vector<bool> vis(4, false);
    for (int i = 0; i < 4; ++i)
    {
      if (vis[i]) continue;
      int len = 0, j = i;
      while (!vis[j]) { vis[j] = true; j = idx[j]; ++len; }
      if (len > 1 && (len % 2 == 0)) sign *= -1;
    }
    return {sorted, inv, sign};
  }

  std::vector<std::array<int, 3>> group_same_shell(const std::array<int, 4>& s)
  {
    std::vector<std::array<int, 3>> groups;
    for (int i = 0; i < 4; ++i)
    {
      int sh = std::abs(s[i]), ads = 0, ats = 0, j = i;
      for (; j < 4; ++j)
      {
        if (s[j] == sh) ++ads;
        else if (s[j] == -sh) ++ats;
        else break;
      }
      groups.push_back({sh - 1, ads, ats});
      i = j - 1;
    }
    return groups;
  }

  // Expand an on-the-fly scalar operator through the production J-scheme
  // engine with BOTH orientations kept (no is_upper_triangle_only() filter).
  U3xU4::MultiShellTensors_phys expand_both_orientations(
      const std::string& name, int maxShell, int hw,
      const HO::Table_nljmjmt& ho)
  {
    JT::jscheme::OnTheFlyProvider provider(name, hw);
    JT::jscheme::ExpandConfig cfg;
    cfg.JJ0 = 0;
    cfg.MMJ0 = 0;
    cfg.TT_filter = 0;
    cfg.MMT0 = 0;
    cfg.parity = 0;
    cfg.prune_zeros = true;
    cfg.keep_empty = false;
    if (name == "L.S")
    {
      cfg.select_LL = [](int LL) { return LL == 2; };
      cfg.select_SS = [](int SS) { return SS == 2; };
    }
    else
    {
      cfg.select_LL = [](int LL) { return LL == 0; };
      cfg.select_SS = [](int SS) { return SS == 0; };
    }

    auto u3_ok = [&](const u3::irrep& irr) {
      if (name == "CoMNumberOp") return irr == u3::irrep(0, 0, 0);
      if (name == "L.L")
        return irr == u3::irrep(0, 0, 0) || irr == u3::irrep(4, 2, 0);
      if (name == "L.S") return irr == u3::irrep(2, 1, 0);
      return irr == u3::irrep(0, 0, 0) || irr == u3::irrep(2, 0, 0) ||
             irr == u3::irrep(2, 2, 0);
    };
    auto u4_ok = [&](const u4::irrep& irr) {
      if (name == "L.S") return irr == u4::irrep(2, 1, 1, 0);
      return irr == u4::irrep(0, 0, 0, 0);
    };

    std::map<std::array<int, 4>,
             std::pair<std::vector<std::vector<int>>, std::vector<int>>>
        quad_map;
    for (int na = 0; na <= maxShell; ++na)
      for (int nb = 0; nb <= maxShell - na; ++nb)
        for (int nc = 0; nc <= maxShell; ++nc)
          for (int nd = 0; nd <= maxShell - nc; ++nd)
          {
            const int sh = na + nb - nc - nd;
            if (sh % 2 != 0) continue;
            if (name == "CoMNumberOp" && sh != 0) continue;
            if ((name == "Kinetic" || name == "Rrel") && sh != 0 &&
                std::abs(sh) != 2)
              continue;
            if ((name == "L.L" || name == "L.S") && !(na == nc && nb == nd) &&
                !(na == nd && nb == nc))
              continue;
            auto [s_ns, inv, ph] =
                sort_shells({na + 1, nb + 1, -nc - 1, -nd - 1});
            auto& e = quad_map[s_ns];
            e.first.push_back(std::move(inv));
            e.second.push_back(ph);
          }

    std::vector<JT::jscheme::ShellQuadTask> tasks;
    for (const auto& [s_ns, ip] : quad_map)
    {
      JT::jscheme::ShellQuadTask task;
      task.sorted_ns = s_ns;
      for (int r = 0; r < 4; ++r)
      {
        task.shells[r] = std::abs(s_ns[r]) - 1;
        task.is_ad[r] = (s_ns[r] > 0);
      }
      const auto& p = ip.first[0];
      task.abcd = {p[0], p[1], p[3], p[2]};
      task.shell_factor =
          (static_cast<double>(ip.first.size()) / 4.0) * ip.second[0];
      const auto groups = group_same_shell(s_ns);
      task.tree = JT::jscheme::describe_tree(groups);

      std::vector<U3xU4::SingleShellTensors> g_lists;
      for (const auto& g : groups)
        g_lists.push_back(U3xU4::GenerateSingleShellTensors(g[0], g[1], g[2]));
      std::vector<U3xU4::CouplingPath> all_res;
      U3xU4::GenerateMultiShellTensors(g_lists, 0, {}, {}, {}, {}, all_res);

      for (const auto& [Gammas, Omegas] : all_res)
      {
        U3xU4::MultiShellTensor_phys t(Gammas, Omegas, 0, 0, 0, ho);
        if (!u3_ok(t.getLastIrrep().u3()) || !u4_ok(t.getLastIrrep().u4()))
          continue;
        task.cand_irreps.push_back(
            JT::jscheme::extract_tree_irreps(Gammas, Omegas));
        task.candidates.push_back(std::move(t));
      }
      if (!task.candidates.empty()) tasks.push_back(std::move(task));
    }

    const int nthreads = omp_get_max_threads();
    std::vector<U3xU4::MultiShellTensors_phys> tl_out(nthreads);
    std::vector<JT::jscheme::ProfileStats> tl_stats(nthreads);
#pragma omp parallel
    {
      sam::initialize_thread();
      const int tid = omp_get_thread_num();
#pragma omp for schedule(dynamic, 1)
      for (std::size_t iq = 0; iq < tasks.size(); ++iq)
        JT::jscheme::process_shell_quad(tasks[iq], provider, cfg, tl_out[tid],
                                        tl_stats[tid]);
    }
    U3xU4::MultiShellTensors_phys out;
    for (auto& v : tl_out)
      for (auto& t : v) out.push_back(std::move(t));
    return out;
  }

  void check_hermiticity(const std::string& name,
                         const U3xU4::MultiShellTensors_phys& tensors)
  {
    std::map<TensorKey, std::size_t> idx;
    for (std::size_t i = 0; i < tensors.size(); ++i)
      idx.emplace(make_key(tensors[i]), i);

    std::size_t checked_r1 = 0, checked_rgt1 = 0;
    for (std::size_t i = 0; i < tensors.size(); ++i)
    {
      const auto& T = tensors[i];
      const TensorKey k = make_key(T);
      const TensorKey ck = conjugate_key(k);
      auto it = idx.find(ck);
      if (it == idx.end())
      {
        // Only negligible numerical noise near the 1e-8 block cutoff may lack
        // a surviving partner.
        double max_s = 0.0;
        for (const auto& blk : T.LLSSTTstrengths())
          for (double v : std::get<5>(blk))
            max_s = std::max(max_s, std::fabs(v));
        std::ostringstream msg;
        msg << name << ": missing Hermitian partner for tensor with |s|="
            << max_s << ": " << T;
        test::require(max_s < 1e-7, msg.str());
        continue;
      }
      const std::size_t j = it->second;
      if (j < i) continue;
      const auto& Tp = tensors[j];

      const auto& last_om = T.Omegas();
      const int rho0 = last_om.empty() ? T.Gammas()[0].rho0max()
                                       : last_om.back().rhomax();
      const int eta0 = last_om.empty() ? T.Gammas()[0].eta0max()
                                       : last_om.back().etamax();
      test::require(eta0 == 1, name + ": unexpected eta0 > 1");

      std::map<std::tuple<int, int, int>, std::size_t> bp;
      for (std::size_t b = 0; b < Tp.LLSSTTstrengths().size(); ++b)
      {
        const auto& blk = Tp.LLSSTTstrengths()[b];
        bp[{int(std::get<1>(blk)), int(std::get<3>(blk)),
            int(std::get<4>(blk))}] = b;
      }

      for (const auto& [km, LL_q, zm, SS_q, TT_q, sv] : T.LLSSTTstrengths())
      {
        const int LL = int(LL_q), SS = int(SS_q), TT = int(TT_q);
        auto bit = bp.find({LL, SS, TT});
        test::require(bit != bp.end(),
                      name + ": partner missing (LL,SS,TT) block");
        const auto& svp = std::get<5>(Tp.LLSSTTstrengths()[bit->second]);
        test::require(sv.size() == svp.size(),
                      name + ": partner strength length mismatch");

        if (rho0 == 1)
        {
          const double sign =
              ((conjugation_phase(T, LL) & 1) == 0) ? 1.0 : -1.0;
          for (std::size_t c = 0; c < sv.size(); ++c)
          {
            std::ostringstream msg;
            msg << name << " Rule 1 mismatch on " << T << " comp[" << c << "]";
            test::near(svp[c], sign * sv[c], msg.str(), 1e-9, 1e-10);
            ++checked_r1;
          }
        }
        else
        {
          double na = 0.0, nb = 0.0;
          for (std::size_t c = 0; c < sv.size(); ++c)
          {
            na += sv[c] * sv[c];
            nb += svp[c] * svp[c];
          }
          std::ostringstream msg;
          msg << name << " Rule 3 norm mismatch on " << T;
          test::near(std::sqrt(nb), std::sqrt(na), msg.str(), 1e-9, 1e-10);
          ++checked_rgt1;
        }
      }
    }
    test::require(checked_r1 > 0, name + ": no Rule 1 components checked");
    std::cout << "  verified " << checked_r1 << " Rule-1 components";
    if (checked_rgt1 > 0)
      std::cout << " + " << checked_rgt1 << " rho>1 norms";
    std::cout << " across " << tensors.size() << " tensors\n";
  }
} // namespace

int main(int argc, char* argv[])
{
  sam::initialize(&argc, &argv);
  test::Suite suite;

  HO::Table_nljmjmt ho10(10);

  for (const std::string name : {"Kinetic", "Rrel", "CoMNumberOp"})
  {
    suite.run(name + ": both-shifts Hermiticity at maxShell 10", [&] {
      auto ts = expand_both_orientations(name, 10, 20, ho10);
      check_hermiticity(name, ts);
    });
  }

  for (const std::string name : {"L.L", "L.S"})
  {
    suite.run(name + ": both-shifts Hermiticity at maxShell 6", [&] {
      auto ts = expand_both_orientations(name, 6, 20, ho10);
      check_hermiticity(name, ts);
    });
  }

  // Cross-check that production expand_new() matches the exact lower-triangle
  // subset (!is_upper_triangle_only()) of the full both-orientations expansion.
  HO::Table_nljmjmt ho6(6);
  U3xU4::Table_gelfand gf6(6);
  for (const std::string name : {"Kinetic", "CoMNumberOp"})
  {
    suite.run(name + ": expand_new() equals !is_upper_triangle_only() subset "
                     "at maxShell 6",
              [&] {
      auto full = expand_both_orientations(name, 6, 20, ho6);
      U3xU4::MultiShellTensors_phys lower;
      for (const auto& t : full)
        if (!t.is_upper_triangle_only()) lower.push_back(t);

      JT::TwoBodyOperator op(name, 20, 6, 0, 6, ho6, gf6);
      auto prod = op.expand_new();
      test::require(prod.size() == lower.size(),
                    name + ": count mismatch: got " +
                        std::to_string(prod.size()) + ", expected " +
                        std::to_string(lower.size()));
      test::near(test::checksum(prod), test::checksum(lower),
                 name + ": checksum mismatch", 1e-10, 1e-12);
    });
  }

  sam::finalize();
  return suite.result();
}
