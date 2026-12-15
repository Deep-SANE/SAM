// Expansion of two-body operators into U(3) x U(4) multi-shell tensors:
//   - expand_new / expand_exist (OpenMP)
//   - expand_new_MPI / expand_exist_MPI (hybrid MPI + OpenMP)
//   - expand_old (legacy TwoBodyMultiShellTensor path via SSTDecomp_phys_db)
//
// The four production methods (expand_new*, expand_exist*) use the J-scheme
// shell-quadruple contraction engine (TwoBodyJSchemeRecoupling.h and
// TwoBodyJSchemeExpand.{h,cpp}), eliminating all 4-fold m-scheme sums,
// m-scheme TBME caching, and single-shell decomp_phys files.
//
// Run-time settings (environment variables, read once at startup; defaults
// keep the plain behavior):
//
// memory & streaming (MPI paths):
//   SAM_EXPAND_FLUSH_CHUNK=N    flush to the per-rank file after batches of
//                               at least N candidate tensors and free them
//                               (default: 2000)
//   SAM_EXPAND_COEFF_CLEAR=N    clear u3lib & u4lib coupling-coefficient caches
//                               every N flush chunks/batches (default: 8; 0 = off)
//   SAM_EXPAND_WRITE_ONLY       do not read the finished expansion back into
//                               every rank after rank 0 merges (default: off)
//
// splitting shell quadruples over MPI ranks:
//   (default)                   static strided split (iq % mpi_size == rank)
//                               over shell quadruples sorted heaviest-first
//   SAM_EXPAND_DYNAMIC_BATCH=N  ranks pull the next N shell quadruples from a
//                               shared MPI RMA atomic counter (default: off)
//
// resuming a stopped static MPI run:
//   SAM_EXPAND_DONE_MODULUS=M   rank count of the earlier static run
//   SAM_EXPAND_DONE_RESIDUES=r1,r2,...  completed rank residues (skipped here)
//   SAM_EXPAND_DONE_DIR=folder  completed .rank_* files folded into merge
//                               (kept on disk, never removed)
//
// diagnostics:
//   SAM_EXPAND_MEMLOG           print per-rank RSS and peak RSS at each chunk
//   SAM_EXPAND_DISCOVERY        log every candidate tensor as KEEP or IGNORE
//                               after contraction (small Nmax only)
//   SAM_EXPAND_PROFILE          print per-stage J-scheme timing & call counts

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <omp.h>
#include <sys/resource.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <malloc/malloc.h> // malloc_zone_pressure_relief
#elif defined(__GLIBC__)
#include <malloc.h> // malloc_trim: return freed heap pages to OS
#endif

#include <convert.h>
#include <print.h>
#include <so3Coeffs/SO3_CGC.h>
#include <so3Coeffs/SO3_Fano.h>
#include <so3Coeffs/SO3_Racah.h>

#include <ExpansionFiles.h>
#include <TwoBodyJSchemeExpand.h>
#include <TwoBodyOperatorJT.h>
#include <sam.h>
#include <u3lib.h> // u3::clear(): wipe coupling-coefficient caches
#include <u4lib.h> // u4::clear(): wipe SU(4) coupling-coefficient caches

namespace JT
{
  namespace
  {
    double wall_now()
    {
      using clock = std::chrono::steady_clock;
      return std::chrono::duration<double>(clock::now().time_since_epoch())
          .count();
    }

    // Return freed heap pages to the OS while worker threads are parked at a
    // flush boundary (no malloc lock contention).
    inline void trim_heap()
    {
#if defined(__APPLE__)
      malloc_zone_pressure_relief(nullptr, 0);
#elif defined(__GLIBC__)
      malloc_trim(0);
#endif
    }

    // Peak (high-water) RSS in GB since process start (SAM_EXPAND_MEMLOG).
    double rss_peak_gb()
    {
      struct rusage ru;
      if (getrusage(RUSAGE_SELF, &ru) == 0)
#if defined(__APPLE__)
        return ru.ru_maxrss / (1024.0 * 1024.0 * 1024.0); // bytes on macOS
#else
        return ru.ru_maxrss / (1024.0 * 1024.0); // KB on Linux
#endif
      return 0.0;
    }

    // Current resident set in GB (Linux /proc; peak suffices elsewhere).
    double rss_now_gb()
    {
#if defined(__linux__)
      long total = 0, resident = 0;
      if (FILE* f = std::fopen("/proc/self/statm", "r"))
      {
        if (std::fscanf(f, "%ld %ld", &total, &resident) != 2) resident = 0;
        std::fclose(f);
      }
      return resident * static_cast<double>(sysconf(_SC_PAGESIZE)) /
             (1024.0 * 1024.0 * 1024.0);
#else
      return 0.0;
#endif
    }

    // Emit one SAM_EXPAND_DISCOVERY line for a candidate tensor.
    void log_discovery(const U3xU4::MultiShellTensor_phys& tensor,
                       int mpi_rank = -1)
    {
      const bool kept = !tensor.LLSSTTstrengths().empty();
      std::cout << "[DISCOVERY] " << (kept ? "KEEP  " : "IGNORE");
      if (mpi_rank >= 0) std::cout << " rank=" << mpi_rank;
      std::cout << " u3=" << tensor.getLastIrrep().u3()
                << " u4=" << tensor.getLastIrrep().u4()
                << " shift_q=" << tensor.shift_quanta()
                << " nLSTT=" << tensor.LLSSTTstrengths().size()
                << " | " << tensor << std::endl;
    }

    // Fold any prior run's completed .rank_* files from SAM_EXPAND_DONE_DIR
    // into `out` via raw byte streaming (kept on disk, never removed).
    template <class Stream>
    std::size_t fold_done_dir(Stream& out, const char* tag)
    {
      std::size_t folded = 0;
      const char* dd = std::getenv("SAM_EXPAND_DONE_DIR");
      if (!dd) return 0;

      for (const auto& e : std::filesystem::directory_iterator(dd))
      {
        if (e.path().filename().string().find(".rank_") == std::string::npos)
          continue;
        std::ifstream df(e.path(), std::ios::binary);
        if (!df) continue;
        std::size_t n = 0;
        utils::readBinary(df, n);
        std::cerr << "[" << tag << "] Rank 0: folding done file " << e.path()
                  << " (" << n << " tensors)" << std::endl;
        folded += n;
        if (n > 0)
        {
          out << df.rdbuf();
          if (!out)
          {
            throw std::runtime_error("Write failed folding done file " +
                                     e.path().string());
          }
        }
      }
      return folded;
    }
  } // namespace

  // ---------------------------------------------------------------------------
  // Combined kinematic selection shared by all four production expand paths
  // ---------------------------------------------------------------------------

  bool TwoBodyOperator::passes_selection(
      const U3xU4::MultiShellTensor_phys& tensor) const
  {
    if (!U3selection(tensor.getLastIrrep().u3())) return false;
    if (!U4selection(tensor.getLastIrrep().u4())) return false;
    if (symmetric_ && tensor.is_upper_triangle_only()) return false;
    const auto u3 = tensor.getLastIrrep().u3();

    // Central 2-body kinematic rule: for a genuine scalar potential the terminal
    // SU(3) asymmetry equals the net HO quanta shift (lam - mu == shift_quanta),
    // else the matrix element vanishes (diff == -3*h2; scalar forces require
    // h2 == 0). Gated to recognized scalar potentials ONLY: it has real
    // false-negatives on normal-ordered 2B+3B (genuine 3-body content gives
    // diff in {0,+-3,+-6,+-9}) and on non-scalar operators. On scalar potentials
    // the only kept tensors it drops carry |strength| < ~1e-4 numerical noise.
    if (known_potentials.count(name_))
    {
      if (u3.lam() - u3.mu() != tensor.shift_quanta()) return false;

      // Spin-isospin exchange (SU(4) 6 vs 10/10bar) must match between the
      // creation pair and the annihilation pair. The SU(4) exchange type is the
      // parity of S+T (6 == S+T odd, 10/10bar == S+T even), and a genuine 2-body
      // scalar interaction conserves S+T parity, so it cannot connect a symmetric
      // spin-isospin pair to an antisymmetric one. Like the lam-mu==shift rule
      // this is a 2-body-structure rule: validated 0 false-negatives on all
      // scalar NN potentials up to Nmax12, but NOT applied to NO2B, whose 3-body
      // content breaks it (318 real false-negatives on Be7/Li7).
      int cre_sign = 0, ann_sign = 0;
      for (const auto& G : tensor.Gammas())
      {
        const auto& p = G.u4();
        int s = 0;
        if (p.P1() == 0 && p.P2() == 1 && p.P3() == 0)
          s = -1; // 6
        else if ((p.P1() == 2 && p.P2() == 0 && p.P3() == 0) || // 10
                 (p.P1() == 0 && p.P2() == 0 && p.P3() == 2))   // 10bar
          s = +1;
        if (s == 0) continue;
        if (G.num_ads() == 2 && G.num_ats() == 0)
          cre_sign = s;
        else if (G.num_ads() == 0 && G.num_ats() == 2)
          ann_sign = s;
      }
      if (cre_sign != 0 && ann_sign != 0 && cre_sign != ann_sign) return false;
    }

    // Pauli + SU(4)-singlet rules apply to any JJ==0 nuclear scalar interaction:
    // recognized scalar potentials AND NO2B-truncated operators (the else-branch
    // in the constructor: read from TBME, not a known general operator, JJ==0).
    // They are antisymmetry / supermultiplet selection rules independent of the
    // potential and of 3-body content; validated 0 false-negatives on N2LO_opt/
    // sat (up to Nmax12) and on NO2B (Be7, Li7). Helper ops (L.L, L.S, Kinetic,
    // ... : on_the_fly) and non-scalar general ops (GamowTeller, JJ!=0) are
    // excluded, not having been validated.
    const bool scalar_nuclear =
        !on_the_fly && JJ() == 0 && known_general_ops.count(name_) == 0;
    if (scalar_nuclear)
    {
      // SU(4)-singlet parity rule: when the terminal SU(4) irrep is the singlet
      // (spin-isospin scalar channel, P1=P2=P3=0), the spatial SU(3) irrep must
      // lie in the space-symmetric sector, i.e. lam and mu both even; an odd
      // (lam,mu) forces compensating spin-isospin exchange the singlet cannot
      // carry. Catches the bulk of the density-chain residual the lam-mu==shift
      // rule leaves (that rule is vacuous for number-conserving density tensors,
      // shift_quanta==0).
      {
        const auto p = tensor.getLastIrrep().u4();
        if (p.P1() == 0 && p.P2() == 0 && p.P3() == 0 &&
            (u3.lam() % 2 != 0 || u3.mu() % 2 != 0))
          return false;
      }

      // Per-pair Pauli antisymmetrization rule: a genuine same-shell two-particle
      // factor (a+a+, num_ads==2) or two-hole factor (aa, num_ats==2) must have
      // its spatial SU(3) exchange symmetry opposite to its SU(4) exchange
      // symmetry (overall antisymmetric). The SU(3) exchange sign is (-1)^mu for
      // a creation pair in (n,0)x(n,0) and (-1)^lam for an annihilation pair in
      // (0,n)x(0,n); the SU(4) sign is +1 for the symmetric 10/10bar and -1 for
      // the antisymmetric 6.
      for (const auto& G : tensor.Gammas())
      {
        const bool cre = (G.num_ads() == 2 && G.num_ats() == 0);
        const bool ann = (G.num_ads() == 0 && G.num_ats() == 2);
        if (!cre && !ann) continue; // density/single factors carry no Pauli rule
        const auto& p = G.u4();
        int su4_sign = 0;
        if (p.P1() == 0 && p.P2() == 1 && p.P3() == 0)
          su4_sign = -1; // 6
        else if ((p.P1() == 2 && p.P2() == 0 && p.P3() == 0) || // 10
                 (p.P1() == 0 && p.P2() == 0 && p.P3() == 2))   // 10bar
          su4_sign = +1;
        if (su4_sign == 0) continue;
        const int q = cre ? G.u3().mu() : G.u3().lam();
        const int spatial_sign = (q % 2 == 0) ? +1 : -1;
        if (spatial_sign * su4_sign != -1) return false;
      }
    }
    return true;
  }

  // ---------------------------------------------------------------------------
  // Private helpers for the J-scheme shell-quadruple pipeline
  // ---------------------------------------------------------------------------

  void TwoBodyOperator::load_tbme_if_needed()
  {
    if (on_the_fly) return;
    if (!is_general_)
    {
      if (!TBME_scalar)
      {
        TBME_scalar.emplace(name_, static_cast<int>(hw_),
                            static_cast<int>(Nmax_),
                            static_cast<int>(valenceShell_),
                            static_cast<int>(maxShell_));
      }
      TBME_scalar->read();
    }
    else
    {
      if (!TBME_general)
      {
        TBME_general.emplace(name_, static_cast<int>(hw_),
                             static_cast<int>(Nmax_),
                             static_cast<int>(valenceShell_),
                             static_cast<int>(maxShell_));
      }
      TBME_general->read();
      JJ_ = static_cast<HO::qn_t>(TBME_general->JJ());
      TT_ = static_cast<HO::qn_t>(TBME_general->TT());
      parity_ = static_cast<HO::qn_t>(TBME_general->parity());
    }
  }

  void TwoBodyOperator::release_tbme()
  {
    if (on_the_fly) return;
    if (TBME_scalar)
    {
      TBME_scalar->clear();
      TBME_scalar.reset();
    }
    else if (TBME_general)
    {
      TBME_general->clear();
      TBME_general.reset();
    }
  }

  std::unique_ptr<jscheme::JSchemeProvider>
  TwoBodyOperator::make_jscheme_provider() const
  {
    if (on_the_fly)
    {
      return std::make_unique<jscheme::OnTheFlyProvider>(
          name_, static_cast<int>(hw_));
    }
    if (TBME_scalar)
    {
      return std::make_unique<jscheme::ScalarTBMEProvider>(
          *TBME_scalar, static_cast<int>(maxShell_));
    }
    assert(TBME_general);
    return std::make_unique<jscheme::GeneralTBMEProvider>(
        *TBME_general, parity(), static_cast<int>(maxShell_));
  }

  jscheme::ExpandConfig
  TwoBodyOperator::make_jscheme_config(bool discovery) const
  {
    jscheme::ExpandConfig cfg;
    cfg.JJ0 = JJ();
    cfg.MMJ0 = MMJ();
    cfg.TT_filter = TT(); // -1 for potentials/NO2B (isospin-mixing), >= 0 otherwise
    cfg.MMT0 = MMT();
    cfg.parity = parity();
    cfg.prune_zeros = true;
    cfg.keep_empty = discovery;
    cfg.select_LL = [this](int LL) { return LLselection(LL); };
    cfg.select_SS = [this](int SS) { return SSselection(SS); };
    return cfg;
  }

  std::vector<jscheme::ShellQuadTask> TwoBodyOperator::build_jscheme_tasks(
      const std::vector<std::array<int, 4>>& all_na_nb_nc_nd,
      const std::vector<std::vector<std::vector<int>>>& all_inverse,
      const std::vector<std::vector<int>>& all_phase) const
  {
    // Build lightweight per-shell-quadruple descriptors ONLY. Candidate
    // SingleShellTensors / MultiShellTensor_phys are generated lazily per
    // shell quadruple inside the OpenMP worker loops via
    // populate_jscheme_task(), avoiding multi-GB peak RSS before contraction.
    std::vector<jscheme::ShellQuadTask> tasks;
    tasks.reserve(all_na_nb_nc_nd.size());

    for (std::size_t iq = 0; iq < all_na_nb_nc_nd.size(); ++iq)
    {
      assert(!all_inverse[iq].empty());
      assert(all_inverse[iq].size() == all_phase[iq].size());

      jscheme::ShellQuadTask task;
      task.sorted_ns = all_na_nb_nc_nd[iq];
      for (int r = 0; r < 4; ++r)
      {
        task.shells[r] = std::abs(task.sorted_ns[r]) - 1;
        task.is_ad[r] = (task.sorted_ns[r] > 0);
      }

      // All inverse[k] permutations for this sorted shell quadruple differ only
      // by swapping creation slots (0 <-> 1) and/or annihilation slots (2 <-> 3),
      // so every term in the permutation sum is identically equal. Evaluate once
      // on p = all_inverse[iq][0] in normal ket order (a=p[0], b=p[1], c=p[3],
      // d=p[2]) with overall weight (count / 4.0) * phase[0].
      const auto& p = all_inverse[iq][0];
      task.abcd = {p[0], p[1], p[3], p[2]};
      task.shell_factor =
          (static_cast<double>(all_inverse[iq].size()) / 4.0) *
          static_cast<double>(all_phase[iq][0]);

      const auto groups = group_same_shell(task.sorted_ns);
      if (symmetric_)
      {
        // Fast shell-quadruple rejection matching is_upper_triangle_only():
        // skip shift < 0, and shift == 0 with first nonzero (ads - ats) < 0,
        // before generating single-shell tensors or coupling paths.
        int shift_q = 0, dd = 0;
        for (const auto& g : groups)
        {
          const int d = g[1] - g[2];
          shift_q += g[0] * d;
          if (dd == 0 && d != 0) dd = (d > 0) ? 1 : -1;
        }
        if (shift_q < 0 || (shift_q == 0 && dd < 0)) continue;
      }
      task.tree = jscheme::describe_tree(groups);
      tasks.push_back(std::move(task));
    }

    // Sort heaviest shell quadruples first for good OpenMP & MPI load balance.
    // Use shell-geometry cost (number of orbital l-tuples times shell sum) and
    // tie-break deterministically on sorted_ns so all MPI ranks build the
    // exact same task ordering.
    auto quad_weight = [](const jscheme::ShellQuadTask& x) -> std::size_t {
      const std::size_t n_l =
          static_cast<std::size_t>((x.shells[0] / 2) + 1) *
          static_cast<std::size_t>((x.shells[1] / 2) + 1) *
          static_cast<std::size_t>((x.shells[2] / 2) + 1) *
          static_cast<std::size_t>((x.shells[3] / 2) + 1);
      const std::size_t s_sum =
          static_cast<std::size_t>(1 + x.shells[0] + x.shells[1] +
                                   x.shells[2] + x.shells[3]);
      return n_l * s_sum;
    };

    std::sort(tasks.begin(), tasks.end(),
              [&quad_weight](const jscheme::ShellQuadTask& x,
                             const jscheme::ShellQuadTask& y) {
                const std::size_t wx = quad_weight(x);
                const std::size_t wy = quad_weight(y);
                if (wx != wy) return wx > wy;
                return x.sorted_ns < y.sorted_ns;
              });

    return tasks;
  }

  void TwoBodyOperator::populate_jscheme_task(
      jscheme::ShellQuadTask& task) const
  {
    const auto groups = group_same_shell(task.sorted_ns);
    const bool is_known_potential = (known_potentials.count(name_) != 0);
    const bool scalar_nuclear =
        !on_the_fly && JJ() == 0 && known_general_ops.count(name_) == 0;

    int shift_q = 0;
    for (const auto& g : groups) shift_q += g[0] * (g[1] - g[2]);

    std::vector<U3xU4::SingleShellTensors> Gammas_lists;
    Gammas_lists.reserve(groups.size());
    for (const auto& g : groups)
    {
      auto list = U3xU4::GenerateSingleShellTensors(g[0], g[1], g[2]);
      if (scalar_nuclear && ((g[1] == 2 && g[2] == 0) ||
                             (g[1] == 0 && g[2] == 2)))
      {
        const bool cre = (g[1] == 2);
        std::erase_if(list, [cre](const U3xU4::SingleShellTensor& G) {
          const auto& p = G.u4();
          int su4_sign = 0;
          if (p.P1() == 0 && p.P2() == 1 && p.P3() == 0)
            su4_sign = -1; // 6
          else if ((p.P1() == 2 && p.P2() == 0 && p.P3() == 0) || // 10
                   (p.P1() == 0 && p.P2() == 0 && p.P3() == 2))   // 10bar
            su4_sign = +1;
          if (su4_sign == 0) return false;
          const int q = cre ? G.u3().mu() : G.u3().lam();
          const int spatial_sign = (q % 2 == 0) ? +1 : -1;
          return (spatial_sign * su4_sign != -1);
        });
      }
      if (list.empty()) return;
      Gammas_lists.push_back(std::move(list));
    }

    const std::size_t n_groups = Gammas_lists.size();
    U3xU4::SingleShellTensors chosen_gammas;
    chosen_gammas.reserve(n_groups);
    U3xU4::OmegaElements chosen_omegas;
    if (n_groups > 1) chosen_omegas.reserve(n_groups - 1);

    // Streaming push/pop DFS over the <= 4 shell groups: filters rejected
    // terminal irreps before constructing MultiShellTensor_phys and never
    // materializes an intermediate all_results vector.
    auto dfs = [&](auto&& self, std::size_t depth) -> void {
      if (depth == n_groups)
      {
        const U3xU4::irrep& last = chosen_omegas.empty()
                                       ? chosen_gammas.back().u3u4()
                                       : chosen_omegas.back().u3u4();
        if (!U3selection(last.u3())) return;
        if (!U4selection(last.u4())) return;
        if (is_known_potential &&
            (last.u3().lam() - last.u3().mu() != shift_q))
          return;
        if (scalar_nuclear)
        {
          const auto& p = last.u4();
          if (p.P1() == 0 && p.P2() == 0 && p.P3() == 0 &&
              (last.u3().lam() % 2 != 0 || last.u3().mu() % 2 != 0))
            return;
        }

        U3xU4::MultiShellTensor_phys tensor(
            chosen_gammas, chosen_omegas, MMT_, JJ_, MMJ_, HO_labels_);
        if (!passes_selection(tensor)) return;

        const auto irreps =
            jscheme::extract_tree_irreps(chosen_gammas, chosen_omegas);
        // Pieri multiplicity invariant for 2-body tensors: only the root node
        // can have outer multiplicity > 1, so alphamax == rhomax * etamax.
        assert(tensor.alphamax() ==
               static_cast<std::size_t>(irreps.rhomax * irreps.etamax));

        task.cand_irreps.push_back(irreps);
        task.candidates.push_back(std::move(tensor));
        return;
      }

      const auto& current_list = Gammas_lists[depth];
      if (depth == 0)
      {
        for (const auto& G : current_list)
        {
          chosen_gammas.push_back(G);
          self(self, 1);
          chosen_gammas.pop_back();
        }
      }
      else
      {
        const U3xU4::irrep prev_irrep = chosen_omegas.empty()
                                            ? chosen_gammas.back().T()
                                            : chosen_omegas.back().u3u4();
        const int prev_rhomax = chosen_omegas.empty()
                                    ? chosen_gammas.back().rho0max()
                                    : chosen_omegas.back().rhomax();
        const int prev_etamax = chosen_omegas.empty()
                                    ? chosen_gammas.back().eta0max()
                                    : chosen_omegas.back().etamax();

        for (const auto& G : current_list)
        {
          auto [new_irreps, rhomaxs, etamaxs] =
              U3xU4::decomposition(prev_irrep, G.T());
          chosen_gammas.push_back(G);
          for (std::size_t i = 0; i < new_irreps.size(); ++i)
          {
            chosen_omegas.emplace_back(prev_rhomax * rhomaxs[i],
                                       new_irreps[i].u3(),
                                       prev_etamax * etamaxs[i],
                                       new_irreps[i].u4());
            self(self, depth + 1);
            chosen_omegas.pop_back();
          }
          chosen_gammas.pop_back();
        }
      }
    };

    dfs(dfs, 0);
  }

  void TwoBodyOperator::run_jscheme_openmp(
      const std::vector<jscheme::ShellQuadTask>& tasks,
      bool discovery, bool profile,
      double wall_start, double wall_enum,
      U3xU4::MultiShellTensors_phys& out) const
  {
    std::cerr << "Processing " << tasks.size()
              << " shell quadruples (lazy candidate generation)" << std::endl;

    const auto provider = make_jscheme_provider();
    const auto cfg = make_jscheme_config(discovery);

    // Periodic u3/u4 cache clearing between batches (SAM_EXPAND_COEFF_CLEAR=0
    // disables it; default 8 batches = >= 512 quads avoids extra rebuilds on
    // small/medium runs while bounding RSS for Nmax=10..14).
    const std::size_t coeff_clear_n = [] {
      const char* e = std::getenv("SAM_EXPAND_COEFF_CLEAR");
      return e ? std::strtoull(e, nullptr, 10) : static_cast<std::size_t>(8);
    }();

    const double t_exp0 = wall_now();
    const int nthreads = omp_get_max_threads();
    const std::size_t batch_quads =
        std::max<std::size_t>(static_cast<std::size_t>(nthreads) * 4, 64);
    std::vector<U3xU4::MultiShellTensors_phys> tl_results(nthreads);
    std::vector<jscheme::ProfileStats> tl_stats(nthreads);

#pragma omp parallel
    {
      sam::initialize_thread();
      const int tid = omp_get_thread_num();

      std::size_t batch_no = 0;
      for (std::size_t base = 0; base < tasks.size(); base += batch_quads)
      {
        const std::size_t stop = std::min(base + batch_quads, tasks.size());

#pragma omp for schedule(dynamic, 1)
        for (std::size_t iq = base; iq < stop; ++iq)
        {
          jscheme::ShellQuadTask local_task = tasks[iq];
          populate_jscheme_task(local_task);
          if (local_task.candidates.empty()) continue;
          ++tl_stats[tid].n_shell_quads;
          tl_stats[tid].n_candidates += local_task.candidates.size();
          jscheme::process_shell_quad(
              std::move(local_task), *provider, cfg, tl_results[tid],
              tl_stats[tid]);
        } // implicit barrier: all threads idle

        ++batch_no;
        if (coeff_clear_n && (batch_no % coeff_clear_n == 0) &&
            stop < tasks.size())
        {
#pragma omp single
          {
            u3::clear();
            u4::clear();
            trim_heap();
          } // implicit barrier before next batch
        }
      }

      sam::finalize_thread();
    }

    const double wall_expand = wall_now() - t_exp0;

    jscheme::ProfileStats stats;
    std::size_t n_produced = 0;
    for (int t = 0; t < nthreads; ++t)
    {
      n_produced += tl_results[t].size();
      stats += tl_stats[t];
    }

    out.reserve(out.size() + n_produced);
    for (int t = 0; t < nthreads; ++t)
    {
      for (auto& tensor : tl_results[t])
      {
        const bool kept = !tensor.LLSSTTstrengths().empty();
        if (discovery) log_discovery(tensor);
        if (kept) out.push_back(std::move(tensor));
      }
      U3xU4::MultiShellTensors_phys().swap(tl_results[t]);
    }

    if (profile)
    {
      jscheme::print_profile(std::cerr, stats, wall_now() - wall_start,
                             wall_enum, wall_expand);
    }
  }

  void TwoBodyOperator::run_jscheme_mpi_to_rankfile(
      std::vector<jscheme::ShellQuadTask>& tasks,
      const std::string& filename, const char* tag,
      bool discovery, bool profile,
      double wall_start, double wall_enum) const
  {
    int mpi_rank = 0, mpi_size = 1;
#ifdef USE_MPI
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);
#endif

    // Optional dynamic work-queue over shell quadruples via MPI passive-target
    // RMA (SAM_EXPAND_DYNAMIC_BATCH=N, N > 0). Default (0/unset): static
    // strided partition (iq % mpi_size == mpi_rank) on heaviest-first tasks.
    const std::size_t dyn_batch = [] {
      const char* e = std::getenv("SAM_EXPAND_DYNAMIC_BATCH");
      return e ? std::strtoull(e, nullptr, 10) : static_cast<std::size_t>(0);
    }();
#ifdef USE_MPI
    const bool dynamic_mode = (dyn_batch > 0) && (mpi_size > 1);
#else
    const bool dynamic_mode = false;
#endif

    // Optional resume support from a prior static run: skip shell-quadruple
    // indices whose residue mod SAM_EXPAND_DONE_MODULUS already completed.
    std::size_t done_modulus = 0;
    std::vector<int> done_residues;
    if (const char* m = std::getenv("SAM_EXPAND_DONE_MODULUS"))
      done_modulus = std::strtoull(m, nullptr, 10);
    if (const char* rs = std::getenv("SAM_EXPAND_DONE_RESIDUES"))
    {
      for (const char* p = rs; *p;)
      {
        char* end = nullptr;
        long v = std::strtol(p, &end, 10);
        if (end == p) break;
        done_residues.push_back(static_cast<int>(v));
        p = (*end == ',') ? end + 1 : end;
      }
    }
    const bool done_skip = (done_modulus > 0) && !done_residues.empty();
    auto is_done = [done_skip, done_modulus, &done_residues](std::size_t iq) {
      if (!done_skip) return false;
      const int res = static_cast<int>(iq % done_modulus);
      for (int r : done_residues)
        if (r == res) return true;
      return false;
    };

    // Build this rank's task index list (tasks are lightweight descriptors;
    // candidates are generated lazily per shell quadruple on the owning rank).
    std::vector<std::size_t> my_quads;
    my_quads.reserve(dynamic_mode ? tasks.size()
                                  : (tasks.size() / mpi_size) + 1);
    for (std::size_t iq = 0; iq < tasks.size(); ++iq)
    {
      if (dynamic_mode)
      {
        if (!is_done(iq)) my_quads.push_back(iq);
      }
      else
      {
        const bool owned =
            (iq % static_cast<std::size_t>(mpi_size) ==
             static_cast<std::size_t>(mpi_rank)) &&
            !is_done(iq);
        if (owned) my_quads.push_back(iq);
      }
    }

    if (dynamic_mode)
    {
      std::cerr << "[" << tag << "] Rank " << mpi_rank
                << ": dynamic queue over " << my_quads.size()
                << " shell quadruples (batch=" << dyn_batch << ")" << std::endl;
    }
    else
    {
      std::cerr << "[" << tag << "] Rank " << mpi_rank << ": processing "
                << my_quads.size() << " / " << tasks.size()
                << " shell quadruples" << std::endl;
    }

    // Flush chunk size in candidate tensors (SAM_EXPAND_FLUSH_CHUNK, default 2000).
    const std::size_t flush_chunk = [] {
      const char* e = std::getenv("SAM_EXPAND_FLUSH_CHUNK");
      const std::size_t c = e ? std::strtoull(e, nullptr, 10) : 0;
      return c ? c : static_cast<std::size_t>(2000);
    }();
    const bool memlog = (std::getenv("SAM_EXPAND_MEMLOG") != nullptr);
    const std::size_t coeff_clear_n = [] {
      const char* e = std::getenv("SAM_EXPAND_COEFF_CLEAR");
      return e ? std::strtoull(e, nullptr, 10) : static_cast<std::size_t>(8);
    }();

    const std::string rank_filename =
        filename + ".rank_" + std::to_string(mpi_rank);
    std::cerr << "[" << tag << "] Rank " << mpi_rank << ": opening rank file "
              << rank_filename << std::endl;
    std::ofstream rf(rank_filename, std::ios::binary);
    if (!rf)
      throw std::runtime_error("Failed to open rank file: " + rank_filename);
    const auto count_pos = rf.tellp();
    std::size_t n_written = 0;
    utils::writeBinary(rf, n_written); // placeholder patched at end

#ifdef USE_MPI
    MPI_Win dyn_win = MPI_WIN_NULL;
    uint64_t* dyn_counter = nullptr;
    if (dynamic_mode)
    {
      if (mpi_rank == 0)
      {
        MPI_Alloc_mem(sizeof(uint64_t), MPI_INFO_NULL, &dyn_counter);
        *dyn_counter = 0;
        MPI_Win_create(dyn_counter, sizeof(uint64_t), sizeof(uint64_t),
                       MPI_INFO_NULL, MPI_COMM_WORLD, &dyn_win);
      }
      else
      {
        MPI_Win_create(nullptr, 0, sizeof(uint64_t), MPI_INFO_NULL,
                       MPI_COMM_WORLD, &dyn_win);
      }
      MPI_Win_lock_all(0, dyn_win);
    }
#endif

    const auto provider = make_jscheme_provider();
    const auto cfg = make_jscheme_config(discovery);

    const double t_exp0 = wall_now();
    const int nthreads = omp_get_max_threads();
    std::vector<U3xU4::MultiShellTensors_phys> tl_batch(nthreads);
    std::vector<jscheme::ProfileStats> tl_stats(nthreads);

    std::size_t next_lo = 0;
    std::size_t chunk_no = 0;
    std::size_t quads_done = 0;
    std::size_t cands_done = 0;
    std::size_t est_cands_per_quad = 200;

#pragma omp parallel
    {
      sam::initialize_thread();
      const int tid = omp_get_thread_num();

      while (true)
      {
        std::size_t base = 0, stop = 0;
        int have_work = 0;

        // One thread claims the next [base, stop) slice of `my_quads` and
        // broadcasts it to the team via copyprivate.
#pragma omp single copyprivate(base, stop, have_work)
        {
          if (dynamic_mode)
          {
#ifdef USE_MPI
            uint64_t inc = static_cast<uint64_t>(dyn_batch), s = 0;
            MPI_Fetch_and_op(&inc, &s, MPI_UINT64_T, 0, 0, MPI_SUM, dyn_win);
            MPI_Win_flush(0, dyn_win);
            if (static_cast<std::size_t>(s) < my_quads.size())
            {
              base = static_cast<std::size_t>(s);
              stop = std::min(base + dyn_batch, my_quads.size());
              have_work = 1;
            }
#endif
          }
          else if (next_lo < my_quads.size())
          {
            base = next_lo;
            const std::size_t min_batch =
                std::min<std::size_t>(static_cast<std::size_t>(nthreads),
                                      std::max<std::size_t>(1, flush_chunk));
            const std::size_t max_batch = std::max<std::size_t>(min_batch, 256);
            std::size_t target =
                std::max<std::size_t>(1, flush_chunk / est_cands_per_quad);
            target = std::clamp<std::size_t>(target, min_batch, max_batch);
            stop = std::min(base + target, my_quads.size());
            next_lo = stop;
            have_work = 1;
          }
        } // implicit barrier + copyprivate broadcast

        if (!have_work) break;

        // Compute this batch of shell quadruples in parallel across threads.
        // Candidates are generated lazily per shell quadruple and destroyed
        // immediately after contraction.
#pragma omp for schedule(dynamic, 1)
        for (std::size_t k = base; k < stop; ++k)
        {
          const std::size_t iq = my_quads[k];
          jscheme::ShellQuadTask local_task = tasks[iq];
          populate_jscheme_task(local_task);
          if (local_task.candidates.empty()) continue;
          ++tl_stats[tid].n_shell_quads;
          tl_stats[tid].n_candidates += local_task.candidates.size();
          jscheme::process_shell_quad(
              std::move(local_task), *provider, cfg, tl_batch[tid],
              tl_stats[tid]);
        } // implicit barrier: batch fully computed before flush

        // One thread flushes this batch to the rank file and frees all memory.
#pragma omp single
        {
          for (int t = 0; t < nthreads; ++t)
          {
            for (const auto& tensor : tl_batch[t])
            {
              const bool kept = !tensor.LLSSTTstrengths().empty();
              if (discovery) log_discovery(tensor, mpi_rank);
              if (kept)
              {
                tensor.writeBinary(rf);
                ++n_written;
              }
            }
            if (tl_batch[t].capacity() > 4096)
              U3xU4::MultiShellTensors_phys().swap(tl_batch[t]);
            else
              tl_batch[t].clear();
          }

          std::size_t total_cands_now = 0;
          for (int t = 0; t < nthreads; ++t)
            total_cands_now += tl_stats[t].n_candidates;
          const std::size_t batch_cands = total_cands_now - cands_done;
          cands_done = total_cands_now;
          const std::size_t batch_quads = stop - base;
          quads_done += batch_quads;
          if (batch_quads > 0)
          {
            est_cands_per_quad =
                std::max<std::size_t>(1, (batch_cands + batch_quads - 1) /
                                             batch_quads);
          }

          trim_heap();

          ++chunk_no;
          double coeff_freed_gb = -1.0;
          if (coeff_clear_n && (chunk_no % coeff_clear_n == 0))
          {
            const double r0 = rss_now_gb();
            u3::clear();
            u4::clear();
            trim_heap();
            coeff_freed_gb = r0 - rss_now_gb();
          }

          if (memlog)
          {
            std::cerr << "[MEM] Rank " << mpi_rank << " @ " << quads_done
                      << " / " << my_quads.size() << " quads (" << n_written
                      << " written): rss=" << rss_now_gb()
                      << " peak=" << rss_peak_gb()
                      << " GB  coeff_freed=" << coeff_freed_gb << " GB"
                      << std::endl;
          }
        } // implicit barrier before next batch
      }

      sam::finalize_thread();
    }

    const double wall_expand = wall_now() - t_exp0;

#ifdef USE_MPI
    if (dynamic_mode)
    {
      MPI_Win_unlock_all(dyn_win);
      MPI_Win_free(&dyn_win);
      if (dyn_counter) MPI_Free_mem(dyn_counter);
    }
#endif

    if (!rf)
      throw std::runtime_error("Write failed on rank file: " + rank_filename);
    rf.seekp(count_pos);
    utils::writeBinary(rf, n_written);
    rf.close();
    std::cerr << "[" << tag << "] Rank " << mpi_rank << ": rank file closed OK ("
              << n_written << " tensors)" << std::endl;

    if (profile)
    {
      jscheme::ProfileStats stats;
      for (int t = 0; t < nthreads; ++t) stats += tl_stats[t];
      jscheme::print_profile(std::cerr, stats, wall_now() - wall_start,
                             wall_enum, wall_expand, mpi_rank);
    }
  }

  // ---------------------------------------------------------------------------
  // Legacy TwoBodyMultiShellTensor expansion (kept intact for existing tests
  // and tutorials; uses SSTDecomp_phys_db and m-scheme setTensorStrength)
  // ---------------------------------------------------------------------------

#define RESTRICT_WITH_NMAX
#define RESTRICT_JJ // only used in expand_old()
  U3xU4::TwoBodyMultiShellTensors TwoBodyOperator::expand_old()
  {
    load_tbme_if_needed();

    U3xU4::TwoBodyMultiShellTensors tensors;

#ifdef RESTRICT_WITH_NMAX
    auto [all_na_nb_nc_nd, all_inverse, all_phase] =
        GenerateAllCombinationsHOShells(Nmax_, valenceShell_, maxShell_);
#else
    auto [all_na_nb_nc_nd, all_inverse, all_phase] =
        GenerateAllCombinationsHOShells(maxShell_);
#endif

    // Shared cache of single-shell tensor decompositions (thread-safe)
    U3xU4::SSTDecomp_phys_db decompdb(maxShell_);

    for (std::size_t i = 0; i < all_na_nb_nc_nd.size(); i++)
    {
      auto groups_ns = group_same_shell(all_na_nb_nc_nd[i]);
      std::vector<U3xU4::SingleShellTensors> Gammas_lists;
      for (const auto& g : groups_ns)
      {
        auto Gammas = U3xU4::GenerateSingleShellTensors(
            std::get<0>(g), std::get<1>(g), std::get<2>(g));
        Gammas_lists.push_back(std::move(Gammas));
      }

      std::vector<U3xU4::CouplingPath> all_results;
      U3xU4::GenerateMultiShellTensors(
          Gammas_lists, 0, {}, {}, {}, {}, all_results);

      for (const auto& [Gammas, Omegas] : all_results)
      {
        if (Gammas.size() > 1)
        {
          for (const auto& Gamma : Gammas)
            assert(Gamma.rho0max() == 1 && Gamma.eta0max() == 1);
        }

        U3xU4::irreps coupled_irreps;
        int Rhomax = 1, Etamax = 1;
        for (const auto& Omega : Omegas)
        {
          coupled_irreps.push_back(Omega.u3u4());
          Rhomax = Omega.rhomax();
          Etamax = Omega.etamax();
        }

        u3::physicalvectors pv3s;
        u4::physicalvectors pv4s;
        if (coupled_irreps.empty())
        {
          pv3s = u3::physicalBasis(Gammas[0].u3());
          pv4s = u4::physicalBasis(Gammas[0].u4());
        }
        else
        {
          pv3s = u3::physicalBasis(coupled_irreps.back().u3());
          pv4s = u4::physicalBasis(coupled_irreps.back().u4());
        }

        for (const auto& pv3 : pv3s)
        {
          int kappa0 = pv3.kappa(), LL0 = 2 * pv3.L();

          for (const auto& pv4 : pv4s)
          {
            int zeta0 = pv4.zeta(), SS0 = pv4.SS(), TT0 = pv4.TT();

            if (TT() >= 0 && TT() != TT0) continue;

#ifdef RESTRICT_JJ
            if (JJ() < std::fabs(LL0 - SS0) || JJ() > (LL0 + SS0)) continue;

            U3xU4::TwoBodyMultiShellTensor tensor(
                Gammas, coupled_irreps,
                coupled_irreps.empty() ? Gammas[0].rho0max() : Rhomax,
                coupled_irreps.empty() ? Gammas[0].eta0max() : Etamax,
                kappa0, LL0, zeta0, SS0, TT0, MMT_, JJ_, MMJ_, {}, HO_labels_);

            bool ignore = setTensorStrength(
                tensor, all_inverse[i], all_phase[i], decompdb);
            if (!ignore) tensors.push_back(std::move(tensor));
#else
            for (int JJ0 = std::abs(LL0 - SS0); JJ0 <= LL0 + SS0; JJ0 += 2)
            {
              U3xU4::TwoBodyMultiShellTensor tensor(
                  Gammas, coupled_irreps,
                  coupled_irreps.empty() ? Gammas[0].rho0max() : Rhomax,
                  coupled_irreps.empty() ? Gammas[0].eta0max() : Etamax,
                  kappa0, LL0, zeta0, SS0, TT0, MMT_, JJ0, MMJ_, {}, HO_labels_);

              bool ignore = setTensorStrength(
                  tensor, all_inverse[i], all_phase[i], decompdb);
              if (!ignore) tensors.push_back(std::move(tensor));
            }
#endif
          }
        }
      }
    }

    decompdb.finalize();
    release_tbme();
    return tensors;
  }

  // ---------------------------------------------------------------------------
  // Production OpenMP expansion: expand_new / expand_exist
  // ---------------------------------------------------------------------------

  U3xU4::MultiShellTensors_phys TwoBodyOperator::expand_new()
  {
    if (valenceShell_ > 0)
      throw std::runtime_error("Set valenceShell to 0 for reusability");

    const double t_start = wall_now();
    const bool discovery = (std::getenv("SAM_EXPAND_DISCOVERY") != nullptr);
    const bool profile = (std::getenv("SAM_EXPAND_PROFILE") != nullptr);

    load_tbme_if_needed();

#ifdef RESTRICT_WITH_NMAX
    auto [all_na_nb_nc_nd, all_inverse, all_phase] =
        GenerateAllCombinationsHOShells(Nmax_, valenceShell_, maxShell_);
#else
    auto [all_na_nb_nc_nd, all_inverse, all_phase] =
        GenerateAllCombinationsHOShells(maxShell_);
#endif

    auto tasks = build_jscheme_tasks(all_na_nb_nc_nd, all_inverse, all_phase);
    { decltype(all_na_nb_nc_nd)().swap(all_na_nb_nc_nd); }
    { decltype(all_inverse)().swap(all_inverse); }
    { decltype(all_phase)().swap(all_phase); }
    const double wall_enum = wall_now() - t_start;

    U3xU4::MultiShellTensors_phys tensors_final;
    run_jscheme_openmp(tasks, discovery, profile, t_start, wall_enum,
                       tensors_final);

    tasks.clear();
    tasks.shrink_to_fit();
    release_tbme();
    sam::clear();

    return tensors_final;
  }

  void TwoBodyOperator::expand_exist(int Nmax_old, int maxShell_old,
                                     U3xU4::MultiShellTensors_phys& tensors)
  {
    const double t_start = wall_now();
    const bool discovery = (std::getenv("SAM_EXPAND_DISCOVERY") != nullptr);
    const bool profile = (std::getenv("SAM_EXPAND_PROFILE") != nullptr);

    load_tbme_if_needed();

#ifdef RESTRICT_WITH_NMAX
    auto [all_na_nb_nc_nd, all_inverse, all_phase] =
        GenerateAllCombinationsHOShells(Nmax_, valenceShell_, maxShell_,
                                        Nmax_old, maxShell_old);
#else
    auto [all_na_nb_nc_nd, all_inverse, all_phase] =
        GenerateAllCombinationsHOShells(maxShell_);
#endif

    auto tasks = build_jscheme_tasks(all_na_nb_nc_nd, all_inverse, all_phase);
    { decltype(all_na_nb_nc_nd)().swap(all_na_nb_nc_nd); }
    { decltype(all_inverse)().swap(all_inverse); }
    { decltype(all_phase)().swap(all_phase); }
    const double wall_enum = wall_now() - t_start;

    run_jscheme_openmp(tasks, discovery, profile, t_start, wall_enum, tensors);

    tasks.clear();
    tasks.shrink_to_fit();
    release_tbme();
    sam::clear();
  }

  // ---------------------------------------------------------------------------
  // Production hybrid MPI + OpenMP expansion: expand_new_MPI / expand_exist_MPI
  // ---------------------------------------------------------------------------

  U3xU4::MultiShellTensors_phys
  TwoBodyOperator::expand_new_MPI(const std::string& filename)
  {
    sam::require_writable(filename);

    if (valenceShell_ > 0)
      throw std::runtime_error("Set valenceShell to 0 for reusability");

    int mpi_rank = 0, mpi_size = 1;
#ifdef USE_MPI
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);
#endif

    const double t_start = wall_now();
    const bool discovery = (std::getenv("SAM_EXPAND_DISCOVERY") != nullptr);
    const bool profile = (std::getenv("SAM_EXPAND_PROFILE") != nullptr);

    load_tbme_if_needed();

#ifdef RESTRICT_WITH_NMAX
    auto [all_na_nb_nc_nd, all_inverse, all_phase] =
        GenerateAllCombinationsHOShells(Nmax_, valenceShell_, maxShell_);
#else
    auto [all_na_nb_nc_nd, all_inverse, all_phase] =
        GenerateAllCombinationsHOShells(maxShell_);
#endif

    auto tasks = build_jscheme_tasks(all_na_nb_nc_nd, all_inverse, all_phase);
    { decltype(all_na_nb_nc_nd)().swap(all_na_nb_nc_nd); }
    { decltype(all_inverse)().swap(all_inverse); }
    { decltype(all_phase)().swap(all_phase); }
    const double wall_enum = wall_now() - t_start;

    run_jscheme_mpi_to_rankfile(tasks, filename, "expand_new",
                                discovery, profile, t_start, wall_enum);

    tasks.clear();
    tasks.shrink_to_fit();
    release_tbme();
    sam::clear();

    std::cerr << "[expand_new] Rank " << mpi_rank
              << ": tensors freed, entering barrier" << std::endl;
#ifdef USE_MPI
    MPI_Barrier(MPI_COMM_WORLD);
#endif
    std::cerr << "[expand_new] Rank " << mpi_rank << ": past write barrier"
              << std::endl;

    // Rank 0 streaming merge: raw byte copy, O(1) tensor memory.
    if (mpi_rank == 0)
    {
      std::ofstream out(filename, std::ios::binary);
      if (!out)
        throw std::runtime_error("Failed to open output file: " + filename);
      utils::writeBinary(out, maxShell_);
      const auto count_pos = out.tellp();
      std::size_t placeholder = 0;
      utils::writeBinary(out, placeholder);
      std::cerr << "[expand_new] Rank 0: header written, streaming rank files"
                << std::endl;

      std::size_t total_tensors = 0;
      for (int r = 0; r < mpi_size; ++r)
      {
        const std::string rf_name = filename + ".rank_" + std::to_string(r);
        std::cerr << "[expand_new] Rank 0: streaming rank file " << r
                  << std::endl;
        std::ifstream rf(rf_name, std::ios::binary);
        std::size_t n = 0;
        utils::readBinary(rf, n);
        std::cerr << "[expand_new] Rank 0: rank " << r << " has " << n
                  << " tensors" << std::endl;
        total_tensors += n;
        if (n > 0) // rdbuf() sets failbit on 0-byte extraction
        {
          out << rf.rdbuf();
          if (!out)
          {
            throw std::runtime_error(
                "Write failed after streaming rank file " + rf_name);
          }
        }
        rf.close();
        std::remove(rf_name.c_str());
        std::cerr << "[expand_new] Rank 0: rank file " << r
                  << " streamed and removed" << std::endl;
      }

      total_tensors += fold_done_dir(out, "expand_new");

      out.seekp(count_pos);
      utils::writeBinary(out, total_tensors);
      out.close();
      std::cerr << "[expand_new] Rank 0: merged " << total_tensors
                << " tensors into " << filename << std::endl;
    }

    std::cerr << "[expand_new] Rank " << mpi_rank << ": entering final barrier"
              << std::endl;
#ifdef USE_MPI
    MPI_Barrier(MPI_COMM_WORLD);
#endif
    std::cerr << "[expand_new] Rank " << mpi_rank
              << ": past final barrier, starting final read" << std::endl;

    if (std::getenv("SAM_EXPAND_WRITE_ONLY"))
    {
      std::cerr << "[expand_new] Rank " << mpi_rank
                << ": WRITE_ONLY -- skipping final read-back" << std::endl;
      return U3xU4::MultiShellTensors_phys{};
    }

    std::ifstream s(filename, std::ios::binary);
    if (!s)
      throw std::runtime_error("Failed to open for final read: " + filename);

    HO::qn_t maxShell = 0;
    utils::readBinary(s, maxShell);

    std::size_t n_tensors = 0;
    utils::readBinary(s, n_tensors);
    std::cerr << "[expand_new] Rank " << mpi_rank << ": final read expects "
              << n_tensors << " tensors" << std::endl;

    U3xU4::MultiShellTensors_phys tensors;
    tensors.reserve(n_tensors);

    for (std::size_t i = 0; i < n_tensors; ++i)
    {
      U3xU4::MultiShellTensor_phys tensor(HO_labels_);
      tensor.readBinary(s);
      tensors.push_back(std::move(tensor));
      if ((i + 1) % 1000 == 0 || i + 1 == n_tensors)
      {
        std::cerr << "[expand_new] Rank " << mpi_rank << ": read tensor "
                  << (i + 1) << " / " << n_tensors << std::endl;
      }
    }

    std::cerr << "[expand_new] Rank " << mpi_rank << ": final read done"
              << std::endl;
    return tensors;
  }

  void TwoBodyOperator::expand_exist_MPI(const std::string& filename,
                                         int Nmax_old, int maxShell_old)
  {
    sam::require_writable(filename);

    if (valenceShell_ > 0)
      throw std::runtime_error("Set valenceShell to 0 for reusability");

    int mpi_rank = 0, mpi_size = 1;
#ifdef USE_MPI
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);
#endif

    const double t_start = wall_now();
    const bool discovery = (std::getenv("SAM_EXPAND_DISCOVERY") != nullptr);
    const bool profile = (std::getenv("SAM_EXPAND_PROFILE") != nullptr);

    load_tbme_if_needed();

#ifdef RESTRICT_WITH_NMAX
    auto [all_na_nb_nc_nd, all_inverse, all_phase] =
        GenerateAllCombinationsHOShells(Nmax_, valenceShell_, maxShell_,
                                        Nmax_old, maxShell_old);
#else
    auto [all_na_nb_nc_nd, all_inverse, all_phase] =
        GenerateAllCombinationsHOShells(maxShell_);
#endif

    auto tasks = build_jscheme_tasks(all_na_nb_nc_nd, all_inverse, all_phase);
    { decltype(all_na_nb_nc_nd)().swap(all_na_nb_nc_nd); }
    { decltype(all_inverse)().swap(all_inverse); }
    { decltype(all_phase)().swap(all_phase); }
    const double wall_enum = wall_now() - t_start;

    run_jscheme_mpi_to_rankfile(tasks, filename, "expand_exist",
                                discovery, profile, t_start, wall_enum);

    tasks.clear();
    tasks.shrink_to_fit();
    release_tbme();
    sam::clear();

    std::cerr << "[expand_exist] Rank " << mpi_rank
              << ": tensors freed, entering barrier" << std::endl;
#ifdef USE_MPI
    MPI_Barrier(MPI_COMM_WORLD);
#endif
    std::cerr << "[expand_exist] Rank " << mpi_rank << ": past write barrier"
              << std::endl;

    // Rank 0 raw-byte append to existing binary file + header patch.
    if (mpi_rank == 0)
    {
      std::cerr << "[expand_exist] Rank 0: opening existing file " << filename
                << std::endl;
      std::fstream f(filename, std::ios::in | std::ios::out | std::ios::binary);
      if (!f) throw std::runtime_error("Failed to open: " + filename);

      const auto maxShell_pos = f.tellg(); // byte 0: maxShell_
      HO::qn_t maxShell = 0;
      utils::readBinary(f, maxShell);
      std::size_t n_tensors_prev = 0;
      utils::readBinary(f, n_tensors_prev);
      std::cerr << "[expand_exist] Rank 0: existing file has "
                << n_tensors_prev << " tensors (maxShell "
                << static_cast<int>(maxShell) << " -> "
                << static_cast<int>(maxShell_) << "), seeking to end"
                << std::endl;

      f.seekp(0, std::ios::end);
      std::size_t n_new = 0;
      for (int r = 0; r < mpi_size; ++r)
      {
        const std::string rf_name = filename + ".rank_" + std::to_string(r);
        std::cerr << "[expand_exist] Rank 0: appending rank file " << r
                  << std::endl;
        std::ifstream rf(rf_name, std::ios::binary);
        std::size_t n = 0;
        utils::readBinary(rf, n);
        std::cerr << "[expand_exist] Rank 0: rank " << r << " has " << n
                  << " tensors" << std::endl;
        n_new += n;
        if (n > 0)
        {
          f << rf.rdbuf();
          if (!f)
          {
            throw std::runtime_error(
                "Write failed after appending rank file " + rf_name);
          }
        }
        rf.close();
        std::remove(rf_name.c_str());
        std::cerr << "[expand_exist] Rank 0: rank file " << r
                  << " appended and removed" << std::endl;
      }

      n_new += fold_done_dir(f, "expand_exist");

      const std::size_t total = n_tensors_prev + n_new;
      std::cerr << "[expand_exist] Rank 0: updating header (maxShell="
                << static_cast<int>(maxShell_) << ", n_tensors=" << total << ")"
                << std::endl;
      f.seekp(maxShell_pos);
      utils::writeBinary(f, maxShell_);
      utils::writeBinary(f, total);
      f.close();

      std::cerr << "[expand_exist] Rank 0: appended " << n_new
                << " tensors, total = " << total << std::endl;
    }

    std::cerr << "[expand_exist] Rank " << mpi_rank
              << ": entering final barrier" << std::endl;
#ifdef USE_MPI
    MPI_Barrier(MPI_COMM_WORLD);
#endif
    std::cerr << "[expand_exist] Rank " << mpi_rank << ": past final barrier"
              << std::endl;
  }

  // ---------------------------------------------------------------------------
  // Strength scaling & binary expansion loader
  // ---------------------------------------------------------------------------

  void TwoBodyOperator::scaleStrengths(
      U3xU4::MultiShellTensors_phys& tensors) const
  {
    if (!on_the_fly) return;
    if (name_ == "Kinetic")
      for (auto& t : tensors)
        t.enhanceStrengths(static_cast<double>(hw_) / 20.0);
    else if (name_ == "Rrel")
      for (auto& t : tensors)
        t.enhanceStrengths(20.0 / static_cast<double>(hw_));
  }

  U3xU4::MultiShellTensors_phys TwoBodyOperator::expand()
  {
    std::string base_dir = dirname() + "/Expansion";
    std::filesystem::create_directories(base_dir);

    std::string filename = base_dir + "/" + name_ + "_hw";
    if (on_the_fly)
      filename += "20";
    else
      filename += std::to_string(static_cast<int>(hw_));

    // If this file exists, return immediately.
    if (std::filesystem::exists(filename))
    {
#ifdef USE_MPI
      return readBinary_MPI(filename); // rescales internally
#else
      return readBinary(filename); // rescales internally
#endif
    }

    sam::throw_missing_expansion(filename, name_, maxShell_ + valenceShell_,
                                 "TwoBodyOperatorJT");
  }

} // namespace JT
