// Rectangular (two-basis, non-symmetric) CSR matrix-element builder.
//
// Builds the transition matrix (bras_dim x kets_dim) into a memory-lean,
// block-distributed utils::CSRMatrix using:
//   - terminal-irrep block assignment across MPI ranks;
//   - disjoint term_bra row-owner groups for race-free OpenMP direct writes;
//   - zero-copy UnifiedShareGammas, SingleRmeThreadCache, and block-local
//     WBlockCache (direct dot product for M = 1, Eigen GEMM for M > 1).

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <map>
#include <tuple>
#include <utility>
#include <vector>

#include <matrix.h>
#include <so3Coeffs/SO3_CGC.h>
#include <so3Coeffs/SO3_Fano.h>

#include <U3SO3xU3SO3.h>
#include <U4SU2SU2xU4SU2SU2.h>

#include <U3xU4ManyNucleonBasis.h>
#include <U3xU4MultiShellTensors.h>
#include <U3xU4MultiShellTensorsME_helpers.h>
#include <U3xU4MultiShellTensorsME_wcache.h>
#include <U3xU4UnifiedShareGammas.h>
#include <sam.h>

namespace U3xU4
{
  template <typename TensorType>
  utils::CSRMatrix MatrixElements_CSR(
      const std::vector<TensorType>& tensors,
      const U3xU4::ManyNucleonBasis& bras,
      const U3xU4::ManyNucleonBasis& kets,
      const U3xU4::Table_gelfand& gelfand_labels)
  {
    auto& cgcs = utils::cgcs();
    auto& racah9 = utils::fanos();
    auto& wigU3SO3db = u3::wigU3SO3db();
    auto& wigU4SU2SU2db = u4::wigU4SU2SU2db();

    // Bra basis metadata.
    const auto bras_irreps = bras.irreps();
    const auto bras_dim = bras.dim();
    const auto& bras_labels = bras.decomposition();
    const auto bras_JJ = bras.JJ();
    const auto bras_MMJ = bras_JJ;
    const auto bras_MMT = bras.MMT();

    // Ket basis metadata.
    const auto kets_irreps = kets.irreps();
    const auto kets_dim = kets.dim();
    const auto& kets_labels = kets.decomposition();
    const auto kets_JJ = kets.JJ();
    const auto kets_MMJ = kets_JJ;
    const auto kets_MMT = kets.MMT();

    auto make_empty = [&]()
    {
      utils::CSRMatrix mat(bras_dim, kets_dim);
      mat.finalize();
      return mat;
    };

    if (tensors.empty()) return make_empty();

    // All tensors share J, MJ, MT (T may vary).
    const auto JJ_opt = tensors[0].JJ();
    const auto MMJ_opt = tensors[0].MMJ();
    assert(MMJ_opt == 0);
    const auto MMT_opt = tensors[0].MMT();

    const auto MMJ = std::min(bras_MMJ, kets_MMJ);
    const auto cgcJ = cgcs.get({kets_JJ, JJ_opt, bras_JJ, MMJ, MMJ_opt, MMJ});
    if (std::fabs(cgcJ) == 0.0) return make_empty();

#ifdef USE_MPI
    int mpi_rank = 0, mpi_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);
#endif

    // ---------------- PREPARATION PHASE (identical across ranks) -------------
    auto start = std::chrono::high_resolution_clock::now();
    const auto tensor_shell_info = precompute_tensor_shell_info(tensors);
    std::vector<std::vector<size_t>> connected_tensors;
    std::vector<std::tuple<size_t, size_t, size_t>> connected_irreps;

    // (I) Flatten all (bra_dist, ket_dist) pairs.
    std::vector<std::pair<size_t, size_t>> dist_pairs;
    for (size_t b = 0; b < bras.n_distributions(); ++b)
      for (size_t k = 0; k < kets.n_distributions(); ++k)
        dist_pairs.push_back({b, k});

    // (II) Per-distribution-pair hit buffer.
    struct GammaResult
    {
      std::vector<size_t> tensors2;
      std::vector<std::pair<size_t, size_t>> irrep_pairs;
    };
    std::vector<std::vector<GammaResult>> all_results(dist_pairs.size());

    // (III) Filter connected tensors and irrep pairs in parallel.
#pragma omp parallel for schedule(dynamic)
    for (size_t p = 0; p < dist_pairs.size(); ++p)
    {
      auto [bra_dist_id, ket_dist_id] = dist_pairs[p];

      auto bra_dist = bras.distribution(bra_dist_id);
      const auto& bra_gamma_irreps_ids = bras.group_dists[bra_dist_id];
      auto bra_dist_to_gamma = map_by_positive_order(bra_dist);

      auto ket_dist = kets.distribution(ket_dist_id);
      const auto& ket_gamma_irreps_ids = kets.group_dists[ket_dist_id];
      auto ket_dist_to_gamma = map_by_positive_order(ket_dist);

      // Particle conservation across every HO shell (bra and ket may differ in
      // shell count when Q0 differs across charge-changing transitions).
      auto all_shells_particles = [&](const auto& tensor)
      {
        const size_t max_shells = std::max(ket_dist.size(), bra_dist.size());
        std::vector<int> delta(max_shells, 0);

        for (const auto& G : tensor.Gammas())
        {
          const size_t n = G.shell();
          if (n >= max_shells) return false;
          delta[n] += G.num_ads() - G.num_ats();
          const int ket_occ = (n < ket_dist.size()) ? ket_dist[n] : 0;
          if (ket_occ < G.num_ats()) return false;
        }

        for (size_t n = 0; n < max_shells; ++n)
        {
          const int ket_occ = (n < ket_dist.size()) ? ket_dist[n] : 0;
          const int bra_occ = (n < bra_dist.size()) ? bra_dist[n] : 0;
          if (ket_occ + delta[n] != bra_occ) return false;
        }
        return true;
      };

      std::vector<size_t> tensors1;
      tensors1.reserve(100);
      for (size_t i = 0; i < tensors.size(); ++i)
        if (all_shells_particles(tensors[i])) tensors1.push_back(i);
      if (tensors1.empty()) continue;

      for (const auto& [bra_gamma_id, bra_irrep_ids] : bra_gamma_irreps_ids)
      {
        auto bra_gamma = bras.gamma(bra_gamma_id);

        for (const auto& [ket_gamma_id, ket_irrep_ids] : ket_gamma_irreps_ids)
        {
          auto ket_gamma = kets.gamma(ket_gamma_id);
          const uint32_t diff_shell_mask = compute_diff_shell_mask(
              bra_dist_to_gamma, bra_gamma, ket_dist_to_gamma, ket_gamma);

          auto single_shell_coupling = [&](const auto& G)
          {
            auto n = G.shell();
            su3::irrep i3, f3;
            u4::irrep i4, f4;
            if (n < bra_dist_to_gamma.size() && bra_dist_to_gamma[n] >= 0)
            {
              f3 = bra_gamma[bra_dist_to_gamma[n]].su3;
              f4 = bra_gamma[bra_dist_to_gamma[n]].u4;
            }
            if (n < ket_dist_to_gamma.size() && ket_dist_to_gamma[n] >= 0)
            {
              i3 = ket_gamma[ket_dist_to_gamma[n]].su3;
              i4 = ket_gamma[ket_dist_to_gamma[n]].u4;
            }
            return u3::Rho(i3, G.u3(), f3) > 0 && u4::Eta(i4, G.u4(), f4) > 0;
          };

          auto all_shells_coupling = [&](const auto& tensor)
          {
            return std::all_of(tensor.Gammas().begin(), tensor.Gammas().end(),
                               single_shell_coupling);
          };

          std::vector<size_t> tensors2;
          tensors2.reserve(100);
          for (const auto& i : tensors1)
          {
            if ((tensor_shell_info.shell_mask[i] & diff_shell_mask) !=
                diff_shell_mask)
              continue;
            if (all_shells_coupling(tensors[i])) tensors2.push_back(i);
          }
          if (tensors2.empty()) continue;

          std::vector<std::pair<size_t, size_t>> irrep_pairs;
          for (const auto& bra_id : bra_irrep_ids)
            for (const auto& ket_id : ket_irrep_ids)
              irrep_pairs.push_back({bra_id, ket_id});

          all_results[p].push_back({std::move(tensors2), std::move(irrep_pairs)});
        }
      }
    }

    // (IV) Serial assembly + MPI terminal-irrep block distribution (LPT).
    auto make_term = [](const auto& db)
    {
      std::vector<std::array<int16_t, 5>> term(db.size());
      for (size_t id = 0; id < term.size(); ++id)
      {
        auto ir = db[id];
        const U3xU4::irrep& t =
            ir.omega.empty() ? ir.gamma[0].u3u4() : ir.omega.back().u3u4();
        term[id] = {static_cast<int16_t>(t.lam()), static_cast<int16_t>(t.mu()),
                    static_cast<int16_t>(t.P1()), static_cast<int16_t>(t.P2()),
                    static_cast<int16_t>(t.P3())};
      }
      return term;
    };
    const auto term_bra = make_term(bras_irreps);
#ifdef USE_MPI
    const auto term_ket = make_term(kets_irreps);
    auto block_key = [&](size_t bra_id, size_t ket_id)
    {
      std::array<int16_t, 10> k;
      const auto& b = term_bra[bra_id];
      const auto& q = term_ket[ket_id];
      for (int z = 0; z < 5; ++z) { k[z] = b[z]; k[z + 5] = q[z]; }
      return k;
    };
#endif

    struct WorkItem { size_t p_idx, r_idx, cost; };
    std::vector<WorkItem> work_items;
    for (size_t p = 0; p < dist_pairs.size(); ++p)
    {
      for (size_t r = 0; r < all_results[p].size(); ++r)
      {
        auto& res = all_results[p][r];
        size_t cost = 0;
        for (auto& [bra_id, ket_id] : res.irrep_pairs)
        {
          const auto& bl = bras_labels[bra_id];
          const size_t bd = bl.back()[5] + bl.back()[0] * bl.back()[2];
          const auto& kl = kets_labels[ket_id];
          const size_t kd = kl.back()[5] + kl.back()[0] * kl.back()[2];
          cost += bd * kd;
        }
        cost += res.tensors2.size() * res.irrep_pairs.size();
        work_items.push_back({p, r, cost});
      }
    }
    dist_pairs.clear();
    dist_pairs.shrink_to_fit();

    std::sort(work_items.begin(), work_items.end(),
              [](const auto& a, const auto& b) { return a.cost > b.cost; });

#ifdef USE_MPI
    std::map<std::array<int16_t, 10>, int> block_rank;
    int next_block_rank = 0;
#endif

    for (auto& item : work_items)
    {
      auto& res = all_results[item.p_idx][item.r_idx];
      bool tensors2_added = false;
      size_t local_tensors2_id = 0;

      for (auto& [bra_id, ket_id] : res.irrep_pairs)
      {
#ifdef USE_MPI
        auto bk = block_key(bra_id, ket_id);
        auto it = block_rank.find(bk);
        int owner;
        if (it == block_rank.end())
        {
          owner = next_block_rank;
          block_rank.emplace(bk, owner);
          next_block_rank = (next_block_rank + 1) % mpi_size;
        }
        else owner = it->second;
        if (owner == mpi_rank)
#endif
        {
          if (!tensors2_added)
          {
            local_tensors2_id = connected_tensors.size();
            connected_tensors.push_back(std::move(res.tensors2));
            tensors2_added = true;
          }
          connected_irreps.emplace_back(bra_id, ket_id, local_tensors2_id);
        }
      }
    }

    work_items.clear();
    work_items.shrink_to_fit();
    all_results.clear();
    all_results.shrink_to_fit();

    auto block_id_of_ci =
        reorder_into_blocks(connected_irreps, connected_tensors,
                            bras_irreps, kets_irreps, tensors);

    // Disjoint term_bra row-owner groups for race-free direct writes to global.
    std::vector<size_t> group_start;
    for (size_t ci = 0; ci < connected_irreps.size(); ++ci)
      if (ci == 0 ||
          term_bra[std::get<0>(connected_irreps[ci])] !=
          term_bra[std::get<0>(connected_irreps[ci - 1])])
        group_start.push_back(ci);
    group_start.push_back(connected_irreps.size());

    const size_t n_groups = group_start.empty() ? 0 : group_start.size() - 1;
    std::vector<size_t> group_order(n_groups);
    for (size_t g = 0; g < n_groups; ++g) group_order[g] = g;
    std::sort(group_order.begin(), group_order.end(), [&](size_t a, size_t b)
    { return (group_start[a + 1] - group_start[a]) >
             (group_start[b + 1] - group_start[b]); });

    const auto bras_label_ids = make_label_ids(bras_labels);
    const auto kets_label_ids = make_label_ids(kets_labels);

    auto end = std::chrono::high_resolution_clock::now();
    auto elapsed =
        std::chrono::duration_cast<std::chrono::duration<double>>(end - start);
#ifdef USE_MPI
    std::cerr << "Matrix elements preparation time: " << elapsed.count() / 60
              << "min on rank " << mpi_rank << std::endl;
    std::cerr << "Number of connected irreps on rank " << mpi_rank
              << ": " << connected_irreps.size() << std::endl;
#else
    std::cout << "Matrix elements preparation time: " << elapsed.count() / 60
              << "min" << std::endl;
    std::cout << "Number of connected irreps: " << connected_irreps.size()
              << std::endl;
#endif

    // ---------------- COMPUTE PHASE ------------------------------------------
    utils::CSRMatrix global(bras_dim, kets_dim);
    U3xU4::RME_db RMEdb(std::max(bras.maxShell(), kets.maxShell()));

#ifdef TIME_ASSEMBLY
    auto _asm_compute0 = std::chrono::high_resolution_clock::now();
    for (auto& _p : g_asm_prof) _p = AsmProf{};
#endif

#ifdef USE_OPENMP
#pragma omp parallel
    {
      sam::initialize_thread();
#endif
      U3xU4::WBlockCache w_cache;
      U3xU4::SingleRmeThreadCache single_rme_cache;
      U3xU4::IrrepUnifier iu;
      U3xU4::UnifiedShareGammas uT_view;
      std::vector<sam::RME> RMEs_buf;
      std::vector<double> MEs;
      size_t cached_bra_id = static_cast<size_t>(-1);
      ManyNucleonBasis::Irrep bra;
      size_t bra_amax = 0;
      size_t bra_offset = 0;
      size_t bra_dim = 0;

#pragma omp for schedule(dynamic, 1)
      for (size_t gi = 0; gi < n_groups; ++gi)
      {
        const size_t grp = group_order[gi];
        for (size_t ci = group_start[grp]; ci < group_start[grp + 1]; ++ci)
        {
          const auto bra_id = std::get<0>(connected_irreps[ci]);
          const auto ket_id = std::get<1>(connected_irreps[ci]);
          const auto connected_tensors_id = std::get<2>(connected_irreps[ci]);

          g_asm_block = block_id_of_ci[ci];
          w_cache.set_block(g_asm_block);

          const auto& tensors2 = connected_tensors[connected_tensors_id];

          const auto& bra_labels = bras_labels[bra_id];
          if (bra_id != cached_bra_id)
          {
            bra = bras_irreps[bra_id];
            bra_amax = bra.alphamax();
            bra_offset = bras_irreps.offset(bra_id);
            bra_dim = bra_labels.back()[5] +
                      bra_labels.back()[0] * bra_labels.back()[2];
            cached_bra_id = bra_id;
          }

          const auto ket = kets_irreps[ket_id];
          const size_t ket_amax = ket.alphamax();
          const auto ket_offset = kets_irreps.offset(ket_id);
          const auto& ket_labels = kets_labels[ket_id];
          const size_t ket_dim =
              ket_labels.back()[5] + ket_labels.back()[0] * ket_labels.back()[2];

          const auto& [ubra, uket] = iu.unify(bra, ket);
          const uint8_t max_first_shell = compute_max_first_shell(ubra, uket);
          const auto& ket_irr = ubra.omega.empty()
                                    ? uket.gamma[0].u3u4()
                                    : uket.omega.back().u3u4();
          const auto& bra_irr = ubra.omega.empty()
                                    ? ubra.gamma[0].u3u4()
                                    : ubra.omega.back().u3u4();

          const size_t R = bra_amax * bra_dim;
          const size_t C = ket_amax * ket_dim;
          MEs.assign(R * C, 0.0);

          accumulate_pair_tensors(
              tensors, tensors2, tensor_shell_info.first_shell, max_first_shell,
              ubra, uket, bra_irr, ket_irr,
              bras_label_ids[bra_id], kets_label_ids[ket_id],
              bra_labels, bra_amax, bra_dim,
              ket_labels, ket_amax, ket_dim,
              cgcJ, kets_JJ, JJ_opt, bras_JJ, kets_MMT, MMT_opt, bras_MMT,
              gelfand_labels, RMEdb, cgcs, racah9, wigU3SO3db, wigU4SU2SU2db,
              uT_view, single_rme_cache, w_cache, RMEs_buf, MEs.data());

          for (size_t i = 0; i < R; ++i)
          {
            const size_t i_ = i + bra_offset;
            for (size_t j = 0; j < C; ++j)
            {
              const size_t j_ = j + ket_offset;
              const double v = MEs[i * C + j];
              if (std::fabs(v) > 1e-10) global.add(i_, j_, v);
            }
          }
        }
      }

#ifdef USE_OPENMP
      sam::finalize_thread();
    } // pragma omp parallel
#endif

#ifdef TIME_ASSEMBLY
    {
      auto _now = std::chrono::high_resolution_clock::now();
      std::cerr << "[assembly] rectangular compute (direct-write): "
                << std::chrono::duration<double>(_now - _asm_compute0).count()
                << " s" << std::endl;
      double _u = 0, _r = 0, _w = 0;
      for (const auto& _s : g_asm_prof)
      {
        _u += _s.unify;
        _r += _s.rme;
        _w += _s.work;
      }
      std::cerr << "[assembly]   (thread-summed) unify=" << _u
                << "  rme=" << _r << "  work=" << _w << " s" << std::endl;
    }
#endif

    sam::clear();
    RMEdb.finalize();
    connected_irreps.clear();
    connected_irreps.shrink_to_fit();
    connected_tensors.clear();
    connected_tensors.shrink_to_fit();

#ifdef USE_MPI
    std::cerr << "Finalize rectangular CSR on rank " << mpi_rank << std::endl;
    global.finalize();
    std::cerr << "Finish computing " << global.size()
              << " matrix elements on rank " << mpi_rank << std::endl;
    MPI_Barrier(MPI_COMM_WORLD);
#else
    global.finalize();
    std::cout << "Finish computing " << global.size() << " matrix elements"
              << std::endl;
#endif

    return global;
  }

  template utils::CSRMatrix MatrixElements_CSR(
      const MultiShellTensors_phys& tensors,
      const U3xU4::ManyNucleonBasis& bras,
      const U3xU4::ManyNucleonBasis& kets,
      const U3xU4::Table_gelfand& gelfand_labels);

  template utils::CSRMatrix MatrixElements_CSR(
      const MultiShellTensors_ShareGammas_phys& tensors,
      const U3xU4::ManyNucleonBasis& bras,
      const U3xU4::ManyNucleonBasis& kets,
      const U3xU4::Table_gelfand& gelfand_labels);
} // namespace U3xU4
