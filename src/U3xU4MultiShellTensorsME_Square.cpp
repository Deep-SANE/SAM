// Square (single-basis, symmetric) CSR matrix-element builder.
//
// Builds the lower triangle of the operator matrix (when EXPLOIT_SYMMETRIC is
// defined) directly into a block-distributed utils::CSRMatrix using:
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
      const U3xU4::ManyNucleonBasis& basis,
      const U3xU4::Table_gelfand& gelfand_labels)
  {
    auto& cgcs = utils::cgcs();
    auto& racah9 = utils::fanos();
    auto& wigU3SO3db = u3::wigU3SO3db();
    auto& wigU4SU2SU2db = u4::wigU4SU2SU2db();

    // Basis metadata.
    const auto irreps = basis.irreps();
    const auto dim = basis.dim();
    const auto& labels = basis.decomposition();
    const auto JJ = basis.JJ();
    const auto MMJ = JJ;
    const auto MMT = basis.MMT();

    auto make_empty = [&]()
    {
      utils::CSRMatrix mat(dim);
      mat.finalize();
      return mat;
    };

    if (tensors.empty()) return make_empty();

    // All tensors share J, MJ, MT (T may vary).
    const auto JJ_opt = tensors[0].JJ();
    const auto MMJ_opt = tensors[0].MMJ();
    assert(MMJ_opt == 0);
    const auto MMT_opt = tensors[0].MMT();

    const auto cgcJ = cgcs.get({JJ, JJ_opt, JJ, MMJ, MMJ_opt, MMJ});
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

    // (I) Flatten (bra_dist, ket_dist) pairs.
    std::vector<std::pair<size_t, size_t>> dist_pairs;
    for (size_t b = 0; b < basis.n_distributions(); ++b)
    {
#ifdef EXPLOIT_SYMMETRIC
      for (size_t k = 0; k <= b; ++k)
#else
      for (size_t k = 0; k < basis.n_distributions(); ++k)
#endif
        dist_pairs.push_back({b, k});
    }

    // (II) Per-distribution-pair hit buffer.
    struct GammaResult
    {
      std::vector<size_t> tensors2;
      std::vector<std::pair<size_t, size_t>> irrep_pairs;
      size_t cost;
    };
    std::vector<std::vector<GammaResult>> all_results(dist_pairs.size());

    // (III) Filter connected tensors and irrep pairs in parallel.
#pragma omp parallel for schedule(dynamic)
    for (size_t p = 0; p < dist_pairs.size(); ++p)
    {
      auto [bra_dist_id, ket_dist_id] = dist_pairs[p];

      auto bra_dist = basis.distribution(bra_dist_id);
      const auto& bra_gamma_irreps_ids = basis.group_dists[bra_dist_id];
      auto bra_dist_to_gamma = map_by_positive_order(bra_dist);

      auto ket_dist = basis.distribution(ket_dist_id);
      const auto& ket_gamma_irreps_ids = basis.group_dists[ket_dist_id];
      auto ket_dist_to_gamma = map_by_positive_order(ket_dist);

      // Particle conservation across every HO shell.
      auto all_shells_particles = [&](const auto& tensor)
      {
        std::vector<int> delta(ket_dist.size(), 0);
        for (const auto& G : tensor.Gammas())
        {
          auto n = G.shell();
          if (n >= ket_dist.size()) return false;
          delta[n] = G.num_ads() - G.num_ats();
          if (ket_dist[n] < G.num_ats()) return false;
        }
        for (size_t n = 0; n < ket_dist.size(); ++n)
          if (ket_dist[n] + delta[n] != bra_dist[n]) return false;
        return true;
      };

      std::vector<size_t> tensors1;
      tensors1.reserve(100);
      for (size_t i = 0; i < tensors.size(); ++i)
        if (all_shells_particles(tensors[i])) tensors1.push_back(i);
      if (tensors1.empty()) continue;

      for (const auto& [bra_gamma_id, bra_irrep_ids] : bra_gamma_irreps_ids)
      {
        auto bra_gamma = basis.gamma(bra_gamma_id);

        for (const auto& [ket_gamma_id, ket_irrep_ids] : ket_gamma_irreps_ids)
        {
#ifdef EXPLOIT_SYMMETRIC
          if (bra_gamma_id < ket_gamma_id) continue;
#endif
          auto ket_gamma = basis.gamma(ket_gamma_id);
          const uint32_t diff_shell_mask = compute_diff_shell_mask(
              bra_dist_to_gamma, bra_gamma, ket_dist_to_gamma, ket_gamma);

          auto single_shell_coupling = [&](const auto& G)
          {
            auto n = G.shell();
            su3::irrep i3, f3;
            u4::irrep i4, f4;
            if (bra_dist_to_gamma[n] >= 0)
            {
              f3 = bra_gamma[bra_dist_to_gamma[n]].su3;
              f4 = bra_gamma[bra_dist_to_gamma[n]].u4;
            }
            if (ket_dist_to_gamma[n] >= 0)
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
          size_t cost = 0;
          for (const auto& bra_id : bra_irrep_ids)
          {
            for (const auto& ket_id : ket_irrep_ids)
            {
#ifdef EXPLOIT_SYMMETRIC
              if (bra_id < ket_id) continue;
#endif
              irrep_pairs.push_back({bra_id, ket_id});

              const auto& bra_labels = labels[bra_id];
              const size_t bra_dim =
                  bra_labels.back()[5] + bra_labels.back()[0] * bra_labels.back()[2];
              const auto& ket_labels = labels[ket_id];
              const size_t ket_dim =
                  ket_labels.back()[5] + ket_labels.back()[0] * ket_labels.back()[2];
              cost += bra_dim * ket_dim;
            }
          }

          cost += tensors2.size() * irrep_pairs.size();
          all_results[p].push_back(
              {std::move(tensors2), std::move(irrep_pairs), cost});
        }
      }
    }

    // (IV) Serial assembly + MPI terminal-irrep block distribution (LPT).
    struct WorkItem { size_t p_idx, r_idx, cost; };
    std::vector<WorkItem> work_items;
    for (size_t p = 0; p < dist_pairs.size(); ++p)
      for (size_t r = 0; r < all_results[p].size(); ++r)
        work_items.push_back({p, r, all_results[p][r].cost});

    dist_pairs.clear();
    dist_pairs.shrink_to_fit();

    std::sort(work_items.begin(), work_items.end(),
              [](const auto& a, const auto& b) { return a.cost > b.cost; });

    std::vector<std::array<int16_t, 5>> term(irreps.size());
    for (size_t id = 0; id < term.size(); ++id)
    {
      auto ir = irreps[id];
      const U3xU4::irrep& t =
          ir.omega.empty() ? ir.gamma[0].u3u4() : ir.omega.back().u3u4();
      term[id] = {static_cast<int16_t>(t.lam()), static_cast<int16_t>(t.mu()),
                  static_cast<int16_t>(t.P1()), static_cast<int16_t>(t.P2()),
                  static_cast<int16_t>(t.P3())};
    }

#ifdef USE_MPI
    auto block_key = [&](size_t bra_id, size_t ket_id)
    {
      std::array<int16_t, 10> k;
      const auto& b = term[bra_id];
      const auto& q = term[ket_id];
      for (int z = 0; z < 5; ++z) { k[z] = b[z]; k[z + 5] = q[z]; }
      return k;
    };
    std::map<std::array<int16_t, 10>, int> block_rank;
    int next_block_rank = 0;
#endif

    for (auto& item : work_items)
    {
      auto& all_result = all_results[item.p_idx][item.r_idx];
      bool tensors2_added = false;
      size_t local_tensors2_id = 0;

      for (auto& [bra_id, ket_id] : all_result.irrep_pairs)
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
            connected_tensors.push_back(std::move(all_result.tensors2));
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

    // Order tensors within each connected set by terminal irrep (when unique).
    if constexpr (requires(const TensorType& t) { t.getLastIrrep(); })
    {
      for (auto& t2 : connected_tensors)
        std::sort(t2.begin(), t2.end(), [&](size_t a, size_t b)
        {
          const auto& ia = tensors[a].getLastIrrep();
          const auto& ib = tensors[b].getLastIrrep();
          return std::array<int, 5>{ia.lam(), ia.mu(), ia.P1(), ia.P2(), ia.P3()}
               < std::array<int, 5>{ib.lam(), ib.mu(), ib.P1(), ib.P2(), ib.P3()};
        });
    }

    // Group connected pairs into contiguous (term_bra, term_ket, bra_id) blocks
    // so both block-local caches and decoded bra irreps are reused.
    std::sort(connected_irreps.begin(), connected_irreps.end(),
              [&](const auto& x, const auto& y)
    {
      const auto& bx = term[std::get<0>(x)];
      const auto& kx = term[std::get<1>(x)];
      const auto& by = term[std::get<0>(y)];
      const auto& ky = term[std::get<1>(y)];
      if (bx != by) return bx < by;
      if (kx != ky) return kx < ky;
      return std::get<0>(x) < std::get<0>(y);
    });

    std::vector<uint32_t> block_id_of_ci(connected_irreps.size());
    uint32_t blk = 0;
    for (size_t ci = 0; ci < connected_irreps.size(); ++ci)
    {
      if (ci > 0)
      {
        const auto& a = connected_irreps[ci];
        const auto& p = connected_irreps[ci - 1];
        if (term[std::get<0>(a)] != term[std::get<0>(p)] ||
            term[std::get<1>(a)] != term[std::get<1>(p)])
          ++blk;
      }
      block_id_of_ci[ci] = blk;
    }

    // Disjoint term_bra row-owner groups for race-free direct writes to global.
    // Every kept pair satisfies bra_id >= ket_id, and lower-triangle routing
    // writes into row max(i_, j_) inside bra_id's row range.
    std::vector<size_t> group_start;
    for (size_t ci = 0; ci < connected_irreps.size(); ++ci)
      if (ci == 0 ||
          term[std::get<0>(connected_irreps[ci])] !=
          term[std::get<0>(connected_irreps[ci - 1])])
        group_start.push_back(ci);
    group_start.push_back(connected_irreps.size());

    const size_t n_groups = group_start.empty() ? 0 : group_start.size() - 1;
    std::vector<size_t> group_order(n_groups);
    for (size_t g = 0; g < n_groups; ++g) group_order[g] = g;
    std::sort(group_order.begin(), group_order.end(), [&](size_t a, size_t b)
    { return (group_start[a + 1] - group_start[a]) >
             (group_start[b + 1] - group_start[b]); });

    const auto label_ids = make_label_ids(labels);

#ifdef DIAGNOSE_MEMORY
    print_rss("after prep phase", mpi_rank, mpi_size);
#endif

    auto end = std::chrono::high_resolution_clock::now();
    auto elapsed =
        std::chrono::duration_cast<std::chrono::duration<double>>(end - start);
#ifdef USE_MPI
    std::cerr << "Matrix elements preparation time: " << elapsed.count() / 60
              << "min on rank " << mpi_rank << std::endl;
    std::cerr << "Number of connected irreps on rank " << mpi_rank
              << ": " << connected_irreps.size() << std::endl;
    std::cerr << "Start computing matrix on rank " << mpi_rank << std::endl;
#else
    std::cout << "Matrix elements preparation time: " << elapsed.count() / 60
              << "min" << std::endl;
    std::cout << "Number of connected irreps: " << connected_irreps.size()
              << std::endl;
    std::cout << "Start computing matrix" << std::endl;
#endif

    // ---------------- COMPUTE PHASE ------------------------------------------
    utils::CSRMatrix global(dim);
#ifdef EXPLOIT_SYMMETRIC
    global.symmetric_ = true;
#endif

    U3xU4::RME_db RMEdb(basis.maxShell());
#ifdef DIAGNOSE_MEMORY
    print_rss("after RMEdb init", mpi_rank, mpi_size);
    {
      auto [rf, rr] = RMEdb.cache_stats();
      print_rme_mem("after RMEdb init", RMEdb.cache_bytes() / 1e9,
                    rf, rr, mpi_rank, mpi_size);
    }
#endif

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
      U3xU4::RmeComputeScratch rme_scratch;
      U3xU4::IrrepUnifier iu;
      U3xU4::UnifiedShareGammas uT_view;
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

#ifdef EXPLOIT_SYMMETRIC
          if (bra_id < ket_id) continue;
#endif

          w_cache.set_block(block_id_of_ci[ci]);
#ifdef SAM_ME_STATS
          w_cache.stats.pairs++;
#endif

          const auto& tensors2 = connected_tensors[connected_tensors_id];

          const auto& bra_labels = labels[bra_id];
          if (bra_id != cached_bra_id)
          {
            bra = irreps[bra_id];
            bra_amax = bra.alphamax();
            bra_offset = irreps.offset(bra_id);
            bra_dim = bra_labels.back()[5] +
                      bra_labels.back()[0] * bra_labels.back()[2];
            cached_bra_id = bra_id;
          }

          const auto ket = irreps[ket_id];
          const size_t ket_amax = ket.alphamax();
          const auto ket_offset = irreps.offset(ket_id);
          const auto& ket_labels = labels[ket_id];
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
              tensors, tensors2, tensor_shell_info, max_first_shell,
              ubra, uket, bra_irr, ket_irr,
              label_ids[bra_id], label_ids[ket_id],
              bra_labels, bra_amax, bra_dim,
              ket_labels, ket_amax, ket_dim,
              cgcJ, JJ, JJ_opt, JJ, MMT, MMT_opt, MMT,
              gelfand_labels, RMEdb, cgcs, racah9, wigU3SO3db, wigU4SU2SU2db,
              uT_view, single_rme_cache, rme_scratch, w_cache, MEs.data());

          for (size_t i = 0; i < R; ++i)
          {
            const Eigen::Index i_ = i + bra_offset;
            assert(i_ >= 0 && i_ < dim);

#ifdef EXPLOIT_SYMMETRIC
            // On diagonal blocks (bra_offset == ket_offset), emit only j <= i
            // so upper-triangle entries in MEs are never folded a second time.
            const size_t j_end = (bra_offset == ket_offset) ? (i + 1) : C;
            for (size_t j = 0; j < j_end; ++j)
            {
              const Eigen::Index j_ = j + ket_offset;
              assert(j_ >= 0 && j_ < dim);
              const double v = MEs[i * C + j];
              if (std::fabs(v) > 1e-8)
                global.add(std::max(i_, j_), std::min(i_, j_), v);
            }
#else
            for (size_t j = 0; j < C; ++j)
            {
              const Eigen::Index j_ = j + ket_offset;
              assert(j_ >= 0 && j_ < dim);
              const double v = MEs[i * C + j];
              if (std::fabs(v) > 1e-8) global.add(i_, j_, v);
            }
#endif
          }
        }
      }

#ifdef SAM_ME_STATS
#pragma omp critical
      {
        const auto& t = w_cache.stats;
#ifdef USE_OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        std::cerr << "[stats] thread " << tid
                  << " blocks=" << t.blocks << " pairs=" << t.pairs
                  << " tensors_visited=" << t.tensors_visited
                  << " unify_ok=" << t.unify_ok << " branches=" << t.branches
                  << " active=" << t.active
                  << "\n[stats]   comp_calls=" << t.comp_calls
                  << " comps_built=" << t.comps_built
                  << " comps_empty=" << t.comps_empty
                  << " c_cols=" << t.c_cols
                  << "\n[stats]   label_pairs=" << t.label_pairs
                  << " nz_u2=" << t.nz_u2 << " nz_u3u4=" << t.nz_u3u4
                  << "\n[stats]   y_items=" << t.y_items
                  << " y_flops=" << t.y_flops
                  << " flush_calls=" << t.flush_calls
                  << " flush_m1=" << t.flush_m1
                  << " flush_cols=" << t.flush_cols
                  << " flush_flops=" << t.flush_flops
                  << std::endl;
      }
#endif
#ifdef USE_OPENMP
      sam::finalize_thread();
    } // pragma omp parallel
#endif

#ifdef TIME_ASSEMBLY
    {
      auto _now = std::chrono::high_resolution_clock::now();
      std::cerr << "[assembly] compute (direct-write, no merge): "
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
    auto _asm_finalize0 = std::chrono::high_resolution_clock::now();
#endif

#ifdef DIAGNOSE_MEMORY
    print_rss("after OMP block (pre-finalize)", mpi_rank, mpi_size);
    {
      auto [rf, rr] = RMEdb.cache_stats();
      print_rme_mem("after OMP block (pre-finalize)", RMEdb.cache_bytes() / 1e9,
                    rf, rr, mpi_rank, mpi_size);
    }
#endif

    sam::clear();
    RMEdb.finalize();
    connected_irreps.clear();
    connected_irreps.shrink_to_fit();
    connected_tensors.clear();
    connected_tensors.shrink_to_fit();

#ifdef DIAGNOSE_MEMORY
    print_rss("after sam::clear + RMEdb::finalize", mpi_rank, mpi_size);
#endif

    // column -> irrep id: each connected pair emits, into each of its rows,
    // one run of increasing columns inside one irrep, so finalize() can order
    // a row by its runs
    std::vector<uint32_t> col_block(dim);
    for (size_t id = 0; id < irreps.size(); ++id)
    {
      const auto& lbl = labels[id];
      const size_t irrep_dim = irreps[id].alphamax() *
                               (lbl.back()[5] + lbl.back()[0] * lbl.back()[2]);
      const size_t off = irreps.offset(id);
      assert(off + irrep_dim <= static_cast<size_t>(dim));
      std::fill(col_block.begin() + off, col_block.begin() + off + irrep_dim,
                static_cast<uint32_t>(id));
    }

#ifdef USE_MPI
    std::cerr << "Finalize global CSR on rank " << mpi_rank << std::endl;
    global.finalize(&col_block);
    std::cerr << "Finish computing " << global.size()
              << " matrix elements on rank " << mpi_rank << std::endl;
    MPI_Barrier(MPI_COMM_WORLD);
#else
    std::cerr << "Finalize global CSR" << std::endl;
    global.finalize(&col_block);
    std::cout << "Finish computing " << global.size() << " matrix elements"
              << std::endl;
#endif

#ifdef TIME_ASSEMBLY
    {
      auto _now = std::chrono::high_resolution_clock::now();
      std::cerr << "[assembly] teardown+finalize: "
                << std::chrono::duration<double>(_now - _asm_finalize0).count()
                << " s" << std::endl;
    }
#endif

#ifdef DIAGNOSE_MEMORY
    print_rss("after CSR finalize", mpi_rank, mpi_size);
#endif

    return global;
  }

  template utils::CSRMatrix MatrixElements_CSR(
      const MultiShellTensors_phys& tensors,
      const U3xU4::ManyNucleonBasis& basis,
      const U3xU4::Table_gelfand& gelfand_labels);

  template utils::CSRMatrix MatrixElements_CSR(
      const MultiShellTensors_ShareGammas_phys& tensors,
      const U3xU4::ManyNucleonBasis& basis,
      const U3xU4::Table_gelfand& gelfand_labels);
} // namespace U3xU4
