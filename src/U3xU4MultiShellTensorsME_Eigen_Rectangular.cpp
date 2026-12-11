// Rectangular (two-basis, non-symmetric) Eigen::SparseMatrix builder.
//
// Shares the same zero-copy UnifiedShareGammas, SingleRmeThreadCache, and
// block-local WBlockCache (GEMM) contraction path as rectangular
// MatrixElements_CSR.

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <iostream>
#include <tuple>
#include <utility>
#include <vector>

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
  Eigen::SparseMatrix<double> MatrixElements_Eigen(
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

    if (tensors.empty()) return Eigen::SparseMatrix<double>(bras_dim, kets_dim);

    const auto JJ_opt = tensors[0].JJ();
    const auto MMJ_opt = tensors[0].MMJ();
    assert(MMJ_opt == 0);
    const auto MMT_opt = tensors[0].MMT();

    const auto MMJ = std::min(bras_MMJ, kets_MMJ);
    const auto cgcJ = cgcs.get({kets_JJ, JJ_opt, bras_JJ, MMJ, MMJ_opt, MMJ});
    if (std::fabs(cgcJ) == 0.0)
      return Eigen::SparseMatrix<double>(bras_dim, kets_dim);

    // ---------------- PREPARATION PHASE --------------------------------------
    auto start = std::chrono::high_resolution_clock::now();
    const auto tensor_shell_info = precompute_tensor_shell_info(tensors);
    std::vector<std::vector<size_t>> connected_tensors;
    std::vector<std::tuple<size_t, size_t, size_t>> connected_irreps;

    std::vector<std::pair<size_t, size_t>> dist_pairs;
    for (size_t b = 0; b < bras.n_distributions(); ++b)
      for (size_t k = 0; k < kets.n_distributions(); ++k)
        dist_pairs.push_back({b, k});

    struct GammaResult
    {
      std::vector<size_t> tensors2;
      std::vector<std::pair<size_t, size_t>> irrep_pairs;
    };
    std::vector<std::vector<GammaResult>> all_results(dist_pairs.size());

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

    for (size_t p = 0; p < dist_pairs.size(); ++p)
    {
      for (auto& all_result : all_results[p])
      {
        const size_t tensors2_id = connected_tensors.size();
        for (auto& [bra_id, ket_id] : all_result.irrep_pairs)
          connected_irreps.emplace_back(bra_id, ket_id, tensors2_id);
        connected_tensors.push_back(std::move(all_result.tensors2));
      }
    }

    all_results.clear();
    all_results.shrink_to_fit();
    dist_pairs.clear();
    dist_pairs.shrink_to_fit();

    auto end = std::chrono::high_resolution_clock::now();
    auto elapsed =
        std::chrono::duration_cast<std::chrono::duration<double>>(end - start);
    std::cout << "Matrix elements preparation time: " << elapsed.count() / 60
              << "min" << std::endl;
    std::cout << "Number of connected irreps: " << connected_irreps.size()
              << std::endl;
    std::cout << "Start computing matrix" << std::endl;

    // ---------------- COMPUTE PHASE ------------------------------------------
    U3xU4::RME_db RMEdb(std::max(bras.maxShell(), kets.maxShell()));

    auto block_id_of_ci =
        reorder_into_blocks(connected_irreps, connected_tensors,
                            bras_irreps, kets_irreps, tensors);
    const auto bras_label_ids = make_label_ids(bras_labels);
    const auto kets_label_ids = make_label_ids(kets_labels);

    Eigen::SparseMatrix<double> mat(bras_dim, kets_dim);
    std::vector<Eigen::Triplet<double>> ija;

#ifdef USE_OPENMP
    mat.reserve(connected_irreps.size() * 100);
    const size_t SIZE_LIMIT = 20000000;
    size_t cnt = 0;

#pragma omp parallel
    {
      sam::initialize_thread();

      std::vector<Eigen::Triplet<double>> ija_local;
      ija_local.reserve(SIZE_LIMIT);

      auto flush = [&]()
      {
        if (ija_local.empty()) return;

        Eigen::SparseMatrix<double> temp(bras_dim, kets_dim);
        temp.setFromTriplets(ija_local.begin(), ija_local.end());

#pragma omp critical(flushing)
        {
          std::cerr << cnt++ << ": " << ija_local.size() << std::endl;
          mat += temp;
        }

        ija_local.clear();
      };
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

#pragma omp for schedule(static)
      for (size_t ci = 0; ci < connected_irreps.size(); ++ci)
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

#ifdef USE_OPENMP
        auto& ija_ = ija_local;
#else
        auto& ija_ = ija;
#endif

        for (size_t i = 0; i < R; ++i)
        {
          const size_t i_ = i + bra_offset;
          for (size_t j = 0; j < C; ++j)
          {
            const size_t j_ = j + ket_offset;
            const double v = MEs[i * C + j];
            if (std::fabs(v) > 1e-10) ija_.emplace_back(i_, j_, v);
          }
        }

#ifdef USE_OPENMP
        if (ija_local.size() >= SIZE_LIMIT) flush();
#endif
      }

#ifdef USE_OPENMP
      flush();
      sam::finalize_thread();
    } // pragma omp parallel
#else
    std::cout << "Finish computing " << ija.size() << " elements" << std::endl;
    mat.reserve(ija.size());
    mat.setFromTriplets(ija.begin(), ija.end());
#endif

    RMEdb.finalize();
    connected_irreps.clear();
    connected_irreps.shrink_to_fit();
    connected_tensors.clear();
    connected_tensors.shrink_to_fit();

    mat.makeCompressed();
    std::cout << "Finish finalizing matrix" << std::endl;
    return mat;
  }

  template Eigen::SparseMatrix<double> MatrixElements_Eigen(
      const MultiShellTensors_phys& tensors,
      const U3xU4::ManyNucleonBasis& bras,
      const U3xU4::ManyNucleonBasis& kets,
      const U3xU4::Table_gelfand& gelfand_labels);

  template Eigen::SparseMatrix<double> MatrixElements_Eigen(
      const MultiShellTensors_ShareGammas_phys& tensors,
      const U3xU4::ManyNucleonBasis& bras,
      const U3xU4::ManyNucleonBasis& kets,
      const U3xU4::Table_gelfand& gelfand_labels);
} // namespace U3xU4
