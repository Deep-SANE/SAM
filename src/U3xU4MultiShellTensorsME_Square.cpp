// Square (single-basis, symmetric) CSR matrix-element builder and matrix-free
// streaming quadratic-form evaluator.
//
// Builds the lower triangle of the operator matrix (when EXPLOIT_SYMMETRIC is
// defined) directly into a block-distributed utils::CSRMatrix using:
//   - deterministic 2D cyclic terminal-irrep block ownership across MPI ranks
//     (non-owned pairs are filtered during prep, never materialized);
//   - flat uint32_t tensor-set and 12-byte ConnectedIrrepPair prep structures;
//   - disjoint term_bra row-owner groups accumulated in mmap-backed per-thread
//     RowGroupBuffer slabs and compacted into 64-stripe mmap-backed CSR slabs
//     so finalize() streams col_idx then values with ~1.02x peak footprint;
//   - zero-copy UnifiedShareGammas, SingleRmeThreadCache, and bounded
//     block-local WBlockCache (direct dot product for M = 1, Eigen GEMM M > 1);
//   - optional matrix-free streaming quadratic-form sink (for
//     Operator::expectationValue) that accumulates left^T * MEs * right per
//     block without allocating any CSRMatrix or row buffers.

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <numeric>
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
  namespace
  {
    thread_local MultiShellTensors_ShareGammas_phys* g_consume_square_tensors =
        nullptr;

    struct SquareQFormSink
    {
      std::span<const QuadraticFormPair> pairs;
      std::vector<double> results;
    };

    thread_local SquareQFormSink* g_square_qform_sink = nullptr;
  }

  template <typename TensorType>
  utils::CSRMatrix MatrixElements_CSR(
      const std::vector<TensorType>& tensors,
      const U3xU4::ManyNucleonBasis& basis,
      const U3xU4::Table_gelfand& gelfand_labels)
  {
    auto release_consumed_tensors = [&]()
    {
      if constexpr (std::is_same_v<TensorType,
                                   MultiShellTensor_ShareGammas_phys>)
      {
        if (g_consume_square_tensors == &tensors)
        {
          MultiShellTensors_ShareGammas_phys().swap(*g_consume_square_tensors);
          g_consume_square_tensors = nullptr;
        }
      }
    };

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

      SquareQFormSink* const qform_sink = g_square_qform_sink;
      const bool qform_mode = (qform_sink != nullptr);

      auto make_empty = [&]()
      {
        if (qform_mode)
        {
          qform_sink->results.assign(qform_sink->pairs.size(), 0.0);
          release_consumed_tensors();
          return utils::CSRMatrix(0, 0, /*alloc_rows=*/false);
        }
        utils::CSRMatrix mat(dim, dim, /*alloc_rows=*/false);
        mat.init_striped(1);
        mat.finalize();
        release_consumed_tensors();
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

      [[maybe_unused]] int mpi_rank = 0;
      [[maybe_unused]] int mpi_size = 1;
#ifdef USE_MPI
      MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
      MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);
      const bool distributed_mpi =
          (mpi_size > 1) && !detail::g_force_full_local_csr;
#endif

      // ---------------- PREPARATION PHASE ------------------------------------
      auto start = std::chrono::high_resolution_clock::now();
      auto tensor_shell_info = precompute_tensor_shell_info(tensors);
      auto term = make_terminal_irreps(irreps);

#ifdef USE_MPI
      // Deterministic 2D cyclic terminal-irrep block ownership across ranks,
      // ordered by decreasing terminal-irrep state weight so heavy blocks
      // spread evenly across ranks while non-owned pairs are skipped in prep.
      std::vector<uint32_t> term_rank_pos;
      if (distributed_mpi)
      {
        std::vector<std::array<int16_t, 5>> unique_terms = term;
        std::sort(unique_terms.begin(), unique_terms.end());
        unique_terms.erase(
            std::unique(unique_terms.begin(), unique_terms.end()),
            unique_terms.end());

        std::vector<uint64_t> term_weight(unique_terms.size(), 0);
        std::vector<uint32_t> irrep_term_id(term.size());
        for (size_t id = 0; id < term.size(); ++id)
        {
          auto it = std::lower_bound(unique_terms.begin(), unique_terms.end(),
                                     term[id]);
          const uint32_t tid = static_cast<uint32_t>(it - unique_terms.begin());
          irrep_term_id[id] = tid;
          const auto& bl = labels[id];
          term_weight[tid] +=
              static_cast<uint64_t>(bl.back()[5] + bl.back()[0] * bl.back()[2]);
        }

        std::vector<uint32_t> order(unique_terms.size());
        std::iota(order.begin(), order.end(), 0u);
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b)
        {
          if (term_weight[a] != term_weight[b])
            return term_weight[a] > term_weight[b];
          return a < b;
        });

        std::vector<uint32_t> pos_of_tid(unique_terms.size());
        for (size_t pos = 0; pos < order.size(); ++pos)
          pos_of_tid[order[pos]] = static_cast<uint32_t>(pos);

        term_rank_pos.resize(term.size());
        for (size_t id = 0; id < term.size(); ++id)
          term_rank_pos[id] = pos_of_tid[irrep_term_id[id]];
      }

      auto owns_pair = [&](size_t bra_id, size_t ket_id) -> bool
      {
        if (!distributed_mpi) return true;
        const uint64_t rb = term_rank_pos[bra_id];
        const uint64_t rk = term_rank_pos[ket_id];
        return static_cast<int>((rb + rk) % static_cast<uint64_t>(mpi_size)) ==
               mpi_rank;
      };
#endif

      // (I) Flatten (bra_dist, ket_dist) pairs.
      std::vector<std::pair<uint32_t, uint32_t>> dist_pairs;
      const size_t n_dists = basis.n_distributions();
      dist_pairs.reserve(
#ifdef EXPLOIT_SYMMETRIC
          n_dists * (n_dists + 1) / 2
#else
          n_dists * n_dists
#endif
      );
      for (size_t b = 0; b < n_dists; ++b)
      {
#ifdef EXPLOIT_SYMMETRIC
        for (size_t k = 0; k <= b; ++k)
#else
        for (size_t k = 0; k < n_dists; ++k)
#endif
          dist_pairs.emplace_back(static_cast<uint32_t>(b),
                                  static_cast<uint32_t>(k));
      }

      // (II) Per-thread flat prep accumulators (zero per-gamma-hit mallocs).
      struct PrepThreadBuf
      {
        std::vector<uint32_t> tensor_ids;
        std::vector<uint32_t> tensor_offsets{0};
        std::vector<std::pair<uint32_t, uint32_t>> irrep_pairs;
        std::vector<uint32_t> pair_offsets{0};
      };
      int max_threads = 1;
#ifdef USE_OPENMP
      max_threads = std::max(1, omp_get_max_threads());
#endif
      std::vector<PrepThreadBuf> tbufs(static_cast<size_t>(max_threads));

      // (III) Filter connected tensors and irrep pairs in parallel.
#ifdef USE_OPENMP
#pragma omp parallel
#endif
      {
        int tid = 0;
#ifdef USE_OPENMP
        tid = omp_get_thread_num();
#endif
        PrepThreadBuf& tb = tbufs[static_cast<size_t>(tid)];
        std::vector<uint32_t> tensors1;
        std::vector<uint32_t> tensors2;
        std::vector<int> delta_fallback;

#ifdef USE_OPENMP
#pragma omp for schedule(dynamic)
#endif
        for (size_t p = 0; p < dist_pairs.size(); ++p)
        {
          auto [bra_dist_id, ket_dist_id] = dist_pairs[p];

          auto bra_dist = basis.distribution(bra_dist_id);
          const auto& bra_gamma_irreps_ids = basis.group_dists[bra_dist_id];
          auto bra_dist_to_gamma = map_by_positive_order(bra_dist);

          auto ket_dist = basis.distribution(ket_dist_id);
          const auto& ket_gamma_irreps_ids = basis.group_dists[ket_dist_id];
          auto ket_dist_to_gamma = map_by_positive_order(ket_dist);

          const size_t n_shells = ket_dist.size();
          // Particle conservation across every HO shell (stack delta for <=32).
          auto all_shells_particles = [&](const auto& tensor)
          {
            if (n_shells <= 32)
            {
              int delta[32]{};
              for (const auto& G : tensor.Gammas())
              {
                const size_t n = static_cast<size_t>(G.shell());
                if (n >= n_shells) return false;
                delta[n] = G.num_ads() - G.num_ats();
                if (ket_dist[n] < G.num_ats()) return false;
              }
              for (size_t n = 0; n < n_shells; ++n)
                if (ket_dist[n] + delta[n] != bra_dist[n]) return false;
              return true;
            }
            delta_fallback.assign(n_shells, 0);
            for (const auto& G : tensor.Gammas())
            {
              const size_t n = static_cast<size_t>(G.shell());
              if (n >= n_shells) return false;
              delta_fallback[n] = G.num_ads() - G.num_ats();
              if (ket_dist[n] < G.num_ats()) return false;
            }
            for (size_t n = 0; n < n_shells; ++n)
              if (ket_dist[n] + delta_fallback[n] != bra_dist[n]) return false;
            return true;
          };

          tensors1.clear();
          for (size_t i = 0; i < tensors.size(); ++i)
            if (all_shells_particles(tensors[i]))
              tensors1.push_back(static_cast<uint32_t>(i));
          if (tensors1.empty()) continue;

          for (const auto& [bra_gamma_id, bra_irrep_ids] : bra_gamma_irreps_ids)
          {
            auto bra_gamma = basis.gamma(bra_gamma_id);

            for (const auto& [ket_gamma_id, ket_irrep_ids] :
                 ket_gamma_irreps_ids)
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
                return u3::Rho(i3, G.u3(), f3) > 0 &&
                       u4::Eta(i4, G.u4(), f4) > 0;
              };

              auto all_shells_coupling = [&](const auto& tensor)
              {
                return std::all_of(tensor.Gammas().begin(),
                                   tensor.Gammas().end(),
                                   single_shell_coupling);
              };

              tensors2.clear();
              for (const uint32_t i : tensors1)
              {
                if ((tensor_shell_info.shell_mask[i] & diff_shell_mask) !=
                    diff_shell_mask)
                  continue;
                if (all_shells_coupling(tensors[i])) tensors2.push_back(i);
              }
              if (tensors2.empty()) continue;

              const size_t pair_start = tb.irrep_pairs.size();
              for (const auto& bra_id : bra_irrep_ids)
              {
                for (const auto& ket_id : ket_irrep_ids)
                {
#ifdef EXPLOIT_SYMMETRIC
                  if (bra_id < ket_id) continue;
#endif
#ifdef USE_MPI
                  if (!owns_pair(bra_id, ket_id)) continue;
#endif
                  tb.irrep_pairs.emplace_back(static_cast<uint32_t>(bra_id),
                                              static_cast<uint32_t>(ket_id));
                }
              }

              if (tb.irrep_pairs.size() > pair_start)
              {
                tb.tensor_ids.insert(tb.tensor_ids.end(), tensors2.begin(),
                                     tensors2.end());
                tb.tensor_offsets.push_back(
                    static_cast<uint32_t>(tb.tensor_ids.size()));
                tb.pair_offsets.push_back(
                    static_cast<uint32_t>(tb.irrep_pairs.size()));
              }
            }
          }
        }
      }

      std::vector<std::pair<uint32_t, uint32_t>>().swap(dist_pairs);
#ifdef USE_MPI
      std::vector<uint32_t>().swap(term_rank_pos);
#endif

      // (IV) Merge per-thread flat prep buffers into exact-reserved CSR sets.
      size_t total_tids = 0, total_tsets = 0, total_pairs = 0;
      for (const auto& tb : tbufs)
      {
        total_tids += tb.tensor_ids.size();
        total_tsets += tb.tensor_offsets.size() - 1;
        total_pairs += tb.irrep_pairs.size();
      }

      FlatTensorSets connected_tensors;
      connected_tensors.ids.reserve(total_tids);
      connected_tensors.offsets.reserve(total_tsets + 1);
      std::vector<ConnectedIrrepPair> connected_irreps;
      connected_irreps.reserve(total_pairs);

      for (auto& tb : tbufs)
      {
        const size_t n_hits = tb.tensor_offsets.size() - 1;
        for (size_t h = 0; h < n_hits; ++h)
        {
          const uint32_t tset_id =
              static_cast<uint32_t>(connected_tensors.size());
          const uint32_t t0 = tb.tensor_offsets[h];
          const uint32_t t1 = tb.tensor_offsets[h + 1];
          connected_tensors.ids.insert(connected_tensors.ids.end(),
                                       tb.tensor_ids.begin() + t0,
                                       tb.tensor_ids.begin() + t1);
          connected_tensors.offsets.push_back(
              static_cast<uint32_t>(connected_tensors.ids.size()));

          const uint32_t p0 = tb.pair_offsets[h];
          const uint32_t p1 = tb.pair_offsets[h + 1];
          for (uint32_t pi = p0; pi < p1; ++pi)
          {
            const auto [bid, kid] = tb.irrep_pairs[pi];
            connected_irreps.push_back({bid, kid, tset_id});
          }
        }
        std::vector<uint32_t>().swap(tb.tensor_ids);
        std::vector<uint32_t>().swap(tb.tensor_offsets);
        std::vector<std::pair<uint32_t, uint32_t>>().swap(tb.irrep_pairs);
        std::vector<uint32_t>().swap(tb.pair_offsets);
      }
      std::vector<PrepThreadBuf>().swap(tbufs);

      auto block_id_of_ci = reorder_into_blocks(
          connected_irreps, connected_tensors, irreps, irreps, tensors, &term,
          &term);

      // Disjoint term_bra row-owner groups for race-free per-group row sorting
      // and striped slab commits. Every kept pair satisfies bra_id >= ket_id,
      // so lower-triangle writes stay strictly inside bra_id's row range.
      std::vector<size_t> group_start;
      for (size_t ci = 0; ci < connected_irreps.size(); ++ci)
        if (ci == 0 ||
            term[connected_irreps[ci].bra_id] !=
                term[connected_irreps[ci - 1].bra_id])
          group_start.push_back(ci);
      group_start.push_back(connected_irreps.size());

      const size_t n_groups = group_start.empty() ? 0 : group_start.size() - 1;
      std::vector<size_t> group_order(n_groups);
      for (size_t g = 0; g < n_groups; ++g) group_order[g] = g;
      std::sort(group_order.begin(), group_order.end(),
                [&](size_t a, size_t b)
                {
                  return (group_start[a + 1] - group_start[a]) >
                         (group_start[b + 1] - group_start[b]);
                });

      const auto& label_ids = basis.llsstt_ids();

      // Column -> irrep id map (CSR mode only) OR active-irrep bitmask
      // (streaming quadratic-form mode only).
      std::vector<uint32_t> col_block;
      std::vector<uint8_t> irrep_active;
      {
        ManyNucleonBasis::Irrep tmp_irr;
        if (!qform_mode)
        {
          col_block.resize(dim);
          for (size_t id = 0; id < irreps.size(); ++id)
          {
            irreps.fill(id, tmp_irr);
            const auto& lbl = labels[id];
            const size_t irrep_dim =
                tmp_irr.alphamax() *
                (lbl.back()[5] + lbl.back()[0] * lbl.back()[2]);
            const size_t off = irreps.offset(id);
            assert(off + irrep_dim <= static_cast<size_t>(dim));
            std::fill(col_block.begin() + off,
                      col_block.begin() + off + irrep_dim,
                      static_cast<uint32_t>(id));
          }
        }
        else
        {
          irrep_active.assign(irreps.size(), 0);
          const auto qpairs = qform_sink->pairs;
          for (size_t id = 0; id < irreps.size(); ++id)
          {
            irreps.fill(id, tmp_irr);
            const auto& lbl = labels[id];
            const size_t irrep_dim =
                tmp_irr.alphamax() *
                (lbl.back()[5] + lbl.back()[0] * lbl.back()[2]);
            const size_t off = irreps.offset(id);
            bool active = false;
            for (const auto& qp : qpairs)
            {
              for (size_t k = 0; k < irrep_dim; ++k)
              {
                if (qp.left[off + k] != 0.0 || qp.right[off + k] != 0.0)
                {
                  active = true;
                  break;
                }
              }
              if (active) break;
            }
            irrep_active[id] = active ? 1 : 0;
          }
        }
      }

#ifdef DIAGNOSE_MEMORY
      if (!detail::g_force_full_local_csr)
        print_rss("after prep phase", mpi_rank, mpi_size);
#endif

      auto end = std::chrono::high_resolution_clock::now();
      auto elapsed =
          std::chrono::duration_cast<std::chrono::duration<double>>(end -
                                                                    start);
#ifdef USE_MPI
      std::cerr << "Matrix elements preparation time: " << elapsed.count() / 60
                << "min on rank " << mpi_rank << std::endl;
      std::cerr << "Number of connected irreps on rank " << mpi_rank << ": "
                << connected_irreps.size() << std::endl;
      std::cerr << "Start computing matrix on rank " << mpi_rank << std::endl;
#else
      std::cout << "Matrix elements preparation time: " << elapsed.count() / 60
                << "min" << std::endl;
      std::cout << "Number of connected irreps: " << connected_irreps.size()
                << std::endl;
      std::cout << "Start computing matrix" << std::endl;
#endif

      // ---------------- COMPUTE PHASE ----------------------------------------
      utils::CSRMatrix global(qform_mode ? 0 : dim, qform_mode ? 0 : dim,
                              /*alloc_rows=*/false);
      if (!qform_mode)
      {
        global.init_striped(64);
#ifdef EXPLOIT_SYMMETRIC
        global.symmetric_ = true;
#endif
      }
      else
      {
        qform_sink->results.assign(qform_sink->pairs.size(), 0.0);
      }

      U3xU4::RME_db RMEdb(basis.maxShell());
#ifdef DIAGNOSE_MEMORY
      if (!detail::g_force_full_local_csr)
      {
        print_rss("after RMEdb init", mpi_rank, mpi_size);
        auto [rf, rr] = RMEdb.cache_stats();
        print_rme_mem("after RMEdb init", RMEdb.cache_bytes() / 1e9, rf, rr,
                      mpi_rank, mpi_size);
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
        uint32_t cached_local_bra_off = 0;
        ManyNucleonBasis::Irrep bra;
        ManyNucleonBasis::Irrep ket;
        size_t bra_amax = 0;
        size_t bra_offset = 0;
        size_t bra_dim = 0;

        // CSR-mode per-thread reusable mmap-backed row-group accumulator and
        // bounded staging batch.
        std::vector<uint32_t> grp_bra_ids;
        std::vector<uint32_t> grp_bra_local_off;
        std::vector<uint32_t> grp_global_rows;
        utils::CSRMatrix::RowGroupBuffer group_buf;
        utils::CSRMatrix::RowData row_tmp;
        utils::CSRMatrix::RowSortScratch sort_scratch;
        std::vector<uint32_t> batch_grows;
        std::vector<uint32_t> batch_offs;
        std::vector<utils::CSRMatrix::ColIndex> batch_cols;
        std::vector<double> batch_vals;
        if (!qform_mode) batch_offs.push_back(0);

        constexpr size_t kFlushEntries = 65536;
        auto flush_batch = [&]()
        {
          if (batch_grows.empty()) return;
          global.commit_sorted_flat(batch_grows.data(), batch_offs.data(),
                                    batch_cols.data(), batch_vals.data(),
                                    batch_grows.size());
          batch_grows.clear();
          batch_offs.clear();
          batch_offs.push_back(0);
          batch_cols.clear();
          batch_vals.clear();
        };

        // Streaming quadratic-form per-thread scalar accumulators.
        const size_t n_qpairs = qform_mode ? qform_sink->pairs.size() : 0;
        std::vector<double> t_qacc(n_qpairs, 0.0);

#ifdef USE_OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (size_t gi = 0; gi < n_groups; ++gi)
        {
          const size_t grp = group_order[gi];
          const size_t ci_beg = group_start[grp];
          const size_t ci_end = group_start[grp + 1];
          if (ci_beg == ci_end) continue;

          size_t total_grp_rows = 0;
          if (!qform_mode)
          {
            // Collect distinct bra_ids owned by this term_bra group.
            grp_bra_ids.clear();
            grp_bra_ids.reserve(ci_end - ci_beg);
            for (size_t ci = ci_beg; ci < ci_end; ++ci)
              grp_bra_ids.push_back(connected_irreps[ci].bra_id);
            std::sort(grp_bra_ids.begin(), grp_bra_ids.end());
            grp_bra_ids.erase(
                std::unique(grp_bra_ids.begin(), grp_bra_ids.end()),
                grp_bra_ids.end());

            grp_bra_local_off.resize(grp_bra_ids.size());
            grp_global_rows.clear();
            for (size_t bi = 0; bi < grp_bra_ids.size(); ++bi)
            {
              const uint32_t bid = grp_bra_ids[bi];
              irreps.fill(bid, bra);
              const auto& bl = labels[bid];
              const size_t bdim = bl.back()[5] + bl.back()[0] * bl.back()[2];
              const size_t R = bra.alphamax() * bdim;
              const size_t boff = irreps.offset(bid);
              grp_bra_local_off[bi] = static_cast<uint32_t>(total_grp_rows);
              for (size_t r = 0; r < R; ++r)
                grp_global_rows.push_back(static_cast<uint32_t>(boff + r));
              total_grp_rows += R;
            }
            group_buf.reset(total_grp_rows);
          }
          cached_bra_id = static_cast<size_t>(-1);

          for (size_t ci = ci_beg; ci < ci_end; ++ci)
          {
            const uint32_t bra_id = connected_irreps[ci].bra_id;
            const uint32_t ket_id = connected_irreps[ci].ket_id;
            const uint32_t connected_tensors_id = connected_irreps[ci].tset_id;

#ifdef EXPLOIT_SYMMETRIC
            if (bra_id < ket_id) continue;
#endif
            if (qform_mode &&
                (!irrep_active[bra_id] || !irrep_active[ket_id]))
              continue;

            w_cache.set_block(block_id_of_ci[ci]);
#ifdef SAM_ME_STATS
            w_cache.stats.pairs++;
#endif

            const auto tensors2 = connected_tensors[connected_tensors_id];

            const auto& bra_labels = labels[bra_id];
            if (bra_id != cached_bra_id)
            {
              irreps.fill(bra_id, bra);
              bra_amax = bra.alphamax();
              bra_offset = irreps.offset(bra_id);
              bra_dim = bra_labels.back()[5] +
                        bra_labels.back()[0] * bra_labels.back()[2];
              if (!qform_mode)
              {
                auto bit = std::lower_bound(grp_bra_ids.begin(),
                                            grp_bra_ids.end(), bra_id);
                assert(bit != grp_bra_ids.end() && *bit == bra_id);
                cached_local_bra_off = grp_bra_local_off[static_cast<size_t>(
                    bit - grp_bra_ids.begin())];
              }
              cached_bra_id = bra_id;
            }

            irreps.fill(ket_id, ket);
            const size_t ket_amax = ket.alphamax();
            const auto ket_offset = irreps.offset(ket_id);
            const auto& ket_labels = labels[ket_id];
            const size_t ket_dim = ket_labels.back()[5] +
                                   ket_labels.back()[0] * ket_labels.back()[2];

            const auto& [ubra, uket] = iu.unify(bra, ket);
            const uint8_t max_first_shell = compute_max_first_shell(ubra, uket);
            const auto& ket_irr = ubra.omega.empty() ? uket.gamma[0].u3u4()
                                                     : uket.omega.back().u3u4();
            const auto& bra_irr = ubra.omega.empty() ? ubra.gamma[0].u3u4()
                                                     : ubra.omega.back().u3u4();

            const size_t R = bra_amax * bra_dim;
            const size_t C = ket_amax * ket_dim;
            MEs.assign(R * C, 0.0);

            accumulate_pair_tensors(
                tensors, tensors2, tensor_shell_info, max_first_shell, ubra,
                uket, bra_irr, ket_irr, label_ids[bra_id], label_ids[ket_id],
                bra_labels, bra_amax, bra_dim, ket_labels, ket_amax, ket_dim,
                cgcJ, JJ, JJ_opt, JJ, MMT, MMT_opt, MMT, gelfand_labels, RMEdb,
                cgcs, racah9, wigU3SO3db, wigU4SU2SU2db, uT_view,
                single_rme_cache, rme_scratch, w_cache, MEs.data());

            if (qform_mode)
            {
              const auto qpairs = qform_sink->pairs;
#ifdef EXPLOIT_SYMMETRIC
              const bool diag_block = (bra_offset == ket_offset);
              for (size_t p = 0; p < n_qpairs; ++p)
              {
                const double* const l_bra = qpairs[p].left + bra_offset;
                const double* const r_bra = qpairs[p].right + bra_offset;
                const double* const l_ket = qpairs[p].left + ket_offset;
                const double* const r_ket = qpairs[p].right + ket_offset;
                const bool same_vec = (qpairs[p].left == qpairs[p].right);

                if (diag_block)
                {
                  if (same_vec)
                  {
                    double diag_sum = 0.0, off_sum = 0.0;
                    for (size_t i = 0; i < R; ++i)
                    {
                      const double li = l_bra[i];
                      const double* row = MEs.data() + i * C;
                      diag_sum += li * row[i] * li;
                      double dot = 0.0;
                      for (size_t j = 0; j < i; ++j) dot += row[j] * l_ket[j];
                      off_sum += li * dot;
                    }
                    t_qacc[p] += diag_sum + 2.0 * off_sum;
                  }
                  else
                  {
                    double bsum = 0.0;
                    for (size_t i = 0; i < R; ++i)
                    {
                      const double li = l_bra[i], ri = r_bra[i];
                      const double* row = MEs.data() + i * C;
                      bsum += li * row[i] * ri;
                      double d1 = 0.0, d2 = 0.0;
                      for (size_t j = 0; j < i; ++j)
                      {
                        const double v = row[j];
                        d1 += v * r_ket[j];
                        d2 += v * l_ket[j];
                      }
                      bsum += li * d1 + ri * d2;
                    }
                    t_qacc[p] += bsum;
                  }
                }
                else
                {
                  if (same_vec)
                  {
                    double bsum = 0.0;
                    for (size_t i = 0; i < R; ++i)
                    {
                      const double li = l_bra[i];
                      if (li == 0.0) continue;
                      const double* row = MEs.data() + i * C;
                      double dot = 0.0;
                      for (size_t j = 0; j < C; ++j) dot += row[j] * l_ket[j];
                      bsum += li * dot;
                    }
                    t_qacc[p] += 2.0 * bsum;
                  }
                  else
                  {
                    double s1 = 0.0, s2 = 0.0;
                    for (size_t i = 0; i < R; ++i)
                    {
                      const double li = l_bra[i], ri = r_bra[i];
                      const double* row = MEs.data() + i * C;
                      double d1 = 0.0, d2 = 0.0;
                      for (size_t j = 0; j < C; ++j)
                      {
                        const double v = row[j];
                        d1 += v * r_ket[j];
                        d2 += v * l_ket[j];
                      }
                      s1 += li * d1;
                      s2 += ri * d2;
                    }
                    t_qacc[p] += s1 + s2;
                  }
                }
              }
#else
              for (size_t p = 0; p < n_qpairs; ++p)
              {
                const double* const l_bra = qpairs[p].left + bra_offset;
                const double* const r_ket = qpairs[p].right + ket_offset;
                double bsum = 0.0;
                for (size_t i = 0; i < R; ++i)
                {
                  const double li = l_bra[i];
                  if (li == 0.0) continue;
                  const double* row = MEs.data() + i * C;
                  double dot = 0.0;
                  for (size_t j = 0; j < C; ++j) dot += row[j] * r_ket[j];
                  bsum += li * dot;
                }
                t_qacc[p] += bsum;
              }
#endif
              continue;
            }

            for (size_t i = 0; i < R; ++i)
            {
              const size_t i_ = i + bra_offset;
              assert(i_ < static_cast<size_t>(dim));
              auto app = group_buf.appender(
                  static_cast<uint32_t>(cached_local_bra_off + i));

#ifdef EXPLOIT_SYMMETRIC
              // On diagonal blocks (bra_offset == ket_offset), emit only
              // j <= i so upper-triangle entries in MEs are never folded twice.
              const size_t j_end = (bra_offset == ket_offset) ? (i + 1) : C;
              for (size_t j = 0; j < j_end; ++j)
              {
                const size_t j_ = j + ket_offset;
                assert(j_ <= i_ && j_ < static_cast<size_t>(dim));
                const double v = MEs[i * C + j];
                if (std::fabs(v) > 1e-8)
                  app.push(static_cast<utils::CSRMatrix::ColIndex>(j_), v);
              }
#else
              for (size_t j = 0; j < C; ++j)
              {
                const size_t j_ = j + ket_offset;
                assert(j_ < static_cast<size_t>(dim));
                const double v = MEs[i * C + j];
                if (std::fabs(v) > 1e-8)
                  app.push(static_cast<utils::CSRMatrix::ColIndex>(j_), v);
              }
#endif
            }
          }

          if (!qform_mode)
          {
            // Finalize (run-order + threshold) and stream all completed rows of
            // this term_bra group into 64-stripe mmap slabs in bounded batches.
            for (size_t r = 0; r < total_grp_rows; ++r)
            {
              if (group_buf.row_size(static_cast<uint32_t>(r)) == 0) continue;
              group_buf.extract_row(static_cast<uint32_t>(r), row_tmp);
              const size_t cnt = utils::CSRMatrix::finalize_row(
                  row_tmp, &col_block, sort_scratch);
              if (cnt == 0) continue;
              batch_grows.push_back(grp_global_rows[r]);
              batch_cols.insert(batch_cols.end(), row_tmp.cols.begin(),
                                row_tmp.cols.end());
              batch_vals.insert(batch_vals.end(), row_tmp.vals.begin(),
                                row_tmp.vals.end());
              batch_offs.push_back(static_cast<uint32_t>(batch_cols.size()));
              if (batch_cols.size() >= kFlushEntries) flush_batch();
            }
            flush_batch();
            group_buf.release_excess();
          }
          if (MEs.capacity() > 1'000'000) std::vector<double>().swap(MEs);
        }

        if (qform_mode)
        {
#ifdef USE_OPENMP
#pragma omp critical(square_qform_reduce)
#endif
          for (size_t p = 0; p < n_qpairs; ++p)
            qform_sink->results[p] += t_qacc[p];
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
          std::cerr << "[stats] thread " << tid << " blocks=" << t.blocks
                    << " pairs=" << t.pairs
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
                    << " flush_flops=" << t.flush_flops << std::endl;
        }
#endif
#ifdef USE_OPENMP
        sam::finalize_thread();
      } // pragma omp parallel
#endif

#ifdef TIME_ASSEMBLY
      {
        auto _now = std::chrono::high_resolution_clock::now();
        std::cerr << "[assembly] compute (striped-slab, pre-sorted): "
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
      if (!detail::g_force_full_local_csr)
      {
        print_rss("after OMP block (pre-finalize)", mpi_rank, mpi_size);
        auto [rf, rr] = RMEdb.cache_stats();
        print_rme_mem("after OMP block (pre-finalize)",
                      RMEdb.cache_bytes() / 1e9, rf, rr, mpi_rank, mpi_size);
      }
#endif

      // Release all caches, prep structures, and (when owned) operator tensors
      // BEFORE CSRMatrix::finalize() so nothing overlaps with CSR assembly.
      sam::clear();
      RMEdb.finalize();
      std::vector<ConnectedIrrepPair>().swap(connected_irreps);
      connected_tensors.clear_and_shrink();
      std::vector<uint32_t>().swap(block_id_of_ci);
      std::vector<std::array<int16_t, 5>>().swap(term);
      tensor_shell_info.clear_and_shrink();
      std::vector<size_t>().swap(group_start);
      std::vector<size_t>().swap(group_order);
      std::vector<uint32_t>().swap(col_block);
      std::vector<uint8_t>().swap(irrep_active);
      release_consumed_tensors();
      utils::release_os_memory();

      if (qform_mode) return global;

#ifdef DIAGNOSE_MEMORY
      if (!detail::g_force_full_local_csr)
        print_rss("after sam::clear + RMEdb::finalize", mpi_rank, mpi_size);
#endif

#ifdef USE_MPI
      std::cerr << "Finalize global CSR on rank " << mpi_rank << std::endl;
      global.finalize();
      std::cerr << "Finish computing " << global.size()
                << " matrix elements on rank " << mpi_rank << std::endl;
      if (distributed_mpi) MPI_Barrier(MPI_COMM_WORLD);
#else
      std::cerr << "Finalize global CSR" << std::endl;
      global.finalize();
      std::cout << "Finish computing " << global.size() << " matrix elements"
                << std::endl;
#endif

#ifdef TIME_ASSEMBLY
      {
        auto _now = std::chrono::high_resolution_clock::now();
        std::cerr << "[assembly] teardown+finalize: "
                  << std::chrono::duration<double>(_now - _asm_finalize0)
                         .count()
                  << " s" << std::endl;
      }
#endif

#ifdef DIAGNOSE_MEMORY
      if (!detail::g_force_full_local_csr)
        print_rss("after CSR finalize", mpi_rank, mpi_size);
#endif

      return global;
  }

  utils::CSRMatrix MatrixElements_CSR_move(
      MultiShellTensors_ShareGammas_phys&& tensors,
      const U3xU4::ManyNucleonBasis& basis,
      const U3xU4::Table_gelfand& gelfand_labels)
  {
    struct Reset
    {
      MultiShellTensors_ShareGammas_phys* prev;
      ~Reset() { g_consume_square_tensors = prev; }
    } guard{g_consume_square_tensors};
    g_consume_square_tensors = &tensors;
    return MatrixElements_CSR(tensors, basis, gelfand_labels);
  }

  std::vector<double> MatrixElements_QuadraticForm_move(
      MultiShellTensors_ShareGammas_phys&& tensors,
      const U3xU4::ManyNucleonBasis& basis,
      const U3xU4::Table_gelfand& gelfand_labels,
      std::span<const QuadraticFormPair> pairs)
  {
    if (pairs.empty())
    {
      MultiShellTensors_ShareGammas_phys().swap(tensors);
      return {};
    }
    SquareQFormSink sink{pairs, {}};
    struct Reset
    {
      MultiShellTensors_ShareGammas_phys* prev_t;
      SquareQFormSink* prev_s;
      ~Reset()
      {
        g_consume_square_tensors = prev_t;
        g_square_qform_sink = prev_s;
      }
    } guard{g_consume_square_tensors, g_square_qform_sink};
    g_consume_square_tensors = &tensors;
    g_square_qform_sink = &sink;
    (void)MatrixElements_CSR(tensors, basis, gelfand_labels);
#ifdef USE_MPI
    if (!sink.results.empty())
      MPI_Allreduce(MPI_IN_PLACE, sink.results.data(),
                    static_cast<int>(sink.results.size()),
                    MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
    return std::move(sink.results);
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
