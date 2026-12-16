// Rectangular (two-basis, non-symmetric) CSR matrix-element builder and
// zero-materialization streaming quadratic-form evaluator.
//
// Two execution modes share the same mathematical kernel (UnifiedShareGammas,
// SingleRmeThreadCache, WBlockCache, and MPI 2D cyclic block ownership):
//
//   1. Streaming quadratic-form mode (for Operator::expectationValue /
//      Operator::transitionStrength): never materializes connected_irreps,
//      block_id_of_ci, or any CSRMatrix. Instead it:
//        - computes bra_active / ket_active before prep and compacts active
//          irreps per (dist, gamma) sorted by terminal (U(3) x U(4)) irrep;
//        - stores only compact gamma-level hits (bg, kg -> tensor IDs),
//          thousands of times smaller than the Cartesian irrep-pair list;
//        - streams (term_bra, term_ket) blocks directly in OpenMP tasks with
//          100% WBlockCache and SingleRmeThreadCache locality, exact
//          terminal-irrep tensor pre-filtering, and lazy MEs zero-fill.
//
//   2. CSR matrix assembly mode (for Operator::matrix_CSR / matrix_Eigen):
//        - deterministic 2D cyclic terminal-irrep block ownership across MPI
//          ranks (non-owned pairs are filtered during prep);
//        - flat uint32_t tensor-set and 12-byte ConnectedIrrepPair prep;
//        - disjoint term_bra row-owner groups accumulated in mmap-backed
//          RowGroupBuffer slabs and compacted into 64-stripe CSR slabs.

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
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
    thread_local MultiShellTensors_ShareGammas_phys* g_consume_rect_tensors =
        nullptr;

    struct RectQFormSink
    {
      std::span<const QuadraticFormPair> pairs;
      std::vector<double> results;
    };

    thread_local RectQFormSink* g_rect_qform_sink = nullptr;
  }

  template <typename TensorType>
  utils::CSRMatrix MatrixElements_CSR(
      const std::vector<TensorType>& tensors,
      const U3xU4::ManyNucleonBasis& bras,
      const U3xU4::ManyNucleonBasis& kets,
      const U3xU4::Table_gelfand& gelfand_labels)
  {
    auto release_consumed_tensors = [&]()
    {
      if constexpr (std::is_same_v<TensorType,
                                   MultiShellTensor_ShareGammas_phys>)
      {
        if (g_consume_rect_tensors == &tensors)
        {
          MultiShellTensors_ShareGammas_phys().swap(*g_consume_rect_tensors);
          g_consume_rect_tensors = nullptr;
        }
      }
    };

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

      RectQFormSink* const qform_sink = g_rect_qform_sink;
      const bool qform_mode = (qform_sink != nullptr);

      auto make_empty = [&]()
      {
        if (qform_mode)
        {
          qform_sink->results.assign(qform_sink->pairs.size(), 0.0);
          release_consumed_tensors();
          return utils::CSRMatrix(0, 0, /*alloc_rows=*/false);
        }
        utils::CSRMatrix mat(bras_dim, kets_dim, /*alloc_rows=*/false);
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

      const auto MMJ = std::min(bras_MMJ, kets_MMJ);
      const auto cgcJ = cgcs.get({kets_JJ, JJ_opt, bras_JJ, MMJ, MMJ_opt, MMJ});
      if (std::fabs(cgcJ) == 0.0) return make_empty();

      [[maybe_unused]] int mpi_rank = 0;
      [[maybe_unused]] int mpi_size = 1;
#ifdef USE_MPI
      MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
      MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);
      const bool distributed_mpi =
          (mpi_size > 1) && !detail::g_force_full_local_csr;
#endif

      // =======================================================================
      // MODE 1: ZERO-MATERIALIZATION STREAMING QUADRATIC-FORM PATH
      // =======================================================================
      if (qform_mode)
      {
        auto start = std::chrono::high_resolution_clock::now();
        const auto qpairs = qform_sink->pairs;
        const size_t n_qpairs = qpairs.size();

        // (1) Compute active bra/ket irrep masks before prep so zero-amplitude
        // irreps (and any gammas/distributions containing only inactive irreps)
        // are skipped before matching tensors.
        std::vector<uint8_t> bra_active(bras_irreps.size(), 0);
        std::vector<uint8_t> ket_active(kets_irreps.size(), 0);
        size_t n_active_bra = 0;
        size_t n_active_ket = 0;
        {
          ManyNucleonBasis::Irrep tmp_irr;
          for (size_t id = 0; id < bras_irreps.size(); ++id)
          {
            bras_irreps.fill(id, tmp_irr);
            const auto& lbl = bras_labels[id];
            const size_t irrep_dim =
                tmp_irr.alphamax() *
                (lbl.back()[5] + lbl.back()[0] * lbl.back()[2]);
            const size_t off = bras_irreps.offset(id);
            bool active = false;
            for (const auto& qp : qpairs)
            {
              for (size_t k = 0; k < irrep_dim; ++k)
              {
                if (qp.left[off + k] != 0.0)
                {
                  active = true;
                  break;
                }
              }
              if (active) break;
            }
            if (active)
            {
              bra_active[id] = 1;
              ++n_active_bra;
            }
          }
          for (size_t id = 0; id < kets_irreps.size(); ++id)
          {
            kets_irreps.fill(id, tmp_irr);
            const auto& lbl = kets_labels[id];
            const size_t irrep_dim =
                tmp_irr.alphamax() *
                (lbl.back()[5] + lbl.back()[0] * lbl.back()[2]);
            const size_t off = kets_irreps.offset(id);
            bool active = false;
            for (const auto& qp : qpairs)
            {
              for (size_t k = 0; k < irrep_dim; ++k)
              {
                if (qp.right[off + k] != 0.0)
                {
                  active = true;
                  break;
                }
              }
              if (active) break;
            }
            if (active)
            {
              ket_active[id] = 1;
              ++n_active_ket;
            }
          }
        }
        if (n_active_bra == 0 || n_active_ket == 0) return make_empty();

        // (2) Deduplicate terminal (lam, mu, P1, P2, P3) irreps for both bases
        // and build deterministic 2D cyclic MPI block ownership on (tb, tk).
        using TermKey = std::array<int16_t, 5>;
        auto build_term_map = [](const std::vector<TermKey>& term,
                                 std::vector<TermKey>& unique_terms,
                                 std::vector<uint32_t>& irrep_term_id)
        {
          unique_terms = term;
          std::sort(unique_terms.begin(), unique_terms.end());
          unique_terms.erase(
              std::unique(unique_terms.begin(), unique_terms.end()),
              unique_terms.end());
          irrep_term_id.resize(term.size());
          for (size_t id = 0; id < term.size(); ++id)
          {
            auto it = std::lower_bound(unique_terms.begin(), unique_terms.end(),
                                       term[id]);
            irrep_term_id[id] =
                static_cast<uint32_t>(it - unique_terms.begin());
          }
        };

        std::vector<TermKey> unique_term_bra, unique_term_ket;
        std::vector<uint32_t> bra_term_id, ket_term_id;
        {
          auto term_bra = make_terminal_irreps(bras_irreps);
          auto term_ket = make_terminal_irreps(kets_irreps);
          build_term_map(term_bra, unique_term_bra, bra_term_id);
          build_term_map(term_ket, unique_term_ket, ket_term_id);
        }
        const size_t n_tb = unique_term_bra.size();
        const size_t n_tk = unique_term_ket.size();

#ifdef USE_MPI
        auto make_term_rank_pos =
            [](size_t n_unique, const std::vector<uint32_t>& irrep_term_id,
               const auto& lbls)
        {
          std::vector<uint64_t> term_weight(n_unique, 0);
          for (size_t id = 0; id < irrep_term_id.size(); ++id)
          {
            const auto& bl = lbls[id];
            term_weight[irrep_term_id[id]] +=
                static_cast<uint64_t>(bl.back()[5] +
                                      bl.back()[0] * bl.back()[2]);
          }
          std::vector<uint32_t> order(n_unique);
          std::iota(order.begin(), order.end(), 0u);
          std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b)
          {
            if (term_weight[a] != term_weight[b])
              return term_weight[a] > term_weight[b];
            return a < b;
          });
          std::vector<uint32_t> pos_of_tid(n_unique);
          for (size_t pos = 0; pos < n_unique; ++pos)
            pos_of_tid[order[pos]] = static_cast<uint32_t>(pos);
          return pos_of_tid;
        };

        std::vector<uint32_t> tb_rank_pos, tk_rank_pos;
        if (distributed_mpi)
        {
          tb_rank_pos = make_term_rank_pos(n_tb, bra_term_id, bras_labels);
          tk_rank_pos = make_term_rank_pos(n_tk, ket_term_id, kets_labels);
        }

        auto owns_block = [&](uint32_t tb, uint32_t tk) -> bool
        {
          if (!distributed_mpi) return true;
          const uint64_t rb = tb_rank_pos[tb];
          const uint64_t rk = tk_rank_pos[tk];
          return static_cast<int>((rb + rk) %
                                  static_cast<uint64_t>(mpi_size)) == mpi_rank;
        };
#else
        auto owns_block = [](uint32_t, uint32_t) -> bool { return true; };
#endif

        // (3) Compact active irreps per (dist, gamma), sorted within each gamma
        // by (term_id, irrep_id) and sliced into contiguous TermSlices.
        struct TermSlice
        {
          uint32_t term_id;
          uint32_t id_beg;
          uint32_t id_end;
        };
        struct ActiveGamma
        {
          uint32_t gamma_id;
          uint32_t slice_beg;
          uint32_t slice_end;
        };

        auto build_active_gammas =
            [](const ManyNucleonBasis& basis,
               const std::vector<uint8_t>& active,
               const std::vector<uint32_t>& term_id_of,
               std::vector<uint32_t>& dist_g_off,
               std::vector<ActiveGamma>& gammas_out,
               std::vector<uint32_t>& irrep_ids_out,
               std::vector<TermSlice>& slices_out)
        {
          const size_t n_dists = basis.n_distributions();
          dist_g_off.resize(n_dists + 1, 0);
          std::vector<uint32_t> tmp_ids;
          for (size_t d = 0; d < n_dists; ++d)
          {
            dist_g_off[d] = static_cast<uint32_t>(gammas_out.size());
            for (const auto& [gamma_id, ids] : basis.group_dists[d])
            {
              tmp_ids.clear();
              for (const auto id : ids)
                if (active[id]) tmp_ids.push_back(static_cast<uint32_t>(id));
              if (tmp_ids.empty()) continue;

              std::sort(tmp_ids.begin(), tmp_ids.end(),
                        [&](uint32_t a, uint32_t b)
              {
                if (term_id_of[a] != term_id_of[b])
                  return term_id_of[a] < term_id_of[b];
                return a < b;
              });

              const uint32_t slice_beg =
                  static_cast<uint32_t>(slices_out.size());
              size_t pos = 0;
              while (pos < tmp_ids.size())
              {
                const uint32_t t = term_id_of[tmp_ids[pos]];
                const uint32_t id_beg =
                    static_cast<uint32_t>(irrep_ids_out.size());
                while (pos < tmp_ids.size() && term_id_of[tmp_ids[pos]] == t)
                {
                  irrep_ids_out.push_back(tmp_ids[pos]);
                  ++pos;
                }
                const uint32_t id_end =
                    static_cast<uint32_t>(irrep_ids_out.size());
                slices_out.push_back({t, id_beg, id_end});
              }
              const uint32_t slice_end =
                  static_cast<uint32_t>(slices_out.size());
              gammas_out.push_back({gamma_id, slice_beg, slice_end});
            }
          }
          dist_g_off[n_dists] = static_cast<uint32_t>(gammas_out.size());
        };

        std::vector<uint32_t> bra_dist_g_off, ket_dist_g_off;
        std::vector<ActiveGamma> bra_gammas, ket_gammas;
        std::vector<uint32_t> bra_irrep_ids, ket_irrep_ids;
        std::vector<TermSlice> bra_slices, ket_slices;
        build_active_gammas(bras, bra_active, bra_term_id, bra_dist_g_off,
                            bra_gammas, bra_irrep_ids, bra_slices);
        build_active_gammas(kets, ket_active, ket_term_id, ket_dist_g_off,
                            ket_gammas, ket_irrep_ids, ket_slices);

        std::vector<uint8_t>().swap(bra_active);
        std::vector<uint8_t>().swap(ket_active);
        std::vector<uint32_t>().swap(bra_term_id);
        std::vector<uint32_t>().swap(ket_term_id);

        // Inverted index: for each terminal bra irrep tb, all (bg, id_beg, id_end)
        // slices belonging to tb (ordered by ascending bg).
        struct TbBgSlice
        {
          uint32_t bg;
          uint32_t id_beg;
          uint32_t id_end;
        };
        std::vector<uint32_t> tb_bg_off(n_tb + 1, 0);
        for (const auto& s : bra_slices) ++tb_bg_off[s.term_id + 1];
        for (size_t tb = 0; tb < n_tb; ++tb)
          tb_bg_off[tb + 1] += tb_bg_off[tb];
        std::vector<TbBgSlice> tb_bg_list(bra_slices.size());
        {
          std::vector<uint32_t> cur = tb_bg_off;
          for (uint32_t bg = 0; bg < bra_gammas.size(); ++bg)
          {
            const auto& g = bra_gammas[bg];
            for (uint32_t si = g.slice_beg; si < g.slice_end; ++si)
            {
              const auto& s = bra_slices[si];
              tb_bg_list[cur[s.term_id]++] = {bg, s.id_beg, s.id_end};
            }
          }
        }
        std::vector<TermSlice>().swap(bra_slices);

        // (4) Precompute tensor shell info and deduplicated terminal irreps per
        // tensor for exact O(1)-cached (tb, tk) block pre-filtering.
        auto tensor_shell_info = precompute_tensor_shell_info(tensors);
        std::vector<TermKey> unique_tensor_terms;
        std::vector<uint32_t> tensor_term_off(tensors.size() + 1, 0);
        std::vector<uint32_t> tensor_term_ids;
        {
          boost::unordered_flat_map<TermKey, uint32_t, boost::hash<TermKey>>
              tt_map;
          std::vector<uint32_t> tmp_tt;
          auto register_term = [&](const U3xU4::irrep& irr) -> uint32_t
          {
            const TermKey k{static_cast<int16_t>(irr.lam()),
                            static_cast<int16_t>(irr.mu()),
                            static_cast<int16_t>(irr.P1()),
                            static_cast<int16_t>(irr.P2()),
                            static_cast<int16_t>(irr.P3())};
            auto [it, inserted] =
                tt_map.emplace(k, static_cast<uint32_t>(unique_tensor_terms.size()));
            if (inserted) unique_tensor_terms.push_back(k);
            return it->second;
          };

          for (size_t i = 0; i < tensors.size(); ++i)
          {
            tensor_term_off[i] = static_cast<uint32_t>(tensor_term_ids.size());
            tmp_tt.clear();
            if constexpr (std::is_same_v<TensorType,
                                         MultiShellTensor_ShareGammas_phys>)
            {
              const auto& gammas = tensors[i].Gammas();
              for (const auto& [om, _] : tensors[i].Omegas_LLSSTTstrengths())
              {
                const auto& irr =
                    om.empty() ? gammas[0].u3u4() : om.back().u3u4();
                tmp_tt.push_back(register_term(irr));
              }
            }
            else
            {
              tmp_tt.push_back(register_term(tensors[i].getLastIrrep()));
            }
            std::sort(tmp_tt.begin(), tmp_tt.end());
            tmp_tt.erase(std::unique(tmp_tt.begin(), tmp_tt.end()),
                         tmp_tt.end());
            tensor_term_ids.insert(tensor_term_ids.end(), tmp_tt.begin(),
                                   tmp_tt.end());
          }
          tensor_term_off[tensors.size()] =
              static_cast<uint32_t>(tensor_term_ids.size());
        }

        // (5) Compact gamma-level prep scan (stores only (bg, kg -> tensors2);
        // never materializes the Cartesian product bra_irrep_ids x ket_irrep_ids).
        std::vector<std::pair<uint32_t, uint32_t>> dist_pairs;
        for (size_t b = 0; b < bras.n_distributions(); ++b)
        {
          if (bra_dist_g_off[b] == bra_dist_g_off[b + 1]) continue;
          for (size_t k = 0; k < kets.n_distributions(); ++k)
          {
            if (ket_dist_g_off[k] == ket_dist_g_off[k + 1]) continue;
            dist_pairs.emplace_back(static_cast<uint32_t>(b),
                                    static_cast<uint32_t>(k));
          }
        }

        struct GammaPrepBuf
        {
          std::vector<std::pair<uint32_t, uint32_t>> hits; // (bg, kg)
          std::vector<uint32_t> tensor_ids;
          std::vector<uint32_t> tensor_offsets{0};
        };
        int max_threads = 1;
#ifdef USE_OPENMP
        max_threads = std::max(1, omp_get_max_threads());
#endif
        std::vector<GammaPrepBuf> gbufs(static_cast<size_t>(max_threads));

        const size_t prep_chunk = std::clamp<size_t>(
            dist_pairs.size() / (static_cast<size_t>(max_threads) * 64), 1, 64);
#ifdef USE_OPENMP
#pragma omp parallel
#endif
        {
          int tid = 0;
#ifdef USE_OPENMP
          tid = omp_get_thread_num();
#endif
          GammaPrepBuf& gb = gbufs[static_cast<size_t>(tid)];
          std::vector<uint32_t> tensors1;
          std::vector<uint32_t> tensors2;
          std::vector<int> delta_fallback;
          std::vector<int> bra_dist_to_gamma;
          std::vector<int> ket_dist_to_gamma;
          ShellCouplingMemo coupling_memo(
              tensor_shell_info.shell_checks.size());

#ifdef USE_OPENMP
#pragma omp for schedule(dynamic, prep_chunk)
#endif
          for (size_t p = 0; p < dist_pairs.size(); ++p)
          {
            auto [bra_dist_id, ket_dist_id] = dist_pairs[p];

            auto bra_dist = bras.distribution(bra_dist_id);
            auto ket_dist = kets.distribution(ket_dist_id);

            const DistMatchSummary dist_match = filter_dist_pair_tensors(
                tensor_shell_info, tensors, bra_dist, ket_dist, tensors1,
                delta_fallback);
            if (tensors1.empty()) continue;

            fill_positive_order(bra_dist, bra_dist_to_gamma);
            fill_positive_order(ket_dist, ket_dist_to_gamma);

            const uint32_t bg_beg = bra_dist_g_off[bra_dist_id];
            const uint32_t bg_end = bra_dist_g_off[bra_dist_id + 1];
            const uint32_t kg_beg = ket_dist_g_off[ket_dist_id];
            const uint32_t kg_end = ket_dist_g_off[ket_dist_id + 1];

            for (uint32_t bg = bg_beg; bg < bg_end; ++bg)
            {
              auto bra_gamma = bras.gamma(bra_gammas[bg].gamma_id);

              for (uint32_t kg = kg_beg; kg < kg_end; ++kg)
              {
                auto ket_gamma = kets.gamma(ket_gammas[kg].gamma_id);
                filter_gamma_pair_tensors(
                    tensor_shell_info, tensors1, dist_match, bra_dist_to_gamma,
                    bra_gamma, ket_dist_to_gamma, ket_gamma, coupling_memo,
                    tensors2);
                if (tensors2.empty()) continue;

                gb.hits.emplace_back(bg, kg);
                gb.tensor_ids.insert(gb.tensor_ids.end(), tensors2.begin(),
                                     tensors2.end());
                gb.tensor_offsets.push_back(
                    static_cast<uint32_t>(gb.tensor_ids.size()));
              }
            }
          }
        }

        tensor_shell_info.release_prep_indices();
        std::vector<std::pair<uint32_t, uint32_t>>().swap(dist_pairs);
        std::vector<uint32_t>().swap(bra_dist_g_off);
        std::vector<uint32_t>().swap(ket_dist_g_off);

        // Merge gamma-level hits into FlatTensorSets + per-bg CSR adjacency.
        const size_t n_bg = bra_gammas.size();
        std::vector<ActiveGamma>().swap(bra_gammas);

        size_t total_tids = 0;
        size_t total_hits = 0;
        std::vector<uint32_t> bg_hit_off(n_bg + 1, 0);
        for (const auto& gb : gbufs)
        {
          total_tids += gb.tensor_ids.size();
          total_hits += gb.hits.size();
          for (const auto& [bg, kg] : gb.hits) ++bg_hit_off[bg + 1];
        }
        for (size_t bg = 0; bg < n_bg; ++bg)
          bg_hit_off[bg + 1] += bg_hit_off[bg];

        struct GammaHit
        {
          uint32_t kg;
          uint32_t tset_id;
        };
        FlatTensorSets connected_tensors;
        connected_tensors.ids.reserve(total_tids);
        connected_tensors.offsets.reserve(total_hits + 1);
        std::vector<GammaHit> bg_hits(total_hits);
        {
          std::vector<uint32_t> cur = bg_hit_off;
          for (auto& gb : gbufs)
          {
            const size_t nh = gb.hits.size();
            for (size_t h = 0; h < nh; ++h)
            {
              const uint32_t tset_id =
                  static_cast<uint32_t>(connected_tensors.size());
              const uint32_t t0 = gb.tensor_offsets[h];
              const uint32_t t1 = gb.tensor_offsets[h + 1];
              connected_tensors.ids.insert(connected_tensors.ids.end(),
                                           gb.tensor_ids.begin() + t0,
                                           gb.tensor_ids.begin() + t1);
              connected_tensors.offsets.push_back(
                  static_cast<uint32_t>(connected_tensors.ids.size()));

              const auto [bg, kg] = gb.hits[h];
              bg_hits[cur[bg]++] = {kg, tset_id};
            }
            std::vector<std::pair<uint32_t, uint32_t>>().swap(gb.hits);
            std::vector<uint32_t>().swap(gb.tensor_ids);
            std::vector<uint32_t>().swap(gb.tensor_offsets);
          }
          std::vector<GammaPrepBuf>().swap(gbufs);
        }

        // Preserve terminal-irrep tensor sorting for MultiShellTensor_phys.
        if constexpr (requires (const TensorType& t) { t.getLastIrrep(); })
        {
          const size_t n_sets = connected_tensors.size();
          for (size_t s = 0; s < n_sets; ++s)
          {
            auto beg =
                connected_tensors.ids.begin() + connected_tensors.offsets[s];
            auto end =
                connected_tensors.ids.begin() + connected_tensors.offsets[s + 1];
            std::sort(beg, end, [&](uint32_t a, uint32_t b)
            {
              const auto& ia = tensors[a].getLastIrrep();
              const auto& ib = tensors[b].getLastIrrep();
              return std::array<int, 5>{ia.lam(), ia.mu(), ia.P1(), ia.P2(),
                                        ia.P3()} <
                     std::array<int, 5>{ib.lam(), ib.mu(), ib.P1(), ib.P2(),
                                        ib.P3()};
            });
          }
        }

        // (6) Build balanced OpenMP streaming tasks over (tb, [tk_beg, tk_end)).
        // Each task bounds per-thread bucket memory to a few MB while keeping
        // 100% of a (tb, tk) block contiguous for WBlockCache reuse.
        struct StreamTask
        {
          uint32_t tb;
          uint32_t tk_beg;
          uint32_t tk_end;
          uint64_t est_pairs;
        };
        std::vector<uint64_t> tb_pairs(n_tb, 0);
        std::vector<uint64_t> tb_block_hits(n_tb, 0);
        uint64_t total_owned_pairs = 0;
        size_t n_active_tb = 0;
        for (uint32_t tb = 0; tb < n_tb; ++tb)
        {
          uint64_t pairs_cnt = 0;
          uint64_t hits_cnt = 0;
          for (uint32_t bi = tb_bg_off[tb]; bi < tb_bg_off[tb + 1]; ++bi)
          {
            const auto& bs = tb_bg_list[bi];
            const uint64_t nb = bs.id_end - bs.id_beg;
            for (uint32_t hi = bg_hit_off[bs.bg]; hi < bg_hit_off[bs.bg + 1];
                 ++hi)
            {
              const auto& kg_info = ket_gammas[bg_hits[hi].kg];
              for (uint32_t ksi = kg_info.slice_beg; ksi < kg_info.slice_end;
                   ++ksi)
              {
                const auto& ks = ket_slices[ksi];
                if (!owns_block(tb, ks.term_id)) continue;
                pairs_cnt += nb * (ks.id_end - ks.id_beg);
                ++hits_cnt;
              }
            }
          }
          tb_pairs[tb] = pairs_cnt;
          tb_block_hits[tb] = hits_cnt;
          total_owned_pairs += pairs_cnt;
          if (pairs_cnt > 0) ++n_active_tb;
        }

        constexpr uint64_t kMaxTaskBlockHits = 1'500'000;
        std::vector<StreamTask> tasks;
        if (n_active_tb > 0)
        {
          const size_t min_tasks = static_cast<size_t>(max_threads) * 4;
          const size_t par_chunks =
              (n_active_tb < min_tasks)
                  ? std::max<size_t>(1,
                                     (min_tasks + n_active_tb - 1) / n_active_tb)
                  : 1;
          for (uint32_t tb = 0; tb < n_tb; ++tb)
          {
            if (tb_pairs[tb] == 0) continue;
            const size_t mem_chunks = static_cast<size_t>(
                (tb_block_hits[tb] + kMaxTaskBlockHits - 1) /
                kMaxTaskBlockHits);
            const size_t n_chunks =
                std::min<size_t>(n_tk, std::max(par_chunks, mem_chunks));
            if (n_chunks <= 1)
            {
              tasks.push_back(
                  {tb, 0u, static_cast<uint32_t>(n_tk), tb_pairs[tb]});
            }
            else
            {
              for (size_t c = 0; c < n_chunks; ++c)
              {
                const uint32_t tk_beg = static_cast<uint32_t>(
                    (static_cast<uint64_t>(c) * n_tk) / n_chunks);
                const uint32_t tk_end = static_cast<uint32_t>(
                    (static_cast<uint64_t>(c + 1) * n_tk) / n_chunks);
                if (tk_beg < tk_end)
                  tasks.push_back({tb, tk_beg, tk_end,
                                   (tb_pairs[tb] + n_chunks - 1) / n_chunks});
              }
            }
          }
          std::sort(tasks.begin(), tasks.end(),
                    [](const StreamTask& a, const StreamTask& b)
                    { return a.est_pairs > b.est_pairs; });
        }
        std::vector<uint64_t>().swap(tb_pairs);
        std::vector<uint64_t>().swap(tb_block_hits);

        auto end = std::chrono::high_resolution_clock::now();
        auto elapsed =
            std::chrono::duration_cast<std::chrono::duration<double>>(end -
                                                                      start);
#ifdef USE_MPI
        std::cerr << "Matrix elements preparation time: "
                  << elapsed.count() / 60 << "min on rank " << mpi_rank
                  << std::endl;
        std::cerr << "Number of connected irreps on rank " << mpi_rank << ": "
                  << total_owned_pairs << " (streaming " << total_hits
                  << " gamma hits)" << std::endl;
#else
        std::cout << "Matrix elements preparation time: "
                  << elapsed.count() / 60 << "min" << std::endl;
        std::cout << "Number of connected irreps: " << total_owned_pairs
                  << " (streaming " << total_hits << " gamma hits)"
                  << std::endl;
#endif

        // (7) Streaming compute phase: iterate (tb, tk) blocks directly with
        // 100% WBlockCache & SingleRmeThreadCache locality and exact
        // terminal-irrep tensor pre-filtering.
        qform_sink->results.assign(n_qpairs, 0.0);
        if (total_owned_pairs == 0)
        {
          sam::clear();
          release_consumed_tensors();
          utils::release_os_memory();
          return utils::CSRMatrix(0, 0, /*alloc_rows=*/false);
        }

        const auto& bras_label_ids = bras.llsstt_ids();
        const auto& kets_label_ids = kets.llsstt_ids();
        U3xU4::RME_db RMEdb(std::max(bras.maxShell(), kets.maxShell()));
        tensor_shell_info.bind_rme_db(RMEdb);

        const bool log_progress = []()
        {
          const char* env = std::getenv("SAM_QFORM_PROGRESS");
          return env != nullptr && env[0] != '\0' && env[0] != '0';
        }();
        std::atomic<size_t> done_tasks{0};
        std::atomic<uint64_t> done_pairs{0};
        std::atomic<uint64_t> skipped_pairs{0};
        const auto compute_t0 = std::chrono::steady_clock::now();
        auto last_log_tp = compute_t0;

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
          ManyNucleonBasis::Irrep ket;
          size_t bra_amax = 0;
          size_t bra_offset = 0;
          size_t bra_dim = 0;

          struct BlockHit
          {
            uint32_t bg_beg;
            uint32_t bg_end;
            uint32_t kg_beg;
            uint32_t kg_end;
            uint32_t tset_id;
          };
          std::vector<uint32_t> tk_counts;
          std::vector<uint32_t> tk_offs;
          std::vector<BlockHit> bucketed_hits;
          std::vector<uint8_t> term_compat(unique_tensor_terms.size(), 0);
          std::vector<uint32_t> block_tensors2;
          uint32_t next_blk_id = 0;

          std::vector<double> t_qacc(n_qpairs, 0.0);

#ifdef USE_OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
          for (size_t ti = 0; ti < tasks.size(); ++ti)
          {
            const auto& task = tasks[ti];
            const uint32_t tb = task.tb;
            const uint32_t tk_beg = task.tk_beg;
            const uint32_t tk_end = task.tk_end;
            const uint32_t n_tk_local = tk_end - tk_beg;

            const auto& b_term = unique_term_bra[tb];
            const su3::irrep bra_su3(static_cast<utils::UInt8>(b_term[0]),
                                     static_cast<utils::UInt8>(b_term[1]));
            const u4::irrep bra_u4(static_cast<utils::UInt8>(b_term[2]),
                                   static_cast<utils::UInt8>(b_term[3]),
                                   static_cast<utils::UInt8>(b_term[4]));

            // Counting-sort all owned gamma-hits for (tb, [tk_beg, tk_end))
            // into contiguous tk buckets so each (tb, tk) block builds
            // WBlockCache once.
            tk_counts.assign(n_tk_local, 0);
            for (uint32_t bi = tb_bg_off[tb]; bi < tb_bg_off[tb + 1]; ++bi)
            {
              const auto& bs = tb_bg_list[bi];
              for (uint32_t hi = bg_hit_off[bs.bg]; hi < bg_hit_off[bs.bg + 1];
                   ++hi)
              {
                const auto& kg_info = ket_gammas[bg_hits[hi].kg];
                for (uint32_t ksi = kg_info.slice_beg; ksi < kg_info.slice_end;
                     ++ksi)
                {
                  const uint32_t tk = ket_slices[ksi].term_id;
                  if (tk < tk_beg) continue;
                  if (tk >= tk_end) break;
                  if (!owns_block(tb, tk)) continue;
                  ++tk_counts[tk - tk_beg];
                }
              }
            }

            tk_offs.resize(n_tk_local + 1);
            tk_offs[0] = 0;
            for (uint32_t r = 0; r < n_tk_local; ++r)
              tk_offs[r + 1] = tk_offs[r] + tk_counts[r];
            const uint32_t total_bh = tk_offs[n_tk_local];
            if (total_bh == 0)
            {
              if (log_progress)
                done_tasks.fetch_add(1, std::memory_order_relaxed);
              continue;
            }

            bucketed_hits.resize(total_bh);
            std::copy_n(tk_offs.data(), n_tk_local, tk_counts.data());
            for (uint32_t bi = tb_bg_off[tb]; bi < tb_bg_off[tb + 1]; ++bi)
            {
              const auto& bs = tb_bg_list[bi];
              for (uint32_t hi = bg_hit_off[bs.bg]; hi < bg_hit_off[bs.bg + 1];
                   ++hi)
              {
                const auto& gh = bg_hits[hi];
                const auto& kg_info = ket_gammas[gh.kg];
                for (uint32_t ksi = kg_info.slice_beg; ksi < kg_info.slice_end;
                     ++ksi)
                {
                  const auto& ks = ket_slices[ksi];
                  if (ks.term_id < tk_beg) continue;
                  if (ks.term_id >= tk_end) break;
                  if (!owns_block(tb, ks.term_id)) continue;
                  const uint32_t dst = tk_counts[ks.term_id - tk_beg]++;
                  bucketed_hits[dst] = {bs.id_beg, bs.id_end, ks.id_beg,
                                        ks.id_end, gh.tset_id};
                }
              }
            }

            uint64_t task_done_pairs = 0;
            uint64_t task_skipped_pairs = 0;

            for (uint32_t tk_rel = 0; tk_rel < n_tk_local; ++tk_rel)
            {
              const uint32_t h_beg = tk_offs[tk_rel];
              const uint32_t h_end = tk_offs[tk_rel + 1];
              if (h_beg == h_end) continue;

              const uint32_t tk = tk_beg + tk_rel;
              const auto& k_term = unique_term_ket[tk];
              const su3::irrep ket_su3(static_cast<utils::UInt8>(k_term[0]),
                                       static_cast<utils::UInt8>(k_term[1]));
              const u4::irrep ket_u4(static_cast<utils::UInt8>(k_term[2]),
                                     static_cast<utils::UInt8>(k_term[3]),
                                     static_cast<utils::UInt8>(k_term[4]));

              // Lazily cache terminal SU(3)xSU(4) coupling compatibility for
              // this (tb, tk) block across the small set of unique tensor
              // terminal irreps: 0 = unchecked, 1 = zero, 2 = compatible.
              std::fill(term_compat.begin(), term_compat.end(),
                        static_cast<uint8_t>(0));
              auto tensor_compatible = [&](uint32_t tid) -> bool
              {
                const uint32_t o0 = tensor_term_off[tid];
                const uint32_t o1 = tensor_term_off[tid + 1];
                for (uint32_t o = o0; o < o1; ++o)
                {
                  const uint32_t tt = tensor_term_ids[o];
                  uint8_t st = term_compat[tt];
                  if (st == 0)
                  {
                    const auto& t_irr = unique_tensor_terms[tt];
                    const su3::irrep t_su3(static_cast<utils::UInt8>(t_irr[0]),
                                           static_cast<utils::UInt8>(t_irr[1]));
                    const u4::irrep t_u4(static_cast<utils::UInt8>(t_irr[2]),
                                         static_cast<utils::UInt8>(t_irr[3]),
                                         static_cast<utils::UInt8>(t_irr[4]));
                    st = (u3::Rho(ket_su3, t_su3, bra_su3) > 0 &&
                          u4::Eta(ket_u4, t_u4, bra_u4) > 0)
                             ? 2
                             : 1;
                    term_compat[tt] = st;
                  }
                  if (st == 2) return true;
                }
                return false;
              };

              bool block_activated = false;
              for (uint32_t h = h_beg; h < h_end; ++h)
              {
                const BlockHit& bh = bucketed_hits[h];
                const uint64_t np =
                    static_cast<uint64_t>(bh.bg_end - bh.bg_beg) *
                    static_cast<uint64_t>(bh.kg_end - bh.kg_beg);
                task_done_pairs += np;

                const auto raw_tensors2 = connected_tensors[bh.tset_id];
                block_tensors2.clear();
                for (const uint32_t tid : raw_tensors2)
                  if (tensor_compatible(tid)) block_tensors2.push_back(tid);
                if (block_tensors2.empty())
                {
                  task_skipped_pairs += np;
                  continue;
                }

                if (!block_activated)
                {
                  if (++next_blk_id == 0xFFFFFFFFu) next_blk_id = 0;
                  w_cache.set_block(next_blk_id);
                  block_activated = true;
                }

                uint8_t min_first_shell = 255;
                for (const uint32_t tid : block_tensors2)
                  min_first_shell = std::min(
                      min_first_shell, tensor_shell_info.first_shell[tid]);

                iu.invalidate_run();
                rme_scratch.gamma_run.invalidate();
                for (uint32_t bi = bh.bg_beg; bi < bh.bg_end; ++bi)
                {
                  const uint32_t bra_id = bra_irrep_ids[bi];
                  const auto& bra_labels = bras_labels[bra_id];
                  if (bra_id != cached_bra_id)
                  {
                    bras_irreps.fill(bra_id, bra);
                    bra_amax = bra.alphamax();
                    bra_offset = bras_irreps.offset(bra_id);
                    bra_dim = bra_labels.back()[5] +
                              bra_labels.back()[0] * bra_labels.back()[2];
                    cached_bra_id = bra_id;
                  }

                  for (uint32_t ki = bh.kg_beg; ki < bh.kg_end; ++ki)
                  {
                    const uint32_t ket_id = ket_irrep_ids[ki];
                    kets_irreps.fill(ket_id, ket);
                    const auto& [ubra, uket] =
                        iu.unify_in_run(bra, ket, h, bra_id);
                    const uint8_t max_first_shell =
                        compute_max_first_shell(ubra, uket);
                    if (min_first_shell > max_first_shell) continue;

                    const size_t ket_amax = ket.alphamax();
                    const auto ket_offset = kets_irreps.offset(ket_id);
                    const auto& ket_labels = kets_labels[ket_id];
                    const size_t ket_dim =
                        ket_labels.back()[5] +
                        ket_labels.back()[0] * ket_labels.back()[2];

                    const auto& ket_irr = ubra.omega.empty()
                                              ? uket.gamma[0].u3u4()
                                              : uket.omega.back().u3u4();
                    const auto& bra_irr = ubra.omega.empty()
                                              ? ubra.gamma[0].u3u4()
                                              : ubra.omega.back().u3u4();

                    const size_t R = bra_amax * bra_dim;
                    const size_t C = ket_amax * ket_dim;
                    if (MEs.size() < R * C) MEs.resize(R * C);

                    if (!accumulate_pair_tensors(
                            tensors, block_tensors2, tensor_shell_info,
                            max_first_shell, ubra, uket, bra_irr, ket_irr,
                            bras_label_ids[bra_id], kets_label_ids[ket_id],
                            bra_labels, bra_amax, bra_dim, ket_labels, ket_amax,
                            ket_dim, cgcJ, kets_JJ, JJ_opt, bras_JJ, kets_MMT,
                            MMT_opt, bras_MMT, gelfand_labels, RMEdb, cgcs,
                            racah9, wigU3SO3db, wigU4SU2SU2db, uT_view,
                            single_rme_cache, rme_scratch, w_cache, MEs.data(),
                            /*lazy_zero_me=*/true, h))
                      continue;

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
                  }
                }
              }
            }

            if (MEs.capacity() > 1'000'000) std::vector<double>().swap(MEs);
            rme_scratch.maybe_shrink();
            rme_scratch.gamma_run.maybe_shrink();

            if (log_progress)
            {
              const size_t dt =
                  done_tasks.fetch_add(1, std::memory_order_relaxed) + 1;
              const uint64_t dp =
                  done_pairs.fetch_add(task_done_pairs,
                                       std::memory_order_relaxed) +
                  task_done_pairs;
              const uint64_t sp =
                  skipped_pairs.fetch_add(task_skipped_pairs,
                                          std::memory_order_relaxed) +
                  task_skipped_pairs;
              const auto now = std::chrono::steady_clock::now();
              if (dt == tasks.size() ||
                  std::chrono::duration<double>(now - last_log_tp).count() >=
                      15.0)
              {
#ifdef USE_OPENMP
#pragma omp critical(rect_qform_progress)
#endif
                {
                  const auto now2 = std::chrono::steady_clock::now();
                  if (dt == tasks.size() ||
                      std::chrono::duration<double>(now2 - last_log_tp)
                              .count() >= 15.0)
                  {
                    last_log_tp = now2;
                    const double sec =
                        std::chrono::duration<double>(now2 - compute_t0)
                            .count();
                    const double pct =
                        100.0 * static_cast<double>(dp) /
                        static_cast<double>(std::max<uint64_t>(
                            1, total_owned_pairs));
                    const double skip_pct =
                        100.0 * static_cast<double>(sp) /
                        static_cast<double>(std::max<uint64_t>(1, dp));
                    const double eta =
                        (dp > 0 && dp < total_owned_pairs)
                            ? sec *
                                  static_cast<double>(total_owned_pairs - dp) /
                                  static_cast<double>(dp)
                            : 0.0;
                    std::cerr << std::fixed << std::setprecision(1)
                              << "[qform] tasks=" << dt << "/" << tasks.size()
                              << " pairs=" << dp << "/" << total_owned_pairs
                              << " (" << pct << "%, term-skipped=" << skip_pct
                              << "%)"
                              << " elapsed=" << sec << "s"
                              << " eta=" << eta << "s"
                              << std::setprecision(3) << " rss=" << rss_gb()
                              << "GB peak=" << rss_peak_gb() << "GB"
                              << std::endl;
                  }
                }
              }
            }
          }

#ifdef USE_OPENMP
#pragma omp critical(rect_qform_reduce)
#endif
          for (size_t p = 0; p < n_qpairs; ++p)
            qform_sink->results[p] += t_qacc[p];

#ifdef USE_OPENMP
          sam::finalize_thread();
        } // pragma omp parallel
#endif

#ifdef TIME_ASSEMBLY
        {
          auto _now = std::chrono::high_resolution_clock::now();
          std::cerr << "[assembly] rectangular streaming qform: "
                    << std::chrono::duration<double>(_now - _asm_compute0)
                           .count()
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
        connected_tensors.clear_and_shrink();
        tensor_shell_info.clear_and_shrink();
        std::vector<GammaHit>().swap(bg_hits);
        std::vector<uint32_t>().swap(bg_hit_off);
        std::vector<ActiveGamma>().swap(ket_gammas);
        std::vector<TermSlice>().swap(ket_slices);
        std::vector<uint32_t>().swap(bra_irrep_ids);
        std::vector<uint32_t>().swap(ket_irrep_ids);
        std::vector<uint32_t>().swap(tb_bg_off);
        std::vector<TbBgSlice>().swap(tb_bg_list);
        std::vector<TermKey>().swap(unique_term_bra);
        std::vector<TermKey>().swap(unique_term_ket);
        std::vector<TermKey>().swap(unique_tensor_terms);
        std::vector<uint32_t>().swap(tensor_term_off);
        std::vector<uint32_t>().swap(tensor_term_ids);
        std::vector<StreamTask>().swap(tasks);
#ifdef USE_MPI
        std::vector<uint32_t>().swap(tb_rank_pos);
        std::vector<uint32_t>().swap(tk_rank_pos);
#endif
        release_consumed_tensors();
        utils::release_os_memory();
        return utils::CSRMatrix(0, 0, /*alloc_rows=*/false);
      }

      // =======================================================================
      // MODE 2: CSR MATRIX ASSEMBLY PATH
      // =======================================================================

      // ---------------- PREPARATION PHASE ------------------------------------
      auto start = std::chrono::high_resolution_clock::now();
      auto tensor_shell_info = precompute_tensor_shell_info(tensors);
      auto term_bra = make_terminal_irreps(bras_irreps);
      auto term_ket = make_terminal_irreps(kets_irreps);

#ifdef USE_MPI
      auto make_rank_pos = [](const std::vector<std::array<int16_t, 5>>& term,
                              const auto& lbls)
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
          const auto& bl = lbls[id];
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

        std::vector<uint32_t> rank_pos(term.size());
        for (size_t id = 0; id < term.size(); ++id)
          rank_pos[id] = pos_of_tid[irrep_term_id[id]];
        return rank_pos;
      };

      std::vector<uint32_t> term_bra_rank_pos, term_ket_rank_pos;
      if (distributed_mpi)
      {
        term_bra_rank_pos = make_rank_pos(term_bra, bras_labels);
        term_ket_rank_pos = make_rank_pos(term_ket, kets_labels);
      }

      auto owns_pair = [&](size_t bra_id, size_t ket_id) -> bool
      {
        if (!distributed_mpi) return true;
        const uint64_t rb = term_bra_rank_pos[bra_id];
        const uint64_t rk = term_ket_rank_pos[ket_id];
        return static_cast<int>((rb + rk) % static_cast<uint64_t>(mpi_size)) ==
               mpi_rank;
      };
#endif

      // (I) Flatten all (bra_dist, ket_dist) pairs.
      std::vector<std::pair<uint32_t, uint32_t>> dist_pairs;
      dist_pairs.reserve(bras.n_distributions() * kets.n_distributions());
      for (size_t b = 0; b < bras.n_distributions(); ++b)
        for (size_t k = 0; k < kets.n_distributions(); ++k)
          dist_pairs.emplace_back(static_cast<uint32_t>(b),
                                  static_cast<uint32_t>(k));

      // (II) Per-thread flat prep accumulators (zero per-gamma-hit mallocs).
      int max_threads = 1;
#ifdef USE_OPENMP
      max_threads = std::max(1, omp_get_max_threads());
#endif
      std::vector<PrepThreadBuf> tbufs(static_cast<size_t>(max_threads));

      // (III) Filter connected tensors and irrep pairs in parallel.
      const size_t prep_chunk = std::clamp<size_t>(
          dist_pairs.size() / (static_cast<size_t>(max_threads) * 64), 1, 64);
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
        std::vector<int> bra_dist_to_gamma;
        std::vector<int> ket_dist_to_gamma;
        ShellCouplingMemo coupling_memo(tensor_shell_info.shell_checks.size());

#ifdef USE_OPENMP
#pragma omp for schedule(dynamic, prep_chunk)
#endif
        for (size_t p = 0; p < dist_pairs.size(); ++p)
        {
          auto [bra_dist_id, ket_dist_id] = dist_pairs[p];

          auto bra_dist = bras.distribution(bra_dist_id);
          auto ket_dist = kets.distribution(ket_dist_id);

          const DistMatchSummary dist_match = filter_dist_pair_tensors(
              tensor_shell_info, tensors, bra_dist, ket_dist, tensors1,
              delta_fallback);
          if (tensors1.empty()) continue;

          const auto& bra_gamma_irreps_ids = bras.group_dists[bra_dist_id];
          const auto& ket_gamma_irreps_ids = kets.group_dists[ket_dist_id];
          fill_positive_order(bra_dist, bra_dist_to_gamma);
          fill_positive_order(ket_dist, ket_dist_to_gamma);

          for (const auto& [bra_gamma_id, bra_irrep_ids] : bra_gamma_irreps_ids)
          {
            auto bra_gamma = bras.gamma(bra_gamma_id);

            for (const auto& [ket_gamma_id, ket_irrep_ids] :
                 ket_gamma_irreps_ids)
            {
              auto ket_gamma = kets.gamma(ket_gamma_id);
              filter_gamma_pair_tensors(
                  tensor_shell_info, tensors1, dist_match, bra_dist_to_gamma,
                  bra_gamma, ket_dist_to_gamma, ket_gamma, coupling_memo,
                  tensors2);
              if (tensors2.empty()) continue;

              const size_t pair_start = tb.irrep_pairs.size();
              for (const auto& bra_id : bra_irrep_ids)
              {
                for (const auto& ket_id : ket_irrep_ids)
                {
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

      tensor_shell_info.release_prep_indices();
      std::vector<std::pair<uint32_t, uint32_t>>().swap(dist_pairs);
#ifdef USE_MPI
      std::vector<uint32_t>().swap(term_bra_rank_pos);
      std::vector<uint32_t>().swap(term_ket_rank_pos);
#endif

      // (IV) Parallel 2-pass counting scatter-merge from tbufs into term_bra
      // buckets + parallel per-bucket sort by (ket_rank, tset_id, bra_id,
      // ket_id) + parallel block_id_of_ci & disjoint term_bra group spans.
      FlatTensorSets connected_tensors;
      std::vector<ConnectedIrrepPair> connected_irreps;
      auto [block_id_of_ci, group_start] = merge_and_reorder_prep_tbufs(
          tbufs, connected_tensors, connected_irreps, tensors, term_bra,
          term_ket);

      const size_t n_groups = group_start.empty() ? 0 : group_start.size() - 1;
      std::vector<size_t> group_order(n_groups);
      for (size_t g = 0; g < n_groups; ++g) group_order[g] = g;
      std::sort(group_order.begin(), group_order.end(),
                [&](size_t a, size_t b)
                {
                  return (group_start[a + 1] - group_start[a]) >
                         (group_start[b + 1] - group_start[b]);
                });

      const auto& bras_label_ids = bras.llsstt_ids();
      const auto& kets_label_ids = kets.llsstt_ids();

      // Ket column -> ket irrep id map for CSR col_block run ordering.
      std::vector<uint32_t> col_block(kets_dim);
      {
        ManyNucleonBasis::Irrep tmp_irr;
        for (size_t id = 0; id < kets_irreps.size(); ++id)
        {
          kets_irreps.fill(id, tmp_irr);
          const auto& lbl = kets_labels[id];
          const size_t irrep_dim =
              tmp_irr.alphamax() *
              (lbl.back()[5] + lbl.back()[0] * lbl.back()[2]);
          const size_t off = kets_irreps.offset(id);
          assert(off + irrep_dim <= static_cast<size_t>(kets_dim));
          std::fill(col_block.begin() + off,
                    col_block.begin() + off + irrep_dim,
                    static_cast<uint32_t>(id));
        }
      }

      auto end = std::chrono::high_resolution_clock::now();
      auto elapsed =
          std::chrono::duration_cast<std::chrono::duration<double>>(end -
                                                                    start);
#ifdef USE_MPI
      std::cerr << "Matrix elements preparation time: " << elapsed.count() / 60
                << "min on rank " << mpi_rank << std::endl;
      std::cerr << "Number of connected irreps on rank " << mpi_rank << ": "
                << connected_irreps.size() << std::endl;
#else
      std::cout << "Matrix elements preparation time: " << elapsed.count() / 60
                << "min" << std::endl;
      std::cout << "Number of connected irreps: " << connected_irreps.size()
                << std::endl;
#endif

      // ---------------- COMPUTE PHASE ----------------------------------------
      utils::CSRMatrix global(bras_dim, kets_dim, /*alloc_rows=*/false);
      global.init_striped(64);
      U3xU4::RME_db RMEdb(std::max(bras.maxShell(), kets.maxShell()));
      tensor_shell_info.bind_rme_db(RMEdb);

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

        std::vector<uint32_t> grp_bra_ids;
        std::vector<uint32_t> grp_bra_local_off;
        std::vector<uint32_t> grp_global_rows;
        utils::CSRMatrix::RowGroupBuffer group_buf;
        utils::CSRMatrix::RowData row_tmp;
        utils::CSRMatrix::RowSortScratch sort_scratch;
        std::vector<uint32_t> batch_grows;
        std::vector<uint32_t> batch_offs{0};
        std::vector<utils::CSRMatrix::ColIndex> batch_cols;
        std::vector<double> batch_vals;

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
            bras_irreps.fill(bid, bra);
            const auto& bl = bras_labels[bid];
            const size_t bdim = bl.back()[5] + bl.back()[0] * bl.back()[2];
            const size_t R = bra.alphamax() * bdim;
            const size_t boff = bras_irreps.offset(bid);
            grp_bra_local_off[bi] = static_cast<uint32_t>(total_grp_rows);
            for (size_t r = 0; r < R; ++r)
              grp_global_rows.push_back(static_cast<uint32_t>(boff + r));
            total_grp_rows += R;
          }
          group_buf.reset(total_grp_rows);
          cached_bra_id = static_cast<size_t>(-1);
          iu.invalidate_run();
          rme_scratch.gamma_run.invalidate();

          for (size_t ci = ci_beg; ci < ci_end; ++ci)
          {
            const uint32_t bra_id = connected_irreps[ci].bra_id;
            const uint32_t ket_id = connected_irreps[ci].ket_id;
            const uint32_t connected_tensors_id = connected_irreps[ci].tset_id;

            w_cache.set_block(block_id_of_ci[ci]);

            const auto tensors2 = connected_tensors[connected_tensors_id];

            const auto& bra_labels = bras_labels[bra_id];
            if (bra_id != cached_bra_id)
            {
              bras_irreps.fill(bra_id, bra);
              bra_amax = bra.alphamax();
              bra_offset = bras_irreps.offset(bra_id);
              bra_dim = bra_labels.back()[5] +
                        bra_labels.back()[0] * bra_labels.back()[2];
              auto bit = std::lower_bound(grp_bra_ids.begin(),
                                          grp_bra_ids.end(), bra_id);
              assert(bit != grp_bra_ids.end() && *bit == bra_id);
              cached_local_bra_off = grp_bra_local_off[static_cast<size_t>(
                  bit - grp_bra_ids.begin())];
              cached_bra_id = bra_id;
            }

            kets_irreps.fill(ket_id, ket);
            const size_t ket_amax = ket.alphamax();
            const auto ket_offset = kets_irreps.offset(ket_id);
            const auto& ket_labels = kets_labels[ket_id];
            const size_t ket_dim = ket_labels.back()[5] +
                                   ket_labels.back()[0] * ket_labels.back()[2];

            const auto& [ubra, uket] =
                iu.unify_in_run(bra, ket, connected_tensors_id, bra_id);
            const uint8_t max_first_shell = compute_max_first_shell(ubra, uket);
            const auto& ket_irr = ubra.omega.empty() ? uket.gamma[0].u3u4()
                                                     : uket.omega.back().u3u4();
            const auto& bra_irr = ubra.omega.empty() ? ubra.gamma[0].u3u4()
                                                     : ubra.omega.back().u3u4();

            const size_t R = bra_amax * bra_dim;
            const size_t C = ket_amax * ket_dim;
            if (MEs.size() < R * C) MEs.resize(R * C);

            if (!accumulate_pair_tensors(
                    tensors, tensors2, tensor_shell_info, max_first_shell, ubra,
                    uket, bra_irr, ket_irr, bras_label_ids[bra_id],
                    kets_label_ids[ket_id], bra_labels, bra_amax, bra_dim,
                    ket_labels, ket_amax, ket_dim, cgcJ, kets_JJ, JJ_opt,
                    bras_JJ, kets_MMT, MMT_opt, bras_MMT, gelfand_labels, RMEdb,
                    cgcs, racah9, wigU3SO3db, wigU4SU2SU2db, uT_view,
                    single_rme_cache, rme_scratch, w_cache, MEs.data(),
                    /*lazy_zero_me=*/true, connected_tensors_id))
              continue;

            for (size_t i = 0; i < R; ++i)
            {
              auto app = group_buf.appender(
                  static_cast<uint32_t>(cached_local_bra_off + i));
              for (size_t j = 0; j < C; ++j)
              {
                const double v = MEs[i * C + j];
                if (std::fabs(v) > 1e-10)
                  app.push(
                      static_cast<utils::CSRMatrix::ColIndex>(j + ket_offset),
                      v);
              }
            }
          }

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
          if (MEs.capacity() > 1'000'000) std::vector<double>().swap(MEs);
          rme_scratch.gamma_run.maybe_shrink();
        }

#ifdef USE_OPENMP
        sam::finalize_thread();
      } // pragma omp parallel
#endif

#ifdef TIME_ASSEMBLY
      {
        auto _now = std::chrono::high_resolution_clock::now();
        std::cerr << "[assembly] rectangular compute (striped-slab): "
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
      std::vector<ConnectedIrrepPair>().swap(connected_irreps);
      connected_tensors.clear_and_shrink();
      std::vector<uint32_t>().swap(block_id_of_ci);
      std::vector<std::array<int16_t, 5>>().swap(term_bra);
      std::vector<std::array<int16_t, 5>>().swap(term_ket);
      tensor_shell_info.clear_and_shrink();
      std::vector<size_t>().swap(group_start);
      std::vector<size_t>().swap(group_order);
      std::vector<uint32_t>().swap(col_block);
      release_consumed_tensors();
      utils::release_os_memory();

#ifdef USE_MPI
      std::cerr << "Finalize rectangular CSR on rank " << mpi_rank << std::endl;
      global.finalize();
      std::cerr << "Finish computing " << global.size()
                << " matrix elements on rank " << mpi_rank << std::endl;
      if (distributed_mpi) MPI_Barrier(MPI_COMM_WORLD);
#else
      global.finalize();
      std::cout << "Finish computing " << global.size() << " matrix elements"
                << std::endl;
#endif

      return global;
  }

  utils::CSRMatrix MatrixElements_CSR_move(
      MultiShellTensors_ShareGammas_phys&& tensors,
      const U3xU4::ManyNucleonBasis& bras,
      const U3xU4::ManyNucleonBasis& kets,
      const U3xU4::Table_gelfand& gelfand_labels)
  {
    struct Reset
    {
      MultiShellTensors_ShareGammas_phys* prev;
      ~Reset() { g_consume_rect_tensors = prev; }
    } guard{g_consume_rect_tensors};
    g_consume_rect_tensors = &tensors;
    return MatrixElements_CSR(tensors, bras, kets, gelfand_labels);
  }

  std::vector<double> MatrixElements_QuadraticForm_move(
      MultiShellTensors_ShareGammas_phys&& tensors,
      const U3xU4::ManyNucleonBasis& bras,
      const U3xU4::ManyNucleonBasis& kets,
      const U3xU4::Table_gelfand& gelfand_labels,
      std::span<const QuadraticFormPair> pairs)
  {
    if (pairs.empty())
    {
      MultiShellTensors_ShareGammas_phys().swap(tensors);
      return {};
    }
    RectQFormSink sink{pairs, {}};
    struct Reset
    {
      MultiShellTensors_ShareGammas_phys* prev_t;
      RectQFormSink* prev_s;
      ~Reset()
      {
        g_consume_rect_tensors = prev_t;
        g_rect_qform_sink = prev_s;
      }
    } guard{g_consume_rect_tensors, g_rect_qform_sink};
    g_consume_rect_tensors = &tensors;
    g_rect_qform_sink = &sink;
    (void)MatrixElements_CSR(tensors, bras, kets, gelfand_labels);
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
      const U3xU4::ManyNucleonBasis& bras,
      const U3xU4::ManyNucleonBasis& kets,
      const U3xU4::Table_gelfand& gelfand_labels);

  template utils::CSRMatrix MatrixElements_CSR(
      const MultiShellTensors_ShareGammas_phys& tensors,
      const U3xU4::ManyNucleonBasis& bras,
      const U3xU4::ManyNucleonBasis& kets,
      const U3xU4::Table_gelfand& gelfand_labels);
} // namespace U3xU4
