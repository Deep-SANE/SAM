#include <U3xU4OnDemandHamiltonian.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include <so3Coeffs/SO3_CGC.h>
#include <so3Coeffs/SO3_Fano.h>

#include <U3SO3xU3SO3.h>
#include <U4SU2SU2xU4SU2SU2.h>

#include <OperatorJT.h>
#include <U3xU4MultiShellTensorsME_helpers.h>
#include <sam.h>

namespace U3xU4
{

namespace
{

struct AsmBlockGroup
{
  uint32_t asm_block_id;
  size_t begin;
  size_t end;
  size_t cost;
};

struct RowColVal
{
  int64_t row;
  int64_t col;
  double val;
};

} // namespace

OnDemandHamiltonian::OnDemandHamiltonian(const U3xU4::ManyNucleonBasis& basis,
                                         const std::string& interaction, int hw,
                                         double lawson, bool clear_after_query)
    : basis_(basis),
      interaction_(interaction),
      hw_(hw),
      lawson_(lawson),
      clear_after_query_(clear_after_query),
      dim_(basis.dim()),
      n_irreps_(basis.irreps().size()),
      JJ_(basis.JJ()),
      MMJ_(basis.JJ()),
      MMT_(basis.MMT()),
      ho_labels_(basis.maxShell()),
      gelfand_labels_(basis.maxShell()),
      rme_db_(basis.maxShell())
{
  JT::Operator op(interaction_, basis_.N(), basis_.Z(), hw_, basis_.Nmax(),
                  ho_labels_, gelfand_labels_);
  if (lawson_ != 0.0) op.set_Lawson(lawson_);
  tensors_ = op.expand();

  if (!tensors_.empty())
  {
    JJ_opt_ = tensors_[0].JJ();
    MMJ_opt_ = tensors_[0].MMJ();
    assert(MMJ_opt_ == 0);
    MMT_opt_ = tensors_[0].MMT();
    cgcJ_ = utils::cgcs().get({JJ_, JJ_opt_, JJ_, MMJ_, MMJ_opt_, MMJ_});
  }

  prepare_selection_graph();
}

void OnDemandHamiltonian::clear_caches(bool flush_rme)
{
  sam::clear();
  if (flush_rme)
  {
    int finalized = 0;
#ifdef USE_MPI
    MPI_Finalized(&finalized);
#endif
    if (!finalized) rme_db_.finalize();
  }
}

void OnDemandHamiltonian::prepare_selection_graph()
{
  const auto irreps = basis_.irreps();
  const auto& labels = basis_.decomposition();
  const int D = basis_.maxShell() + 1;

  irrep_offset_.resize(n_irreps_ + 1, 0);
  irrep_amax_.resize(n_irreps_, 0);
  irrep_block_dim_.resize(n_irreps_, 0);
  irrep_dim_.resize(n_irreps_, 0);
  irrep_user_block_.resize(n_irreps_, 0);
  state_to_irrep_.resize(dim_, 0);

  std::vector<std::array<int16_t, 5>> term(n_irreps_);
  std::vector<std::array<int16_t, 7>> user_keys(n_irreps_);
  std::vector<U3xU4::irrep> irrep_term_u3u4(n_irreps_);

  for (size_t id = 0; id < n_irreps_; ++id)
  {
    const auto irr = irreps[id];
    const auto& irr_labels = labels[id];
    const uint64_t off = irreps.offset(id);
    const uint32_t amax = static_cast<uint32_t>(irr.alphamax());
    const uint32_t bdim = static_cast<uint32_t>(
        irr_labels.back()[5] + irr_labels.back()[0] * irr_labels.back()[2]);
    const uint32_t idim = amax * bdim;

    irrep_offset_[id] = off;
    irrep_amax_[id] = amax;
    irrep_block_dim_[id] = bdim;
    irrep_dim_[id] = idim;

    for (uint64_t s = off; s < off + idim; ++s)
    {
      state_to_irrep_[s] = static_cast<uint32_t>(id);
    }

    const U3xU4::irrep& t =
        irr.omega.empty() ? irr.gamma[0].u3u4() : irr.omega.back().u3u4();
    irrep_term_u3u4[id] = t;
    term[id] = {static_cast<int16_t>(t.lam()), static_cast<int16_t>(t.mu()),
                static_cast<int16_t>(t.P1()), static_cast<int16_t>(t.P2()),
                static_cast<int16_t>(t.P3())};

    const auto padded = U3xU4::IrrepUnifier::pad(irr, D);
    if (D > 1)
    {
      const auto& last = padded.omega.back();
      user_keys[id] = {static_cast<int16_t>(last.u3().n13()),
                       static_cast<int16_t>(last.u3().n23()),
                       static_cast<int16_t>(last.u3().n33()),
                       static_cast<int16_t>(last.u4().n14()),
                       static_cast<int16_t>(last.u4().n24()),
                       static_cast<int16_t>(last.u4().n34()),
                       static_cast<int16_t>(last.u4().n44())};
    }
    else
    {
      const auto& g0 = padded.gamma[0];
      user_keys[id] = {static_cast<int16_t>(g0.u3().n13()),
                       static_cast<int16_t>(g0.u3().n23()),
                       static_cast<int16_t>(g0.u3().n33()),
                       static_cast<int16_t>(g0.u4().n14()),
                       static_cast<int16_t>(g0.u4().n24()),
                       static_cast<int16_t>(g0.u4().n34()),
                       static_cast<int16_t>(g0.u4().n44())};
    }
  }
  irrep_offset_[n_irreps_] = dim_;

  // Assign terminal-irrep block IDs in lexicographic order of normalized
  // terminal [f1, f2, f3, g1, g2, g3, g4] labels
  std::vector<U3xU4::irrep> term_block_u3u4;
  {
    auto unique_keys = user_keys;
    std::sort(unique_keys.begin(), unique_keys.end());
    unique_keys.erase(std::unique(unique_keys.begin(), unique_keys.end()),
                      unique_keys.end());
    n_user_blocks_ = unique_keys.size();
    term_block_u3u4.resize(n_user_blocks_);
    std::vector<uint8_t> term_block_set(n_user_blocks_, 0);

    for (size_t id = 0; id < n_irreps_; ++id)
    {
      auto it = std::lower_bound(unique_keys.begin(), unique_keys.end(),
                                 user_keys[id]);
      const uint32_t ub =
          static_cast<uint32_t>(std::distance(unique_keys.begin(), it));
      irrep_user_block_[id] = ub;
      if (!term_block_set[ub])
      {
        term_block_u3u4[ub] = irrep_term_u3u4[id];
        term_block_set[ub] = 1;
      }
    }
  }

  diag_pair_ci_.assign(n_irreps_, std::numeric_limits<uint32_t>::max());
  pairs_by_bra_.resize(n_irreps_);
  pairs_by_ket_.resize(n_irreps_);
  diag_user_block_pairs_.resize(n_user_blocks_);

  if (tensors_.empty() || std::fabs(cgcJ_) == 0.0 || n_irreps_ == 0)
  {
    return;
  }

  // Precompute per-tensor active-shell bitmasks and terminal operator irreps
  const bool use_shell_bitmask = (basis_.maxShell() < 64);
  std::vector<uint64_t> tensor_shell_mask(tensors_.size(), 0);
  size_t max_tensor_shells = 0;

  using OpTermKey = std::array<int, 6>; // (lam, mu, n14, n24, n34, n44)
  std::map<OpTermKey, uint32_t> op_term_map;
  std::vector<std::pair<u3::irrep, u4::irrep>> unique_op_terms;
  std::vector<std::vector<uint32_t>> tensor_op_term_ids(tensors_.size());

  auto register_op_term = [&](const u3::irrep& u3_irr, const u4::irrep& u4_irr)
  {
    const OpTermKey key = {u3_irr.lam(), u3_irr.mu(),  u4_irr.n14(),
                           u4_irr.n24(), u4_irr.n34(), u4_irr.n44()};
    auto [it, inserted] = op_term_map.emplace(
        key, static_cast<uint32_t>(unique_op_terms.size()));
    if (inserted) unique_op_terms.emplace_back(u3_irr, u4_irr);
    return it->second;
  };

  for (size_t i = 0; i < tensors_.size(); ++i)
  {
    const auto& gammas = tensors_[i].Gammas();
    max_tensor_shells = std::max(max_tensor_shells, gammas.size());
    if (use_shell_bitmask)
    {
      uint64_t mask = 0;
      for (const auto& G : gammas)
      {
        mask |= (uint64_t{1} << G.shell());
      }
      tensor_shell_mask[i] = mask;
    }

    auto& ids = tensor_op_term_ids[i];
    if (gammas.size() == 1)
    {
      ids.push_back(register_op_term(gammas[0].u3(), gammas[0].u4()));
    }
    else
    {
      for (const auto& [Omega, _] : tensors_[i].Omegas_LLSSTTstrengths())
      {
        if (!Omega.empty())
        {
          const auto& ob = Omega.back();
          ids.push_back(register_op_term(ob.u3(), ob.u4()));
        }
      }
    }
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  }

  const size_t n_op_terms = unique_op_terms.size();
  const size_t n_op_words = (n_op_terms + 63) / 64;
  std::vector<uint64_t> tensor_op_bits(tensors_.size() * n_op_words, 0);
  for (size_t i = 0; i < tensors_.size(); ++i)
  {
    for (uint32_t op_id : tensor_op_term_ids[i])
    {
      tensor_op_bits[i * n_op_words + (op_id >> 6)] |=
          (uint64_t{1} << (op_id & 63u));
    }
  }

  // Precompute terminal-irrep U(3) x U(4) coupling table across all
  // (ub_bra, ub_ket) pairs: bit op_id is set iff op_id couples ub_ket -> ub_bra
  std::vector<uint64_t> term_allowed(
      n_user_blocks_ * n_user_blocks_ * n_op_words, 0);
  if (n_op_words > 0)
  {
#pragma omp parallel for schedule(dynamic)
    for (size_t ub_bra = 0; ub_bra < n_user_blocks_; ++ub_bra)
    {
      const auto& b_u3 = term_block_u3u4[ub_bra].u3();
      const auto& b_u4 = term_block_u3u4[ub_bra].u4();
      for (size_t ub_ket = 0; ub_ket < n_user_blocks_; ++ub_ket)
      {
        const auto& k_u3 = term_block_u3u4[ub_ket].u3();
        const auto& k_u4 = term_block_u3u4[ub_ket].u4();
        const size_t base = (ub_bra * n_user_blocks_ + ub_ket) * n_op_words;
        for (size_t op_id = 0; op_id < n_op_terms; ++op_id)
        {
          if (u3::Rho(k_u3, unique_op_terms[op_id].first, b_u3) > 0 &&
              u4::Eta(k_u4, unique_op_terms[op_id].second, b_u4) > 0)
          {
            term_allowed[base + (op_id >> 6)] |=
                (uint64_t{1} << (op_id & 63u));
          }
        }
      }
    }
  }

  // Parallel selection-rule scan over distribution pairs (bra_dist >= ket_dist)
  std::vector<std::pair<size_t, size_t>> dist_pairs;
  for (size_t b = 0; b < basis_.n_distributions(); ++b)
  {
    for (size_t k = 0; k <= b; ++k)
    {
      dist_pairs.emplace_back(b, k);
    }
  }

  struct GammaHit
  {
    std::vector<size_t> tensors2;
    std::vector<std::pair<uint32_t, uint32_t>> irrep_pairs;
  };
  std::vector<std::vector<GammaHit>> all_results(dist_pairs.size());

#pragma omp parallel for schedule(dynamic)
  for (size_t p = 0; p < dist_pairs.size(); ++p)
  {
    auto [bra_dist_id, ket_dist_id] = dist_pairs[p];

    auto bra_dist = basis_.distribution(bra_dist_id);
    const auto& bra_gamma_irreps_ids = basis_.group_dists[bra_dist_id];
    auto bra_dist_to_gamma = map_by_positive_order(bra_dist);

    auto ket_dist = basis_.distribution(ket_dist_id);
    const auto& ket_gamma_irreps_ids = basis_.group_dists[ket_dist_id];
    auto ket_dist_to_gamma = map_by_positive_order(ket_dist);

    auto all_shells_particles = [&](const auto& tensor)
    {
      std::vector<int> delta(ket_dist.size(), 0);
      for (const auto& G : tensor.Gammas())
      {
        auto n = G.shell();
        if (static_cast<size_t>(n) >= ket_dist.size()) return false;
        delta[n] = G.num_ads() - G.num_ats();
        if (ket_dist[n] < G.num_ats()) return false;
      }
      for (size_t n = 0; n < ket_dist.size(); ++n)
      {
        if (ket_dist[n] + delta[n] != bra_dist[n]) return false;
      }
      return true;
    };

    std::vector<size_t> tensors1;
    tensors1.reserve(100);
    for (size_t i = 0; i < tensors_.size(); ++i)
    {
      if (all_shells_particles(tensors_[i])) tensors1.push_back(i);
    }
    if (tensors1.empty()) continue;

    std::vector<uint64_t> tensors2_op_bits(n_op_words, 0);
    std::vector<uint8_t> diff_shells;
    if (!use_shell_bitmask) diff_shells.resize(ket_dist.size(), 0);

    for (const auto& [bra_gamma_id, bra_irrep_ids] : bra_gamma_irreps_ids)
    {
      auto bra_gamma = basis_.gamma(bra_gamma_id);

      for (const auto& [ket_gamma_id, ket_irrep_ids] : ket_gamma_irreps_ids)
      {
        if (bra_gamma_id < ket_gamma_id) continue;
        auto ket_gamma = basis_.gamma(ket_gamma_id);

        // Shells where bra_gamma and ket_gamma differ must be acted on by the
        // tensor (spectator shells act as Identity and require exact equality).
        uint64_t diff_mask = 0;
        size_t n_diff = 0;
        if (!use_shell_bitmask)
          std::fill(diff_shells.begin(), diff_shells.end(), 0);
        for (size_t n = 0; n < ket_dist.size(); ++n)
        {
          const int bi = bra_dist_to_gamma[n];
          const int ki = ket_dist_to_gamma[n];
          bool differs = false;
          if (bi >= 0 && ki >= 0)
          {
            const auto& bg = bra_gamma[bi];
            const auto& kg = ket_gamma[ki];
            differs = (bg.su3 != kg.su3 || bg.u4 != kg.u4 ||
                       bg.alphamax != kg.alphamax);
          }
          else if ((bi >= 0) != (ki >= 0))
          {
            differs = true;
          }
          if (differs)
          {
            ++n_diff;
            if (use_shell_bitmask)
              diff_mask |= (uint64_t{1} << n);
            else
              diff_shells[n] = 1;
          }
        }
        if (n_diff > max_tensor_shells) continue;

        auto spectator_shells_ok = [&](size_t tensor_idx)
        {
          if (use_shell_bitmask)
          {
            return (diff_mask & ~tensor_shell_mask[tensor_idx]) == 0;
          }
          size_t covered = 0;
          for (const auto& G : tensors_[tensor_idx].Gammas())
          {
            const size_t n = static_cast<size_t>(G.shell());
            if (n < diff_shells.size() && diff_shells[n]) ++covered;
          }
          return covered == n_diff;
        };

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
          if (!spectator_shells_ok(i)) continue;
          if (all_shells_coupling(tensors_[i])) tensors2.push_back(i);
        }
        if (tensors2.empty()) continue;

        // Union of terminal operator irreps available in tensors2
        std::fill(tensors2_op_bits.begin(), tensors2_op_bits.end(), 0);
        for (const auto& i : tensors2)
        {
          const size_t off_t = i * n_op_words;
          for (size_t w = 0; w < n_op_words; ++w)
          {
            tensors2_op_bits[w] |= tensor_op_bits[off_t + w];
          }
        }

        std::vector<std::pair<uint32_t, uint32_t>> irrep_pairs;
        for (const auto& bra_id : bra_irrep_ids)
        {
          const size_t ub_bra = irrep_user_block_[bra_id];
          const size_t row_off = ub_bra * n_user_blocks_;
          for (const auto& ket_id : ket_irrep_ids)
          {
            if (bra_id < ket_id) continue;
            if (n_op_words > 0)
            {
              const size_t base =
                  (row_off + irrep_user_block_[ket_id]) * n_op_words;
              bool allowed = false;
              for (size_t w = 0; w < n_op_words; ++w)
              {
                if ((tensors2_op_bits[w] & term_allowed[base + w]) != 0)
                {
                  allowed = true;
                  break;
                }
              }
              if (!allowed) continue;
            }
            irrep_pairs.emplace_back(static_cast<uint32_t>(bra_id),
                                     static_cast<uint32_t>(ket_id));
          }
        }
        if (!irrep_pairs.empty())
        {
          all_results[p].push_back(
              {std::move(tensors2), std::move(irrep_pairs)});
        }
      }
    }
  }

  for (auto& slot : all_results)
  {
    for (auto& hit : slot)
    {
      const uint32_t tset_id =
          static_cast<uint32_t>(connected_tensors_.size());
      connected_tensors_.push_back(std::move(hit.tensors2));
      for (const auto& [bra_id, ket_id] : hit.irrep_pairs)
      {
        connected_irreps_.push_back({bra_id, ket_id, tset_id, 0});
      }
    }
  }

  // Sort connected_irreps_ by terminal (bra_irr, ket_irr), then (bra_id, ket_id)
  std::sort(connected_irreps_.begin(), connected_irreps_.end(),
            [&](const ConnectedPair& a, const ConnectedPair& b)
            {
              const auto& ta_bra = term[a.bra_id];
              const auto& tb_bra = term[b.bra_id];
              if (ta_bra != tb_bra) return ta_bra < tb_bra;
              const auto& ta_ket = term[a.ket_id];
              const auto& tb_ket = term[b.ket_id];
              if (ta_ket != tb_ket) return ta_ket < tb_ket;
              if (a.bra_id != b.bra_id) return a.bra_id < b.bra_id;
              return a.ket_id < b.ket_id;
            });

  // Assign contiguous asm_block_id for each distinct (term_bra, term_ket) block
  if (!connected_irreps_.empty())
  {
    uint32_t blk = 0;
    connected_irreps_[0].asm_block_id = 0;
    for (size_t ci = 1; ci < connected_irreps_.size(); ++ci)
    {
      const auto& cur = connected_irreps_[ci];
      const auto& prev = connected_irreps_[ci - 1];
      if (term[cur.bra_id] != term[prev.bra_id] ||
          term[cur.ket_id] != term[prev.ket_id])
      {
        ++blk;
      }
      connected_irreps_[ci].asm_block_id = blk;
    }
    n_asm_blocks_ = static_cast<size_t>(blk + 1);
  }

  // Build fast lookup indices
  for (size_t ci = 0; ci < connected_irreps_.size(); ++ci)
  {
    const uint32_t ci_u32 = static_cast<uint32_t>(ci);
    const auto& pair = connected_irreps_[ci];
    pairs_by_bra_[pair.bra_id].emplace_back(pair.ket_id, ci_u32);
    if (pair.bra_id == pair.ket_id)
    {
      diag_pair_ci_[pair.bra_id] = ci_u32;
    }
    else
    {
      pairs_by_ket_[pair.ket_id].emplace_back(pair.bra_id, ci_u32);
    }

    const uint32_t ub_bra = irrep_user_block_[pair.bra_id];
    const uint32_t ub_ket = irrep_user_block_[pair.ket_id];
    if (ub_bra == ub_ket)
    {
      diag_user_block_pairs_[ub_bra].push_back(ci_u32);
    }
  }

  for (size_t id = 0; id < n_irreps_; ++id)
  {
    std::sort(pairs_by_bra_[id].begin(), pairs_by_bra_[id].end());
    std::sort(pairs_by_ket_[id].begin(), pairs_by_ket_[id].end());
  }
}

uint32_t OnDemandHamiltonian::find_pair_ci(uint32_t bra_id,
                                           uint32_t ket_id) const
{
  assert(bra_id >= ket_id);
  const auto& list = pairs_by_bra_[bra_id];
  auto it = std::lower_bound(
      list.begin(), list.end(), ket_id,
      [](const std::pair<uint32_t, uint32_t>& elem, uint32_t val)
      { return elem.first < val; });
  if (it != list.end() && it->first == ket_id)
  {
    return it->second;
  }
  return std::numeric_limits<uint32_t>::max();
}

void OnDemandHamiltonian::compute_irrep_pair_block(
    size_t ci, std::vector<double>& MEs) const
{
  const auto& pair = connected_irreps_[ci];
  const size_t bra_id = pair.bra_id;
  const size_t ket_id = pair.ket_id;
  const auto& tensors2 = connected_tensors_[pair.tensor_set_id];

  const auto irreps = basis_.irreps();
  const auto& labels = basis_.decomposition();

  const auto bra = irreps[bra_id];
  const size_t bra_amax = irrep_amax_[bra_id];
  const size_t bra_dim = irrep_block_dim_[bra_id];
  const auto& bra_labels = labels[bra_id];

  const auto ket = irreps[ket_id];
  const size_t ket_amax = irrep_amax_[ket_id];
  const size_t ket_dim = irrep_block_dim_[ket_id];
  const auto& ket_labels = labels[ket_id];

  const size_t R = bra_amax * bra_dim;
  const size_t C = ket_amax * ket_dim;
  MEs.assign(R * C, 0.0);

  if (tensors_.empty() || std::fabs(cgcJ_) == 0.0) return;

  auto& cgcs = utils::cgcs();
  auto& racah9 = utils::fanos();
  auto& wigU3SO3db = u3::wigU3SO3db();
  auto& wigU4SU2SU2db = u4::wigU4SU2SU2db();

  U3xU4::IrrepUnifier iu;
  const auto& [ubra, uket] = iu.unify(bra, ket);
  const auto& ket_irr =
      ubra.omega.empty() ? uket.gamma[0].u3u4() : uket.omega.back().u3u4();
  const auto& bra_irr =
      ubra.omega.empty() ? ubra.gamma[0].u3u4() : ubra.omega.back().u3u4();
  const bool same_irrep = (bra_id == ket_id);

  for (const auto& tensor_id : tensors2)
  {
    const auto& tensor = tensors_[tensor_id];
    auto uT = U3xU4::unify_tensor(tensor, ubra, uket);
    if (!uT.has_value()) continue;

    const auto& Gammas = uT->Gammas();
    const auto& Omegas_LLSSTTstrengths = uT->Omegas_LLSSTTstrengths();

    auto RMEs = uT->RME(ubra, uket, gelfand_labels_, rme_db_);
    assert(RMEs.size() == Omegas_LLSSTTstrengths.size());

    for (size_t rme_id = 0; rme_id < RMEs.size(); ++rme_id)
    {
      const auto& rmes = RMEs[rme_id];
      const auto& Omegas = Omegas_LLSSTTstrengths[rme_id].first;
      const auto& LLSSTTstrengths = Omegas_LLSSTTstrengths[rme_id].second;

      const auto& irr =
          Omegas.empty() ? Gammas.back().u3u4() : Omegas.back().u3u4();

      const size_t tensor_amax = U3xU4::alphamax(Gammas, Omegas);
      const auto rhomax = rmes.rhomax();
      const auto etamax = rmes.etamax();

      for (const auto& [kmax, LL, zmax, SS, TT, strengths] : LLSSTTstrengths)
      {
        for (const auto& bra_label : bra_labels)
        {
          const auto bra_kmax = bra_label[0];
          const auto bra_LL = bra_label[1];
          const auto bra_zmax = bra_label[2];
          const auto bra_SS = bra_label[3];
          const auto bra_TT = bra_label[4];
          const auto bra_label_offset = bra_label[5];

          for (const auto& ket_label : ket_labels)
          {
            const auto ket_kmax = ket_label[0];
            const auto ket_LL = ket_label[1];
            const auto ket_zmax = ket_label[2];
            const auto ket_SS = ket_label[3];
            const auto ket_TT = ket_label[4];
            const auto ket_label_offset = ket_label[5];

            const auto cgcT =
                cgcs.get({ket_TT, TT, bra_TT, MMT_, MMT_opt_, MMT_});
            const auto cgcU2 = cgcJ_ * cgcT *
                               racah9.get({ket_LL, ket_SS, JJ_, LL, SS, JJ_opt_,
                                           bra_LL, bra_SS, JJ_});
            if (std::fabs(cgcU2) < 1e-12) continue;

            const auto& cgcU3 =
                cached_U3SO3(wigU3SO3db, ket_irr.lam(), ket_irr.mu(),
                             ket_LL / 2, irr.lam(), irr.mu(), LL / 2,
                             bra_irr.lam(), bra_irr.mu(), bra_LL / 2);
            if (cgcU3.empty()) continue;

            const auto& cgcU4 = cached_U4SU2SU2(
                wigU4SU2SU2db, ket_irr.P1(), ket_irr.P2(), ket_irr.P3(), ket_SS,
                ket_TT, irr.P1(), irr.P2(), irr.P3(), SS, TT, bra_irr.P1(),
                bra_irr.P2(), bra_irr.P3(), bra_SS, bra_TT);
            if (cgcU4.empty()) continue;

            for (size_t bra_a = 0; bra_a < bra_amax; ++bra_a)
            {
              for (int bra_k = 0; bra_k < bra_kmax; ++bra_k)
              {
                for (int bra_z = 0; bra_z < bra_zmax; ++bra_z)
                {
                  const size_t i =
                      bra_a * bra_dim +
                      static_cast<size_t>(bra_label_offset +
                                          bra_k * bra_zmax + bra_z);

                  for (size_t ket_a = 0; ket_a < ket_amax; ++ket_a)
                  {
                    for (int ket_k = 0; ket_k < ket_kmax; ++ket_k)
                    {
                      for (int ket_z = 0; ket_z < ket_zmax; ++ket_z)
                      {
                        const size_t j =
                            ket_a * ket_dim +
                            static_cast<size_t>(ket_label_offset +
                                                ket_k * ket_zmax + ket_z);
                        if (same_irrep && i < j) continue;

                        double acc = 0.0;
                        for (size_t tensor_a = 0; tensor_a < tensor_amax;
                             ++tensor_a)
                        {
                          for (int k = 0; k < kmax; ++k)
                          {
                            for (int z = 0; z < zmax; ++z)
                            {
                              const double sc =
                                  cgcU2 *
                                  (*strengths)[(tensor_a * kmax + k) * zmax +
                                               z];

                              for (size_t rho = 0; rho < rhomax; ++rho)
                              {
                                const double c3 = cgcU3(ket_k, k, bra_k, rho);
                                if (c3 == 0.0) continue;
                                const double sc3 = sc * c3;

                                for (size_t eta = 0; eta < etamax; ++eta)
                                {
                                  acc += sc3 * cgcU4(ket_z, z, bra_z, eta) *
                                         rmes(bra_a, ket_a, tensor_a, rho, eta);
                                }
                              }
                            }
                          }
                        }
                        MEs[i * C + j] += acc;
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}

void OnDemandHamiltonian::compute_irrep_pair_diagonal(size_t ci,
                                                      double* out_diag) const
{
  const auto& pair = connected_irreps_[ci];
  assert(pair.bra_id == pair.ket_id);
  const size_t id = pair.bra_id;
  const auto& tensors2 = connected_tensors_[pair.tensor_set_id];

  const auto irreps = basis_.irreps();
  const auto& labels = basis_.decomposition();

  const auto irr = irreps[id];
  const size_t amax = irrep_amax_[id];
  const size_t bdim = irrep_block_dim_[id];
  const size_t R = amax * bdim;
  const auto& irr_labels = labels[id];

  for (size_t i = 0; i < R; ++i) out_diag[i] = 0.0;
  if (tensors_.empty() || std::fabs(cgcJ_) == 0.0) return;

  auto& cgcs = utils::cgcs();
  auto& racah9 = utils::fanos();
  auto& wigU3SO3db = u3::wigU3SO3db();
  auto& wigU4SU2SU2db = u4::wigU4SU2SU2db();

  U3xU4::IrrepUnifier iu;
  const auto& [ubra, uket] = iu.unify(irr, irr);
  const auto& term_irr =
      ubra.omega.empty() ? ubra.gamma[0].u3u4() : ubra.omega.back().u3u4();

  for (const auto& tensor_id : tensors2)
  {
    const auto& tensor = tensors_[tensor_id];
    auto uT = U3xU4::unify_tensor(tensor, ubra, uket);
    if (!uT.has_value()) continue;

    const auto& Gammas = uT->Gammas();
    const auto& Omegas_LLSSTTstrengths = uT->Omegas_LLSSTTstrengths();

    auto RMEs = uT->RME(ubra, uket, gelfand_labels_, rme_db_);
    assert(RMEs.size() == Omegas_LLSSTTstrengths.size());

    for (size_t rme_id = 0; rme_id < RMEs.size(); ++rme_id)
    {
      const auto& rmes = RMEs[rme_id];
      const auto& Omegas = Omegas_LLSSTTstrengths[rme_id].first;
      const auto& LLSSTTstrengths = Omegas_LLSSTTstrengths[rme_id].second;

      const auto& t_irr =
          Omegas.empty() ? Gammas.back().u3u4() : Omegas.back().u3u4();

      const size_t tensor_amax = U3xU4::alphamax(Gammas, Omegas);
      const auto rhomax = rmes.rhomax();
      const auto etamax = rmes.etamax();

      for (const auto& [kmax, LL, zmax, SS, TT, strengths] : LLSSTTstrengths)
      {
        for (const auto& label : irr_labels)
        {
          const auto l_kmax = label[0];
          const auto l_LL = label[1];
          const auto l_zmax = label[2];
          const auto l_SS = label[3];
          const auto l_TT = label[4];
          const auto l_offset = label[5];

          const auto cgcT = cgcs.get({l_TT, TT, l_TT, MMT_, MMT_opt_, MMT_});
          const auto cgcU2 = cgcJ_ * cgcT *
                             racah9.get({l_LL, l_SS, JJ_, LL, SS, JJ_opt_,
                                         l_LL, l_SS, JJ_});
          if (std::fabs(cgcU2) < 1e-12) continue;

          const auto& cgcU3 = cached_U3SO3(
              wigU3SO3db, term_irr.lam(), term_irr.mu(), l_LL / 2, t_irr.lam(),
              t_irr.mu(), LL / 2, term_irr.lam(), term_irr.mu(), l_LL / 2);
          if (cgcU3.empty()) continue;

          const auto& cgcU4 = cached_U4SU2SU2(
              wigU4SU2SU2db, term_irr.P1(), term_irr.P2(), term_irr.P3(), l_SS,
              l_TT, t_irr.P1(), t_irr.P2(), t_irr.P3(), SS, TT, term_irr.P1(),
              term_irr.P2(), term_irr.P3(), l_SS, l_TT);
          if (cgcU4.empty()) continue;

          for (size_t a = 0; a < amax; ++a)
          {
            for (int lk = 0; lk < l_kmax; ++lk)
            {
              for (int lz = 0; lz < l_zmax; ++lz)
              {
                const size_t local_i =
                    a * bdim +
                    static_cast<size_t>(l_offset + lk * l_zmax + lz);

                double acc = 0.0;
                for (size_t tensor_a = 0; tensor_a < tensor_amax; ++tensor_a)
                {
                  for (int k = 0; k < kmax; ++k)
                  {
                    for (int z = 0; z < zmax; ++z)
                    {
                      const double sc =
                          cgcU2 *
                          (*strengths)[(tensor_a * kmax + k) * zmax + z];

                      for (size_t rho = 0; rho < rhomax; ++rho)
                      {
                        const double c3 = cgcU3(lk, k, lk, rho);
                        if (c3 == 0.0) continue;
                        const double sc3 = sc * c3;

                        for (size_t eta = 0; eta < etamax; ++eta)
                        {
                          acc += sc3 * cgcU4(lz, z, lz, eta) *
                                 rmes(a, a, tensor_a, rho, eta);
                        }
                      }
                    }
                  }
                }
                out_diag[local_i] += acc;
              }
            }
          }
        }
      }
    }
  }

  for (size_t i = 0; i < R; ++i)
  {
    if (std::fabs(out_diag[i]) <= ME_ZERO_TOL) out_diag[i] = 0.0;
  }
}

const std::vector<double>& OnDemandHamiltonian::diagonal()
{
  if (diagonal_cached_) return diagonal_;

  diagonal_.assign(dim_, 0.0);
  if (tensors_.empty() || std::fabs(cgcJ_) == 0.0 || dim_ == 0)
  {
    diagonal_cached_ = true;
    return diagonal_;
  }

  std::vector<uint32_t> active_cis;
  active_cis.reserve(n_irreps_);
  for (size_t id = 0; id < n_irreps_; ++id)
  {
    if (diag_pair_ci_[id] != std::numeric_limits<uint32_t>::max())
    {
      active_cis.push_back(diag_pair_ci_[id]);
    }
  }
  std::sort(active_cis.begin(), active_cis.end());

  std::vector<AsmBlockGroup> groups;
  for (size_t idx = 0; idx < active_cis.size();)
  {
    const uint32_t blk = connected_irreps_[active_cis[idx]].asm_block_id;
    size_t end = idx;
    size_t cost = 0;
    while (end < active_cis.size() &&
           connected_irreps_[active_cis[end]].asm_block_id == blk)
    {
      const uint32_t id = connected_irreps_[active_cis[end]].bra_id;
      cost += irrep_dim_[id];
      ++end;
    }
    groups.push_back({blk, idx, end, cost});
    idx = end;
  }

  std::vector<size_t> group_order(groups.size());
  for (size_t g = 0; g < groups.size(); ++g) group_order[g] = g;
  std::sort(group_order.begin(), group_order.end(),
            [&](size_t a, size_t b)
            { return groups[a].cost > groups[b].cost; });

  int mpi_rank = 0, mpi_size = 1;
#ifdef USE_MPI
  MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
  MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);
#endif

#ifdef USE_OPENMP
#pragma omp parallel
  {
    sam::initialize_thread();
#endif

#pragma omp for schedule(dynamic, 1)
    for (size_t gi = 0; gi < group_order.size(); ++gi)
    {
      if (static_cast<int>(gi % static_cast<size_t>(mpi_size)) != mpi_rank)
      {
        continue;
      }
      const auto& grp = groups[group_order[gi]];
      g_asm_block = grp.asm_block_id;

      for (size_t idx = grp.begin; idx < grp.end; ++idx)
      {
        const uint32_t ci = active_cis[idx];
        const uint32_t id = connected_irreps_[ci].bra_id;
        compute_irrep_pair_diagonal(ci, diagonal_.data() + irrep_offset_[id]);
      }
    }

    g_asm_block = 0xFFFFFFFFu;
#ifdef USE_OPENMP
    sam::finalize_thread();
  }
#endif

#ifdef USE_MPI
  if (mpi_size > 1)
  {
    MPI_Allreduce(MPI_IN_PLACE, diagonal_.data(),
                  static_cast<int>(diagonal_.size()), MPI_DOUBLE, MPI_SUM,
                  MPI_COMM_WORLD);
  }
#endif

  if (clear_after_query_) sam::clear();
  diagonal_cached_ = true;
  return diagonal_;
}

std::tuple<std::vector<int64_t>, std::vector<int64_t>, std::vector<double>>
OnDemandHamiltonian::within_blocks(const std::vector<int32_t>& blocks,
                                   bool lower)
{
  std::vector<uint8_t> requested_user_block(n_user_blocks_, 0);
  for (int32_t b : blocks)
  {
    if (b < 0 || static_cast<size_t>(b) >= n_user_blocks_)
    {
      throw std::out_of_range("Terminal-irrep block index out of range: " +
                              std::to_string(b));
    }
    requested_user_block[static_cast<size_t>(b)] = 1;
  }

  std::vector<uint32_t> active_cis;
  for (size_t b = 0; b < n_user_blocks_; ++b)
  {
    if (!requested_user_block[b]) continue;
    const auto& cis = diag_user_block_pairs_[b];
    active_cis.insert(active_cis.end(), cis.begin(), cis.end());
  }
  std::sort(active_cis.begin(), active_cis.end());

  std::vector<AsmBlockGroup> groups;
  for (size_t idx = 0; idx < active_cis.size();)
  {
    const uint32_t blk = connected_irreps_[active_cis[idx]].asm_block_id;
    size_t end = idx;
    size_t cost = 0;
    while (end < active_cis.size() &&
           connected_irreps_[active_cis[end]].asm_block_id == blk)
    {
      const auto& pair = connected_irreps_[active_cis[end]];
      cost += static_cast<size_t>(irrep_dim_[pair.bra_id]) *
              static_cast<size_t>(irrep_dim_[pair.ket_id]);
      ++end;
    }
    groups.push_back({blk, idx, end, cost});
    idx = end;
  }

  std::vector<size_t> group_order(groups.size());
  for (size_t g = 0; g < groups.size(); ++g) group_order[g] = g;
  std::sort(group_order.begin(), group_order.end(),
            [&](size_t a, size_t b)
            { return groups[a].cost > groups[b].cost; });

  std::vector<std::vector<RowColVal>> group_triples(groups.size());

  int mpi_rank = 0, mpi_size = 1;
#ifdef USE_MPI
  MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
  MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);
#endif

#ifdef USE_OPENMP
#pragma omp parallel
  {
    sam::initialize_thread();
#endif
    std::vector<double> MEs;

#pragma omp for schedule(dynamic, 1)
    for (size_t gi = 0; gi < group_order.size(); ++gi)
    {
      if (static_cast<int>(gi % static_cast<size_t>(mpi_size)) != mpi_rank)
      {
        continue;
      }
      const size_t g = group_order[gi];
      const auto& grp = groups[g];
      auto& out = group_triples[g];
      g_asm_block = grp.asm_block_id;

      for (size_t idx = grp.begin; idx < grp.end; ++idx)
      {
        const uint32_t ci = active_cis[idx];
        const auto& pair = connected_irreps_[ci];
        const uint64_t bra_off = irrep_offset_[pair.bra_id];
        const uint64_t ket_off = irrep_offset_[pair.ket_id];
        const size_t R = irrep_dim_[pair.bra_id];
        const size_t C = irrep_dim_[pair.ket_id];
        const bool same_irrep = (pair.bra_id == pair.ket_id);

        compute_irrep_pair_block(ci, MEs);

        for (size_t i = 0; i < R; ++i)
        {
          const int64_t gi_row = static_cast<int64_t>(bra_off + i);
          for (size_t j = 0; j < C; ++j)
          {
            if (same_irrep && i < j) continue;
            const double v = MEs[i * C + j];
            if (std::fabs(v) <= ME_ZERO_TOL) continue;

            const int64_t gj_col = static_cast<int64_t>(ket_off + j);
            const int64_t r = std::max(gi_row, gj_col);
            const int64_t c = std::min(gi_row, gj_col);
            out.push_back({r, c, v});
            if (!lower && r != c)
            {
              out.push_back({c, r, v});
            }
          }
        }
      }
    }

    g_asm_block = 0xFFFFFFFFu;
#ifdef USE_OPENMP
    sam::finalize_thread();
  }
#endif

  size_t local_count = 0;
  for (const auto& v : group_triples) local_count += v.size();

  std::vector<int64_t> rows_out;
  std::vector<int64_t> cols_out;
  std::vector<double> vals_out;

#ifdef USE_MPI
  if (mpi_size > 1)
  {
    std::vector<RowColVal> local_flat;
    local_flat.reserve(local_count);
    for (const auto& v : group_triples)
    {
      local_flat.insert(local_flat.end(), v.begin(), v.end());
    }

    int local_bytes = static_cast<int>(local_flat.size() * sizeof(RowColVal));
    std::vector<int> recv_bytes(static_cast<size_t>(mpi_size), 0);
    MPI_Allgather(&local_bytes, 1, MPI_INT, recv_bytes.data(), 1, MPI_INT,
                  MPI_COMM_WORLD);

    std::vector<int> displs(static_cast<size_t>(mpi_size), 0);
    size_t total_bytes = 0;
    for (int r = 0; r < mpi_size; ++r)
    {
      displs[static_cast<size_t>(r)] = static_cast<int>(total_bytes);
      total_bytes += static_cast<size_t>(recv_bytes[static_cast<size_t>(r)]);
    }

    std::vector<RowColVal> all_flat(total_bytes / sizeof(RowColVal));
    MPI_Allgatherv(local_flat.data(), local_bytes, MPI_BYTE, all_flat.data(),
                   recv_bytes.data(), displs.data(), MPI_BYTE, MPI_COMM_WORLD);

    rows_out.resize(all_flat.size());
    cols_out.resize(all_flat.size());
    vals_out.resize(all_flat.size());
    for (size_t k = 0; k < all_flat.size(); ++k)
    {
      rows_out[k] = all_flat[k].row;
      cols_out[k] = all_flat[k].col;
      vals_out[k] = all_flat[k].val;
    }
  }
  else
#endif
  {
    rows_out.reserve(local_count);
    cols_out.reserve(local_count);
    vals_out.reserve(local_count);
    for (const auto& v : group_triples)
    {
      for (const auto& t : v)
      {
        rows_out.push_back(t.row);
        cols_out.push_back(t.col);
        vals_out.push_back(t.val);
      }
    }
  }

  if (clear_after_query_) sam::clear();
  return {std::move(rows_out), std::move(cols_out), std::move(vals_out)};
}

std::tuple<std::vector<int64_t>, std::vector<int32_t>, std::vector<double>>
OnDemandHamiltonian::rows(const std::vector<int64_t>& states)
{
  const size_t K = states.size();
  std::vector<int64_t> row_ptr(K + 1, 0);
  if (K == 0 || tensors_.empty() || std::fabs(cgcJ_) == 0.0 || dim_ == 0)
  {
    return {std::move(row_ptr), {}, {}};
  }

  // Group requested states by their basis irrep_id:
  // touched_states[irrep_id] holds (out_row_r, local_state_offset)
  struct RequestedState
  {
    uint32_t out_row;
    uint32_t local_idx;
  };
  std::vector<std::vector<RequestedState>> touched_states(n_irreps_);
  std::vector<uint32_t> touched_irreps;
  touched_irreps.reserve(K);

  for (size_t r = 0; r < K; ++r)
  {
    const int64_t s = states[r];
    if (s < 0 || static_cast<size_t>(s) >= dim_)
    {
      throw std::out_of_range("State index out of range in rows(): " +
                              std::to_string(s));
    }
    const uint32_t irrep_id = state_to_irrep_[static_cast<size_t>(s)];
    const uint32_t local_idx =
        static_cast<uint32_t>(static_cast<uint64_t>(s) - irrep_offset_[irrep_id]);
    if (touched_states[irrep_id].empty())
    {
      touched_irreps.push_back(irrep_id);
    }
    touched_states[irrep_id].push_back(
        {static_cast<uint32_t>(r), local_idx});
  }

  // Collect all connected canonical irrep pairs incident to any touched irrep
  std::vector<uint32_t> active_cis;
  for (uint32_t irrep_id : touched_irreps)
  {
    for (const auto& [ket_id, ci] : pairs_by_bra_[irrep_id])
    {
      (void)ket_id;
      active_cis.push_back(ci);
    }
    for (const auto& [bra_id, ci] : pairs_by_ket_[irrep_id])
    {
      (void)bra_id;
      active_cis.push_back(ci);
    }
  }
  std::sort(active_cis.begin(), active_cis.end());
  active_cis.erase(std::unique(active_cis.begin(), active_cis.end()),
                   active_cis.end());

  std::vector<AsmBlockGroup> groups;
  for (size_t idx = 0; idx < active_cis.size();)
  {
    const uint32_t blk = connected_irreps_[active_cis[idx]].asm_block_id;
    size_t end = idx;
    size_t cost = 0;
    while (end < active_cis.size() &&
           connected_irreps_[active_cis[end]].asm_block_id == blk)
    {
      const auto& pair = connected_irreps_[active_cis[end]];
      cost += static_cast<size_t>(irrep_dim_[pair.bra_id]) *
              static_cast<size_t>(irrep_dim_[pair.ket_id]);
      ++end;
    }
    groups.push_back({blk, idx, end, cost});
    idx = end;
  }

  std::vector<size_t> group_order(groups.size());
  for (size_t g = 0; g < groups.size(); ++g) group_order[g] = g;
  std::sort(group_order.begin(), group_order.end(),
            [&](size_t a, size_t b)
            { return groups[a].cost > groups[b].cost; });

  std::vector<std::vector<RowColVal>> group_triples(groups.size());

  int mpi_rank = 0, mpi_size = 1;
#ifdef USE_MPI
  MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
  MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);
#endif

#ifdef USE_OPENMP
#pragma omp parallel
  {
    sam::initialize_thread();
#endif
    std::vector<double> MEs;

#pragma omp for schedule(dynamic, 1)
    for (size_t gi = 0; gi < group_order.size(); ++gi)
    {
      if (static_cast<int>(gi % static_cast<size_t>(mpi_size)) != mpi_rank)
      {
        continue;
      }
      const size_t g = group_order[gi];
      const auto& grp = groups[g];
      auto& out = group_triples[g];
      g_asm_block = grp.asm_block_id;

      for (size_t idx = grp.begin; idx < grp.end; ++idx)
      {
        const uint32_t ci = active_cis[idx];
        const auto& pair = connected_irreps_[ci];
        const uint32_t bra_id = pair.bra_id;
        const uint32_t ket_id = pair.ket_id;
        const uint64_t bra_off = irrep_offset_[bra_id];
        const uint64_t ket_off = irrep_offset_[ket_id];
        const size_t R = irrep_dim_[bra_id];
        const size_t C = irrep_dim_[ket_id];
        const bool same_irrep = (bra_id == ket_id);

        compute_irrep_pair_block(ci, MEs);

        // 1. Requested rows belonging to bra_id
        for (const auto& req : touched_states[bra_id])
        {
          const size_t local_i = req.local_idx;
          for (size_t local_j = 0; local_j < C; ++local_j)
          {
            const double v = (same_irrep && local_i < local_j)
                                 ? MEs[local_j * C + local_i]
                                 : MEs[local_i * C + local_j];
            if (std::fabs(v) > ME_ZERO_TOL)
            {
              out.push_back({static_cast<int64_t>(req.out_row),
                             static_cast<int64_t>(ket_off + local_j), v});
            }
          }
        }

        // 2. Requested rows belonging to ket_id (when ket_id != bra_id)
        if (!same_irrep)
        {
          for (const auto& req : touched_states[ket_id])
          {
            const size_t local_j = req.local_idx;
            for (size_t local_i = 0; local_i < R; ++local_i)
            {
              const double v = MEs[local_i * C + local_j];
              if (std::fabs(v) > ME_ZERO_TOL)
              {
                out.push_back({static_cast<int64_t>(req.out_row),
                               static_cast<int64_t>(bra_off + local_i), v});
              }
            }
          }
        }
      }
    }

    g_asm_block = 0xFFFFFFFFu;
#ifdef USE_OPENMP
    sam::finalize_thread();
  }
#endif

  // Assemble (out_row, col, val) triples into CSR format sorted by column
  std::vector<std::vector<std::pair<int32_t, double>>> per_row(K);

#ifdef USE_MPI
  if (mpi_size > 1)
  {
    size_t local_count = 0;
    for (const auto& v : group_triples) local_count += v.size();
    std::vector<RowColVal> local_flat;
    local_flat.reserve(local_count);
    for (const auto& v : group_triples)
    {
      local_flat.insert(local_flat.end(), v.begin(), v.end());
    }

    int local_bytes = static_cast<int>(local_flat.size() * sizeof(RowColVal));
    std::vector<int> recv_bytes(static_cast<size_t>(mpi_size), 0);
    MPI_Allgather(&local_bytes, 1, MPI_INT, recv_bytes.data(), 1, MPI_INT,
                  MPI_COMM_WORLD);

    std::vector<int> displs(static_cast<size_t>(mpi_size), 0);
    size_t total_bytes = 0;
    for (int r = 0; r < mpi_size; ++r)
    {
      displs[static_cast<size_t>(r)] = static_cast<int>(total_bytes);
      total_bytes += static_cast<size_t>(recv_bytes[static_cast<size_t>(r)]);
    }

    std::vector<RowColVal> all_flat(total_bytes / sizeof(RowColVal));
    MPI_Allgatherv(local_flat.data(), local_bytes, MPI_BYTE, all_flat.data(),
                   recv_bytes.data(), displs.data(), MPI_BYTE, MPI_COMM_WORLD);

    for (const auto& t : all_flat)
    {
      per_row[static_cast<size_t>(t.row)].emplace_back(
          static_cast<int32_t>(t.col), t.val);
    }
  }
  else
#endif
  {
    for (const auto& v : group_triples)
    {
      for (const auto& t : v)
      {
        per_row[static_cast<size_t>(t.row)].emplace_back(
            static_cast<int32_t>(t.col), t.val);
      }
    }
  }

  size_t total_nnz = 0;
  for (size_t r = 0; r < K; ++r)
  {
    auto& row_entries = per_row[r];
    std::sort(row_entries.begin(), row_entries.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    row_ptr[r] = static_cast<int64_t>(total_nnz);
    total_nnz += row_entries.size();
  }
  row_ptr[K] = static_cast<int64_t>(total_nnz);

  std::vector<int32_t> col_idx(total_nnz);
  std::vector<double> values(total_nnz);
  size_t pos = 0;
  for (size_t r = 0; r < K; ++r)
  {
    for (const auto& [c, v] : per_row[r])
    {
      col_idx[pos] = c;
      values[pos] = v;
      ++pos;
    }
  }

  if (clear_after_query_) sam::clear();
  return {std::move(row_ptr), std::move(col_idx), std::move(values)};
}

std::vector<double> OnDemandHamiltonian::elements(
    const std::vector<int64_t>& row_indices,
    const std::vector<int64_t>& col_indices)
{
  if (row_indices.size() != col_indices.size())
  {
    throw std::invalid_argument(
        "row_indices and col_indices must have the same length in elements()");
  }

  const size_t M = row_indices.size();
  std::vector<double> out(M, 0.0);
  if (M == 0 || tensors_.empty() || std::fabs(cgcJ_) == 0.0 || dim_ == 0)
  {
    return out;
  }

  struct ElementQuery
  {
    uint32_t ci;
    uint32_t query_idx;
    uint32_t local_i;
    uint32_t local_j;
  };
  std::vector<ElementQuery> queries;
  queries.reserve(M);
  bool all_diagonal = true;

  for (size_t m = 0; m < M; ++m)
  {
    const int64_t ri = row_indices[m];
    const int64_t ci_col = col_indices[m];
    if (ri < 0 || static_cast<size_t>(ri) >= dim_ || ci_col < 0 ||
        static_cast<size_t>(ci_col) >= dim_)
    {
      throw std::out_of_range("Index out of range in elements()");
    }

    if (ri == ci_col && diagonal_cached_)
    {
      out[m] = diagonal_[static_cast<size_t>(ri)];
      continue;
    }

    if (ri != ci_col) all_diagonal = false;

    const uint64_t r = static_cast<uint64_t>(std::max(ri, ci_col));
    const uint64_t c = static_cast<uint64_t>(std::min(ri, ci_col));
    const uint32_t bra_id = state_to_irrep_[r];
    const uint32_t ket_id = state_to_irrep_[c];
    const uint32_t pair_ci = find_pair_ci(bra_id, ket_id);
    if (pair_ci == std::numeric_limits<uint32_t>::max())
    {
      continue; // Forbidden by U(3)xU(4) selection rules -> 0.0
    }

    const uint32_t local_i = static_cast<uint32_t>(r - irrep_offset_[bra_id]);
    const uint32_t local_j = static_cast<uint32_t>(c - irrep_offset_[ket_id]);
    queries.push_back(
        {pair_ci, static_cast<uint32_t>(m), local_i, local_j});
  }

  if (queries.empty()) return out;

  // Sort queries by ci (which also orders them by asm_block_id)
  std::sort(queries.begin(), queries.end(),
            [](const ElementQuery& a, const ElementQuery& b)
            {
              if (a.ci != b.ci) return a.ci < b.ci;
              return a.query_idx < b.query_idx;
            });

  // Group contiguous queries sharing the same ci into CiSpan, then group
  // contiguous CiSpans sharing the same asm_block_id into AsmBlockGroup
  struct CiSpan
  {
    uint32_t ci;
    size_t q_begin;
    size_t q_end;
  };
  std::vector<CiSpan> ci_spans;
  for (size_t q = 0; q < queries.size();)
  {
    const uint32_t ci = queries[q].ci;
    size_t end = q;
    while (end < queries.size() && queries[end].ci == ci) ++end;
    ci_spans.push_back({ci, q, end});
    q = end;
  }

  std::vector<AsmBlockGroup> groups;
  for (size_t s = 0; s < ci_spans.size();)
  {
    const uint32_t blk = connected_irreps_[ci_spans[s].ci].asm_block_id;
    size_t end = s;
    size_t cost = 0;
    while (end < ci_spans.size() &&
           connected_irreps_[ci_spans[end].ci].asm_block_id == blk)
    {
      const auto& pair = connected_irreps_[ci_spans[end].ci];
      cost += all_diagonal
                  ? static_cast<size_t>(irrep_dim_[pair.bra_id])
                  : static_cast<size_t>(irrep_dim_[pair.bra_id]) *
                        static_cast<size_t>(irrep_dim_[pair.ket_id]);
      ++end;
    }
    groups.push_back({blk, s, end, cost});
    s = end;
  }

  std::vector<size_t> group_order(groups.size());
  for (size_t g = 0; g < groups.size(); ++g) group_order[g] = g;
  std::sort(group_order.begin(), group_order.end(),
            [&](size_t a, size_t b)
            { return groups[a].cost > groups[b].cost; });

  int mpi_rank = 0, mpi_size = 1;
#ifdef USE_MPI
  MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
  MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);
#endif

#ifdef USE_OPENMP
#pragma omp parallel
  {
    sam::initialize_thread();
#endif
    std::vector<double> MEs;

#pragma omp for schedule(dynamic, 1)
    for (size_t gi = 0; gi < group_order.size(); ++gi)
    {
      if (static_cast<int>(gi % static_cast<size_t>(mpi_size)) != mpi_rank)
      {
        continue;
      }
      const auto& grp = groups[group_order[gi]];
      g_asm_block = grp.asm_block_id;

      for (size_t s = grp.begin; s < grp.end; ++s)
      {
        const auto& span = ci_spans[s];
        const uint32_t ci = span.ci;
        const auto& pair = connected_irreps_[ci];
        const size_t R = irrep_dim_[pair.bra_id];
        const size_t C = irrep_dim_[pair.ket_id];

        if (all_diagonal && pair.bra_id == pair.ket_id)
        {
          MEs.assign(R, 0.0);
          compute_irrep_pair_diagonal(ci, MEs.data());
          for (size_t q = span.q_begin; q < span.q_end; ++q)
          {
            out[queries[q].query_idx] = MEs[queries[q].local_i];
          }
        }
        else
        {
          compute_irrep_pair_block(ci, MEs);
          for (size_t q = span.q_begin; q < span.q_end; ++q)
          {
            const double v =
                MEs[static_cast<size_t>(queries[q].local_i) * C +
                    static_cast<size_t>(queries[q].local_j)];
            out[queries[q].query_idx] = (std::fabs(v) > ME_ZERO_TOL) ? v : 0.0;
          }
        }
      }
    }

    g_asm_block = 0xFFFFFFFFu;
#ifdef USE_OPENMP
    sam::finalize_thread();
  }
#endif

#ifdef USE_MPI
  if (mpi_size > 1)
  {
    MPI_Allreduce(MPI_IN_PLACE, out.data(), static_cast<int>(out.size()),
                  MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  }
#endif

  if (clear_after_query_) sam::clear();
  return out;
}

std::tuple<std::vector<uint32_t>, std::vector<uint32_t>, std::vector<uint32_t>>
OnDemandHamiltonian::connected_irrep_pairs() const
{
  const size_t n = connected_irreps_.size();
  std::vector<uint32_t> bra_ids(n);
  std::vector<uint32_t> ket_ids(n);
  std::vector<uint32_t> block_ids(n);
  for (size_t ci = 0; ci < n; ++ci)
  {
    bra_ids[ci] = connected_irreps_[ci].bra_id;
    ket_ids[ci] = connected_irreps_[ci].ket_id;
    block_ids[ci] = connected_irreps_[ci].asm_block_id;
  }
  return {std::move(bra_ids), std::move(ket_ids), std::move(block_ids)};
}

std::vector<double> OnDemandHamiltonian::bilinear_irrep_pairs(
    const std::vector<uint32_t>& pair_indices,
    const std::vector<double>& bra_vec,
    const std::vector<double>& ket_vec)
{
  if (bra_vec.size() != dim_ || ket_vec.size() != dim_)
  {
    throw std::invalid_argument(
        "bra_vec and ket_vec must have length dim() in bilinear_irrep_pairs()");
  }
  return bilinear_irrep_pairs(pair_indices, bra_vec.data(), ket_vec.data());
}

std::vector<double> OnDemandHamiltonian::bilinear_irrep_pairs(
    const std::vector<uint32_t>& pair_indices, const double* bra_vec,
    const double* ket_vec)
{
  const size_t M = pair_indices.size();
  std::vector<double> out(M, 0.0);
  if (M == 0 || tensors_.empty() || std::fabs(cgcJ_) == 0.0 || dim_ == 0)
  {
    return out;
  }
  if (bra_vec == nullptr || ket_vec == nullptr)
  {
    throw std::invalid_argument(
        "Null vector pointer in bilinear_irrep_pairs()");
  }

  const size_t n_pairs = connected_irreps_.size();
  struct PairQuery
  {
    uint32_t ci;
    uint32_t query_idx;
  };
  std::vector<PairQuery> queries;
  queries.reserve(M);
  for (size_t m = 0; m < M; ++m)
  {
    const uint32_t ci = pair_indices[m];
    if (static_cast<size_t>(ci) >= n_pairs)
    {
      throw std::out_of_range("pair index out of range in bilinear_irrep_pairs()");
    }
    queries.push_back({ci, static_cast<uint32_t>(m)});
  }

  // Sort by ci (which also orders by asm_block_id) and deduplicate into spans
  std::sort(queries.begin(), queries.end(),
            [](const PairQuery& a, const PairQuery& b)
            {
              if (a.ci != b.ci) return a.ci < b.ci;
              return a.query_idx < b.query_idx;
            });

  struct CiSpan
  {
    uint32_t ci;
    size_t q_begin;
    size_t q_end;
  };
  std::vector<CiSpan> ci_spans;
  for (size_t q = 0; q < queries.size();)
  {
    const uint32_t ci = queries[q].ci;
    size_t end = q;
    while (end < queries.size() && queries[end].ci == ci) ++end;
    ci_spans.push_back({ci, q, end});
    q = end;
  }

  std::vector<AsmBlockGroup> groups;
  for (size_t s = 0; s < ci_spans.size();)
  {
    const uint32_t blk = connected_irreps_[ci_spans[s].ci].asm_block_id;
    size_t end = s;
    size_t cost = 0;
    while (end < ci_spans.size() &&
           connected_irreps_[ci_spans[end].ci].asm_block_id == blk)
    {
      const auto& pair = connected_irreps_[ci_spans[end].ci];
      cost += static_cast<size_t>(irrep_dim_[pair.bra_id]) *
              static_cast<size_t>(irrep_dim_[pair.ket_id]);
      ++end;
    }
    groups.push_back({blk, s, end, cost});
    s = end;
  }

  std::vector<size_t> group_order(groups.size());
  for (size_t g = 0; g < groups.size(); ++g) group_order[g] = g;
  std::sort(group_order.begin(), group_order.end(),
            [&](size_t a, size_t b)
            { return groups[a].cost > groups[b].cost; });

  std::vector<double> span_vals(ci_spans.size(), 0.0);

  int mpi_rank = 0, mpi_size = 1;
#ifdef USE_MPI
  MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
  MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);
#endif

#ifdef USE_OPENMP
#pragma omp parallel
  {
    sam::initialize_thread();
#endif
    std::vector<double> MEs;

#pragma omp for schedule(dynamic, 1)
    for (size_t gi = 0; gi < group_order.size(); ++gi)
    {
      if (static_cast<int>(gi % static_cast<size_t>(mpi_size)) != mpi_rank)
      {
        continue;
      }
      const auto& grp = groups[group_order[gi]];
      g_asm_block = grp.asm_block_id;

      for (size_t s = grp.begin; s < grp.end; ++s)
      {
        const uint32_t ci = ci_spans[s].ci;
        const auto& pair = connected_irreps_[ci];
        const uint32_t bra_id = pair.bra_id;
        const uint32_t ket_id = pair.ket_id;
        const uint64_t bra_off = irrep_offset_[bra_id];
        const uint64_t ket_off = irrep_offset_[ket_id];
        const size_t R = irrep_dim_[bra_id];
        const size_t C = irrep_dim_[ket_id];
        const bool same_irrep = (bra_id == ket_id);

        compute_irrep_pair_block(ci, MEs);

        double acc = 0.0;
        const double* b_ptr = bra_vec + bra_off;
        const double* k_ptr = ket_vec + ket_off;
        if (!same_irrep)
        {
          for (size_t i = 0; i < R; ++i)
          {
            const double bi = b_ptr[i];
            if (bi == 0.0) continue;
            const double* row_me = MEs.data() + i * C;
            double row_acc = 0.0;
            for (size_t j = 0; j < C; ++j)
            {
              const double v = row_me[j];
              if (std::fabs(v) > ME_ZERO_TOL) row_acc += v * k_ptr[j];
            }
            acc += bi * row_acc;
          }
        }
        else
        {
          // MEs stores only the lower triangle (i >= j)
          for (size_t i = 0; i < R; ++i)
          {
            const double bi = b_ptr[i];
            const double ki = k_ptr[i];
            const double* row_me = MEs.data() + i * C;
            for (size_t j = 0; j < i; ++j)
            {
              const double v = row_me[j];
              if (std::fabs(v) > ME_ZERO_TOL)
              {
                acc += (bi * k_ptr[j] + b_ptr[j] * ki) * v;
              }
            }
            const double vd = row_me[i];
            if (std::fabs(vd) > ME_ZERO_TOL) acc += bi * ki * vd;
          }
        }
        span_vals[s] = acc;
      }
    }

    g_asm_block = 0xFFFFFFFFu;
#ifdef USE_OPENMP
    sam::finalize_thread();
  }
#endif

#ifdef USE_MPI
  if (mpi_size > 1)
  {
    MPI_Allreduce(MPI_IN_PLACE, span_vals.data(),
                  static_cast<int>(span_vals.size()), MPI_DOUBLE, MPI_SUM,
                  MPI_COMM_WORLD);
  }
#endif

  for (size_t s = 0; s < ci_spans.size(); ++s)
  {
    const double val = span_vals[s];
    for (size_t q = ci_spans[s].q_begin; q < ci_spans[s].q_end; ++q)
    {
      out[queries[q].query_idx] = val;
    }
  }

  if (clear_after_query_) sam::clear();
  return out;
}

} // namespace U3xU4
