#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <ranges>
#include <set>
#include <span>
#include <string>
#include <tuple>
#include <stdexcept>
#include <utility>
#include <vector>

#include <boost/container_hash/hash.hpp>
#include <boost/unordered/unordered_flat_map.hpp>

#include <convert.h>
#include <ND.h>
#include <print.h>
#include <tree_generator.h>
#include <so3Coeffs/SO3_CGC.h>

#include <U3basis.h>
#include <U3decomposition.h>
#include <U3irrep.h>

#include <U4basis.h>
#include <U4decomposition.h>
#include <U4irrep.h>

#include <UNtoU3_adapter.h>

#include <U3xU4GammaOmega.h>
#include <U3xU4irrep.h>
#include <U3xU4ManyNucleonBasis.h>

namespace U3xU4
{
  // **** hw_subspace ****

  // selection rules: used during truncation
  bool hw_subspace::U3_selection(const u3::irrep& irr) const
  {
    if (u3s.empty())
      return true;
    else
    {
      bool flag = false;
      for (const auto& ir : u3s)
        if (ir == irr)
        {
          flag = true;
          break;
        }
      return flag;
    }
  }

  bool hw_subspace::U4_selection(const u4::irrep& irr) const
  {
    if (u4s.empty())
      return true;
    else
    {
      bool flag = false;
      for (const auto& ir : u4s)
        if (ir == irr)
        {
          flag = true;
          break;
        }
      return flag;
    }
  }

  bool hw_subspace::SS_selection(utils::Int8 SS) const
  {
    if (SSs.empty())
      return true;
    else
    {
      bool flag = false;
      for (const auto& ir : SSs)
        if (ir == static_cast<int>(SS))
        {
          flag = true;
          break;
        }
      return flag;
    }
  }

  bool hw_subspace::TT_selection(utils::Int8 TT) const
  {
    if (TTs.empty())
      return true;
    else
    {
      bool flag = false;
      for (const auto& ir : TTs)
        if (ir == static_cast<int>(TT))
        {
          flag = true;
          break;
        }
      return flag;
    }
  }

  template <typename T>
  static void apply_permutation_by_indices(
    std::vector<T>& vec, const std::vector<size_t>& indices)
  {
    std::vector<T> tmp;
    tmp.reserve(vec.size());
    for (size_t idx : indices) tmp.push_back(vec[idx]);     
    vec = std::move(tmp);
  }

  // sort u3s in decreasing order of C2
  void hw_subspace::sort_u3_by_C2_decreasing()
  {
    assert(!u3s.empty() && u4s.empty() && SSs.empty() && TTs.empty());

    // build index array [0,1,2,...]
    std::vector<size_t> indices;
    for (size_t i = 0; i < u3s.size(); i++) indices.push_back(i);

    // sort indices by u3s[*].C2() decreasing
    std::stable_sort(
      indices.begin(), indices.end(), [&](size_t i, size_t j)
    { 
      const auto& a = u3s[i];
      const auto& b = u3s[j];

      return std::make_tuple(a.C2(), a.n13(), a.n23(), a.n33()) >
             std::make_tuple(b.C2(), b.n13(), b.n23(), b.n33());
    });

    // apply permutation consistently
    apply_permutation_by_indices(u3s, indices);
    if (!probs.empty()) apply_permutation_by_indices(probs, indices);
  }

  void hw_subspace::sort_u4_by_C2_increasing()
  {
    assert(u3s.empty() && !u4s.empty() && SSs.empty() && TTs.empty());

    // build index array [0,1,2,...]
    std::vector<size_t> indices;
    for (size_t i = 0; i < u4s.size(); i++) indices.push_back(i);

    // sort indices by u4s[*].C2() increasing
    std::stable_sort(
      indices.begin(), indices.end(), [&](size_t i, size_t j)
    { 
      const auto& a = u4s[i];
      const auto& b = u4s[j];

      return std::make_tuple(a.C2(), a.n14(), a.n24(), a.n34(), a.n44()) <
             std::make_tuple(b.C2(), b.n14(), b.n24(), b.n34(), b.n44());
    });

    // apply permutation consistently
    apply_permutation_by_indices(u4s, indices);
    if (!probs.empty()) apply_permutation_by_indices(probs, indices);
  }

  void hw_subspace::sort_SS()
  {
    assert(u3s.empty() && u4s.empty() && !SSs.empty() && TTs.empty());

    // build index array [0,1,2,...]
    std::vector<size_t> indices;
    for (size_t i = 0; i < SSs.size(); i++) indices.push_back(i);

    // sort indices by SS increasing
    std::stable_sort(indices.begin(), indices.end(), [
      &](size_t i, size_t j) { return SSs[i] < SSs[j]; });

    // apply permutation consistently
    apply_permutation_by_indices(SSs, indices);
    if (!probs.empty()) apply_permutation_by_indices(probs, indices);
  }

  void hw_subspace::sort_TT()
  {
    assert(u3s.empty() && u4s.empty() && SSs.empty() && !TTs.empty());

    // build index array [0,1,2,...]
    std::vector<size_t> indices;
    for (size_t i = 0; i < TTs.size(); i++) indices.push_back(i);

    // sort indices by SS increasing
    std::stable_sort(indices.begin(), indices.end(), [
      &](size_t i, size_t j) { return TTs[i] < TTs[j]; });

    // apply permutation consistently
    apply_permutation_by_indices(TTs, indices);
    if (!probs.empty()) apply_permutation_by_indices(probs, indices);
  }

  std::ostream& operator<<(std::ostream& os, const hw_subspace& s)
  {
    os << "subspace hw = " << static_cast<int>(s.hw) << "\n";
    if (!s.u3s.empty())
    {
      if (!s.probs.empty())
      {
        os << "u3::irrep,C2 ===> probabilities \n";
        for (size_t i = 0; i < s.u3s.size(); i++)
        {
          os << s.u3s[i] << s.u3s[i].C2() << " ===> ";
          for (const auto& p : s.probs[i]) os << p << "%\t";
          os << "\n";
        }
      }
      else
      {
        os << "u3::irrep,C2\n";
        for (const auto& irr : s.u3s) os << irr << irr.C2() << "\n";
      }
    }
    
    if (!s.u4s.empty())
    {
      if (!s.probs.empty())
      {
        os << "u4::irrep,C2 ===> probabilities \n";
        for (size_t i = 0; i < s.u4s.size(); i++)
        {
          os << s.u4s[i] << s.u4s[i].C2() << " ===> ";
          for (const auto& p : s.probs[i]) os << p << "%\t";
          os << "\n";
        }
      }
      else
      {
        os << "u4::irrep,C2\n";
        for (const auto& irr : s.u4s) os << irr << irr.C2() << "\n";
      }
    }

    if (!s.SSs.empty())
    {
      if (!s.probs.empty())
      {
        os << "SS ===> probabilities \n";
        for (size_t i = 0; i < s.SSs.size(); i++)
        {
          os << s.SSs[i] << " ===> ";
          for (const auto& p : s.probs[i]) os << p << "%\t";
          os << "\n";
        }
      }
      else
      {
        os << "SS\n";
        for (const auto& irr : s.SSs) os << irr << "\n";
      }
    }

    if (!s.TTs.empty())
    {
      if (!s.probs.empty())
      {
        os << "TT ===> probabilities \n";
        for (size_t i = 0; i < s.TTs.size(); i++)
        {
          os << s.TTs[i] << " ===> ";
          for (const auto& p : s.probs[i]) os << p << "%\t";
          os << "\n";
        }
      }
      else
      {
        os << "TT\n";
        for (const auto& irr : s.TTs) os << irr << "\n";
      }
    }

    return os;
  }

  // print to file
  void hw_subspace::print_to_file(std::ostream& os) const
  {
    os << static_cast<int>(hw) << "\n"
       << static_cast<int>(u3s.size()) << "\n"
       << static_cast<int>(u4s.size()) << "\n"
       << static_cast<int>(SSs.size()) << "\n"
       << static_cast<int>(TTs.size()) << "\n"
       << static_cast<int>(probs.size()) << "\n"
       << static_cast<int>(probs[0].size()) << "\n";

    if (!u3s.empty())
      for (size_t i = 0; i < u3s.size(); i++)
      {
        os << u3s[i].n13() << " " << u3s[i].n23() << " " << u3s[i].n33()
           << "\t" << u3s[i].C2() << "\t";

        for (const auto& p : probs[i]) os << p << "\t";
        os << "\n";
      }

    if (!u4s.empty())
      for (size_t i = 0; i < u4s.size(); i++)
      {
        os << u4s[i].n14() << " " << u4s[i].n24() << " " 
           << u4s[i].n34() << " " << u4s[i].n44()
           << "\t" << u4s[i].C2() << "\t";

        for (const auto& p : probs[i]) os << p << "\t";
        os << "\n";
      }

    if (!SSs.empty())
      for (size_t i = 0; i < SSs.size(); i++)
      {
        os << SSs[i] << "\t";
        for (const auto& p : probs[i]) os << p << "\t";
        os << "\n";
      }

    if (!TTs.empty())
      for (size_t i = 0; i < TTs.size(); i++)
      {
        os << TTs[i] << "\t";
        for (const auto& p : probs[i]) os << p << "\t";
        os << "\n";
      }

    return;
  }

  // **** ManyNucleonBasis::IrrepDB ****

  ManyNucleonBasis::IrrepDB::IrrepDB(const ManyNucleonBasis& basis)
      : basis_(basis)
  { }

  void ManyNucleonBasis::IrrepDB::fill(size_t irrep_id, Irrep& res) const
  {
    assert(irrep_id < basis_.irreps_.size());

    res.gamma.clear();
    res.omega.clear();

    auto [dist_id, gamma_id, omega_u4_id, omega_su3_id, offset] =
        basis_.irreps_[irrep_id];

    auto dist = basis_.distribution(dist_id);

    size_t n = 0; // active shell candidate

    auto gamma = basis_.gamma(gamma_id);

    assert(gamma.size() > 0);

    if (res.gamma.capacity() < gamma.size()) res.gamma.reserve(gamma.size());

    // create resulting gamma:
    for (size_t i = 0; i < gamma.size(); i++)
    {
      // find next active shell:
      assert(n < dist.size());
      while (dist[n] == 0)
      {
        n++;
        assert(n < dist.size());
      }

      const auto& ge = gamma[i];

      auto A = ge.u4.quanta(); // particles
      auto N = A * n;          // quanta

      u3::irrep u3(ge.su3, N);

      res.gamma.emplace_back(n, ge.alphamax, u3, ge.u4);

      n++;
    }

    assert(res.gamma.size() == gamma.size());

    if (gamma.size() == 1)
    {
      assert(omega_u4_id == INVALID_OMEGA_ID);
      assert(omega_su3_id == INVALID_OMEGA_ID);
      return;
    }

    auto omega_u4 = basis_.omega_u4(omega_u4_id);
    auto omega_su3 = basis_.omega_su3(omega_su3_id);

    assert(omega_u4.size() == gamma.size() - 1);
    assert(omega_su3.size() == gamma.size() - 1);

    if (res.omega.capacity() < omega_u4.size())
      res.omega.reserve(omega_u4.size());

    // combine omega U(4) and SU(3) parts:
    for (size_t i = 0; i < omega_u4.size(); i++)
    {
      const auto& oe_u4 = omega_u4[i];
      const auto& oe_su3 = omega_su3[i];

      res.omega.emplace_back(oe_su3.rhomax, oe_su3.su3, oe_u4.etamax, oe_u4.u4);
    }
  }

  ManyNucleonBasis::Irrep ManyNucleonBasis::IrrepDB::operator[](size_t irrep_id) const
  {
    ManyNucleonBasis::Irrep res;
    fill(irrep_id, res);
    return res;
  }

  size_t ManyNucleonBasis::IrrepDB::offset(size_t irrep_id) const
  {
    assert(irrep_id < basis_.irreps_.size());
    return basis_.irreps_[irrep_id].offset;
  }

  std::vector<hw_subspace> isospin_subspaces(int Nmax, int TT)
  {
    std::vector<hw_subspace> subspaces;
    if (TT < 0) return subspaces;
    for (int n = Nmax % 2; n <= Nmax; n += 2)
      subspaces.emplace_back(n, u3::irreps{}, u4::irreps{},
                             std::vector<HO::qn_t>{},
                             std::vector<HO::qn_t>{static_cast<HO::qn_t>(TT)});
    return subspaces;
  }

  // **** ManyNucleonBasis ****

  ManyNucleonBasis::ManyNucleonBasis(int N, int Z, int Nmax, int JJ)
      : A_(Z + N),
        MMT_(N - Z),
        Nmax_(Nmax),
        JJ_(JJ),
        n0hw_(Nmax % 2),
        dim_(0)
  { }

  ManyNucleonBasis::ManyNucleonBasis(int N, int Z, int Nmax, int JJ,
                     const std::vector<hw_subspace>& hw_subspaces)
      : A_(Z + N),
        MMT_(N - Z),
        Nmax_(Nmax),
        JJ_(JJ),
        n0hw_(Nmax % 2),
        dim_(0),
        hw_subspaces_(hw_subspaces)
  { }

  ManyNucleonBasis::ManyNucleonBasis(int N, int Z, int Nmax, int JJ, int TT)
      : ManyNucleonBasis(N, Z, Nmax, JJ, isospin_subspaces(Nmax, TT))
  {
    // T >= |M_T| = |N - Z|/2, and 2T has the parity of 2M_T
    if (TT < std::abs(N - Z) || (TT - (N - Z)) % 2 != 0)
      throw std::invalid_argument(
          "Sorry, 2T = " + std::to_string(TT) + " is not possible for N = " +
          std::to_string(N) + ", Z = " + std::to_string(Z) +
          ": 2T must be at least |N - Z| = " + std::to_string(std::abs(N - Z)) +
          " and have the same parity");
    TT_ = TT;
  }

  void ManyNucleonBasis::construct()
  {
    dim_ = 0;

    shells_.clear();
    gamma_elements_.clear();
    gamma_offsets_.assign(1, 0);
    omega_elements_u4_.clear();
    omega_u4_offsets_.assign(1, 0);
    omega_elements_su3_.clear();
    omega_su3_offsets_.assign(1, 0);
    irreps_.clear();
    unique_llsstts_.clear();
    irrep_llsstt_id_.clear();
    group_dists.clear();

    generate_distributions();
    precompute_shell_gammas();
    generate_gammas();

    // Release build-only caches once the basis is constructed.
    decltype(shell_gamma_cache_){}.swap(shell_gamma_cache_);
    decltype(shell_TT_min_){}.swap(shell_TT_min_);
  }

  size_t ManyNucleonBasis::n_irreps() const { return irreps_.size(); }

  void ManyNucleonBasis::generate_distributions()
  {
    // configuration of a single shell:
    using ShellConfig = std::vector<DistributionElement>;

    // (1) the (unique) 0hw shell configuration: protons and neutrons each
    // fill their lowest shells, (n+1)(n+2) per shell. Filling A nucleons
    // 2(n+1)(n+2) per shell instead undercounts the 0hw quanta when one
    // species overflows the shells the other leaves (e.g. 14Be, 15C): the
    // lowest Nhw subspaces then have no state with T >= |M_T|, and Nmax is
    // shifted from the physical one.

    assert(A_ > 0);

    ShellConfig v0hw_config;
    quanta_0hw = 0;
    const auto lowest = HO::lowestConfiguration(Z(), N());
    for (size_t shell = 0; shell < lowest.size(); shell++)
    {
      v0hw_config.push_back(lowest[shell]);
      quanta_0hw += shell * lowest[shell];
    }

    int n = static_cast<int>(lowest.size()) - 1; // last occupied shell for 0hw
    assert(n >= 0);

    n0max_ = n;
    nmax_ = n0max_ + Nmax_;
    D_ = nmax_ + 1;

    v0hw_config.resize(D_);

    // (2) generate shell configurations subspace by subspace using two rolling
    // sets (prev/next), streaming Nmax-parity-matching subspaces directly into
    // shells_ without retaining all subspaces simultaneously.
    std::set<ShellConfig> prev_configs;
    prev_configs.insert(std::move(v0hw_config));

    if (n0hw_ == 0)
      for (const auto& cfg : prev_configs)
        std::ranges::copy(cfg, std::back_inserter(shells_));

    std::set<ShellConfig> next_configs;
    ShellConfig new_config(D_);
    for (size_t Nsubspace = 1; Nsubspace <= static_cast<size_t>(Nmax_);
         Nsubspace++)
    {
      next_configs.clear();

      for (const auto& seed_config : prev_configs)
      {
        // try to raise 1 nucleon for each occupied shell:
        for (size_t q = 0; q < static_cast<size_t>(nmax_); q++)
        {
          // number of nucleons that can fit into next HO shell:
          const auto N = 2 * (q + 2) * (q + 3);

          // if it is possible to raise a nucleon:
          if (seed_config[q] && seed_config[q + 1] + 1 <= N)
          {
            new_config = seed_config;
            new_config[q] -= 1;
            new_config[q + 1] += 1;
            next_configs.insert(new_config);
          }
        }
      }

      prev_configs.swap(next_configs);

      if (static_cast<int>(Nsubspace % 2) == n0hw_)
        for (const auto& cfg : prev_configs)
          std::ranges::copy(cfg, std::back_inserter(shells_));
    }
  }

  // Per-distribution memoization of decomposition(hw, u4, su3) -> (local_uid, dim).
  struct ManyNucleonBasis::LlssttDistCache
  {
    struct Key
    {
      int n14, n24, n34, n44;
      int lam, mu;
      bool operator==(const Key&) const = default;
    };
    struct KeyHash
    {
      size_t operator()(const Key& k) const noexcept
      {
        size_t h = 0;
        boost::hash_combine(h, k.n14);
        boost::hash_combine(h, k.n24);
        boost::hash_combine(h, k.n34);
        boost::hash_combine(h, k.n44);
        boost::hash_combine(h, k.lam);
        boost::hash_combine(h, k.mu);
        return h;
      }
    };
    struct Entry
    {
      uint32_t local_uid; // INVALID_OMEGA_ID when dim == 0
      int dim;
    };

    boost::unordered_flat_map<Key, Entry, KeyHash> map;

    static Key make_key(const u4::irrep& u4, const su3::irrep& su3) noexcept
    {
      return {u4.n14(), u4.n24(), u4.n34(), u4.n44(),
              su3.lambda(), su3.mu()};
    }
  };

  void ManyNucleonBasis::generate_gammas()
  {
    const size_t ndist = n_distributions();
    group_dists.resize(ndist);

    // (1) generate each distribution independently. Distributions share no
    // mutable state here: shell_gamma_cache_ was fully populated by
    // precompute_shell_gammas() (so it is read-only), and the u3lib/u4lib
    // decomposition/physicalBasis calls are pure. Each thread writes only its
    // own DistGammaResult with distribution-local ids.
    std::vector<DistGammaResult> results(ndist);

    #pragma omp parallel for schedule(dynamic)
    for (size_t dist_id = 0; dist_id < ndist; dist_id++)
      generate_gammas_for_distribution(dist_id, results[dist_id]);

    // Pre-sum exact sizes across all distributions so global arrays allocate
    // once with zero geometric growth overhead.
    size_t tot_ge = 0, tot_g = 0;
    size_t tot_oe_u4 = 0, tot_ou4 = 0;
    size_t tot_oe_su3 = 0, tot_osu3 = 0;
    size_t tot_ir = 0;
    for (const auto& r : results)
    {
      tot_ge += r.gamma_elements.size();
      tot_g += r.gamma_offsets.size() - 1;
      tot_oe_u4 += r.omega_elements_u4.size();
      tot_ou4 += r.omega_u4_offsets.size() - 1;
      tot_oe_su3 += r.omega_elements_su3.size();
      tot_osu3 += r.omega_su3_offsets.size() - 1;
      tot_ir += r.irreps.size();
    }

    assert(tot_ge <= std::numeric_limits<uint32_t>::max());
    assert(tot_oe_u4 <= std::numeric_limits<uint32_t>::max());
    assert(tot_oe_su3 <= std::numeric_limits<uint32_t>::max());

    gamma_elements_.reserve(tot_ge);
    gamma_offsets_.reserve(tot_g + 1);
    omega_elements_u4_.reserve(tot_oe_u4);
    omega_u4_offsets_.reserve(tot_ou4 + 1);
    omega_elements_su3_.reserve(tot_oe_su3);
    omega_su3_offsets_.reserve(tot_osu3 + 1);
    irreps_.reserve(tot_ir);
    irrep_llsstt_id_.reserve(tot_ir);

    // Globally deduplicate subgroup decomposition tables across distributions
    // by exact table value so every distinct table is stored once.
    using LlssttTable = std::vector<std::array<int, 6>>;
    struct LlssttTableHash
    {
      size_t operator()(const LlssttTable& v) const noexcept
      {
        return boost::hash<LlssttTable>{}(v);
      }
    };
    boost::unordered_flat_map<LlssttTable, uint32_t, LlssttTableHash>
        global_llsstt_map;
    std::vector<uint32_t> llsstt_remap;

    // (2) merge in distribution order, rebasing local ids/offsets onto the
    // global arrays and freeing each DistGammaResult immediately as merged.
    for (size_t dist_id = 0; dist_id < ndist; dist_id++)
    {
      DistGammaResult& r = results[dist_id];

      const uint32_t ge_off     = static_cast<uint32_t>(gamma_elements_.size());
      const uint32_t g_off      = static_cast<uint32_t>(gamma_offsets_.size() - 1);
      const uint32_t oe_u4_off  = static_cast<uint32_t>(omega_elements_u4_.size());
      const uint32_t ou4_off    = static_cast<uint32_t>(omega_u4_offsets_.size() - 1);
      const uint32_t oe_su3_off = static_cast<uint32_t>(omega_elements_su3_.size());
      const uint32_t osu3_off   = static_cast<uint32_t>(omega_su3_offsets_.size() - 1);
      const size_t irrep_off    = irreps_.size();
      const uint64_t dim_off    = dim_;

      // gamma elements + CSR gamma offsets
      gamma_elements_.insert(gamma_elements_.end(),
          std::make_move_iterator(r.gamma_elements.begin()),
          std::make_move_iterator(r.gamma_elements.end()));
      for (size_t k = 1; k < r.gamma_offsets.size(); ++k)
        gamma_offsets_.push_back(r.gamma_offsets[k] + ge_off);

      // omega elements + CSR omega offsets (U4 and SU3)
      omega_elements_u4_.insert(omega_elements_u4_.end(),
          std::make_move_iterator(r.omega_elements_u4.begin()),
          std::make_move_iterator(r.omega_elements_u4.end()));
      for (size_t k = 1; k < r.omega_u4_offsets.size(); ++k)
        omega_u4_offsets_.push_back(r.omega_u4_offsets[k] + oe_u4_off);

      omega_elements_su3_.insert(omega_elements_su3_.end(),
          std::make_move_iterator(r.omega_elements_su3.begin()),
          std::make_move_iterator(r.omega_elements_su3.end()));
      for (size_t k = 1; k < r.omega_su3_offsets.size(); ++k)
        omega_su3_offsets_.push_back(r.omega_su3_offsets[k] + oe_su3_off);

      // irreps (rebase gamma_id, omega ids, offset) + deduplicated LLSSTT ids
      for (auto ir : r.irreps)
      {
        ir.gamma_id += g_off;
        if (ir.omega_u4_id != INVALID_OMEGA_ID)
          ir.omega_u4_id += ou4_off;
        if (ir.omega_su3_id != INVALID_OMEGA_ID)
          ir.omega_su3_id += osu3_off;
        ir.offset += dim_off;
        irreps_.push_back(ir);
      }

      llsstt_remap.resize(r.unique_llsstts.size());
      for (size_t k = 0; k < r.unique_llsstts.size(); ++k)
      {
        auto [it, inserted] = global_llsstt_map.try_emplace(
            r.unique_llsstts[k], static_cast<uint32_t>(unique_llsstts_.size()));
        if (inserted) unique_llsstts_.push_back(std::move(r.unique_llsstts[k]));
        llsstt_remap[k] = it->second;
      }
      for (uint32_t luid : r.irrep_llsstt_id)
        irrep_llsstt_id_.push_back(llsstt_remap[luid]);

      // grouping (rebase gamma_id and irrep ids)
      auto& gd = group_dists[dist_id];
      gd.reserve(r.group.size());
      for (auto& [gamma_id, irrep_ids] : r.group)
      {
        for (auto& id : irrep_ids) id += irrep_off;
        gd.emplace_back(gamma_id + g_off, std::move(irrep_ids));
      }

      dim_ += r.dim;

      // Release per-distribution temporary buffers immediately to cap peak RSS.
      r = DistGammaResult{};
    }

    unique_llsstts_.shrink_to_fit();
    assert(irrep_llsstt_id_.size() == irreps_.size());
  }

  void ManyNucleonBasis::generate_gammas_for_distribution(size_t dist_id,
                                                          DistGammaResult& r)
  {
    assert(dist_id < n_distributions());

    const auto dist = distribution(dist_id);

    // (1) bind single-shell gamma spans directly (zero vector copies) and
    // compute distribution-constant quanta / hw / hw_subspace pointer.
    utils::NDSpan<GammaElement> nds;
    int quanta = 0;
    for (int n = 0; n < static_cast<int>(dist.size()); n++)
    {
      const int A = dist[n];
      if (A == 0) continue;

      quanta += n * A;
      // memoized single-shell reduction (read-only during parallel loop)
      nds.add_dimension(single_shell_gammas(n, A));
    }

    const int hw = quanta - quanta_0hw;
    const hw_subspace* sub_ptr = nullptr;
    if (isTruncated())
    {
      for (const auto& subspace : hw_subspaces_)
      {
        if (subspace.hw == hw)
        {
          sub_ptr = &subspace;
          break;
        }
      }
    }

    // (2) gammas = Cartesian product of single-shell gamma elements:
    const size_t n_combinations = nds.cardinality();
    const size_t n_active_shells = nds.n_dimensions();

    assert(n_active_shells > 0);

    std::vector<GammaElement> gamma(n_active_shells);

    // Distribution-local U(4) omega tree cache: many SU(3) gamma tuples share
    // the exact same single-shell U(4) tuple, so we generate U(4) omegas once
    // and share their committed omega_u4_id across all matching gammas.
    std::map<std::vector<u4::irrep>, U4TupleCacheEntry> u4_cache;
    std::vector<u4::irrep> u4_key;
    if (n_active_shells > 1) u4_key.resize(n_active_shells);

    // Per-distribution memoization of decomposition(hw, u4, su3) -> unique id.
    LlssttDistCache llsstt_cache;

    auto couple_u4 = [](const auto& first, const auto& second, auto& stack)
    {
      auto [u4s, mults] = u4::decomposition(first.u4, second.u4);

      for (size_t i = 0; i < u4s.size(); i++)
        stack.emplace(mults[i], u4s[i]);
    };

    // add gammas to basis:
    for (size_t index = 0; index < n_combinations; index++)
    {
      nds.extract_multi_element(index, gamma);

      // a single gamma element case:
      if (n_active_shells == 1)
      {
        const auto& ge = gamma[0];

        bool select = true;
        if (sub_ptr != nullptr)
        {
          u4::irrep u4_(ge.u4.P1(), ge.u4.P2(), ge.u4.P3());
          select = sub_ptr->U3_selection(ge.su3) &&
                   sub_ptr->U4_selection(u4_);
        }
        if (!select) continue;

        const auto dkey = LlssttDistCache::make_key(ge.u4, ge.su3);
        auto dit = llsstt_cache.map.find(dkey);
        if (dit == llsstt_cache.map.end())
        {
          auto [tbl, dim_irrep] = decomposition(hw, ge.u4, ge.su3);
          uint32_t luid = INVALID_OMEGA_ID;
          if (dim_irrep > 0)
          {
            luid = static_cast<uint32_t>(r.unique_llsstts.size());
            r.unique_llsstts.push_back(std::move(tbl));
          }
          dit = llsstt_cache.map
                    .emplace(dkey, LlssttDistCache::Entry{luid, dim_irrep})
                    .first;
        }
        const auto dim_gamma =
            static_cast<size_t>(ge.alphamax) * dit->second.dim;

        if (dim_gamma > 0)
        {
          const uint32_t gamma_id =
              static_cast<uint32_t>(r.gamma_offsets.size() - 1);
          r.gamma_elements.push_back(ge);
          r.gamma_offsets.push_back(
              static_cast<uint32_t>(r.gamma_elements.size()));

          r.group.push_back({gamma_id, {r.irreps.size()}});

          r.irreps.emplace_back(static_cast<uint32_t>(dist_id), gamma_id,
                                INVALID_OMEGA_ID, INVALID_OMEGA_ID, r.dim);

          r.irrep_llsstt_id.push_back(dit->second.local_uid);

          r.dim += dim_gamma;
        }
      }
      else
      {
        for (size_t s = 0; s < n_active_shells; ++s) u4_key[s] = gamma[s].u4;

        auto [it, inserted] = u4_cache.try_emplace(u4_key);
        auto& u4_entry = it->second;
        if (inserted)
        {
          utils::tree_generator<OmegaElementU4> te_u4;
          te_u4.generate(gamma, couple_u4, u4_entry.omegas_u4);

          const size_t nu4 = u4_entry.omegas_u4.size();
          u4_entry.mult_u4.resize(nu4);
          u4_entry.local_id.assign(nu4, INVALID_OMEGA_ID);
          u4_entry.selected.resize(nu4);
          u4_entry.any_selected = false;

          for (size_t i = 0; i < nu4; ++i)
          {
            const auto& om = u4_entry.omegas_u4[i];
            const bool sel =
                (sub_ptr == nullptr) || sub_ptr->U4_selection(om.back().u4);
            u4_entry.selected[i] = sel ? 1 : 0;
            if (sel)
            {
              u4_entry.any_selected = true;
              uint32_t m = 1;
              for (const auto& oe : om) m *= oe.etamax;
              u4_entry.mult_u4[i] = m;
            }
          }
        }

        if (!u4_entry.any_selected) continue;

        generate_omegas_for_gamma(dist_id, hw, sub_ptr, gamma, u4_entry,
                                  llsstt_cache, r);
      }
    }
  }

  void ManyNucleonBasis::generate_single_shell_gamma_elements(
      int n, int A, std::vector<GammaElement>& gamma_elements, int TT_min)
  {
    std::vector<u4::irrep> u4_irreps;
    generate_U4_irreps(n, A, u4_irreps);

    UNtoU3<4> gen;
    gen.set_shell(n);
    int N = (n + 1) * (n + 2) / 2;

    gamma_elements.clear();

    for (auto u4 : u4_irreps)
    {
      // a U(4) irrep that cannot reach 2T = TT_min never ends in a state of
      // the target isospin: skip it before the (expensive) U(N) reduction
      if (TT_min > 0)
      {
        int TT_max = 0;
        for (const auto& labels : u4::physicalBasis(u4))
          TT_max = std::max<int>(TT_max, labels.TT());
        if (TT_max < TT_min) continue;
      }

      gen.reduceU4(u4, N);
      auto res = gen.irreps();

      for (const auto& [u3, alphamax] : res)
        gamma_elements.emplace_back(u4, alphamax, u3);
    }
  }

  const std::vector<ManyNucleonBasis::GammaElement>&
  ManyNucleonBasis::single_shell_gammas(int n, int A)
  {
    auto it = shell_gamma_cache_.find({n, A});
    if (it != shell_gamma_cache_.end()) return it->second;

    auto TT_min = shell_TT_min_.find({n, A});
    std::vector<GammaElement> ge;
    generate_single_shell_gamma_elements(
        n, A, ge, (TT_min != shell_TT_min_.end()) ? TT_min->second : 0);
    return shell_gamma_cache_.emplace(std::pair{n, A}, std::move(ge))
        .first->second;
  }

  void ManyNucleonBasis::precompute_shell_gammas()
  {
    // Collect every (shell n, particles A) that occurs in any distribution and
    // reduce it once. This removes the redundant UN->U(3)xU(4) branching that
    // was repeated for the same (n, A) across distributions, and leaves the
    // cache read-only for the (parallel) gamma loop.
    //
    // Isospin pruning: the total T of a distribution is at most the sum of
    // its shells' T, and shell n with k nucleons reaches at most
    // 2T = min(k, 2c - k), c = (n+1)(n+2) states per nucleon species (one
    // species fills first). For the total to reach the target 2T (|N - Z|,
    // or the fixed TT), shell n needs 2T >= target - (largest 2T of the other
    // shells). The cache is shared by every distribution with (n, A), so keep
    // the smallest such requirement over them.
    const int TT_target = std::max(std::abs(MMT_), TT_);
    shell_TT_min_.clear();
    std::set<std::pair<int, int>> na_pairs;
    for (size_t dist_id = 0; dist_id < n_distributions(); dist_id++)
    {
      const auto dist = distribution(dist_id);
      int TT_sum = 0;
      for (int n = 0; n < static_cast<int>(dist.size()); n++)
        TT_sum += std::min<int>(dist[n], 2 * (n + 1) * (n + 2) - dist[n]);
      for (int n = 0; n < static_cast<int>(dist.size()); n++)
        if (dist[n] > 0)
        {
          na_pairs.insert({n, dist[n]});
          const int TT_shell =
              std::min<int>(dist[n], 2 * (n + 1) * (n + 2) - dist[n]);
          const int need = std::max(0, TT_target - (TT_sum - TT_shell));
          auto [it, inserted] = shell_TT_min_.try_emplace({n, dist[n]}, need);
          if (!inserted) it->second = std::min(it->second, need);
        }
    }
    for (const auto& [n, A] : na_pairs) single_shell_gammas(n, A);
  }

  void ManyNucleonBasis::generate_U4_irreps(int n, int A,
                                            std::vector<u4::irrep>& u4_irreps)
  {
    int nsps = (n + 1) * (n + 2) / 2;

    // if (A > 4 * nsps) return;
    assert(A <= 4 * nsps);

    for (int n14 = std::min(A, nsps); n14 >= 0; --n14)
    {
      for (int n24 = n14; n24 >= 0; --n24)
      {
        if (n14 + n24 > A)
          continue;

        for (int n34 = n24; n34 >= 0; --n34)
        {
          if (n14 + n24 + n34 > A)
            continue;

          int n44 = A - (n14 + n24 + n34);

          if (n44 <= n34 && n44 >= 0)
            u4_irreps.emplace_back(n14, n24, n34, n44);
        }
      }
    }
  }

  int ManyNucleonBasis::compute_dim(const u4::irrep& u4, const su3::irrep& su3)
  {
    int dim = 0;

    auto u4_basis = u4::physicalBasis(u4);

    for (auto const& labels : u4_basis)
    {
      if (labels.TT() >= abs(MMT_))
      {
        int zeta = labels.zeta();
        int SS = labels.SS();

        dim += zeta * compute_dim(su3, SS);
      }
    }

    return dim;
  }

  int ManyNucleonBasis::compute_dim(const su3::irrep& su3, int SS)
  {
    int dim = 0;

    for (int L = 0; L <= su3.lambda() + su3.mu(); L++)
    {
      int k0max = su3::kmax(su3, L);

      if (k0max)
      {
        for (size_t jj = std::abs(2 * L - SS); jj <= (2 * L + SS); jj += 2)
          if ((jj == JJ_) || (JJ_ == -1))
            dim += k0max;
      }
    }

    return dim;
  }

  std::pair<std::vector<std::array<int,6>>, int> 
  ManyNucleonBasis::decomposition(int hw, const u4::irrep& u4, const su3::irrep& su3)
  {
    // int dim = 0;
    std::vector<std::array<int,6>> LLSSTTs;

    auto pv4s = u4::physicalBasis(u4);
    auto pv3s = u3::physicalBasis(su3);

    int offset = 0;
    for (const auto& pv4 : pv4s)
    {
      int z0max = pv4.zeta(), SS = pv4.SS(), TT = pv4.TT();

      if (TT < abs(MMT_)) continue;

      bool select = true;
      if (isTruncated())
      {
        for (const auto& subspace : hw_subspaces_)
        {
          if (subspace.hw == hw)
          {
            select = subspace.SS_selection(SS) &&
                     subspace.TT_selection(TT);
            break;
          }
        }
      }
      if (!select) continue;
      
      // int dim_su3 = 0;
      for (const auto& pv3 : pv3s)
      {
        int k0max = pv3.kappa(), LL = 2 * pv3.L();

        for (int jj = abs(LL - SS); jj <= (LL + SS); jj+= 2)
          if (jj == JJ_ || JJ_ == -1) 
          {
            // dim_su3 += k0max;
            LLSSTTs.push_back({k0max, LL, z0max, SS, TT, offset});
            offset += z0max * k0max;
          }
      }
      // dim += z0max * dim_su3;
    }
    return std::make_pair(LLSSTTs, offset);
    // return std::make_pair(LLSSTTs, dim);
  }

  void ManyNucleonBasis::generate_omegas_for_gamma(
      size_t dist_id, int hw, const hw_subspace* sub_ptr,
      const std::vector<GammaElement>& gamma,
      U4TupleCacheEntry& u4_entry, LlssttDistCache& llsstt_cache,
      DistGammaResult& r)
  {
    const size_t gamma_size = gamma.size();
    assert(gamma_size > 1);

    // (1) gamma2omega for SU(3) (U(4) omegas are cached per U(4) tuple):
    std::vector<std::vector<OmegaElementSU3>> omegas_su3;

    auto couple_su3 = [](const auto& first, const auto& second, auto& stack)
    {
      auto [su3s, mults] = su3::decomposition(first.su3, second.su3);

      for (size_t i = 0; i < su3s.size(); i++)
        stack.emplace(mults[i], su3s[i]);
    };

    utils::tree_generator<OmegaElementSU3> te_su3;
    te_su3.generate(gamma, couple_su3, omegas_su3);

    const size_t nsu3 = omegas_su3.size();
    std::vector<uint8_t> su3_selected(nsu3, 0);
    std::vector<uint32_t> su3_mult(nsu3, 1);
    bool any_su3_selected = false;

    for (size_t j = 0; j < nsu3; ++j)
    {
      const auto& om = omegas_su3[j];
      const bool sel =
          (sub_ptr == nullptr) || sub_ptr->U3_selection(om.back().su3);
      if (sel)
      {
        su3_selected[j] = 1;
        any_su3_selected = true;
        uint32_t m = 1;
        for (const auto& oe : om) m *= oe.rhomax;
        su3_mult[j] = m;
      }
    }
    if (!any_su3_selected) return;

    // (2) total gamma multiplicity:
    uint32_t mult_gamma = 1;
    for (const auto& ge : gamma) mult_gamma *= ge.alphamax;

    // (3) lazily commit gamma, omega_u4 (shared across distribution), and
    // omega_su3 only when at least one irrep survives (dim_omega > 0):
    std::vector<uint32_t> su3_local_id(nsu3, INVALID_OMEGA_ID);
    uint32_t gamma_id = INVALID_OMEGA_ID;
    std::vector<size_t> irrep_ids;

    const size_t nu4 = u4_entry.omegas_u4.size();
    for (size_t i = 0; i < nu4; i++)
    {
      if (!u4_entry.selected[i]) continue;

      const auto& omega_u4 = u4_entry.omegas_u4[i];
      const auto& last_oe_u4 = omega_u4.back();
      const uint32_t mult_gu4 = mult_gamma * u4_entry.mult_u4[i];

      for (size_t j = 0; j < nsu3; j++)
      {
        if (!su3_selected[j]) continue;

        const auto& omega_su3 = omegas_su3[j];
        const auto& last_oe_su3 = omega_su3.back();
        const uint32_t mult = mult_gu4 * su3_mult[j];

        const auto dkey =
            LlssttDistCache::make_key(last_oe_u4.u4, last_oe_su3.su3);
        auto dit = llsstt_cache.map.find(dkey);
        if (dit == llsstt_cache.map.end())
        {
          auto [tbl, dim_irrep] =
              decomposition(hw, last_oe_u4.u4, last_oe_su3.su3);
          uint32_t luid = INVALID_OMEGA_ID;
          if (dim_irrep > 0)
          {
            luid = static_cast<uint32_t>(r.unique_llsstts.size());
            r.unique_llsstts.push_back(std::move(tbl));
          }
          dit = llsstt_cache.map
                    .emplace(dkey, LlssttDistCache::Entry{luid, dim_irrep})
                    .first;
        }
        const int dim_irrep = dit->second.dim;

        const size_t dim_omega = static_cast<size_t>(mult) * dim_irrep;

        if (dim_omega > 0)
        {
          if (gamma_id == INVALID_OMEGA_ID)
          {
            gamma_id = static_cast<uint32_t>(r.gamma_offsets.size() - 1);
            r.gamma_elements.insert(r.gamma_elements.end(),
                                    gamma.begin(), gamma.end());
            r.gamma_offsets.push_back(
                static_cast<uint32_t>(r.gamma_elements.size()));
          }

          if (u4_entry.local_id[i] == INVALID_OMEGA_ID)
          {
            u4_entry.local_id[i] =
                static_cast<uint32_t>(r.omega_u4_offsets.size() - 1);
            r.omega_elements_u4.insert(r.omega_elements_u4.end(),
                                       omega_u4.begin(), omega_u4.end());
            r.omega_u4_offsets.push_back(
                static_cast<uint32_t>(r.omega_elements_u4.size()));
          }

          if (su3_local_id[j] == INVALID_OMEGA_ID)
          {
            su3_local_id[j] =
                static_cast<uint32_t>(r.omega_su3_offsets.size() - 1);
            r.omega_elements_su3.insert(r.omega_elements_su3.end(),
                                        omega_su3.begin(), omega_su3.end());
            r.omega_su3_offsets.push_back(
                static_cast<uint32_t>(r.omega_elements_su3.size()));
          }

          irrep_ids.push_back(r.irreps.size());
          r.irreps.emplace_back(static_cast<uint32_t>(dist_id), gamma_id,
                                u4_entry.local_id[i], su3_local_id[j], r.dim);
          r.irrep_llsstt_id.push_back(dit->second.local_uid);
          r.dim += dim_omega;
        }
      }
    }

    if (!irrep_ids.empty())
      r.group.emplace_back(gamma_id, std::move(irrep_ids));
  }

/*
  std::vector<std::vector<std::array<int,6>>> ManyNucleonBasis::decomposition() const
  {
    auto irrs = irreps();

    std::vector<std::vector<std::array<int,6>>> labels(irrs.size());

    for (size_t irr_id = 0; irr_id < irrs.size(); irr_id++)
    {
      const auto& irr = irrs[irr_id];

      u3::physicalvectors u3_basis = (irr.omega.empty())
        ? u3::physicalBasis(irr.gamma.back().u3())
        : u3::physicalBasis(irr.omega.back().u3());

      u4::physicalvectors u4_basis = (irr.omega.empty())
        ? u4::physicalBasis(irr.gamma.back().u4())
        : u4::physicalBasis(irr.omega.back().u4());

      int offset = 0;
      for (const auto& u4_labels : u4_basis)
      {
        if (u4_labels.TT() < abs(MMT_)) continue;

        for (const auto& u3_labels : u3_basis)
        {
          if (u2::mult(2 * u3_labels.L(), u4_labels.SS(), JJ()) == 1)
          {
            labels[irr_id].push_back({u3_labels.kappa(), 2 * u3_labels.L(),
              u4_labels.zeta(), u4_labels.SS(), u4_labels.TT(),offset});
            offset += (u3_labels.kappa() * u4_labels.zeta());
          }
        }
      }
    }

    return labels;
  }
*/

  std::vector<std::array<int,6>> 
    ManyNucleonBasis::decomposition(const Irrep& irr) const
  {
    std::vector<std::array<int,6>> labels;

    u3::physicalvectors u3_basis = (irr.omega.empty())
        ? u3::physicalBasis(irr.gamma.back().u3())
        : u3::physicalBasis(irr.omega.back().u3());

    u4::physicalvectors u4_basis = (irr.omega.empty())
        ? u4::physicalBasis(irr.gamma.back().u4())
        : u4::physicalBasis(irr.omega.back().u4());

    int offset = 0;
    for (const auto& u4_labels : u4_basis)
    {
      if (u4_labels.TT() < abs(MMT_)) continue;

      for (const auto& u3_labels : u3_basis)
      {
        if (u2::mult(2 * u3_labels.L(), u4_labels.SS(), JJ()) == 1)
        {
          labels.push_back({u3_labels.kappa(), 2 * u3_labels.L(),
            u4_labels.zeta(), u4_labels.SS(), u4_labels.TT(),offset});
            offset += (u3_labels.kappa() * u4_labels.zeta());
        }
      }
    }
    
    return labels;
  }


  // **** IrrepUnifier ****

  std::tuple<const ManyNucleonBasis::Irrep&, const ManyNucleonBasis::Irrep&>
  IrrepUnifier::unify(const ManyNucleonBasis::Irrep& i1,
                      const ManyNucleonBasis::Irrep& i2)
  {
    invalidate_run();

    // (1) setup:
    auto& o1 = o1_;
    auto& o2 = o2_;

    o1.gamma.clear();
    o1.omega.clear();

    o2.gamma.clear();
    o2.omega.clear();

    // (2) unify gamma elements:
    assert(i1.gamma.size() > 0);
    assert(i2.gamma.size() > 0);

    size_t g1 = 0; // igamma1 element index
    size_t g2 = 0; // igamma2 element index

    while ((g1 < i1.gamma.size()) || (g2 < i2.gamma.size()))
    {
      if ((g1 < i1.gamma.size()) && (g2 < i2.gamma.size()))
      {
        assert(i1.gamma[g1].vacuum() == false);
        assert(i2.gamma[g2].vacuum() == false);

        if (i1.gamma[g1].shell() == i2.gamma[g2].shell())
        {
          o1.gamma.push_back(i1.gamma[g1++]);
          o2.gamma.push_back(i2.gamma[g2++]);
        }
        else if (i1.gamma[g1].shell() < i2.gamma[g2].shell())
        {
          o2.gamma.emplace_back(i1.gamma[g1].shell(), 1, u3::irrep{}, u4::irrep{});
          o1.gamma.push_back(i1.gamma[g1++]);
        }
        else // if (i1.gamma[g1].shell() > i2.gamma[g2].shell())
        {
          o1.gamma.emplace_back(i2.gamma[g2].shell(), 1, u3::irrep{}, u4::irrep{});
          o2.gamma.push_back(i2.gamma[g2++]);
        }
      }
      else if (g1 < i1.gamma.size())
      {
        assert(i1.gamma[g1].vacuum() == false);

        o2.gamma.emplace_back(i1.gamma[g1].shell(), 1, u3::irrep{}, u4::irrep{});
        o1.gamma.push_back(i1.gamma[g1++]);
      }
      else // if (g2 < i2.gamma.size())
      {
        assert(i2.gamma[g2].vacuum() == false);

        o1.gamma.emplace_back(i2.gamma[g2].shell(), 1, u3::irrep{}, u4::irrep{});
        o2.gamma.push_back(i2.gamma[g2++]);
      }
    }

    assert(o1.gamma.size() == o2.gamma.size());

    // check unification of shells:
    for (size_t i = 0; i < o1.gamma.size(); i++)
      assert(o1.gamma[i].shell() == o2.gamma[i].shell());

    // (3) reconstruct omega elements for bra and ket:
    reconstruct_omegas(i1, o1);
    reconstruct_omegas(i2, o2);

    assert(o1.gamma.size() == o1.omega.size() + 1);
    assert(o1.omega.size() == o2.omega.size());

    // (4) return result:
    return std::tie(std::as_const(o1_), std::as_const(o2_));
  }

  std::tuple<const ManyNucleonBasis::Irrep&, const ManyNucleonBasis::Irrep&>
  IrrepUnifier::unify_in_run(const ManyNucleonBasis::Irrep& i1,
                             const ManyNucleonBasis::Irrep& i2,
                             uint32_t run_id, uint32_t bra_id)
  {
    if (run_id != cur_run_id_)
    {
      cur_run_id_ = run_id;
      cur_bra_id_ = std::numeric_limits<uint32_t>::max();

      const size_t n1 = i1.gamma.size();
      const size_t n2 = i2.gamma.size();
      bool same = (n1 == n2);
      if (same)
      {
        for (size_t k = 0; k < n1; ++k)
        {
          if (i1.gamma[k].shell() != i2.gamma[k].shell())
          {
            same = false;
            break;
          }
        }
      }
      same_shells_ = same;
      if (same)
      {
        o1_exact_ = true;
        o2_exact_ = true;
        return std::tie(i1, i2);
      }

      o1_.gamma.clear();
      o2_.gamma.clear();
      size_t g1 = 0, g2 = 0;
      while (g1 < n1 || g2 < n2)
      {
        if (g1 < n1 && g2 < n2)
        {
          if (i1.gamma[g1].shell() == i2.gamma[g2].shell())
          {
            o1_.gamma.push_back(i1.gamma[g1++]);
            o2_.gamma.push_back(i2.gamma[g2++]);
          }
          else if (i1.gamma[g1].shell() < i2.gamma[g2].shell())
          {
            o2_.gamma.emplace_back(i1.gamma[g1].shell(), 1, u3::irrep{}, u4::irrep{});
            o1_.gamma.push_back(i1.gamma[g1++]);
          }
          else
          {
            o1_.gamma.emplace_back(i2.gamma[g2].shell(), 1, u3::irrep{}, u4::irrep{});
            o2_.gamma.push_back(i2.gamma[g2++]);
          }
        }
        else if (g1 < n1)
        {
          o2_.gamma.emplace_back(i1.gamma[g1].shell(), 1, u3::irrep{}, u4::irrep{});
          o1_.gamma.push_back(i1.gamma[g1++]);
        }
        else
        {
          o1_.gamma.emplace_back(i2.gamma[g2].shell(), 1, u3::irrep{}, u4::irrep{});
          o2_.gamma.push_back(i2.gamma[g2++]);
        }
      }
      o1_exact_ = (o1_.gamma.size() == n1);
      o2_exact_ = (o2_.gamma.size() == n2);
    }

    if (same_shells_) return std::tie(i1, i2);

    if (!o1_exact_ && bra_id != cur_bra_id_)
    {
      reconstruct_omegas(i1, o1_);
      cur_bra_id_ = bra_id;
    }
    if (!o2_exact_) reconstruct_omegas(i2, o2_);

    return std::tie(o1_exact_ ? i1 : std::as_const(o1_),
                    o2_exact_ ? i2 : std::as_const(o2_));
  }

  ManyNucleonBasis::Irrep IrrepUnifier::pad(const ManyNucleonBasis::Irrep& irr,
                                            int n_shells)
  {
    assert(irr.gamma.size() > 0);

    if (irr.gamma.back().shell() >= n_shells)
      throw std::invalid_argument(
          "Sorry, an occupied shell lies beyond the requested padding");

    ManyNucleonBasis::Irrep res;

    size_t g = 0; // gamma element index
    for (int n = 0; n < n_shells; n++)
    {
      if (g < irr.gamma.size() && irr.gamma[g].shell() == n)
      {
        assert(irr.gamma[g].vacuum() == false);
        res.gamma.push_back(irr.gamma[g++]);
      }
      else
        res.gamma.emplace_back(n, 1, u3::irrep{}, u4::irrep{});
    }
    assert(g == irr.gamma.size());

    reconstruct_omegas(irr, res);

    assert(res.gamma.size() == res.omega.size() + 1);
    return res;
  }

  U3xU4::OmegaElement IrrepUnifier::couple(const U3xU4::irrep A,
                                           const U3xU4::irrep B,
                                           bool A_occupied, bool B_occupied,
                                           const U3xU4::OmegaElement* poe)
  {
    if (!A_occupied && !B_occupied)
      return {1, {}, 1, {}};
    else if (!A_occupied)
    {
      u3::irrep u3 = B.u3();
      u4::irrep u4 = B.u4();
      u3.normalize();
      u4.normalize();
      return {1, u3, 1, u4};
    }
    else if (!B_occupied)
    {
      u3::irrep u3 = A.u3();
      u4::irrep u4 = A.u4();
      u3.normalize();
      u4.normalize();
      return {1, u3, 1, u4};
    }
    else
    {
      assert(poe != nullptr);
      return *poe;
    }
  }

  void IrrepUnifier::reconstruct_omegas(const ManyNucleonBasis::Irrep& in,
                                        ManyNucleonBasis::Irrep& out)
  {
    if (in.gamma.size() == out.gamma.size())
    {
      out.omega = in.omega;
      return;
    }
    out.omega.clear();

    size_t om = 0;

    // gamma elements are never normalized, so they tell the occupancy:
    bool A_occupied = !out.gamma[0].vacuum();

    for (size_t g = 1; g < out.gamma.size(); g++)
    {
      assert(out.omega.size() == g - 1);

      const U3xU4::irrep& A =
          (g == 1) ? static_cast<const U3xU4::irrep&>(out.gamma[0])
                   : static_cast<const U3xU4::irrep&>(out.omega.back());

      const U3xU4::irrep& B = out.gamma[g];
      bool B_occupied = !out.gamma[g].vacuum();

      const U3xU4::OmegaElement* poe = nullptr;
      if (A_occupied && B_occupied)
      {
        assert(om < in.omega.size());
        poe = in.omega.data() + om++;
      }

      out.omega.push_back(couple(A, B, A_occupied, B_occupied, poe));
      A_occupied = A_occupied || B_occupied;
    }

    // every stored omega element is used exactly once:
    assert(om == in.omega.size());
  }

} // namespace U3xU4
