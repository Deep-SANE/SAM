#pragma once

// Diagnostic: time/count the multishell getStrengths hot loop -- splits the
// per-term cost into the me-phase (getME antisymmetrized sum) vs the
// multiplicity-accumulation phase, and counts getME calls. Uncomment, rebuild,
// run, then call U3xU4::report_getStrengths_timing() after the expand loop.
// (Only the scalar getStrengths is instrumented -- enough for potentials.)
// #define TIME_GETSTRENGTHS

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include <HOutilities.h>
#include <RME.h>
#include <U3xU4GammaOmega.h>
#include <U3xU4irrep.h>
#include <U3xU4ManyNucleonBasis.h>
#include <U3xU4SingleShellTensors.h>
#include <U3xU4SingleShellTensorsRME_Database.h>
#include <U3xU4SingleShellTensorsDecomposition_Database.h>

#include <Int.h>

namespace U3xU4
{
  // Print (and reset) the getStrengths timing/counters gathered under
  // TIME_GETSTRENGTHS. A no-op when the flag is off.
  void report_getStrengths_timing();

  /* Class for holding one-body multi-shell tensors
              (n13 n23 n33) (n14 n24 n34 n44)
      [Ta x Tb]
              kappa 2L 2S 2T 2MT 2J 2MJ
    where Ta and Tb can be either ad or at in such a way that
    the first tensor is always in a lower or equal shell.
    The reduction (n14 n24 n34 n44)->(S,T) is always multiplicity free.
  */
  class OneBodyMultiShellTensor
  {
  private:
    U3xU4::irrep a_, // first tensor
                 b_, // second tensor
                 t_; // coupled tensor

    uint8_t kappamax_;
    HO::qn_t LL_, SS_, TT_, MMT_, JJ_, MMJ_;

    // Store coefficients in the expansion of one-body JT-coupled operator.
    // The size of this array is equal to kappamax.
    std::vector<double> coeffs_;

  public:
    // Constructor
    OneBodyMultiShellTensor(
      const U3xU4::irrep& a, const U3xU4::irrep& b, const U3xU4::irrep& t, 
      utils::UInt8 kappamax, utils::Int8 LL, utils::Int8 SS, 
      utils::Int8 TT, utils::Int8 MMT, utils::Int8 JJ,
      utils::Int8 MMJ, const std::vector<double>& coeffs)
        : a_(a),
          b_(b),
          t_(t),
          kappamax_(kappamax),
          LL_(LL),
          SS_(SS),
          TT_(TT),
          MMT_(MMT),
          JJ_(JJ),
          MMJ_(MMJ),
          coeffs_(coeffs)
    { }

    // Getters
    const auto& a() const { return a_; }
    const auto& b() const { return b_; }
    const auto& t() const { return t_; }
    const auto& getLastIrrep() const { return t_; }
    int kappamax() const { return static_cast<int>(kappamax_); }
    int LL() const { return static_cast<int>(LL_); }
    int SS() const { return static_cast<int>(SS_); }
    int TT() const { return static_cast<int>(TT_); }
    int MMT() const { return static_cast<int>(MMT_); }
    int JJ() const { return static_cast<int>(JJ_); }
    int MMJ() const { return static_cast<int>(MMJ_); }
    const auto& coeffs() const { return coeffs_; }

    // Get specific coefficient
    double coeff(int k) const { return coeffs_[k]; }

    // Print
    friend std::ostream& operator<<(std::ostream& s,
                                    const OneBodyMultiShellTensor& x);

    // binary writing and reading
    void writeBinary(std::ostream& s) const;
    void readBinary(std::istream& s);
  };
  using OneBodyMultiShellTensors = std::vector<OneBodyMultiShellTensor>;

  /* Class for holding two-body multi-shell tensors
         rho(n13 n23 n33) eta(n14 n24 n34 n44)
        T
         kappa 2L zeta 2S 2T 2MT 2J 2MJ
    where T is a coupled tensor of single-shell tensors that are coupled
    in an increasing order of shell numbers.
    E.g. 1: no tensor in the same shell
            [[[T1 x T2] x T3] x T4]
    E.g. 2: two tensors T2 and T3 in the same shell
            [[T1 x [T2 x T3]] x T4]
    E.g. 3: three tensors T2, T3, T4 in the same shell
            [T1 x [[T2 x T3] x T4]]
    E.g. 4: four tensors in the same shell
            [[T1 x T2] x [T3 x T4]]
    Tensors of the same shell are always next to each other such that
    ad's are always on the left of at's.

    Note on the multiplicities:
    1. Couling with either ad or at is always free of multiplicities.
    2. Case 1: There is only one single-shell tensor of form [[ad x ad] x [at x at]],
               there is a multiplicity (rho,eta) for the final coupling. There is no
               intershell coupling irrep.
    3. For all other cases, single-shell tensors are free of multiplicity because
       none of them can reach two ad's and two at's.
    4. Case 2: two single-shell tensors (free of multiplicity), there is only one 
               intershell coupling, which may have multiplicity.
    5. Case 3: three single-shell tensors, there are three cases:
               1 tensor x 1 tensor x 2 tensors => multiplicity for the last intershell
                                                  coupling
               1 tensor x 2 tensors x 1 tensor => free of multiplicity
               2 tensors x 1 tensor x 1 tensor => free of multiplicity
    6. Case 4: four single-shell tensors, there is only one case:
               1 tensor x 1 tensor x 1 tensor x 1 tensor => free of multiplicity
  */
  class TwoBodyMultiShellTensor
  {
  private:
    const HO::Table_nljmjmt& labels_;

    // List of single-shell tensors, each corresponds to Gamma in the document.
    U3xU4::SingleShellTensors Gammas_;

    // The coupled irreps, each corresponds to Omega in the document.
    // This list has one less element than the single_shell_tensors list.
    U3xU4::irreps Omegas_;

    // The last element of coupled_irreps will dictate the following:
    uint8_t rhomax_, etamax_,  kappamax_, zetamax_; 
    HO::qn_t LL_, SS_, TT_, MMT_, JJ_, MMJ_;

    /* Store coefficients in the expansion of two-body JT-coupled operator.
       The size of this array is equal to rhomax * etamax * kappamax * zetamax.
       To access the elements:
       for (int r = 0; r < rhomax; r++)
         for (int e = 0; e < etamax; e++)
           for (int k = 0; k < kappa; k++)
             for (int z = 0; z < zeta; z++)
               index = ((r * etamax + e) * kappamax + k) * zetamax + z;
    */
    std::vector<double> coeffs_;

  public:
    // Constructor
    TwoBodyMultiShellTensor(const HO::Table_nljmjmt& labels)
        : labels_(labels), rhomax_(0), etamax_(0), kappamax_(0), 
          LL_(0), zetamax_(0), SS_(0), TT_(0), MMT_(0), JJ_(0), MMJ_(0)
    {}
    TwoBodyMultiShellTensor(
      const U3xU4::SingleShellTensors& Gammas, const U3xU4::irreps& Omegas, 
      utils::UInt8 rhomax, utils::UInt8 etamax,
      utils::UInt8 kappamax, utils::Int8 LL, 
      utils::UInt8 zetamax, utils::Int8 SS, utils::Int8 TT, 
      utils::Int8 MMT, utils::Int8 JJ, utils::Int8 MMJ, 
      const std::vector<double>& coeffs, const HO::Table_nljmjmt& labels)
        : Gammas_(Gammas),
          Omegas_(Omegas),
          rhomax_(rhomax),
          etamax_(etamax),
          kappamax_(kappamax),
          LL_(LL),
          zetamax_(zetamax),
          SS_(SS),
          TT_(TT),
          MMT_(MMT),
          JJ_(JJ),
          MMJ_(MMJ),
          coeffs_(coeffs),
          labels_(labels)
    {
      assert(Gammas_.size() > 0 && Gammas_.size() == Omegas_.size() + 1);
    }

    // Getters
    const auto& Gammas() const { return Gammas_; }
    const auto& Omegas() const { return Omegas_; }
    const U3xU4::irrep& getLastIrrep() const 
    { 
      if (Omegas_.empty())
        return Gammas_.back().u3u4();
      else
        return Omegas_.back();
    }
    int rhomax() const { return static_cast<int>(rhomax_); }
    int etamax() const { return static_cast<int>(etamax_); }
    int kappamax() const { return static_cast<int>(kappamax_); }
    int zetamax() const { return static_cast<int>(zetamax_); }
    int LL() const { return static_cast<int>(LL_); }
    int SS() const { return static_cast<int>(SS_); }
    int TT() const { return static_cast<int>(TT_); }
    int MMT() const { return static_cast<int>(MMT_); }
    int JJ() const { return static_cast<int>(JJ_); }
    int MMJ() const { return static_cast<int>(MMJ_); }
    const auto& coeffs() const { return coeffs_; }

    // Setter
    void setCoeffs(const std::vector<double>& coeffs)
    {
      coeffs_ = coeffs;
    }
    void setCoeffs(std::vector<double>&& coeffs)
    {
      coeffs_ = std::move(coeffs);
    }

    // Get specific coefficient
    double coeff(int r, int e, int k, int z)
    {
      return coeffs_[((r * etamax() + e) * kappamax() + k) * zetamax() + z];
    }

    // Print
    friend std::ostream& operator<<(std::ostream& s,
                                    const TwoBodyMultiShellTensor& x);

    // Write to binary file
    void writeBinary(std::ostream& s) const;

    // Read from binary file
    void readBinary(std::istream& s);

    // Expand into uncoupled products of creation operators (ad)
    // and annihilation operators (a)
    // coeffs have rhomax x etamax x kappamax x zetamax columns, index of each
    // column is
    // ((rho * etamax + eta) * kappamax + kappa) * zetamax + zeta
    Expansion expand(SSTDecomp_phys_db& db) const;
  };
  using TwoBodyMultiShellTensors = std::vector<TwoBodyMultiShellTensor>;

  // Non-owning 16-byte view into a flat double strength pool.
  // Supports both value-style (data/size/empty/begin/end/[]) and pointer-style
  // (-> / * / bool) access so callers written for std::vector<double> or
  // std::shared_ptr<std::vector<double>> both work with zero overhead.
  class StrengthSlice
  {
    const double* ptr_ = nullptr;
    size_t len_ = 0;

  public:
    constexpr StrengthSlice() noexcept = default;
    constexpr StrengthSlice(const double* ptr, size_t len) noexcept
        : ptr_(ptr), len_(len)
    { }

    const double* data() const noexcept { return ptr_; }
    size_t size() const noexcept { return len_; }
    bool empty() const noexcept { return len_ == 0; }
    const double* begin() const noexcept { return ptr_; }
    const double* end() const noexcept { return ptr_ + len_; }
    const double& operator[](size_t i) const noexcept { return ptr_[i]; }

    operator std::span<const double>() const noexcept { return {ptr_, len_}; }

    const StrengthSlice* operator->() const noexcept { return this; }
    const StrengthSlice& operator*() const noexcept { return *this; }
    explicit operator bool() const noexcept { return ptr_ != nullptr; }

    bool operator==(const StrengthSlice& o) const noexcept
    {
      return len_ == o.len_ &&
             (len_ == 0 || std::equal(ptr_, ptr_ + len_, o.ptr_));
    }
  };
  static_assert(sizeof(StrengthSlice) == 16);

  // Small-buffer-optimized container for OmegaElement chains (32 B total).
  // Stores up to 3 OmegaElements inline (0 heap allocations for all 1-body and
  // 2-body multi-shell tensors, which have at most 4 active shells -> 3 Omegas),
  // spilling to a heap array only when size() > 3.
  class SmallOmegas
  {
    static constexpr size_t kInlineCap = 3;
    static constexpr uint8_t kHeapTag = 0xFF;

    static_assert(std::is_trivially_copyable_v<U3xU4::OmegaElement>);
    static_assert(std::is_trivially_destructible_v<U3xU4::OmegaElement>);
    static_assert(alignof(U3xU4::OmegaElement) <= 8);
    static_assert(sizeof(U3xU4::OmegaElement) * kInlineCap <= 31);

    struct HeapRep
    {
      U3xU4::OmegaElement* ptr;
      uint32_t sz;
      uint32_t cap;
    };
    static_assert(sizeof(HeapRep) <= 31);

    alignas(8) unsigned char storage_[31];
    uint8_t tag_ = 0; // 0..3 = inline count, kHeapTag = heap allocation

    bool is_heap() const noexcept { return tag_ == kHeapTag; }

    HeapRep load_heap() const noexcept
    {
      HeapRep hr;
      std::memcpy(&hr, storage_, sizeof(HeapRep));
      return hr;
    }

    void store_heap(HeapRep hr) noexcept
    {
      std::memcpy(storage_, &hr, sizeof(HeapRep));
      tag_ = kHeapTag;
    }

    void init_inline_storage() noexcept
    {
      ::new (static_cast<void*>(storage_)) U3xU4::OmegaElement[kInlineCap];
    }

    U3xU4::OmegaElement* inline_ptr() noexcept
    {
      return std::launder(reinterpret_cast<U3xU4::OmegaElement*>(storage_));
    }

    const U3xU4::OmegaElement* inline_ptr() const noexcept
    {
      return std::launder(
          reinterpret_cast<const U3xU4::OmegaElement*>(storage_));
    }

    void assign_from(const U3xU4::OmegaElement* src, size_t n)
    {
      if (n <= kInlineCap)
      {
        if (is_heap())
        {
          delete[] load_heap().ptr;
          init_inline_storage();
        }
        if (n > 0) std::copy_n(src, n, inline_ptr());
        tag_ = static_cast<uint8_t>(n);
      }
      else
      {
        if (is_heap())
        {
          HeapRep hr = load_heap();
          if (hr.cap < n)
          {
            delete[] hr.ptr;
            hr.ptr = new U3xU4::OmegaElement[n];
            hr.cap = static_cast<uint32_t>(n);
          }
          std::copy_n(src, n, hr.ptr);
          hr.sz = static_cast<uint32_t>(n);
          store_heap(hr);
        }
        else
        {
          auto* p = new U3xU4::OmegaElement[n];
          std::copy_n(src, n, p);
          store_heap({p, static_cast<uint32_t>(n), static_cast<uint32_t>(n)});
        }
      }
    }

  public:
    using value_type = U3xU4::OmegaElement;

    SmallOmegas() noexcept : tag_(0) { init_inline_storage(); }

    SmallOmegas(const U3xU4::OmegaElements& src) : tag_(0)
    {
      init_inline_storage();
      assign_from(src.data(), src.size());
    }

    SmallOmegas(std::span<const U3xU4::OmegaElement> src) : tag_(0)
    {
      init_inline_storage();
      assign_from(src.data(), src.size());
    }

    SmallOmegas(const SmallOmegas& o) : tag_(0)
    {
      init_inline_storage();
      assign_from(o.data(), o.size());
    }

    SmallOmegas(SmallOmegas&& o) noexcept : tag_(0)
    {
      if (o.is_heap())
      {
        store_heap(o.load_heap());
        o.init_inline_storage();
        o.tag_ = 0;
      }
      else
      {
        init_inline_storage();
        if (o.tag_ > 0) std::copy_n(o.inline_ptr(), o.tag_, inline_ptr());
        tag_ = o.tag_;
        o.tag_ = 0;
      }
    }

    SmallOmegas& operator=(const SmallOmegas& o)
    {
      if (this != &o) assign_from(o.data(), o.size());
      return *this;
    }

    SmallOmegas& operator=(SmallOmegas&& o) noexcept
    {
      if (this == &o) return *this;
      if (is_heap()) delete[] load_heap().ptr;
      if (o.is_heap())
      {
        store_heap(o.load_heap());
        o.init_inline_storage();
        o.tag_ = 0;
      }
      else
      {
        init_inline_storage();
        if (o.tag_ > 0) std::copy_n(o.inline_ptr(), o.tag_, inline_ptr());
        tag_ = o.tag_;
        o.tag_ = 0;
      }
      return *this;
    }

    ~SmallOmegas() noexcept
    {
      if (is_heap()) delete[] load_heap().ptr;
    }

    size_t size() const noexcept
    {
      return is_heap() ? static_cast<size_t>(load_heap().sz)
                       : static_cast<size_t>(tag_);
    }
    bool empty() const noexcept { return size() == 0; }

    U3xU4::OmegaElement* data() noexcept
    {
      return is_heap() ? load_heap().ptr : inline_ptr();
    }
    const U3xU4::OmegaElement* data() const noexcept
    {
      return is_heap() ? load_heap().ptr : inline_ptr();
    }

    U3xU4::OmegaElement* begin() noexcept { return data(); }
    U3xU4::OmegaElement* end() noexcept { return data() + size(); }
    const U3xU4::OmegaElement* begin() const noexcept { return data(); }
    const U3xU4::OmegaElement* end() const noexcept { return data() + size(); }

    U3xU4::OmegaElement& operator[](size_t i) noexcept { return data()[i]; }
    const U3xU4::OmegaElement& operator[](size_t i) const noexcept
    {
      return data()[i];
    }

    U3xU4::OmegaElement& front() noexcept { return data()[0]; }
    const U3xU4::OmegaElement& front() const noexcept { return data()[0]; }
    U3xU4::OmegaElement& back() noexcept { return data()[size() - 1]; }
    const U3xU4::OmegaElement& back() const noexcept
    {
      return data()[size() - 1];
    }

    operator std::span<const U3xU4::OmegaElement>() const noexcept
    {
      return {data(), size()};
    }

    void clear() noexcept
    {
      if (is_heap())
      {
        delete[] load_heap().ptr;
        init_inline_storage();
      }
      tag_ = 0;
    }

    void resize(size_t n)
    {
      const size_t cur = size();
      if (n <= kInlineCap)
      {
        if (!is_heap())
        {
          for (size_t i = cur; i < n; ++i)
            inline_ptr()[i] = U3xU4::OmegaElement{};
          tag_ = static_cast<uint8_t>(n);
        }
        else
        {
          HeapRep hr = load_heap();
          U3xU4::OmegaElement tmp[kInlineCap];
          const size_t keep = std::min(cur, n);
          if (keep > 0) std::copy_n(hr.ptr, keep, tmp);
          delete[] hr.ptr;
          init_inline_storage();
          if (keep > 0) std::copy_n(tmp, keep, inline_ptr());
          tag_ = static_cast<uint8_t>(n);
        }
      }
      else
      {
        if (is_heap())
        {
          HeapRep hr = load_heap();
          if (n > hr.cap)
          {
            auto* p = new U3xU4::OmegaElement[n];
            if (cur > 0) std::copy_n(hr.ptr, cur, p);
            delete[] hr.ptr;
            hr.ptr = p;
            hr.cap = static_cast<uint32_t>(n);
          }
          else
          {
            for (size_t i = cur; i < n; ++i) hr.ptr[i] = U3xU4::OmegaElement{};
          }
          hr.sz = static_cast<uint32_t>(n);
          store_heap(hr);
        }
        else
        {
          auto* p = new U3xU4::OmegaElement[n];
          if (cur > 0) std::copy_n(inline_ptr(), cur, p);
          store_heap({p, static_cast<uint32_t>(n), static_cast<uint32_t>(n)});
        }
      }
    }

    bool operator==(const SmallOmegas& o) const noexcept
    {
      return size() == o.size() && std::equal(begin(), end(), o.begin());
    }
    bool operator==(const U3xU4::OmegaElements& o) const noexcept
    {
      return size() == o.size() && std::equal(begin(), end(), o.begin());
    }
  };
  static_assert(sizeof(SmallOmegas) == 32);

  /* Class for holding a general U3xU4 multi-shell tensor.
     It has an array of single-shell tensors U3xU4::SingleShellTensor
     and an array of OmegaElement's (coupled irreps with their multiplicities).
     No tensor components are specified. This class primarily serves
     to compute multi-shell RMEs.
  */
  class MultiShellTensor_ShareGammas_phys;

  class MultiShellTensor
  {
    friend class MultiShellTensor_ShareGammas_phys;

  private:
    U3xU4::SingleShellTensors Gammas_;

    SmallOmegas Omegas_;

  public:
    // Constructor
    MultiShellTensor() = default;
    MultiShellTensor(const U3xU4::SingleShellTensors& Gammas,
                     const U3xU4::OmegaElements& Omegas)
        : Gammas_(Gammas), Omegas_(Omegas)
    {
      assert(Gammas.size() == Omegas.size() + 1);
    }
    template <typename T>
      requires std::same_as<std::remove_cvref_t<T>, SmallOmegas>
    MultiShellTensor(const U3xU4::SingleShellTensors& Gammas, T&& Omegas)
        : Gammas_(Gammas), Omegas_(std::forward<T>(Omegas))
    {
      assert(Gammas.size() == Omegas_.size() + 1);
    }

    // Getters
    const auto& Gammas() const { return Gammas_; }
    const auto& Omegas() const { return Omegas_; }
    const U3xU4::irrep& getLastIrrep() const
    {
      if (Omegas_.empty())
        return Gammas_.back().u3u4();
      else
        return Omegas_.back();
    }

    // Get change of oscillator quanta
    int shift_quanta() const
    {
      int res = 0;
      for (const auto& G : Gammas_) res += G.shift_quanta();
      return res;
    }

    // Sign of the first nonzero shell occupancy change (num_ads - num_ats)
    // scanning Gammas_ in increasing shell order (+1, -1, or 0 if every shell
    // has net change 0). Because ManyNucleonBasis orders distributions within
    // each Nhw subspace lexicographically by occupancy vector (std::set), a
    // shift_quanta() == 0 tensor connects bra_dist_id > ket_dist_id iff this
    // sign is +1, bra_dist_id < ket_dist_id iff -1, and bra_dist_id ==
    // ket_dist_id iff 0.
    int shift_dist_dir() const
    {
      for (const auto& G : Gammas_)
      {
        const int d = G.num_ads() - G.num_ats();
        if (d != 0) return (d > 0) ? 1 : -1;
      }
      return 0;
    }

    // True iff this tensor can only connect bra_dist_id < ket_dist_id in
    // ManyNucleonBasis (either lowering Nhw, or conserving Nhw while lowering
    // the shell-occupancy distribution lexicographically). Such tensors never
    // contribute to the lower triangle (bra_id >= ket_id) of a symmetric
    // matrix.
    bool is_upper_triangle_only() const
    {
      const int sq = shift_quanta();
      return sq < 0 || (sq == 0 && shift_dist_dir() < 0);
    }

    // comparison:
    bool operator==(const MultiShellTensor&) const = default;

    // Print
    friend std::ostream& operator<<(std::ostream& s,
                                    const MultiShellTensor& x);

    // Write to binary file
    void writeBinary(std::ostream& s) const;

    // Read from binary file
    void readBinary(std::istream& s);

    // This method assumes that everything is already unified, i.e., bra and ket
    // irreps are unified, and identities have been filled in already.
    bool RME_exist(const ManyNucleonBasis::Irrep& bra,
                   const ManyNucleonBasis::Irrep& ket) const;

    sam::RME RME(const ManyNucleonBasis::Irrep& bra,
                 const ManyNucleonBasis::Irrep& ket) const;

    sam::RME RME(const ManyNucleonBasis::Irrep& bra,
                 const ManyNucleonBasis::Irrep& ket,
                 const U3xU4::Table_gelfand& labels) const;
  };
  using MultiShellTensors = std::vector<MultiShellTensor>;

  // A function to couple single-shell tensors into multi-shell tensors
  using CouplingPath = 
    std::pair<U3xU4::SingleShellTensors, // list of selected single-shell tensors
              U3xU4::OmegaElements>;     // list of all coupled (irrep,rhomax,etamax)

  void GenerateMultiShellTensors(
      const std::vector<U3xU4::SingleShellTensors>&
                                        Tadat_lists,// list of lists of Tadat
      size_t depth,                                 // recursion depth
      U3xU4::SingleShellTensors Tadat_choices,      // current choices
      U3xU4::irreps coupled_irreps,                 // current coupled irreps
      std::vector<int> rhomax_list,                 // rhomax values
      std::vector<int> etamax_list,                 // etamax values
      std::vector<CouplingPath>& all_results);      // final results

  /**
   * Unification of a multi-shell tensor with a basis irrep.
   *
   * @param T Multi-shell tensor to be unified.
   * @param irrep Basis irrep.
   *
   * @return Unified multi-shell tensor, or, an empty optional if unification
   * is not possible.
   */
  std::optional<MultiShellTensor>
  unify_tensor(const MultiShellTensor& T, const ManyNucleonBasis::Irrep& irrep);

  /* Class for holding a general U3xU4 multi-shell tensor with physical labels.
     It has total spin (JJ,MMJ) and isospin (TT,MMT) quantum numbers, 
     a MultiShellTensor object and an array of subgroup labels, namely 
     (kappamax,LL,zetamax,SS). In addition, it also stores an array of tensor 
     strengths, which are coefficients in the expansion from JT-coupled operator. 
     The strengths are stored in a 2D array: 
     - The 1st dimension has the same size with the array of subgroup labels
     - The 2nd dimension has varying size, depending on the multiplicities of
       the tensor, including all multiplicities of SingleShellTensors, 
       intershell couplings, kappamax and zetamax. All of these can be extracted
       easily using utils::NDIndex object. 
  */
  class MultiShellTensor_phys : public U3xU4::MultiShellTensor
  {
    friend class MultiShellTensor_ShareGammas_phys;

  public:
    using labels_type = std::tuple<uint8_t,              // kappamax
                                   HO::qn_t,             // LL
                                   uint8_t,              // zetamax
                                   HO::qn_t,             // SS
                                   HO::qn_t,             // TT
                                   std::vector<double>>; // strengths

  private:
    const HO::Table_nljmjmt& labels_;

    HO::qn_t MMT_, JJ_, MMJ_;

    std::vector<labels_type> LLSSTTstrengths_;

  public:
    // Constructor
    MultiShellTensor_phys(const HO::Table_nljmjmt& labels)
      : labels_(labels), MMT_(0), JJ_(0), MMJ_(0)
    {}
    MultiShellTensor_phys(
      const U3xU4::SingleShellTensors& Gammas,
      const U3xU4::OmegaElements& Omegas,
      utils::Int8 MMT, utils::Int8 JJ, utils::Int8 MMJ,
      const HO::Table_nljmjmt& labels)
        : U3xU4::MultiShellTensor(Gammas, Omegas),
          labels_(labels), MMT_(MMT), JJ_(JJ), MMJ_(MMJ)
    { }

    MultiShellTensor_phys(const MultiShellTensor_phys&) = default;
    MultiShellTensor_phys(MultiShellTensor_phys&&) noexcept = default;

    // Getters
    const U3xU4::MultiShellTensor& T() const { return *this; }
    int MMT() const { return static_cast<int>(MMT_); }
    int JJ() const { return static_cast<int>(JJ_); }
    int MMJ() const { return static_cast<int>(MMJ_); }
    const HO::Table_nljmjmt& labels() const { return labels_; }
    const auto& LLSSTTstrengths() const { return LLSSTTstrengths_; }

    // comparison:
    bool operator==(const MultiShellTensor_phys& x) const
    {
      return T() == x.T() && MMT_ == x.MMT_ && JJ_ == x.JJ_ && MMJ_ == x.MMJ_;
    }

    // Calculate multiplicities
    size_t alphamax() const
    {
      size_t res = 1;
      for (const auto& G : Gammas()) res *= G.rho0max() * G.eta0max();
      for (const auto& O : Omegas()) res *= O.rhomax() * O.etamax();
      return res;
    }

    // Print
    friend std::ostream& operator<<(std::ostream& s,
                                    const MultiShellTensor_phys& x);

    // Write to binary file
    void writeBinary(std::ostream& s) const;

    // Read from binary file
    void readBinary(std::istream& s);

    // Expand into uncoupled products of creation operators (ad)
    // and annihilation operators (a)
    Expansion expand(int LL, int SS, int TT, SSTDecomp_phys_db& db) const;

    // Get two-body strength directly during expand()
    std::vector<double> getStrengths(int LL, int SS, int TT,
                    const HO::TwBME_scalar& TBME,
                    const std::vector<std::vector<int>>& inverse,
                    const std::vector<int>& phase,
                    SSTDecomp_phys_db& db) const;
    std::vector<double> getStrengths(int LL, int SS, int TT,
                    const HO::TwBME_general& TBME,
                    const std::vector<std::vector<int>>& inverse,
                    const std::vector<int>& phase,
                    SSTDecomp_phys_db& db) const;

    // Setter: done after expanding and computing strengths
    void setLLSSTTstrengths(const std::vector<labels_type>& LLSSTTstrengths)
    {
      LLSSTTstrengths_ = LLSSTTstrengths;
    }
    void setLLSSTTstrengths(std::vector<labels_type>&& LLSSTTstrengths)
    {
      LLSSTTstrengths_ = std::move(LLSSTTstrengths);
    }

    // Add to existing strengths
    void addLLSSTTstrengths(const std::vector<labels_type>& LLSSTTstrengths)
    {
      for (const auto& [k, LL, z, SS, TT, strengths] : LLSSTTstrengths)
      {
        bool found = false;
        for (auto& [k_, LL_, z_, SS_, TT_, strengths_] : LLSSTTstrengths_)
        {
          if (k == k_ && LL == LL_ && z == z_ && SS == SS_ && TT == TT_)
          {
            assert(strengths.size() == strengths_.size());
            for (size_t i = 0; i < strengths.size(); i++)
              strengths_[i] += strengths[i];

            found = true;
            break;
          }
        }
        if (!found)
          LLSSTTstrengths_.push_back({k, LL, z, SS, TT, strengths});
      }
    }

    void addLLSSTTstrengths(std::vector<labels_type>&& LLSSTTstrengths)
    {
      for (auto& [k, LL, z, SS, TT, strengths] : LLSSTTstrengths)
      {
        bool found = false;
        for (auto& [k_, LL_, z_, SS_, TT_, strengths_] : LLSSTTstrengths_)
        {
          if (k == k_ && LL == LL_ && z == z_ && SS == SS_ && TT == TT_)
          {
            assert(strengths.size() == strengths_.size());
            for (size_t i = 0; i < strengths.size(); i++)
              strengths_[i] += strengths[i];

            found = true;
            break;
          }
        }
        if (!found)
          LLSSTTstrengths_.push_back({k, LL, z, SS, TT, std::move(strengths)});
      }
    }

    // Multiply the strengths with a number
    void enhanceStrengths(double x)
    {
      for (auto& [k, LL, z, SS, TT, strengths] : LLSSTTstrengths_)
        for (auto& s : strengths) s *= x;
    }

    void shrink_to_fit()
    {
      for (auto& entry : LLSSTTstrengths_) std::get<5>(entry).shrink_to_fit();
      LLSSTTstrengths_.shrink_to_fit();
    }
  };
  using MultiShellTensors_phys = std::vector<MultiShellTensor_phys>;
  
  /* Class for holding multiple general U3xU4 multi-shell tensors,
     which share the same U3xU4::SingleShellTensors
  */
  class MultiShellTensor_ShareGammas_phys
  {
  public:
    using labels_type = std::tuple<uint8_t,        // kappamax
                                   HO::qn_t,       // LL
                                   uint8_t,        // zetamax
                                   HO::qn_t,       // SS
                                   HO::qn_t,       // TT
                                   StrengthSlice>; // view into strength_pool_
    static_assert(sizeof(labels_type) <= 24);

    using legacy_labels_type =
        std::tuple<uint8_t, HO::qn_t, uint8_t, HO::qn_t, HO::qn_t,
                   std::shared_ptr<std::vector<double>>>;

    using branch_type = std::pair<std::span<const U3xU4::OmegaElement>,
                                  std::span<const labels_type>>;
    static_assert(sizeof(branch_type) == 32);

  private:
    U3xU4::SingleShellTensors Gammas_;

    HO::qn_t MMT_ = 0, JJ_ = 0, MMJ_ = 0;

    std::vector<U3xU4::OmegaElement> omega_pool_;
    std::vector<labels_type> label_pool_;
    std::vector<double> strength_pool_;
    std::vector<branch_type> Omegas_LLSSTTstrengths_;

    void rebind_from(const U3xU4::OmegaElement* src_om,
                     const labels_type* src_lbl,
                     const double* src_str) noexcept
    {
      const double* dst_str = strength_pool_.data();
      for (auto& l : label_pool_)
      {
        auto& sl = std::get<5>(l);
        if (!sl.empty())
        {
          const ptrdiff_t off = sl.data() - src_str;
          sl = StrengthSlice(dst_str + off, sl.size());
        }
        else
        {
          sl = StrengthSlice(nullptr, 0);
        }
      }

      const U3xU4::OmegaElement* dst_om = omega_pool_.data();
      const labels_type* dst_lbl = label_pool_.data();
      for (auto& [om_sp, lbl_sp] : Omegas_LLSSTTstrengths_)
      {
        if (!om_sp.empty())
        {
          const ptrdiff_t off = om_sp.data() - src_om;
          om_sp = std::span<const U3xU4::OmegaElement>(dst_om + off,
                                                       om_sp.size());
        }
        else
        {
          om_sp = {};
        }
        if (!lbl_sp.empty())
        {
          const ptrdiff_t off = lbl_sp.data() - src_lbl;
          lbl_sp = std::span<const labels_type>(dst_lbl + off, lbl_sp.size());
        }
        else
        {
          lbl_sp = {};
        }
      }
    }

    void init_single_branch(const U3xU4::MultiShellTensor_phys& t)
    {
      omega_pool_.assign(t.Omegas_.begin(), t.Omegas_.end());
      size_t tot_str = 0;
      for (const auto& entry : t.LLSSTTstrengths_)
        tot_str += std::get<5>(entry).size();
      strength_pool_.reserve(tot_str);
      label_pool_.reserve(t.LLSSTTstrengths_.size());
      for (const auto& [k, LL, z, SS, TT, strengths] : t.LLSSTTstrengths_)
      {
        const size_t s_off = strength_pool_.size();
        if (!strengths.empty())
          strength_pool_.insert(strength_pool_.end(),
                                strengths.begin(), strengths.end());
        label_pool_.emplace_back(
            k, LL, z, SS, TT,
            StrengthSlice(strengths.empty() ? nullptr
                                            : strength_pool_.data() + s_off,
                          strengths.size()));
      }
      Omegas_LLSSTTstrengths_.reserve(1);
      Omegas_LLSSTTstrengths_.emplace_back(
          std::span<const U3xU4::OmegaElement>(
              omega_pool_.empty() ? nullptr : omega_pool_.data(),
              omega_pool_.size()),
          std::span<const labels_type>(
              label_pool_.empty() ? nullptr : label_pool_.data(),
              label_pool_.size()));
    }

  public:
    // Constructors
    MultiShellTensor_ShareGammas_phys() = default;

    // Flat-pool constructor (used by unify_tensor for zero nested allocs).
    MultiShellTensor_ShareGammas_phys(
        U3xU4::SingleShellTensors Gammas,
        std::vector<U3xU4::OmegaElement> omega_pool,
        std::vector<labels_type> label_pool,
        std::vector<double> strength_pool,
        std::vector<branch_type> branches,
        utils::Int8 MMT, utils::Int8 JJ, utils::Int8 MMJ)
        : Gammas_(std::move(Gammas)),
          MMT_(MMT),
          JJ_(JJ),
          MMJ_(MMJ),
          omega_pool_(std::move(omega_pool)),
          label_pool_(std::move(label_pool)),
          strength_pool_(std::move(strength_pool)),
          Omegas_LLSSTTstrengths_(std::move(branches))
    { }

    // Legacy nested constructor (kept for tests/tutorials).
    MultiShellTensor_ShareGammas_phys(
        U3xU4::SingleShellTensors Gammas,
        const std::vector<std::pair<U3xU4::OmegaElements,
                                    std::vector<legacy_labels_type>>>&
            Omegas_LLSSTTstrengths,
        utils::Int8 MMT, utils::Int8 JJ, utils::Int8 MMJ)
        : Gammas_(std::move(Gammas)),
          MMT_(MMT),
          JJ_(JJ),
          MMJ_(MMJ)
    {
      size_t tot_om = 0, tot_lbl = 0, tot_str = 0;
      for (const auto& [oms, lbls] : Omegas_LLSSTTstrengths)
      {
        tot_om += oms.size();
        tot_lbl += lbls.size();
        for (const auto& l : lbls)
          if (const auto& sp = std::get<5>(l)) tot_str += sp->size();
      }
      omega_pool_.reserve(tot_om);
      label_pool_.reserve(tot_lbl);
      strength_pool_.reserve(tot_str);
      Omegas_LLSSTTstrengths_.reserve(Omegas_LLSSTTstrengths.size());

      for (const auto& [oms, lbls] : Omegas_LLSSTTstrengths)
      {
        const size_t om_off = omega_pool_.size();
        if (!oms.empty())
          omega_pool_.insert(omega_pool_.end(), oms.begin(), oms.end());

        const size_t lbl_off = label_pool_.size();
        for (const auto& [k, LL, z, SS, TT, sp] : lbls)
        {
          if (sp && !sp->empty())
          {
            const size_t s_off = strength_pool_.size();
            strength_pool_.insert(strength_pool_.end(),
                                  sp->begin(), sp->end());
            label_pool_.emplace_back(
                k, LL, z, SS, TT,
                StrengthSlice(strength_pool_.data() + s_off, sp->size()));
          }
          else
          {
            label_pool_.emplace_back(
                k, LL, z, SS, TT, StrengthSlice(nullptr, 0));
          }
        }

        Omegas_LLSSTTstrengths_.emplace_back(
            std::span<const U3xU4::OmegaElement>(
                oms.empty() ? nullptr : omega_pool_.data() + om_off,
                oms.size()),
            std::span<const labels_type>(
                lbls.empty() ? nullptr : label_pool_.data() + lbl_off,
                lbls.size()));
      }
    }

    MultiShellTensor_ShareGammas_phys(const U3xU4::MultiShellTensor_phys& t)
        : Gammas_(t.Gammas()),
          MMT_(t.MMT_),
          JJ_(t.JJ_),
          MMJ_(t.MMJ_)
    {
      init_single_branch(t);
    }

    MultiShellTensor_ShareGammas_phys(U3xU4::MultiShellTensor_phys&& t)
        : Gammas_(std::move(t.Gammas_)),
          MMT_(t.MMT_),
          JJ_(t.JJ_),
          MMJ_(t.MMJ_)
    {
      init_single_branch(t);
      decltype(t.LLSSTTstrengths_){}.swap(t.LLSSTTstrengths_);
    }

    MultiShellTensor_ShareGammas_phys(const MultiShellTensor_ShareGammas_phys& o)
        : Gammas_(o.Gammas_),
          MMT_(o.MMT_),
          JJ_(o.JJ_),
          MMJ_(o.MMJ_),
          omega_pool_(o.omega_pool_),
          label_pool_(o.label_pool_),
          strength_pool_(o.strength_pool_),
          Omegas_LLSSTTstrengths_(o.Omegas_LLSSTTstrengths_)
    {
      rebind_from(o.omega_pool_.data(), o.label_pool_.data(),
                  o.strength_pool_.data());
    }

    MultiShellTensor_ShareGammas_phys& operator=(
        const MultiShellTensor_ShareGammas_phys& o)
    {
      if (this != &o)
      {
        MultiShellTensor_ShareGammas_phys tmp(o);
        *this = std::move(tmp);
      }
      return *this;
    }

    // Moving the three pool vectors transfers their heap buffers without
    // relocating elements, so all spans and StrengthSlices remain valid.
    MultiShellTensor_ShareGammas_phys(
        MultiShellTensor_ShareGammas_phys&&) noexcept = default;
    MultiShellTensor_ShareGammas_phys& operator=(
        MultiShellTensor_ShareGammas_phys&&) noexcept = default;

    // Getters
    const auto& Gammas() const { return Gammas_; }
    const auto& Omegas_LLSSTTstrengths() const { return Omegas_LLSSTTstrengths_; }
    int MMT() const { return static_cast<int>(MMT_); }
    int JJ() const { return static_cast<int>(JJ_); }
    int MMJ() const { return static_cast<int>(MMJ_); }

    // Print
    friend std::ostream& operator<<(std::ostream& s,
                                    const MultiShellTensor_ShareGammas_phys& x);

    // comparison:
    bool shareGammas(const U3xU4::MultiShellTensor_phys& t) const
    {
      return Gammas_.size() == t.Gammas().size() &&
             std::equal(Gammas_.begin(), Gammas_.end(), t.Gammas().begin());
    }
    
    // add Omegas_LLSSTTstrengths_ from a new tensor only if they share Gammas
    void addOmegasLLSSTTstrengths(const U3xU4::MultiShellTensor_phys& t)
    {
      assert(MMT() == t.MMT() && JJ() == t.JJ() && MMJ() == t.MMJ());

      const auto& t_om = t.Omegas();
      const auto& t_lbls = t.LLSSTTstrengths();

      for (size_t bi = 0; bi < Omegas_LLSSTTstrengths_.size(); ++bi)
      {
        const auto& br_om = Omegas_LLSSTTstrengths_[bi].first;
        assert(br_om.size() == t_om.size()); // because of same Gammas

        if (!std::equal(br_om.begin(), br_om.end(), t_om.begin())) continue;

        // Matching Omega branch found: accumulate matching LST blocks in place
        // and collect any genuinely new LST blocks for this branch.
        const auto br_lbl = Omegas_LLSSTTstrengths_[bi].second;
        const size_t br_lbl_off = br_lbl.empty()
            ? label_pool_.size()
            : static_cast<size_t>(br_lbl.data() - label_pool_.data());
        const size_t br_lbl_len = br_lbl.size();

        std::array<uint8_t, 16> stack_is_new{};
        std::vector<uint8_t> heap_is_new;
        uint8_t* is_new = stack_is_new.data();
        if (t_lbls.size() > stack_is_new.size())
        {
          heap_is_new.assign(t_lbls.size(), 0);
          is_new = heap_is_new.data();
        }

        size_t new_blocks = 0;
        size_t new_doubles = 0;
        for (size_t si = 0; si < t_lbls.size(); ++si)
        {
          const auto& [k, LL, z, SS, TT, strengths] = t_lbls[si];
          bool found_LST = false;
          for (size_t li = 0; li < br_lbl_len; ++li)
          {
            const auto& [k_, LL_, z_, SS_, TT_, strengths_] =
                label_pool_[br_lbl_off + li];
            if (k == k_ && LL == LL_ && z == z_ && SS == SS_ && TT == TT_)
            {
              assert(strengths.size() == strengths_.size());
              if (!strengths.empty())
              {
                const size_t s_off = static_cast<size_t>(
                    strengths_.data() - strength_pool_.data());
                for (size_t i = 0; i < strengths.size(); ++i)
                  strength_pool_[s_off + i] += strengths[i];
              }
              found_LST = true;
              break;
            }
          }
          if (!found_LST)
          {
            is_new[si] = 1;
            ++new_blocks;
            new_doubles += strengths.size();
          }
        }

        if (new_blocks == 0) return;

        // Append new strength doubles (rebinding StrengthSlices if pool grows).
        if (strength_pool_.size() + new_doubles > strength_pool_.capacity())
        {
          std::vector<uint32_t> str_offs(label_pool_.size(), 0);
          const double* old_s = strength_pool_.data();
          for (size_t i = 0; i < label_pool_.size(); ++i)
          {
            const auto& sl = std::get<5>(label_pool_[i]);
            if (!sl.empty())
              str_offs[i] = static_cast<uint32_t>(sl.data() - old_s);
          }
          strength_pool_.reserve(
              std::max(strength_pool_.size() + new_doubles,
                       strength_pool_.capacity() * 2));
          const double* new_s = strength_pool_.data();
          for (size_t i = 0; i < label_pool_.size(); ++i)
          {
            auto& sl = std::get<5>(label_pool_[i]);
            if (!sl.empty()) sl = StrengthSlice(new_s + str_offs[i], sl.size());
          }
        }

        std::vector<labels_type> to_insert;
        to_insert.reserve(new_blocks);
        for (size_t si = 0; si < t_lbls.size(); ++si)
        {
          if (!is_new[si]) continue;
          const auto& [k, LL, z, SS, TT, strengths] = t_lbls[si];
          const size_t s_off = strength_pool_.size();
          if (!strengths.empty())
            strength_pool_.insert(strength_pool_.end(),
                                  strengths.begin(), strengths.end());
          to_insert.emplace_back(
              k, LL, z, SS, TT,
              StrengthSlice(strengths.empty() ? nullptr
                                              : strength_pool_.data() + s_off,
                            strengths.size()));
        }

        // Save branch label offsets before inserting into label_pool_.
        const size_t n_br = Omegas_LLSSTTstrengths_.size();
        std::vector<uint32_t> lbl_offs(n_br, 0);
        std::vector<uint32_t> lbl_lens(n_br, 0);
        const labels_type* old_l = label_pool_.data();
        for (size_t j = 0; j < n_br; ++j)
        {
          const auto sp = Omegas_LLSSTTstrengths_[j].second;
          lbl_lens[j] = static_cast<uint32_t>(sp.size());
          if (!sp.empty())
            lbl_offs[j] = static_cast<uint32_t>(sp.data() - old_l);
        }

        const size_t insert_pos =
            (br_lbl_len == 0) ? label_pool_.size() : (br_lbl_off + br_lbl_len);
        label_pool_.insert(
            label_pool_.begin() + static_cast<ptrdiff_t>(insert_pos),
            to_insert.begin(), to_insert.end());

        const labels_type* new_l = label_pool_.data();
        for (size_t j = 0; j < n_br; ++j)
        {
          if (j == bi)
          {
            const size_t start = (br_lbl_len == 0) ? insert_pos : br_lbl_off;
            Omegas_LLSSTTstrengths_[j].second = std::span<const labels_type>(
                new_l + start, br_lbl_len + new_blocks);
          }
          else if (lbl_lens[j] > 0)
          {
            size_t off = lbl_offs[j];
            if (off >= insert_pos) off += new_blocks;
            Omegas_LLSSTTstrengths_[j].second =
                std::span<const labels_type>(new_l + off, lbl_lens[j]);
          }
        }
        return;
      }

      // New Omega branch: append to the three flat pools, rebinding only pools
      // that reallocate.
      const size_t n_br = Omegas_LLSSTTstrengths_.size();
      size_t add_str = 0;
      for (const auto& l : t_lbls) add_str += std::get<5>(l).size();

      const bool realloc_om =
          (omega_pool_.size() + t_om.size() > omega_pool_.capacity());
      const bool realloc_lbl =
          (label_pool_.size() + t_lbls.size() > label_pool_.capacity());
      const bool realloc_str =
          (strength_pool_.size() + add_str > strength_pool_.capacity());

      if (realloc_om)
      {
        std::vector<uint32_t> om_offs(n_br, 0);
        const U3xU4::OmegaElement* old_o = omega_pool_.data();
        for (size_t j = 0; j < n_br; ++j)
        {
          const auto sp = Omegas_LLSSTTstrengths_[j].first;
          if (!sp.empty())
            om_offs[j] = static_cast<uint32_t>(sp.data() - old_o);
        }
        omega_pool_.reserve(std::max(omega_pool_.size() + t_om.size(),
                                     omega_pool_.capacity() * 2));
        const U3xU4::OmegaElement* new_o = omega_pool_.data();
        for (size_t j = 0; j < n_br; ++j)
        {
          auto& sp = Omegas_LLSSTTstrengths_[j].first;
          if (!sp.empty())
            sp = std::span<const U3xU4::OmegaElement>(new_o + om_offs[j],
                                                      sp.size());
        }
      }

      if (realloc_str)
      {
        std::vector<uint32_t> str_offs(label_pool_.size(), 0);
        const double* old_s = strength_pool_.data();
        for (size_t i = 0; i < label_pool_.size(); ++i)
        {
          const auto& sl = std::get<5>(label_pool_[i]);
          if (!sl.empty())
            str_offs[i] = static_cast<uint32_t>(sl.data() - old_s);
        }
        strength_pool_.reserve(std::max(strength_pool_.size() + add_str,
                                        strength_pool_.capacity() * 2));
        const double* new_s = strength_pool_.data();
        for (size_t i = 0; i < label_pool_.size(); ++i)
        {
          auto& sl = std::get<5>(label_pool_[i]);
          if (!sl.empty()) sl = StrengthSlice(new_s + str_offs[i], sl.size());
        }
      }

      if (realloc_lbl)
      {
        std::vector<uint32_t> lbl_offs(n_br, 0);
        const labels_type* old_l = label_pool_.data();
        for (size_t j = 0; j < n_br; ++j)
        {
          const auto sp = Omegas_LLSSTTstrengths_[j].second;
          if (!sp.empty())
            lbl_offs[j] = static_cast<uint32_t>(sp.data() - old_l);
        }
        label_pool_.reserve(std::max(label_pool_.size() + t_lbls.size(),
                                     label_pool_.capacity() * 2));
        const labels_type* new_l = label_pool_.data();
        for (size_t j = 0; j < n_br; ++j)
        {
          auto& sp = Omegas_LLSSTTstrengths_[j].second;
          if (!sp.empty())
            sp = std::span<const labels_type>(new_l + lbl_offs[j], sp.size());
        }
      }

      const size_t om_off = omega_pool_.size();
      if (!t_om.empty())
        omega_pool_.insert(omega_pool_.end(), t_om.begin(), t_om.end());

      const size_t lbl_off = label_pool_.size();
      for (const auto& [k, LL, z, SS, TT, strengths] : t_lbls)
      {
        const size_t s_off = strength_pool_.size();
        if (!strengths.empty())
          strength_pool_.insert(strength_pool_.end(),
                                strengths.begin(), strengths.end());
        label_pool_.emplace_back(
            k, LL, z, SS, TT,
            StrengthSlice(strengths.empty() ? nullptr
                                            : strength_pool_.data() + s_off,
                          strengths.size()));
      }

      Omegas_LLSSTTstrengths_.emplace_back(
          std::span<const U3xU4::OmegaElement>(
              t_om.empty() ? nullptr : omega_pool_.data() + om_off,
              t_om.size()),
          std::span<const labels_type>(
              t_lbls.empty() ? nullptr : label_pool_.data() + lbl_off,
              t_lbls.size()));
    }

    void addOmegasLLSSTTstrengths(U3xU4::MultiShellTensor_phys&& t)
    {
      addOmegasLLSSTTstrengths(
          static_cast<const U3xU4::MultiShellTensor_phys&>(t));
      decltype(t.LLSSTTstrengths_){}.swap(t.LLSSTTstrengths_);
    }

    void shrink_to_fit()
    {
      const size_t n_br = Omegas_LLSSTTstrengths_.size();
      std::vector<uint32_t> om_offs(n_br, 0), lbl_offs(n_br, 0);
      const U3xU4::OmegaElement* old_o = omega_pool_.data();
      const labels_type* old_l = label_pool_.data();
      for (size_t j = 0; j < n_br; ++j)
      {
        const auto& [om_sp, lbl_sp] = Omegas_LLSSTTstrengths_[j];
        if (!om_sp.empty())
          om_offs[j] = static_cast<uint32_t>(om_sp.data() - old_o);
        if (!lbl_sp.empty())
          lbl_offs[j] = static_cast<uint32_t>(lbl_sp.data() - old_l);
      }

      std::vector<uint32_t> str_offs(label_pool_.size(), 0);
      const double* old_s = strength_pool_.data();
      for (size_t i = 0; i < label_pool_.size(); ++i)
      {
        const auto& sl = std::get<5>(label_pool_[i]);
        if (!sl.empty())
          str_offs[i] = static_cast<uint32_t>(sl.data() - old_s);
      }

      omega_pool_.shrink_to_fit();
      label_pool_.shrink_to_fit();
      strength_pool_.shrink_to_fit();
      Omegas_LLSSTTstrengths_.shrink_to_fit();

      const double* new_s = strength_pool_.data();
      for (size_t i = 0; i < label_pool_.size(); ++i)
      {
        auto& sl = std::get<5>(label_pool_[i]);
        if (!sl.empty()) sl = StrengthSlice(new_s + str_offs[i], sl.size());
      }
      const U3xU4::OmegaElement* new_o = omega_pool_.data();
      const labels_type* new_l = label_pool_.data();
      for (size_t j = 0; j < n_br; ++j)
      {
        auto& [om_sp, lbl_sp] = Omegas_LLSSTTstrengths_[j];
        if (!om_sp.empty())
          om_sp = std::span<const U3xU4::OmegaElement>(new_o + om_offs[j],
                                                       om_sp.size());
        if (!lbl_sp.empty())
          lbl_sp = std::span<const labels_type>(new_l + lbl_offs[j],
                                                lbl_sp.size());
      }
    }

    // list of RMEs
    std::vector<sam::RME> RME(const ManyNucleonBasis::Irrep& bra,
                              const ManyNucleonBasis::Irrep& ket,
                              const U3xU4::Table_gelfand& labels,
                              U3xU4::RME_db& RMEdb) const;
  };
  using MultiShellTensors_ShareGammas_phys = 
    std::vector<MultiShellTensor_ShareGammas_phys>;

  std::optional<MultiShellTensor_ShareGammas_phys> 
    unify_tensor(const MultiShellTensor_ShareGammas_phys& T, 
                 const ManyNucleonBasis::Irrep& bra,
                 const ManyNucleonBasis::Irrep& ket);

  // helper function to check RMEs multiplicities:
  template <typename G, typename O>
  size_t alphamax(const G& gamma, const O& omega)
  {
    assert(gamma.size() == omega.size() + 1);

    size_t res = 1;

    for (const auto& ge : gamma)
      if (ge.state() == U3xU4::GammaElement::State::Basis)
        res *= ge.alphamax();
      else if (ge.state() == U3xU4::GammaElement::State::Tensor)
        res *= ge.rhomax() * ge.etamax();

    for (const auto& oe : omega)
      res *= oe.rhomax() * oe.etamax();

    return res;
  }

  /////////////////// COMPUTING MATRIX ELEMENTS ///////////////////

  // Symmetric matrix
  template <typename TensorType>
  utils::CSRMatrix MatrixElements_CSR(
                  const std::vector<TensorType>& tensors, 
                  const U3xU4::ManyNucleonBasis& basis,
                  const U3xU4::Table_gelfand& gelfand_labels);

  template <typename TensorType>
  Eigen::SparseMatrix<double> MatrixElements_Eigen(
                  const std::vector<TensorType>& tensors, 
                  const U3xU4::ManyNucleonBasis& basis,
                  const U3xU4::Table_gelfand& gelfand_labels);

  // Rectangular matrix
  template <typename TensorType>
  Eigen::SparseMatrix<double> MatrixElements_Eigen(
                  const std::vector<TensorType>& tensors,
                  const U3xU4::ManyNucleonBasis& bras,
                  const U3xU4::ManyNucleonBasis& kets,
                  const U3xU4::Table_gelfand& gelfand_labels);

  // Rectangular matrix (CSR, block-distributed across MPI ranks)
  template <typename TensorType>
  utils::CSRMatrix MatrixElements_CSR(
                  const std::vector<TensorType>& tensors,
                  const U3xU4::ManyNucleonBasis& bras,
                  const U3xU4::ManyNucleonBasis& kets,
                  const U3xU4::Table_gelfand& gelfand_labels);

} // namespace U3xU4
