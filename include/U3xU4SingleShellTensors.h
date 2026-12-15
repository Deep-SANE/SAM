#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <Eigen/Dense>

#include <HOutilities.h>
#include <U3xU4GammaOmega.h>
#include <U3xU4gelfand.h>
#include <U3xU4irrep.h>
#include <RME.h>

#include <convert.h>
#include <Int.h>

#ifdef HAVE_FMT
#include <fmt/format.h>
#endif

#include <U3xU4Creators.h>
#include <U3xU4Annihilators.h>

namespace U3xU4
{
  ////// PRODUCT OF CREATION AND ANNIHILATION OPERATORS/TENSORS ///////

  // Compact 32-byte structural key uniquely identifying a SingleShellTensor's
  // RME file (1-to-1 with SingleShellTensor::filename(), zero heap allocation).
  struct SingleShellTensorKey
  {
    std::array<uint64_t, 4> w{};

    bool operator==(const SingleShellTensorKey&) const = default;
  };

  struct SingleShellTensorKeyHash
  {
    size_t operator()(const SingleShellTensorKey& k) const noexcept
    {
      auto mix = [](uint64_t x) noexcept {
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return x;
      };
      uint64_t h = mix(k.w[0]);
      h = mix(h ^ (k.w[1] + 0x9e3779b97f4a7c15ULL));
      h = mix(h ^ (k.w[2] + 0x9e3779b97f4a7c15ULL));
      return static_cast<size_t>(mix(h ^ (k.w[3] + 0x9e3779b97f4a7c15ULL)));
    }
  };

  // Flat Gelfand expansion for SingleShellTensor::RME() (avoids per-term
  // Eigen::RowVectorXd and vector<ad_gelfand/at_gelfand> heap allocations).
  struct GelfandExpansionFlat
  {
    std::vector<double> coeffs; // nrows * ncols, row-major
    std::vector<uint8_t> ad_rc; // nrows * num_ads * 2 : (r, c) pairs
    std::vector<uint8_t> a_rc;  // nrows * num_ats * 2 : (r, c) pairs
    size_t ncols = 0;
    uint8_t num_ads = 0;
    uint8_t num_ats = 0;

    size_t rows() const { return ncols ? coeffs.size() / ncols : 0; }
    const double* coeff_row(size_t t) const { return coeffs.data() + t * ncols; }
  };

  /* Class for holding single-shell tensors, which are coupled products
     of ad's and at's. It can have up to 3 ad's and 3 at's
     Tensor components are not specified
  */
  class SingleShellTensor : public U3xU4::GammaElement
  {
  private:
    // coupled tensor characters (at most 2 elements: up to 3 ad's / 3 at's)
    // 0 element for ad/at
    // 1 element for [ad x ad](U3 x U4)
    // 2 elements for [[ad x ad](U3 x U4) x ad](U3_1 x U4_1)
    std::array<U3xU4::irrep, 2> Omega_ads_{};
    std::array<U3xU4::irrep, 2> Omega_ats_{};
    uint8_t ads_ = 0;         // number of ad's
    uint8_t ats_ = 0;         // number of at's
    uint8_t n_omega_ads_ = 0; // active count in Omega_ads_ (<= 2)
    uint8_t n_omega_ats_ = 0; // active count in Omega_ats_ (<= 2)

    // final tensor coupling stored in GammaElement base class

    void assign_omegas(std::span<const U3xU4::irrep> o_ads,
                       std::span<const U3xU4::irrep> o_ats)
    {
      assert(o_ads.size() <= 2);
      assert(o_ats.size() <= 2);
      n_omega_ads_ = static_cast<uint8_t>(o_ads.size());
      n_omega_ats_ = static_cast<uint8_t>(o_ats.size());
      Omega_ads_.fill(U3xU4::irrep{});
      Omega_ats_.fill(U3xU4::irrep{});
      for (uint8_t k = 0; k < n_omega_ads_; ++k) Omega_ads_[k] = o_ads[k];
      for (uint8_t k = 0; k < n_omega_ats_; ++k) Omega_ats_[k] = o_ats[k];
    }

  public:
    // Constructor
    SingleShellTensor() : U3xU4::GammaElement(0, 0, {}, 0, {})
    { }

    SingleShellTensor(utils::UInt8 n,
                      utils::UInt8 ads, utils::UInt8 ats,
                      const U3xU4::irreps& Omega_ads,
                      const U3xU4::irreps& Omega_ats,
                      const U3xU4::irrep& T,
                      utils::UInt8 rho0max, utils::UInt8 eta0max)
        : U3xU4::GammaElement(n, rho0max, T.u3(), eta0max, T.u4()),
          ads_(ads),
          ats_(ats)
    {
      assign_omegas(Omega_ads, Omega_ats);
    }

    // comparison:
    bool operator==(const SingleShellTensor& other) const
    {
      return ads_ == other.ads_ &&
             ats_ == other.ats_ &&
             n_omega_ads_ == other.n_omega_ads_ &&
             n_omega_ats_ == other.n_omega_ats_ &&
             Omega_ads_ == other.Omega_ads_ &&
             Omega_ats_ == other.Omega_ats_ &&
             static_cast<const U3xU4::GammaElement&>(*this) ==
             static_cast<const U3xU4::GammaElement&>(other);
    }

    // Getters
    std::span<const U3xU4::irrep> Omega_ads() const
    {
      return {Omega_ads_.data(), n_omega_ads_};
    }
    std::span<const U3xU4::irrep> Omega_ats() const
    {
      return {Omega_ats_.data(), n_omega_ats_};
    }

    // Get the number of ad's
    int num_ads() const { return static_cast<int>(ads_); }

    // Get the number of at's
    int num_ats() const { return static_cast<int>(ats_); }

    // Get change of oscillator quanta
    int shift_quanta() const { return shell() * (num_ads() - num_ats()); }

    // Check if it's identity
    bool identity() const { return (ads_ == 0) && (ats_ == 0); }

    const U3xU4::irrep& T() const { return *this; }

    int rho0max() const { return rhomax(); }
    int eta0max() const { return etamax(); }

    // Compact 32-byte POD key matching filename() 1-to-1
    SingleShellTensorKey structural_key() const noexcept
    {
      uint8_t b[32]{};
      b[0] = static_cast<uint8_t>(shell());
      b[1] = ads_;
      b[2] = ats_;
      b[3] = n_omega_ads_;
      b[4] = n_omega_ats_;
      b[5] = static_cast<uint8_t>(rho0max());
      b[6] = static_cast<uint8_t>(eta0max());
      b[7] = static_cast<uint8_t>(lam());
      b[8] = static_cast<uint8_t>(mu());
      b[9] = static_cast<uint8_t>(P1());
      b[10] = static_cast<uint8_t>(P2());
      b[11] = static_cast<uint8_t>(P3());
      for (uint8_t k = 0; k < n_omega_ads_; ++k)
      {
        const size_t o = 12 + static_cast<size_t>(k) * 5;
        b[o + 0] = static_cast<uint8_t>(Omega_ads_[k].lam());
        b[o + 1] = static_cast<uint8_t>(Omega_ads_[k].mu());
        b[o + 2] = static_cast<uint8_t>(Omega_ads_[k].P1());
        b[o + 3] = static_cast<uint8_t>(Omega_ads_[k].P2());
        b[o + 4] = static_cast<uint8_t>(Omega_ads_[k].P3());
      }
      for (uint8_t k = 0; k < n_omega_ats_; ++k)
      {
        const size_t o = 22 + static_cast<size_t>(k) * 5;
        b[o + 0] = static_cast<uint8_t>(Omega_ats_[k].lam());
        b[o + 1] = static_cast<uint8_t>(Omega_ats_[k].mu());
        b[o + 2] = static_cast<uint8_t>(Omega_ats_[k].P1());
        b[o + 3] = static_cast<uint8_t>(Omega_ats_[k].P2());
        b[o + 4] = static_cast<uint8_t>(Omega_ats_[k].P3());
      }
      SingleShellTensorKey key;
      std::memcpy(key.w.data(), b, 32);
      return key;
    }

    // Print
    friend std::ostream& operator<<(std::ostream& s, const SingleShellTensor& x);

    // Write to binary file
    void writeBinary(std::ostream& s) const;

    // Read from binary file
    void readBinary(std::istream& s);

    // Build name of the binary RME file on demand (not cached per instance)
    std::string filename() const;

    /* Compute RMEs of single-shell U(3)xU(4) tensors
                      rho0 U(3)_0
    < Gamma_f ||| Tadat           ||| Gamma_i >
                      eta0 U(4)_0
      where rho0 and eta0 are from the structure of the tensor itself.

      Inputs:
      i: initial irrep
      f: final irrep

      Outputs:
      RMEs are stored in an array via a sam::RME object
    */
    bool RME_exist(const U3xU4::GammaElement& f, const U3xU4::GammaElement& i) const;

    sam::RME RME(const U3xU4::GammaElement& f, const U3xU4::GammaElement& i) const;

    sam::RME RME(const U3xU4::GammaElement& f, const U3xU4::GammaElement& i,
                 const U3xU4::Table_gelfand& labels) const;
  };
  using SingleShellTensors = std::vector<SingleShellTensor>;

  // Find all single-shell tensors composed of
  // num_ads creation tensors and num_ats annihilation tensors
  SingleShellTensors
    GenerateSingleShellTensors(int n, int num_ads, int num_ats);

  /* Class for holding single-shell tensors, which are coupled products
     of ad's and at's. It can have up to 3 ad's and 3 at's
     Tensor components are represented by Gelfand patterns
  */
  class SingleShellTensor_gelfand : public U3xU4::SingleShellTensor
  {
  private:
    const u3::gelfands& sps3_;      // Gelfand array for [n,0,0]
    const u3::gelfands& sps3_conj_; // Gelfand array for [n,n,0]

    const u4::gelfands& sps4_;      // Gelfand array for [1,0,0,0]
    const u4::gelfands& sps4_conj_; // Gelfand array for [1,1,1,0]

    // tensor component represented by two Gelfand patterns
    u3::gelfand g3_; // associated with T.u3
    u4::gelfand g4_; // associated with T.u4

  public:
    // Constructor
    SingleShellTensor_gelfand(
      const U3xU4::SingleShellTensor& base,
      const u3::gelfands& sps3, const u3::gelfands& sps3_conj,
      const u4::gelfands& sps4, const u4::gelfands& sps4_conj,
      const u3::gelfand& g3, const u4::gelfand& g4)
        : SingleShellTensor(base),
          sps3_(sps3), sps3_conj_(sps3_conj),
          sps4_(sps4), sps4_conj_(sps4_conj),
          g3_(g3),
          g4_(g4)
    { }

    SingleShellTensor_gelfand(
      utils::UInt8 n, 
      const u3::gelfands& sps3, const u3::gelfands& sps3_conj,
      const u4::gelfands& sps4, const u4::gelfands& sps4_conj, 
      utils::UInt8 ads, utils::UInt8 ats,
      const U3xU4::irreps& Omega_ads,
      const U3xU4::irreps& Omega_ats,
      const U3xU4::irrep& T, 
      utils::UInt8 rho0max, utils::UInt8 eta0max,
      const u3::gelfand& g3, const u4::gelfand& g4)
        : SingleShellTensor(n, ads, ats, Omega_ads, Omega_ats, 
                                            T, rho0max, eta0max),
          sps3_(sps3), sps3_conj_(sps3_conj),
          sps4_(sps4), sps4_conj_(sps4_conj),
          g3_(g3),
          g4_(g4)
    { }

    // Print
    friend std::ostream& operator<<(std::ostream& s, const SingleShellTensor_gelfand& x);

    // Expand in terms of uncoupled products of ad's and a's
    // (not at's because a phase is added)
    // coeffs have rhomax x etamax columns, index of each column is
    // rho * etamax + eta
    std::tuple<std::vector<Eigen::RowVectorXd>, // coeffs
               std::vector<U3xU4::ads_gelfand>, // ad's
               std::vector<U3xU4::ats_gelfand>> // a's
    expand() const;

    // Flat zero-per-term-allocation expansion for SingleShellTensor::RME()
    GelfandExpansionFlat expand_flat() const;
  };
  using SingleShellTensors_gelfand = std::vector<SingleShellTensor_gelfand>;

  /* Class for holding single-shell tensors, which are coupled products
     of ad's and at's. It can have up to 3 ad's and 3 at's
     Tensor components are represented by kappa LL zeta SS TT MMT JJ MMJ
  */
  // Decomposition cache (defined in U3xU4SingleShellTensorsDecomposition_Database.h,
  // which includes this header). Forward-declared here so SingleShellTensor_phys
  // methods can take it by reference without a circular include.
  class SSTDecomp_phys_db;

  class SingleShellTensor_phys : public U3xU4::SingleShellTensor
  {
  private:
    // A lookup table for the labels
    const HO::Table_nljmjmt& labels_;

    // tensor components
    uint8_t kappamax_, zetamax_;
    HO::qn_t LL_, SS_, TT_, MMT_, JJ_, MMJ_;

  public:
    // Constructor
    SingleShellTensor_phys(const U3xU4::SingleShellTensor& T,
      utils::Int8 LL, utils::Int8 SS,
      utils::Int8 TT, utils::Int8 MMT,
      utils::Int8 JJ, utils::Int8 MMJ,
      const HO::Table_nljmjmt& labels)
        : SingleShellTensor(T),
          LL_(LL),
          SS_(SS),
          TT_(TT),
          MMT_(MMT),
          JJ_(JJ),
          MMJ_(MMJ),
          labels_(labels)
    {
      kappamax_ = utils::itou8(u3::Kappa(u3(), LL_ / 2));
      zetamax_ = utils::itou8(u4::Zeta(u4(), SS_, TT_));
    }
    SingleShellTensor_phys(
      utils::UInt8 n, 
      utils::UInt8 ads, utils::UInt8 ats,
      const U3xU4::irreps& Omega_ads,
      const U3xU4::irreps& Omega_ats,
      const U3xU4::irrep& T, 
      utils::UInt8 rho0max, utils::UInt8 eta0max,
      utils::Int8 LL, utils::Int8 SS,
      utils::Int8 TT, utils::Int8 MMT,
      utils::Int8 JJ, utils::Int8 MMJ,
      const HO::Table_nljmjmt& labels)
        : SingleShellTensor(n, ads, ats, Omega_ads, Omega_ats, 
                                            T, rho0max, eta0max),
          LL_(LL),
          SS_(SS),
          TT_(TT),
          MMT_(MMT),
          JJ_(JJ),
          MMJ_(MMJ),
          labels_(labels)
    {
      kappamax_ = utils::itou8(u3::Kappa(u3(), LL_ / 2));
      zetamax_ = utils::itou8(u4::Zeta(u4(), SS_, TT_));
    }

    // Getters
    int kappamax() const { return static_cast<int>(kappamax_); }
    int zetamax() const { return static_cast<int>(zetamax_); }
    int LL() const { return static_cast<int>(LL_); }
    int SS() const { return static_cast<int>(SS_); }
    int TT() const { return static_cast<int>(TT_); }
    int MMT() const { return static_cast<int>(MMT_); }
    int JJ() const { return static_cast<int>(JJ_); }
    int MMJ() const { return static_cast<int>(MMJ_); }

    // Label table this tensor's operators are expressed against (needed to
    // rebuild ad_phys/at_phys when loading a cached expansion).
    const HO::Table_nljmjmt& labels() const { return labels_; }

    // Print
    friend std::ostream& operator<<(std::ostream& s, const SingleShellTensor_phys& x);

    // Expand in terms of uncoupled products of ad's and a's (not at's because a
    // phase is added). Returns the shared flat Expansion; coeff rows have
    // rhomax x etamax x kappamax x zetamax columns, index of each column is
    // ((rho * etamax + eta) * kappamax + kappa) * zetamax + zeta.
    Expansion expand() const;

    // Get two-body strength from the cached expansion (db.get) contracted
    // against the matrix elements.
    std::vector<double>
      getStrengths(const HO::TwBME_scalar& TBME, SSTDecomp_phys_db& db) const;
    std::vector<double>
      getStrengths(const HO::TwBME_general& TBME, SSTDecomp_phys_db& db) const;
  };
  using SingleShellTensors_phys = std::vector<SingleShellTensor_phys>;
  using ads_ats_phys = std::vector<std::variant<ad_phys, at_phys>>;
} // namespace U3xU4

#ifdef HAVE_FMT

// formatter for SingleShellTensor:

template <>
class fmt::formatter<U3xU4::SingleShellTensor>
{
public:
  constexpr auto parse(format_parse_context& ctx) { return ctx.begin(); }

  template <typename Context>
  constexpr auto format(const U3xU4::SingleShellTensor& t, Context& ctx) const
  {
    return fmt::format_to(ctx.out(), "{}({},{}){}{}{}{}", t.shell(), t.num_ads(),
                          t.num_ats(), t.rho0max(), t.u3(), t.eta0max(), t.u4());
  }
};

#endif
