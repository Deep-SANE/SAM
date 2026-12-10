#ifndef SAM_U4XSU3_MANY_NUCLEON_BASIS_H
#define SAM_U4XSU3_MANY_NUCLEON_BASIS_H

#include <array>
#include <cassert>
#include <cstdint>
#include <limits>
#include <map>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include <convert.h>
#include <Int.h>
#include <matrix.h>

#include <U3irrep.h>
#include <U4irrep.h>

#include <HOutilities.h>
#include <U3xU4GammaOmega.h>
#include <U3xU4gelfand.h>
#include <U3xU4irrep.h>

namespace U3xU4
{
  /**
   * Class that represents a particular hw sub model space.
   */
  struct hw_subspace
  {
    // Members
    HO::qn_t hw;

    u3::irreps u3s;
    u4::irreps u4s;
    std::vector<HO::qn_t> SSs, TTs;

    // 2D array for storing probabilities of multiple states
    // only non-empty after analyzing w.f.
    std::vector<std::vector<double>> probs; 

    // Constructors
    hw_subspace() = default;
    hw_subspace(utils::Int8 hw_, const u3::irreps& u3s_, const u4::irreps& u4s_,
      const std::vector<HO::qn_t>& SSs_, const std::vector<HO::qn_t>& TTs_)
        : hw(hw_), u3s(u3s_), u4s(u4s_), SSs(SSs_), TTs(TTs_)
    {}
    hw_subspace(utils::Int8 hw_, const u3::irreps& u3s_, const u4::irreps& u4s_,
      const std::vector<HO::qn_t>& SSs_, const std::vector<HO::qn_t>& TTs_,
                const std::vector<std::vector<double>>& probs_)
        : hw(hw_), u3s(u3s_), u4s(u4s_), SSs(SSs_), TTs(TTs_), probs(probs_)
    {}

    // selection rules: used during truncation
    // if u3s is empty, no selection is performed
    bool U3_selection(const u3::irrep& irr) const;
    // if u4s is empty, no selection is performed
    bool U4_selection(const u4::irrep& irr) const;
    // if SSs is empty, no selection is performed
    bool SS_selection(utils::Int8 SS) const;
    // if TTs is empty, no selection is performed
    bool TT_selection(utils::Int8 TT) const;

    // sort u3s in decreasing order of C2; u4s, SSs, TTs must be empty
    // if probs is not empty, it will be sorted too
    void sort_u3_by_C2_decreasing();

    // sort u4s in increasing order of C2; u3s, SSs, TTs must be empty
    // if probs is not empty, it will be sorted too
    void sort_u4_by_C2_increasing();

    // sort SSs in increasing order; u3s, u4s, TTs must be empty
    // if probs is not empty, it will be sorted too
    void sort_SS();

    // sort TTs in increasing order; u3s, u4s, SSs must be empty
    // if probs is not empty, it will be sorted too
    void sort_TT();

    // print to terminal
    friend std::ostream& operator<<(std::ostream& os, const hw_subspace& s);

    // print to file
    void print_to_file(std::ostream& os) const;
  };

  // the sub model spaces that keep only isospin T = TT/2 in every Nhw
  // excitation n = Nmax % 2, Nmax % 2 + 2, ..., Nmax; empty (no selection)
  // for TT < 0
  std::vector<hw_subspace> isospin_subspaces(int Nmax, int TT);

  /**
   * Class that represents the many nucleon basis.
   */
  class ManyNucleonBasis
  {
  public:
    // **** PUBLIC MEMBER TYPES ****

    /**
     * Single basis irrep.
     */
    struct Irrep
    {
      std::vector<U3xU4::GammaElement> gamma;
      std::vector<U3xU4::OmegaElement> omega;

      size_t alphamax() const
      {
        size_t res = 1;
        for (const auto& g : gamma) res *= g.alphamax();
        for (const auto& o : omega) res *= (o.rhomax() * o.etamax());
        return res;
      }
    };

    /**
     * Database of basis irreps.
     */
    class IrrepDB
    {
      const ManyNucleonBasis& basis_;

      /*
      // storage for resulting gamma and omega elements:
      std::vector<uint16_t> active_shells_;
      std::vector<U3xU4::GammaElement> gamma_;
      std::vector<U3xU4::OmegaElement> omega_;
      */

    public:
      /**
       * Constructor.
       *
       * @param basis Basis to which irrep database is related.
       */
      IrrepDB(const ManyNucleonBasis& basis);

      /**
       * Size of the irrep database.
       *
       * @return Number of basis irreps.
       */
      auto size() const { return basis_.n_irreps(); }

      /**
       * Gets a basis irrep.
       *
       * @param irrep_id ID of the irrep to be returned.
       *
       * @return A required basis irrep.
       */
      Irrep operator[](size_t irrep_id) const;

      size_t offset(size_t irrep_id) const;
    };

    // **** PUBLIC MEMBER FUNCTIONS  ****

    /**
     * Constructor that sets the model space parameters.
     *
     * @param N Number of neutrons.
     * @param Z Number of protons.
     * @param Nmax Nmax parameter.
     * @param JJ Total angular momemtum J multiplied by 2.
     */
    ManyNucleonBasis(int N, int Z, int Nmax, int JJ);

    /**
     * Constructor that sets the model space parameters.
     *
     * @param N Number of neutrons.
     * @param Z Number of protons.
     * @param Nmax Nmax parameter.
     * @param JJ Total angular momemtum J multiplied by 2.
     * @param 
     */
    ManyNucleonBasis(int N, int Z, int Nmax, int JJ,
                     const std::vector<hw_subspace>& hw_subspaces);

    /**
     * Constructor for a basis of good isospin: keeps only T = TT/2 in every
     * Nhw excitation (isospin_subspaces(Nmax, TT)). The basis is truncated
     * (isTruncated() is true).
     *
     * @param N Number of neutrons.
     * @param Z Number of protons.
     * @param Nmax Nmax parameter.
     * @param JJ Total angular momemtum J multiplied by 2.
     * @param TT Isospin T multiplied by 2; TT >= |N - Z|, with the parity
     *           of N - Z (std::invalid_argument otherwise).
     */
    ManyNucleonBasis(int N, int Z, int Nmax, int JJ, int TT);

    /**
     * Basis construction.
     */
    void construct();

    /**
     * Database of basis irreps.
     *
     * @returns Database of basis irreps.
     */
    auto irreps() const { return IrrepDB(*this); }

    /**
     * Basis dimension.
     *
     * @returns Dimension of the basis.
     */
    auto dim() const { return dim_; }

  private:
    // **** PRIVATE MEMBER TYPES ****

    using DistributionElement = uint16_t;

     // class that represents a single basis gamma element:
    struct GammaElement
    {
      u4::irrep u4;
      uint16_t alphamax; // U(N)->U(3) reduction multiplicity
      su3::irrep su3;

    public:
      GammaElement() : alphamax(1) { }

      GammaElement(const u4::irrep& u4, int alphamax, const su3::irrep& su3)
          : u4(u4), alphamax(utils::itou16(alphamax)), su3(su3)
      { }
    };

    // class that represents an SU(3) part of a single basis omega element:
    struct OmegaElementSU3
    {
      uint16_t rhomax; // SU(3) coupling multiplicity
      su3::irrep su3;

    public:
      OmegaElementSU3() : rhomax(1) { }

      OmegaElementSU3(int rhomax, const su3::irrep& su3)
          : rhomax(utils::itou16(rhomax)), su3(su3)
      { }
    };

    // class that represents a U(4) part of a single basis omega element:
    struct OmegaElementU4
    {
      uint16_t etamax; // U(4) coupling multiplicity
      u4::irrep u4;

    public:
      OmegaElementU4() : etamax(1) { }

      OmegaElementU4(int etamax, const u4::irrep& u4)
          : etamax(utils::itou16(etamax)), u4(u4)
      { }
    };

    // internal representation of basis irreps:
    struct InternalIrrep
    {
      uint32_t dist_id;
      uint32_t gamma_id;
      uint32_t omega_u4_id;
      uint32_t omega_su3_id;
      uint64_t offset;
    };

    // Per-distribution generation output, produced independently (in parallel)
    // by generate_gammas_for_distribution and then merged into the global
    // arrays in distribution order. All ids/offsets are LOCAL to this result
    // (gamma_id indexes `gammas`, omega ids index `omegas_*`, irrep offset is
    // the cumulative dim within this distribution). The serial merge rebases
    // them onto the global arrays, reproducing the sequential result exactly.
    struct DistGammaResult
    {
      std::vector<GammaElement> gamma_elements;
      std::vector<std::pair<size_t, size_t>> gammas;

      std::vector<OmegaElementU4> omega_elements_u4;
      std::vector<std::pair<size_t, size_t>> omegas_u4;

      std::vector<OmegaElementSU3> omega_elements_su3;
      std::vector<std::pair<size_t, size_t>> omegas_su3;

      std::vector<InternalIrrep> irreps;                 // aligned with LLSSTTs
      std::vector<std::vector<std::array<int, 6>>> LLSSTTs;

      std::vector<std::pair<uint32_t, std::vector<size_t>>> group; // gamma->irreps

      size_t dim = 0; // total dimension contributed by this distribution
    };

    // **** PRIVATE MEMBER VARIABLES ****

    int A_;   // number of nucleons; equal to (Z+N)
    int MMT_; // proton-neutron "difference"; N-Z
    int Nmax_;
    int JJ_;

    int n0hw_; // lowest considered HO shell; 0 for even Nmax, 1 for odd Nmax

    size_t dim_; // basis dimension

    // (1) distributions:

    int n0max_; // highest occupied HO shell for 0hw

    int nmax_; // highest occupied HO shell (for Nmaxhw); equal to
               // (n0max_ + Nmax_)

    int quanta_0hw; // total quanta at 0hw

    size_t D_; // number of shells in each distribution; equal to (nmax_+1)

    std::vector<DistributionElement>
        shells_; // occupancy of shells for distributions

    // (2) gammas:

    std::vector<GammaElement> gamma_elements_;
    std::vector<std::pair<size_t, size_t>> gammas_;

    // memoized single-shell gamma elements, keyed by (shell n, particles A).
    std::map<std::pair<int, int>, std::vector<GammaElement>> shell_gamma_cache_;

    // smallest 2T that shell n with A nucleons must be able to reach, over
    // the distributions that contain (n, A): with the other shells at their
    // largest isospin, the total must still reach the target isospin (see
    // precompute_shell_gammas). U(4) irreps below it are never reduced.
    std::map<std::pair<int, int>, int> shell_TT_min_;

    // (3) omegas:

    std::vector<OmegaElementU4> omega_elements_u4_;
    std::vector<std::pair<size_t, size_t>> omegas_u4_;

    std::vector<OmegaElementSU3> omega_elements_su3_;
    std::vector<std::pair<size_t, size_t>> omegas_su3_;

    inline static const uint32_t INVALID_OMEGA_ID =
        std::numeric_limits<uint32_t>::max();

    // (4) irreps:

    std::vector<InternalIrrep> irreps_;

    // (5) subgroup labels:

    std::vector<std::vector<std::array<int,6>>> LLSSTTs_;

    // (6) sub-model spaces:

    std::vector<hw_subspace> hw_subspaces_;

    int TT_ = -1; // twice the isospin kept in every subspace; -1: not fixed

    // (7) grouping ID's into distribution spaces

    std::vector<                                      // index = dist_id
      std::vector<                      
        std::pair<uint32_t,                           // gamma_id
                  std::vector<size_t>>>> group_dists; // list of irrep_id's


    // **** PRIVATE MEMBER FUNCTIONS ****

    // (1) distributions:

    /**
     * Number of basis distributions.
     *
     * @return Number of distributions.
     */
    auto n_distributions() const
    {
      assert(shells_.size() % D_ == 0);
      return shells_.size() / D_;
    }

    /**
     * Returns a distribution by ID.
     *
     * @param dist_id ID of the required distribution.
     *
     * @return Required distribution.
     */
    auto distribution(size_t dist_id) const
    {
      auto end_index = D_ * (dist_id + 1) - 1;
      assert(end_index < shells_.size());

      return std::span(shells_.data() + D_ * dist_id, D_);
    }

    // (2) gammas:

    /**
     * Number of gammas in the basis.
     *
     * @return Number of gammas.
     */
    auto n_gammas() const { return gammas_.size(); }

    /**
     * Returns a gamma by ID.
     *
     * @param gamma_id ID of the required gamma.
     * 
     * @return Required gamma.
     */
    auto gamma(size_t gamma_id) const
    {
      assert(gamma_id < gammas_.size());

      auto begin_index = gammas_[gamma_id].first;
      auto end_index = gammas_[gamma_id].second;

      assert(end_index <= gamma_elements_.size());

      return std::span(gamma_elements_.data() + begin_index,
                       gamma_elements_.data() + end_index);
    }

    // (3) omegas:

    /**
     * Returns a U(4) omega by ID.
     *
     * @param omega_u4_id ID of the required U(4) omega.
     * 
     * @return Required U(4) omega.
     */
    auto omega_u4(size_t omega_u4_id) const
    {
      assert(omega_u4_id != INVALID_OMEGA_ID);
      assert(omega_u4_id < omegas_u4_.size());

      auto begin_index = omegas_u4_[omega_u4_id].first;
      auto end_index = omegas_u4_[omega_u4_id].second;

      assert(end_index <= omega_elements_u4_.size());

      return std::span(omega_elements_u4_.data() + begin_index,
                       omega_elements_u4_.data() + end_index);
    }

    /**
     * Returns a SU(3) omega by ID.
     *
     * @param omega_su3_id ID of the required SU(3) omega.
     * 
     * @return Required SU(3) omega.
     */
    auto omega_su3(size_t omega_su3_id) const
    {
      assert(omega_su3_id != INVALID_OMEGA_ID);
      assert(omega_su3_id < omegas_su3_.size());

      auto begin_index = omegas_su3_[omega_su3_id].first;
      auto end_index = omegas_su3_[omega_su3_id].second;

      assert(end_index <= omega_elements_su3_.size());

      return std::span(omega_elements_su3_.data() + begin_index,
                       omega_elements_su3_.data() + end_index);
    }

    // (4) irreps:

    /**
     * Number of basis irreps.
     * 
     * @return Number of irreps in the basis.
     */
    size_t n_irreps() const;

    // (5) basis construction distributions:

    /**
     * Generates model space distributions.
     *
     * Generate all possible distributions of the model space according to A and
     * Nmax.
     */
    void generate_distributions();

    /**
     * Generates all the basis gammas.
     */
    void generate_gammas();

    /**
     * Generates gammas (and omegas) for a specific basis distribution.
     *
     * @param dist_id ID of the required distribution for which to generate
     * gammas.
     */
    void generate_gammas_for_distribution(size_t dist_id, DistGammaResult& r);

    /**
     * Generates gamma elements for a single shell.
     *
     * @param n Shell number.
     * @param A Number of particles in the shell.
     * @param gamma_elements Resulting vector of gamma elements.
     * @param TT_min Skip U(4) irreps whose largest 2T is below TT_min.
     *
     * @note To avoid repetitive memory allocations, the vector where the
     * generated gamma elements are stored is passed by reference.
     */
    void generate_single_shell_gamma_elements(
        int n, int A, std::vector<GammaElement>& gamma_elements,
        int TT_min = 0);

    // Cached accessor for single-shell gamma elements. They depend only on
    // (n, A), which recurs across many distributions, so the (expensive)
    // UN->U(3)xU(4) reduction is computed once per (n, A) and memoized.
    const std::vector<GammaElement>& single_shell_gammas(int n, int A);

    // Populate shell_gamma_cache_ for every (n, A) that appears in the
    // distributions. Run before the (parallel) gamma loop so the cache is
    // read-only there.
    void precompute_shell_gammas();

    /**
     * Generates U(4) irreps for A particles in nth shell.
     *
     * @param n Shell number.
     * @param A Number of particles in teh shell.
     * @param u4_irreps Resulting vector of U(4) irreps.
     *
     * @note To avoid repetitive memory allocations, the vector where the
     * generated U(4) irreps are stored is passed by reference.
     */
    void generate_U4_irreps(int n, int A, std::vector<u4::irrep>& u4_irreps);

    /**
     * Calculates the dimension of a pair of U(4) and SU(3) irreps.
     *
     * @param u4 U(4) irrep.
     * @param su3 SU(3) irrep.
     *
     * @return Dimension.
     */
    int compute_dim(const u4::irrep& u4, const su3::irrep& su3);

    /**
     * Calculates the dimension of an SU(3) irrep and spin.
     *
     * @param su3 SU(3) irrep.
     * @param SS Spin multiplied by 2.
     *
     * @return Dimension.
     */
    int compute_dim(const su3::irrep& su3, int SS);

    /**
     * Calculates the dimension of a pair of U(4) and SU(3) irreps and
     * returns subgroup labels (LL, SS, TT).
     *
     * @param hw subspace Nhw
     * @param u4 U(4) irrep.
     * @param su3 SU(3) irrep.
     *
     * @return Dimension.
     */
    std::pair<std::vector<std::array<int,6>>, int> 
      decomposition(int hw, const u4::irrep& u4, const su3::irrep& su3);

    /**
     * Generates omegas for a gamma.
     *
     * @param dist_id ID of the gamma distribution.
     * @param gamma_id ID of the required gamma for which to generate omegas.
     */
    void generate_omegas_for_gamma(size_t dist_id, size_t gamma_id,
                                   const std::vector<GammaElement>& gamma,
                                   DistGammaResult& r,
                                   std::vector<size_t>& irrep_ids);
  
  public:
    // get nucleon counts and model space parameters
    int A() const { return A_; }
    int Z() const { return (A_ - MMT_) / 2; }
    int N() const { return (A_ + MMT_) / 2; }
    int Nmax() const { return Nmax_; }
    int quanta0hw() const { return quanta_0hw; }

    // get twice angular momentum
    int JJ() const { return static_cast<int>(JJ_); }

    // get twice isospin projection
    int MMT() const { return static_cast<int>(MMT_); }

    // get valence shell
    int valenceShell() const { return n0max_; }

    // get maxShell
    int maxShell() const { return nmax_; }

    // determine if this model space is truncated
    bool isTruncated() const { return !hw_subspaces_.empty(); }

    // get twice the isospin kept in every Nhw excitation (the TT
    // constructor); -1 when T is not fixed this way
    int TT() const { return TT_; }

    // perform decomposition to LL,SS,TT
    // std::vector<std::vector<std::array<int,6>>> decomposition() const;
    const std::vector<std::vector<std::array<int,6>>>& decomposition() const
    {
      return LLSSTTs_;
    }
    std::vector<std::array<int,6>> decomposition(const Irrep& irr) const;

    /////////////////// COMPUTING MATRIX ELEMENTS ///////////////////

    // Symmetric matrix
    template <typename TensorType>
    friend utils::CSRMatrix MatrixElements_CSR(
                  const std::vector<TensorType>& tensors, 
                  const U3xU4::ManyNucleonBasis& basis,
                  const U3xU4::Table_gelfand& gelfand_labels);

    template <typename TensorType>
    friend Eigen::SparseMatrix<double> MatrixElements_Eigen(
                  const std::vector<TensorType>& tensors, 
                  const U3xU4::ManyNucleonBasis& basis,
                  const U3xU4::Table_gelfand& gelfand_labels);

    // Rectangular matrix
    template <typename TensorType>
    friend Eigen::SparseMatrix<double> MatrixElements_Eigen(
                  const std::vector<TensorType>& tensors,
                  const U3xU4::ManyNucleonBasis& bras,
                  const U3xU4::ManyNucleonBasis& kets,
                  const U3xU4::Table_gelfand& gelfand_labels);

    // Rectangular matrix (CSR)
    template <typename TensorType>
    friend utils::CSRMatrix MatrixElements_CSR(
                  const std::vector<TensorType>& tensors,
                  const U3xU4::ManyNucleonBasis& bras,
                  const U3xU4::ManyNucleonBasis& kets,
                  const U3xU4::Table_gelfand& gelfand_labels);

    friend class OnDemandHamiltonian;
  };

  // class for unifying 2 irreps wrt to their shells:
  class IrrepUnifier
  {
    ManyNucleonBasis::Irrep o1_, o2_;

  public:
    /**
     * Unifies two irreps wrt their shells: each gets the shells occupied in
     * either one (vacuum gamma where empty), and the omega elements are
     * rebuilt accordingly.
     *
     * @param i1 Bra irrep.
     * @param i2 Ket irrep.
     *
     * @return References to the unified bra and ket irreps; they stay valid
     * until the next call of unify() on this object.
     */
    std::tuple<const ManyNucleonBasis::Irrep&, const ManyNucleonBasis::Irrep&>
    unify(const ManyNucleonBasis::Irrep& i1, const ManyNucleonBasis::Irrep& i2);

    /**
     * Pads an irrep to all shells 0, ..., n_shells - 1.
     *
     * Empty shells get the vacuum gamma [0,0,0][0,0,0,0] with alphamax 1, and
     * the omega elements are rebuilt with the same coupling rule as unify():
     * coupling with the vacuum gives the other irrep (U(3) part normalized)
     * with rhomax = etamax = 1; between two occupied sides the stored omega
     * element is kept.
     *
     * @param irr Basis irrep (occupied shells only, in increasing order).
     * @param n_shells Number of shells after padding; must exceed every
     * occupied shell index.
     *
     * @return Irrep with n_shells gamma and n_shells - 1 omega elements.
     */
    static ManyNucleonBasis::Irrep pad(const ManyNucleonBasis::Irrep& irr,
                                       int n_shells);

  private:
    // coupling of an omega element with a gamma element; A is the coupled
    // irrep so far, B the next gamma, poe the stored omega element (used
    // only when both sides hold nucleons). occupancy is passed explicitly
    // because a normalized closed shell, [0,0,0][0,0,0,0], looks like the
    // vacuum:
    static U3xU4::OmegaElement couple(const U3xU4::irrep A,
                                      const U3xU4::irrep B,
                                      bool A_occupied, bool B_occupied,
                                      const U3xU4::OmegaElement* poe);

    // rebuilds the omega elements of a shell-extended irrep `out` from the
    // stored omega elements of the original irrep `in`:
    static void reconstruct_omegas(const ManyNucleonBasis::Irrep& in,
                                   ManyNucleonBasis::Irrep& out);
  };
} // namespace U3xU4

#endif
