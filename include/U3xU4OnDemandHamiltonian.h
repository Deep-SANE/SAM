#ifndef SAM_U3XU4_ON_DEMAND_HAMILTONIAN_H
#define SAM_U3XU4_ON_DEMAND_HAMILTONIAN_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <HOutilities.h>
#include <U3xU4Expansion.h>
#include <U3xU4ManyNucleonBasis.h>
#include <U3xU4MultiShellTensors.h>
#include <U3xU4SingleShellTensorsRME_Database.h>

namespace U3xU4
{

struct TensorShellInfo;

/**
 * On-demand symmetry-adapted Hamiltonian (or general JT=0 scalar operator)
 * evaluator.
 *
 * Construction runs only the operator expansion and the U(3)xU(4) selection-
 * rule preparation phase (building the compact CSR connected basis-irrep graph
 * grouped by terminal-irrep pairs), without computing or storing the
 * Hamiltonian matrix.
 *
 * All queries (diagonal, within_blocks, rows, elements, bilinear_irrep_pairs)
 * schedule connected irrep pairs grouped by their terminal-irrep pair
 * B = (T_bra, T_ket) so that each OpenMP thread processes whole terminal-irrep
 * blocks consecutively, using zero-copy UnifiedShareGammas, SingleRmeThreadCache,
 * and bounded stack-scoped WBlockCache.
 */
class OnDemandHamiltonian
{
public:
  static constexpr double ME_ZERO_TOL = 1e-8;

  struct ConnectedPair
  {
    uint32_t bra_id;
    uint32_t ket_id;
    uint32_t tensor_set_id;
    uint32_t asm_block_id;
  };

  /**
   * Construct an on-demand Hamiltonian evaluator for a constructed basis.
   *
   * @param basis Constructed ManyNucleonBasis (must outlive this object).
   * @param interaction Operator name (e.g. "Hamiltonian with N2LO_opt_bare").
   * @param hw Harmonic-oscillator frequency in MeV.
   * @param lawson Lawson center-of-mass penalty scale beta.
   * @param clear_after_query If true, call sam::clear() after each query.
   */
  OnDemandHamiltonian(const U3xU4::ManyNucleonBasis& basis,
                      const std::string& interaction =
                          "Hamiltonian with N2LO_opt_bare",
                      int hw = 20, double lawson = 0.0,
                      bool clear_after_query = false);

  ~OnDemandHamiltonian();

  OnDemandHamiltonian(const OnDemandHamiltonian&) = delete;
  OnDemandHamiltonian& operator=(const OnDemandHamiltonian&) = delete;

  // Model space & graph statistics
  size_t dim() const { return dim_; }
  size_t n_irreps() const { return n_irreps_; }
  size_t n_terminal_blocks() const { return n_user_blocks_; }
  size_t n_connected_irrep_pairs() const { return connected_irreps_.size(); }
  size_t n_connected_term_blocks() const { return n_asm_blocks_; }
  const std::string& interaction() const { return interaction_; }
  int hw() const { return hw_; }
  double lawson() const { return lawson_; }
  bool clear_after_query() const { return clear_after_query_; }
  void set_clear_after_query(bool flag) { clear_after_query_ = flag; }

  /**
   * Clear coupling/recoupling caches in u3lib, u4lib, and SAM.
   *
   * @param flush_rme If true, also flush and clear the single-shell RME_db.
   */
  void clear_caches(bool flush_rme = false);

  /**
   * Compute (or return cached) diagonal matrix elements H_ii for i = 0..dim-1.
   */
  const std::vector<double>& diagonal();

  /**
   * Compute all nonzero matrix elements (row, col, val) inside the requested
   * terminal-irrep diagonal blocks (block[i] == block[j] in blocks).
   *
   * @param blocks Terminal-irrep block indices, ordered lexicographically by
   *               their normalized terminal [f1,f2,f3,g1,g2,g3,g4] labels.
   * @param lower If true, return only the lower triangle (row >= col); if
   *              false, return both (row, col) and (col, row).
   */
  std::tuple<std::vector<int64_t>, std::vector<int64_t>, std::vector<double>>
  within_blocks(const std::vector<int32_t>& blocks, bool lower = false);

  /**
   * Compute full rows of H for the given basis state indices, returned as CSR
   * arrays (row_ptr, col_idx, values) of shape (states.size(), dim).
   *
   * @param states 1D list of basis state indices in [0, dim).
   */
  std::tuple<std::vector<int64_t>, std::vector<int32_t>, std::vector<double>>
  rows(const std::vector<int64_t>& states);

  /**
   * Compute arbitrary matrix elements H[rows[m], cols[m]] for m = 0..M-1.
   *
   * @param row_indices Basis state row indices in [0, dim).
   * @param col_indices Basis state column indices in [0, dim).
   */
  std::vector<double> elements(const std::vector<int64_t>& row_indices,
                               const std::vector<int64_t>& col_indices);

  /**
   * Starting basis state index of each irrep (length n_irreps + 1; last entry
   * equals dim()).
   */
  const std::vector<uint64_t>& irrep_offsets() const { return irrep_offset_; }

  /**
   * Terminal-irrep block index in [0, n_terminal_blocks) for each basis irrep
   * (length n_irreps).
   */
  const std::vector<uint32_t>& irrep_terminal_blocks() const
  {
    return irrep_user_block_;
  }

  /**
   * Canonical lower-triangle (bra_id >= ket_id) symmetry-allowed connected
   * basis-irrep pairs as three parallel arrays (bra_ids, ket_ids, block_ids),
   * each of length n_connected_irrep_pairs().
   */
  std::tuple<std::vector<uint32_t>, std::vector<uint32_t>,
             std::vector<uint32_t>>
  connected_irrep_pairs() const;

  /**
   * Compute bilinear contractions bra_vec[bra]^T H^{(ci)} ket_vec[ket] for the
   * requested connected irrep-pair indices ci in [0, n_connected_irrep_pairs).
   *
   * For diagonal irrep pairs (bra_id == ket_id), the full symmetric subblock
   * contraction is returned; for off-diagonal pairs (bra_id > ket_id), the
   * rectangular subblock contraction over bra_id x ket_id is returned.
   *
   * @param pair_indices Connected irrep-pair indices into connected_irrep_pairs().
   * @param bra_vec Pointer to length-dim() array for bra amplitudes.
   * @param ket_vec Pointer to length-dim() array for ket amplitudes.
   */
  std::vector<double> bilinear_irrep_pairs(
      const std::vector<uint32_t>& pair_indices, const double* bra_vec,
      const double* ket_vec);

  std::vector<double> bilinear_irrep_pairs(
      const std::vector<uint32_t>& pair_indices,
      const std::vector<double>& bra_vec,
      const std::vector<double>& ket_vec);

private:
  const U3xU4::ManyNucleonBasis& basis_;
  std::string interaction_;
  int hw_;
  double lawson_;
  bool clear_after_query_;

  size_t dim_ = 0;
  size_t n_irreps_ = 0;
  size_t n_user_blocks_ = 0;
  size_t n_asm_blocks_ = 0;

  int JJ_ = 0;
  int MMJ_ = 0;
  int MMT_ = 0;
  int JJ_opt_ = 0;
  int MMJ_opt_ = 0;
  int MMT_opt_ = 0;
  double cgcJ_ = 0.0;

  U3xU4::Table_gelfand gelfand_labels_;
  U3xU4::MultiShellTensors_ShareGammas_phys tensors_;
  std::unique_ptr<TensorShellInfo> tensor_shell_info_;
  mutable U3xU4::RME_db rme_db_;

  // Per-irrep metadata (state -> irrep uses upper_bound on irrep_offset_)
  std::vector<uint64_t> irrep_offset_;     // size n_irreps_ + 1
  std::vector<uint32_t> irrep_amax_;       // size n_irreps_
  std::vector<uint32_t> irrep_block_dim_;  // size n_irreps_
  std::vector<uint32_t> irrep_dim_;        // size n_irreps_
  std::vector<uint32_t> irrep_user_block_; // size n_irreps_ (lexicographic terminal-irrep block ID)
  std::vector<uint32_t> label_ids_;        // size n_irreps_ (deduplicated decomposition label ID)

  // Compact 12-byte canonical lower-triangle connected irrep pair (bra >= ket).
  // Sorted by (asm_block_id, bra_id, ket_id); asm_block_offsets_ marks each
  // terminal-irrep block span in connected_irreps_.
  struct CompactPair
  {
    uint32_t bra_id;
    uint32_t ket_id;
    uint32_t tensor_set_id;
  };
  static_assert(sizeof(CompactPair) == 12);

  // Flat uint32_t CSR storage for connected tensor ID sets (0 per-hit mallocs,
  // mmap-backed >= 256 KiB for lazy faulting and immediate munmap on destroy).
  std::vector<uint32_t, MmapLargeAllocator<uint32_t>> connected_tensor_ids_;
  std::vector<uint32_t, MmapLargeAllocator<uint32_t>> connected_tensor_offsets_; // size n_tsets + 1
  std::vector<CompactPair, MmapLargeAllocator<CompactPair>> connected_irreps_;
  std::vector<uint32_t> asm_block_offsets_;                                      // size n_asm_blocks_ + 1

  // Flat uint32_t CSR adjacency indices into connected_irreps_
  // pairs_by_bra: [offsets[bra], offsets[bra+1]) sorted by ket_id (ket <= bra)
  std::vector<uint32_t, MmapLargeAllocator<uint32_t>> pairs_by_bra_ci_;
  std::vector<uint32_t> pairs_by_bra_offsets_; // size n_irreps_ + 1
  // pairs_by_ket: off-diagonal (bra > ket) built lazily on first rows() call
  std::vector<uint32_t, MmapLargeAllocator<uint32_t>> pairs_by_ket_ci_;
  std::vector<uint32_t> pairs_by_ket_offsets_; // empty until pairs_by_ket_built_
  bool pairs_by_ket_built_ = false;
  // diag_pair_ci_[id]: ci for (id, id), or UINT32_MAX if not connected
  std::vector<uint32_t> diag_pair_ci_;
  // Flat CSR diagonal user-block pairs: all ci with user_block(bra) == b == user_block(ket)
  std::vector<uint32_t, MmapLargeAllocator<uint32_t>> diag_user_block_cis_;
  std::vector<uint32_t> diag_user_block_offsets_; // size n_user_blocks_ + 1

  // Cached diagonal
  bool diagonal_cached_ = false;
  std::vector<double> diagonal_;

  struct QueryScratch;

  void prepare_selection_graph();
  void ensure_pairs_by_ket();

  // Map basis state index s in [0, dim_) to its irrep_id via irrep_offset_.
  uint32_t find_state_irrep(uint64_t s) const;

  // Map canonical connected-pair index ci to its terminal-irrep asm_block_id.
  uint32_t asm_block_of_ci(uint32_t ci) const;

  // Span of tensor indices for tensor_set_id.
  std::span<const uint32_t> tensor_set(uint32_t set_id) const
  {
    return {connected_tensor_ids_.data() + connected_tensor_offsets_[set_id],
            connected_tensor_offsets_[set_id + 1] -
                connected_tensor_offsets_[set_id]};
  }

  // Compute the R x C subblock of matrix elements for connected_irreps_[ci]
  // into qs.MEs using stack-scoped Wave 1 caches.
  void compute_irrep_pair_block(size_t ci, uint32_t asm_block_id,
                                QueryScratch& qs) const;

  // Compute only the diagonal elements (local_i == local_j) of a diagonal
  // irrep pair (bra_id == ket_id).
  void compute_irrep_pair_diagonal(size_t ci, uint32_t asm_block_id,
                                   QueryScratch& qs, double* out_diag) const;

  // Lookup ci for canonical pair (bra_id >= ket_id), or UINT32_MAX if absent.
  uint32_t find_pair_ci(uint32_t bra_id, uint32_t ket_id) const;
};

} // namespace U3xU4

#endif
