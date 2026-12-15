// Rectangular (two-basis, non-symmetric) Eigen::SparseMatrix builder.
//
// Delegates to the low-peak mmap-striped rectangular MatrixElements_CSR builder
// (forcing full local assembly even under multi-rank MPI) and converts the
// finalized CSR directly into a compressed ColMajor Eigen::SparseMatrix<double>
// in one exact allocation, eliminating triplet buffers and mat += temp.

#include <Eigen/Sparse>
#include <vector>

#include <matrix.h>

#include <U3xU4ManyNucleonBasis.h>
#include <U3xU4MultiShellTensors.h>
#include <U3xU4MultiShellTensorsME_helpers.h>

namespace U3xU4
{
  template <typename TensorType>
  Eigen::SparseMatrix<double> MatrixElements_Eigen(
      const std::vector<TensorType>& tensors,
      const U3xU4::ManyNucleonBasis& bras,
      const U3xU4::ManyNucleonBasis& kets,
      const U3xU4::Table_gelfand& gelfand_labels)
  {
    utils::CSRMatrix csr = [&]()
    {
      detail::ForceFullLocalCSRGuard local_guard;
      return MatrixElements_CSR(tensors, bras, kets, gelfand_labels);
    }();
    Eigen::SparseMatrix<double> mat = csr.toEigenColMajor();
    csr.clear();
    utils::release_os_memory();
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
