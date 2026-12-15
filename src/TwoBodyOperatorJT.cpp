#include <algorithm>
#include <cassert>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <omp.h>

#include <convert.h>
#include <print.h>
using utils::print;
#include <so3Coeffs/SO3_CGC.h>
#include <so3Coeffs/SO3_Racah.h>
#include <so3Coeffs/SO3_Fano.h>

#include <sam.h>

#include <TwoBodyOperatorJT.h>
#include <DataDirectory.h>
#include <ExpansionFiles.h>

namespace JT
{
  TwoBodyOperator::TwoBodyOperator(const std::string& name, int hw, int Nmax, 
                                   int valenceShell, int maxShell,
                                   const HO::Table_nljmjmt& HO_labels,
                                   const U3xU4::Table_gelfand& gelfand_labels)
      : HO_labels_(HO_labels), gelfand_labels_(gelfand_labels)
  {
    if (maxShell > 14)
      throw std::out_of_range("Sorry, we only have maxShell up to 14");

    hw_ = (hw >= 0) ? utils::ito8(hw) : 20;
    Nmax_ = (Nmax >= 0) ? utils::ito8(Nmax) : 14;
    valenceShell_ = (valenceShell > 0) ? utils::ito8(valenceShell) : 0;
    maxShell_ = (maxShell >= 0) ? utils::ito8(maxShell) : 14;

    name_ = name;
    JJ_ = 0;
    MMJ_ = 0;
    TT_ = 0;
    MMT_ = 0;
    parity_ = 0;
    symmetric_ = true;

    if (known_scalar_ops.count(name)) 
    {
      on_the_fly = true;
    }
    else if (known_potentials.count(name))
    {
      TT_ = -1;
      on_the_fly = false;
      is_general_ = false;
    }
    else if (known_general_ops.count(name))
    {
      on_the_fly = false;
      symmetric_ = false;
      is_general_ = true;

      if (name.find("GamowTellerMinus") != std::string::npos)
      {
        JJ_ = 2;
        TT_ = 2;
        MMT_ = -2;
      }
    }
    else // Unknown nuclear potentials, e.g., from NO2B truncation
    {
#ifdef USE_MPI
      int mpi_rank = 0;
      MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);

      if (mpi_rank == 0)
#endif
      std::cout << "WARNING: This operator isn't known" << std::endl;

      TT_ = -1;
      on_the_fly = false;
      is_general_ = false;
    }
  }

  void TwoBodyOperator::is() const
  {
#ifdef USE_MPI
    int mpi_rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);

    if (mpi_rank == 0)
#endif
    {
      if (name_ == "L.L")
        std::cout << "Two-body part of L.L" << std::endl;
      else if (name_ == "L.S")
        std::cout << "Two-body part of L.S" << std::endl;
      else if (name_ == "CoMNumberOp")
        std::cout << "Two-body part of CoM number operator without 1/A"
                  << std::endl;
      else if (name_ == "Kinetic")
        std::cout << "Two-body part of the relative kinetic energy without 1/A"
                  << std::endl;
      else if (name_ == "Rrel")
        std::cout
            << "Two-body part of the intrinsic mass radius squared without -1/A"
            << std::endl;
      else if (on_the_fly == false)
        std::cout << "Two-body operator: " << name_ << std::endl;
    }

    if (name_ != "L.L" && name_ != "L.S" && name_ != "CoMNumberOp" &&
        name_ != "Kinetic" && name_ != "Rrel" && on_the_fly == true)
      throw std::invalid_argument("This operator has not been implemented");
  }

  std::ostream& operator<<(std::ostream& s, const TwoBodyOperator& x)
  {
    if (x.name_ == "L.L")
      s << "Two-body part of L.L";
    else if (x.name_ == "L.S")
      s << "Two-body part of L.S";
    else if (x.name_ == "CoMNumberOp")
      s << "Two-body part of CoM number operator without 1/A";
    else if (x.name_ == "Kinetic")
      s << "Two-body part of the relative kinetic energy without 1/A";
    else if (x.name_ == "Rrel")
      s << "Two-body part of the intrinsic mass radius squared without -1/A";
    else if (x.on_the_fly == false)
      s << "Two-body operator: " << x.name_;
    else
      throw std::invalid_argument("This operator has not been implemented");

    return s;
  }

  std::string TwoBodyOperator::dirname() const
  {
    std::string dir = sam::data_dir() + "/TwoBodyOperatorJT/" + name_;
    
    std::filesystem::create_directories(dir);
    return dir;
  }

  // Write to binary file
  void TwoBodyOperator::writeBinary(const std::string& filename, 
                     const U3xU4::MultiShellTensors_phys& tensors) const
  {
#ifdef USE_MPI
    int mpi_rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);

    std::cerr << "Start writing " << name_ 
              << " to binary file on rank " << mpi_rank << std::endl;
#else
    std::cout << "Start writing " << name_ << " to binary file" << std::endl;
#endif

    if (valenceShell_ > 0) throw std::runtime_error("Set valenceShell to 0 for reusability");

    // if (Nmax_ != maxShell_) hrow std::runtime_error("Set Nmax and maxShell equal");

    std::ofstream s(filename, std::ios::binary);
    if (!s)
      throw std::runtime_error("Failed to open file for writing: " + filename);

    utils::writeBinary(s, maxShell_);

    // Number of tensors
    size_t n_tensors = tensors.size();
    utils::writeBinary(s, n_tensors);

    for (const auto& tensor : tensors) tensor.writeBinary(s);

#ifdef USE_MPI
    std::cerr << "Finish writing to binary file on rank " << mpi_rank << std::endl;
#else
    std::cout << "Finish writing to binary file" << std::endl;
#endif
  }

  // Read from binary file (shared implementation for readBinary / readBinary_MPI).
  // When filtering (Nmax_ < file maxShell, valenceShell_ > 0, or maxShell_ < file
  // maxShell), peeks Gammas_ shells/ads/ats from the stream first and skips
  // rejected records in-place without constructing MultiShellTensor_phys or
  // SingleShellTensor objects, and avoids over-reserving n_tensors.
  U3xU4::MultiShellTensors_phys TwoBodyOperator::readBinary_impl(
    const std::string& filename, bool mpi_log)
  {
    int mpi_rank = 0;
#ifdef USE_MPI
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
#endif

    // 256 KiB read buffer keeps small backward seekg() on kept tensors in-RAM.
    std::vector<char> io_buf(1u << 18);
    std::ifstream s;
    s.rdbuf()->pubsetbuf(io_buf.data(), static_cast<std::streamsize>(io_buf.size()));
    s.open(filename, std::ios::binary);
    if (!s)
      throw std::runtime_error("Failed to open file for reading: " + filename);

    HO::qn_t maxShell;
    utils::readBinary(s, maxShell);

    // stop if the file does not reach this calculation's shells. A file
    // expanded with Nmax = maxShell = M holds the pairs of total quanta <= M;
    // a calculation with valence shell v and Nmax needs pairs up to
    // 2v + Nmax = maxShell_ + valenceShell_ quanta.
    if (maxShell_ + valenceShell_ > maxShell)
      sam::throw_expansion_too_small(filename, maxShell,
                                     maxShell_ + valenceShell_,
                                     "TwoBodyOperatorJT");

    if (mpi_log)
    {
      std::cerr << "Start reading " << name_ 
                << " from binary file with capacity maxShell = " 
                << static_cast<int>(maxShell) << " on rank " << mpi_rank << std::endl;
    }
    else
    {
#ifdef USE_MPI
      std::cerr << "Start reading " << name_ 
                << " from binary file with capacity maxShell = " 
                << static_cast<int>(maxShell) << " on rank " << mpi_rank << std::endl;
#else
      std::cout << "Start reading " << name_ 
                << " from binary file with capacity maxShell = " 
                << static_cast<int>(maxShell) << std::endl;
#endif
    }

    // Read number of tensors
    size_t n_tensors;
    utils::readBinary(s, n_tensors);

    const bool full_read =
        (valenceShell_ == 0 && Nmax_ >= maxShell && maxShell_ >= maxShell);

    U3xU4::MultiShellTensors_phys tensors;
    if (full_read) tensors.reserve(n_tensors);

    auto skip_remainder = [&](std::istream& in)
    {
      size_t n_Omegas = 0;
      utils::readBinary(in, n_Omegas);
      // OmegaElement = U3xU4::irrep (7B) + rhomax (1B) + etamax (1B) = 9B;
      // followed by MMT_, JJ_, MMJ_ (3B).
      in.ignore(static_cast<std::streamsize>(n_Omegas * 9 + 3));

      size_t cnt = 0;
      utils::readBinary(in, cnt);
      for (size_t b = 0; b < cnt; ++b)
      {
        in.ignore(5); // kappamax, LL, zetamax, SS, TT
        size_t cnt_strength = 0;
        utils::readBinary(in, cnt_strength);
        in.ignore(static_cast<std::streamsize>(cnt_strength * sizeof(double)));
      }
    };

    for (size_t i = 0; i < n_tensors; ++i)
    {
      if (!full_read)
      {
        const std::streampos tensor_start = s.tellg();
        size_t n_Gammas = 0;
        utils::readBinary(s, n_Gammas);

        bool reject = false;
        int ab_Nhw = 0, cd_Nhw = 0, shift_quanta = 0, ads_tot = 0, ats_tot = 0;
        for (size_t g = 0; g < n_Gammas; ++g)
        {
          s.ignore(7); // U3xU4::irrep (3B + 4B)
          uint8_t shell = 0, ads = 0, ats = 0;
          utils::readBinary(s, shell);
          s.ignore(2); // rho0max, eta0max
          utils::readBinary(s, ads);
          utils::readBinary(s, ats);
          const std::streamsize om_bytes = static_cast<std::streamsize>(
              (std::max(0, static_cast<int>(ads) - 1) +
               std::max(0, static_cast<int>(ats) - 1)) * 7);
          if (om_bytes > 0) s.ignore(om_bytes);

          const int sh = static_cast<int>(shell);
          if (sh > static_cast<int>(maxShell_)) reject = true;
          const int exc = (sh > static_cast<int>(valenceShell_))
                              ? (sh - static_cast<int>(valenceShell_))
                              : 0;
          ab_Nhw += exc * static_cast<int>(ads);
          cd_Nhw += exc * static_cast<int>(ats);
          shift_quanta += sh * (static_cast<int>(ads) - static_cast<int>(ats));
          ads_tot += static_cast<int>(ads);
          ats_tot += static_cast<int>(ats);
        }

        // Clamped pair excitation and shell cutoff matching HOmes.cpp and
        // GenerateAllCombinationsHOShells: no basis state occupies shells
        // beyond maxShell_, nor carries > Nmax_ quanta above valenceShell_.
        if (reject || ab_Nhw > static_cast<int>(Nmax_) ||
            cd_Nhw > static_cast<int>(Nmax_) ||
            std::abs(shift_quanta) > static_cast<int>(Nmax_))
        {
          skip_remainder(s);
          continue;
        }
        assert(ads_tot == 2);
        assert(ats_tot == 2);
        s.seekg(tensor_start);
      }

      U3xU4::MultiShellTensor_phys tensor(HO_labels_);
      tensor.readBinary(s);

      if (full_read)
      {
        int ads = 0, ats = 0;
        for (const auto& G : tensor.Gammas())
        {
          ads += G.num_ads();
          ats += G.num_ats();
        }
        assert(ads == 2);
        assert(ats == 2);
      }

      tensors.push_back(std::move(tensor));
    }

    if (!full_read) tensors.shrink_to_fit();

    if (mpi_log)
    {
      std::cerr << "Finish reading from binary file on rank " << mpi_rank << std::endl;
    }
    else
    {
#ifdef USE_MPI
      std::cerr << "Finish reading to binary file on rank " << mpi_rank << std::endl;
#else
      std::cout << "Finish reading to binary file" << std::endl;
#endif
    }

    scaleStrengths(tensors);
    return tensors;
  }

  U3xU4::MultiShellTensors_phys TwoBodyOperator::readBinary(
    const std::string& filename)
  {
    return readBinary_impl(filename, false);
  }

  U3xU4::MultiShellTensors_phys TwoBodyOperator::readBinary_MPI(
    const std::string& filename)
  {
    return readBinary_impl(filename, true);
  }

  // Matrix representation
  utils::CSRMatrix 
  TwoBodyOperator::matrix_CSR(const U3xU4::ManyNucleonBasis& basis)
  {
    auto tensors = expand();
    return U3xU4::MatrixElements_CSR(tensors, basis, gelfand_labels_);
  }

  Eigen::SparseMatrix<double> 
  TwoBodyOperator::matrix_Eigen(const U3xU4::ManyNucleonBasis& basis)
  {
    auto tensors = expand();
    return U3xU4::MatrixElements_Eigen(tensors, basis, gelfand_labels_);
  }
  
  Eigen::SparseMatrix<double> TwoBodyOperator::matrix_Eigen(
    const U3xU4::ManyNucleonBasis& bras, 
    const U3xU4::ManyNucleonBasis& kets)
  {
    auto tensors = expand();
    return U3xU4::MatrixElements_Eigen(tensors, bras, kets, gelfand_labels_);
  }

  // Tensor Analyzers
  std::vector<std::pair<u3::irrep, sam::strength_stats>>
    TwoBodyOperator::U3_tensor_analyzer_write()
  {
    std::string base_dir = dirname() + "/Analysis";
    std::filesystem::create_directories(base_dir);

    std::string filename = base_dir + "/" + name_
                         + "_hw" + std::to_string(static_cast<int>(hw_))
                         + "_Nmax" + std::to_string(static_cast<int>(Nmax_))
                         + "_U3.dat";

    auto tensors = expand();
    return sam::U3_tensor_analyzer(tensors, filename);
  }
  
  std::vector<std::pair<u3::irrep, sam::strength_stats>>
    TwoBodyOperator::U3_tensor_analyzer()
  {
    auto tensors = expand();
    return sam::U3_tensor_analyzer(tensors);
  }

  std::vector<std::pair<u4::irrep, sam::strength_stats>>
    TwoBodyOperator::U4_tensor_analyzer_write()
  {
    std::string base_dir = dirname() + "/Analysis";
    std::filesystem::create_directories(base_dir);

    std::string filename = base_dir + "/" + name_
                         + "_hw" + std::to_string(static_cast<int>(hw_))
                         + "_Nmax" + std::to_string(static_cast<int>(Nmax_))
                         + "_U4.dat";

    auto tensors = expand();
    return sam::U4_tensor_analyzer(tensors, filename);
  }
  
  std::vector<std::pair<u4::irrep, sam::strength_stats>>
    TwoBodyOperator::U4_tensor_analyzer()
  {
    auto tensors = expand();
    return sam::U4_tensor_analyzer(tensors);
  }

  std::vector<std::pair<int, sam::strength_stats>>
    TwoBodyOperator::LL_tensor_analyzer_write()
  {
    std::string base_dir = dirname() + "/Analysis";
    std::filesystem::create_directories(base_dir);

    std::string filename = base_dir + "/" + name_
                         + "_hw" + std::to_string(static_cast<int>(hw_))
                         + "_Nmax" + std::to_string(static_cast<int>(Nmax_))
                         + "_LL.dat";

    auto tensors = expand();
    return sam::LL_tensor_analyzer(tensors, filename);
  }

  std::vector<std::pair<int, sam::strength_stats>>
    TwoBodyOperator::LL_tensor_analyzer()
  {
    auto tensors = expand();
    return sam::LL_tensor_analyzer(tensors);
  }

  std::vector<std::pair<int, sam::strength_stats>>
    TwoBodyOperator::SS_tensor_analyzer_write()
  {
    std::string base_dir = dirname() + "/Analysis";
    std::filesystem::create_directories(base_dir);

    std::string filename = base_dir + "/" + name_
                         + "_hw" + std::to_string(static_cast<int>(hw_))
                         + "_Nmax" + std::to_string(static_cast<int>(Nmax_))
                         + "_SS.dat";

    auto tensors = expand();
    return sam::SS_tensor_analyzer(tensors, filename);
  }

  std::vector<std::pair<int, sam::strength_stats>>
    TwoBodyOperator::SS_tensor_analyzer()
  {
    auto tensors = expand();
    return sam::SS_tensor_analyzer(tensors);
  }
} // namespace JT
