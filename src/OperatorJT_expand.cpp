#include <cstdint>
#include <utility>
#include <vector>

#include <boost/container_hash/hash.hpp>

#include <OperatorJT.h>

namespace JT
{
  namespace
  {
    inline size_t hash_gammas(const U3xU4::SingleShellTensors& gammas) noexcept
    {
      size_t h = gammas.size();
      for (const auto& G : gammas)
      {
        boost::hash_combine(h, G.shell());
        boost::hash_combine(h, G.num_ads());
        boost::hash_combine(h, G.num_ats());
        boost::hash_combine(h, G.rho0max());
        boost::hash_combine(h, G.eta0max());
        const auto& u3i = G.u3();
        boost::hash_combine(h, u3i.n13());
        boost::hash_combine(h, u3i.n23());
        boost::hash_combine(h, u3i.n33());
        const auto& u4i = G.u4();
        boost::hash_combine(h, u4i.n14());
        boost::hash_combine(h, u4i.n24());
        boost::hash_combine(h, u4i.n34());
        boost::hash_combine(h, u4i.n44());
        for (const auto& o : G.Omega_ads())
        {
          boost::hash_combine(h, o.u3().n13());
          boost::hash_combine(h, o.u3().n23());
          boost::hash_combine(h, o.u3().n33());
          boost::hash_combine(h, o.u4().n14());
          boost::hash_combine(h, o.u4().n24());
          boost::hash_combine(h, o.u4().n34());
          boost::hash_combine(h, o.u4().n44());
        }
        for (const auto& o : G.Omega_ats())
        {
          boost::hash_combine(h, o.u3().n13());
          boost::hash_combine(h, o.u3().n23());
          boost::hash_combine(h, o.u3().n33());
          boost::hash_combine(h, o.u4().n14());
          boost::hash_combine(h, o.u4().n24());
          boost::hash_combine(h, o.u4().n34());
          boost::hash_combine(h, o.u4().n44());
        }
      }
      return h;
    }

    inline size_t
    hash_phys_tensor(const U3xU4::MultiShellTensor_phys& t) noexcept
    {
      size_t h = hash_gammas(t.Gammas());
      boost::hash_combine(h, t.MMT());
      boost::hash_combine(h, t.JJ());
      boost::hash_combine(h, t.MMJ());
      for (const auto& O : t.Omegas())
      {
        boost::hash_combine(h, O.rhomax());
        boost::hash_combine(h, O.etamax());
        const auto& u3i = O.u3();
        boost::hash_combine(h, u3i.n13());
        boost::hash_combine(h, u3i.n23());
        boost::hash_combine(h, u3i.n33());
        const auto& u4i = O.u4();
        boost::hash_combine(h, u4i.n14());
        boost::hash_combine(h, u4i.n24());
        boost::hash_combine(h, u4i.n34());
        boost::hash_combine(h, u4i.n44());
      }
      return h;
    }

    // Zero-key-copy open-addressed index for O(1) Gamma-sharing merges into
    // MultiShellTensors_ShareGammas_phys (replaces O(N^2) reverse scans and
    // avoids duplicating SingleShellTensors as map keys).
    class GammasIndex
    {
      std::vector<uint32_t> table_; // stores (idx + 1), 0 = empty
      std::vector<size_t> hashes_;  // aligned with tensors

      void rehash(size_t new_cap)
      {
        table_.assign(new_cap, 0u);
        const size_t mask = new_cap - 1;
        for (size_t idx = 0; idx < hashes_.size(); ++idx)
        {
          size_t slot = hashes_[idx] & mask;
          while (table_[slot] != 0u) slot = (slot + 1) & mask;
          table_[slot] = static_cast<uint32_t>(idx + 1);
        }
      }

    public:
      void merge_into(U3xU4::MultiShellTensors_ShareGammas_phys& tensors,
                      U3xU4::MultiShellTensor_phys&& src)
      {
        if (table_.empty()) rehash(64);
        else if ((hashes_.size() + 1) * 2 > table_.size())
          rehash(table_.size() * 2);

        const size_t h = hash_gammas(src.Gammas());
        const size_t mask = table_.size() - 1;
        size_t slot = h & mask;
        while (table_[slot] != 0u)
        {
          const uint32_t idx = table_[slot] - 1;
          if (hashes_[idx] == h && tensors[idx].shareGammas(src))
          {
            tensors[idx].addOmegasLLSSTTstrengths(std::move(src));
            return;
          }
          slot = (slot + 1) & mask;
        }

        const uint32_t new_idx = static_cast<uint32_t>(tensors.size());
        tensors.push_back(std::move(src));
        hashes_.push_back(h);
        table_[slot] = new_idx + 1;
      }

      void clear()
      {
        std::vector<uint32_t>().swap(table_);
        std::vector<size_t>().swap(hashes_);
      }
    };

    // Zero-key-copy open-addressed index for O(1) merges in expand_old().
    class PhysTensorIndex
    {
      std::vector<uint32_t> table_;
      std::vector<size_t> hashes_;

      void rehash(size_t new_cap)
      {
        table_.assign(new_cap, 0u);
        const size_t mask = new_cap - 1;
        for (size_t idx = 0; idx < hashes_.size(); ++idx)
        {
          size_t slot = hashes_[idx] & mask;
          while (table_[slot] != 0u) slot = (slot + 1) & mask;
          table_[slot] = static_cast<uint32_t>(idx + 1);
        }
      }

    public:
      void merge_into(U3xU4::MultiShellTensors_phys& tensors,
                      U3xU4::MultiShellTensor_phys&& src)
      {
        if (table_.empty()) rehash(64);
        else if ((hashes_.size() + 1) * 2 > table_.size())
          rehash(table_.size() * 2);

        const size_t h = hash_phys_tensor(src);
        const size_t mask = table_.size() - 1;
        size_t slot = h & mask;
        while (table_[slot] != 0u)
        {
          const uint32_t idx = table_[slot] - 1;
          if (hashes_[idx] == h && src == tensors[idx])
          {
            tensors[idx].addLLSSTTstrengths(src.LLSSTTstrengths());
            return;
          }
          slot = (slot + 1) & mask;
        }

        const uint32_t new_idx = static_cast<uint32_t>(tensors.size());
        tensors.push_back(std::move(src));
        hashes_.push_back(h);
        table_[slot] = new_idx + 1;
      }

      void clear()
      {
        std::vector<uint32_t>().swap(table_);
        std::vector<size_t>().swap(hashes_);
      }
    };
  } // namespace

  U3xU4::MultiShellTensors_phys Operator::expand_old()
  {
    if (one_body.count(name_))
    {
      JT::OneBodyOperator op(name_, hw_, Nmax_, valenceShell_, maxShell_,
                             HO_labels_, gelfand_labels_);
      return op.expand();
    }
    else if (two_body.count(name_))
    {
      JT::TwoBodyOperator op(name_, hw_, Nmax_, valenceShell_, maxShell_,
                             HO_labels_, gelfand_labels_);
      return op.expand();
    }
    else if (one_plus_two_body.count(name_))
    {
      if (name_ == "GamowTellerPlus_2B_N3LO_EM500_bare")
        throw std::runtime_error("Expansion unavailable");
      else if (name_ == "GamowTellerMinus_2B_N3LO_EM500_bare")
      {
        U3xU4::MultiShellTensors_phys tensors;
        {
          JT::OneBodyOperator op1("GamowTellerMinus", hw_, Nmax_, valenceShell_,
                                  maxShell_, HO_labels_, gelfand_labels_);
          auto tensors1 = op1.expand();
          for (auto& tensor1 : tensors1)
            tensors.push_back(std::move(tensor1));
        }
        {
          JT::TwoBodyOperator op2(name_, hw_, Nmax_, valenceShell_, maxShell_,
                                  HO_labels_, gelfand_labels_);
          auto tensors2 = op2.expand();
          const double coeff2 = -SQRT2 / gAx;
          tensors.reserve(tensors.size() + tensors2.size());
          for (auto& tensor2 : tensors2)
          {
            tensor2.enhanceStrengths(coeff2);
            tensors.push_back(std::move(tensor2));
          }
        }
        tensors.shrink_to_fit();
        return tensors;
      }
      else
      {
        double coeff1 = 0.0, coeff2 = 0.0;
        if (name_ == "L.L" || name_ == "L.S")
        {
          coeff1 = 1.0;
          coeff2 = 1.0;
        }
        else if (name_ == "CoMNumberOp")
        {
          const double A = N_ + Z_;
          coeff1 = 1.0 / A;
          coeff2 = 1.0 / A;
        }
        else if (name_ == "Kinetic")
        {
          const double A = N_ + Z_;
          coeff1 = (A - 1.0) / A;
          coeff2 = 1.0 / A;
        }
        else if (name_ == "Rrel")
        {
          const double A = N_ + Z_;
          coeff1 = (A - 1.0) / A;
          coeff2 = -1.0 / A;
        }

        U3xU4::MultiShellTensors_phys tensors;
        {
          JT::OneBodyOperator op1(name_, hw_, Nmax_, valenceShell_, maxShell_,
                                  HO_labels_, gelfand_labels_);
          auto tensors1 = op1.expand();
          for (auto& tensor1 : tensors1)
          {
            if (tensor1.is_upper_triangle_only()) continue;
            if (coeff1 != 1.0) tensor1.enhanceStrengths(coeff1);
            tensors.push_back(std::move(tensor1));
          }
        }
        {
          JT::TwoBodyOperator op2(name_, hw_, Nmax_, valenceShell_, maxShell_,
                                  HO_labels_, gelfand_labels_);
          auto tensors2 = op2.expand();
          for (auto& tensor2 : tensors2)
          {
            if (tensor2.is_upper_triangle_only()) continue;
            if (coeff2 != 1.0) tensor2.enhanceStrengths(coeff2);
            tensors.push_back(std::move(tensor2));
          }
        }
        tensors.shrink_to_fit();
        return tensors;
      }
    }
    else // Hamiltonian
    {
      // Load and merge one operator component per scope so raw vectors are
      // destroyed before the next piece is loaded.
      U3xU4::MultiShellTensors_phys tensors;
      PhysTensorIndex pindex;

      const double A = N_ + Z_;
      const double com_coeff = Lawson / A;
      const double ke1_coeff = (A - 1.0) / A;
      const double ke2_coeff = 1.0 / A;

      auto merge_piece = [&](U3xU4::MultiShellTensors_phys&& src, double scale)
      {
        for (auto& t : src)
        {
          if (t.is_upper_triangle_only()) continue;
          if (scale != 1.0) t.enhanceStrengths(scale);
          pindex.merge_into(tensors, std::move(t));
        }
      };

      {
        JT::OneBodyOperator CoM1("CoMNumberOp", hw_, Nmax_, valenceShell_,
                                 maxShell_, HO_labels_, gelfand_labels_);
        merge_piece(CoM1.expand(), com_coeff);
      }
      {
        JT::OneBodyOperator KE1("Kinetic", hw_, Nmax_, valenceShell_, maxShell_,
                                HO_labels_, gelfand_labels_);
        merge_piece(KE1.expand(), ke1_coeff);
      }
      {
        JT::TwoBodyOperator CoM2("CoMNumberOp", hw_, Nmax_, valenceShell_,
                                 maxShell_, HO_labels_, gelfand_labels_);
        merge_piece(CoM2.expand(), com_coeff);
      }
      {
        JT::TwoBodyOperator KE2("Kinetic", hw_, Nmax_, valenceShell_, maxShell_,
                                HO_labels_, gelfand_labels_);
        merge_piece(KE2.expand(), ke2_coeff);
      }
      {
        JT::TwoBodyOperator NN(potential_name_, hw_, Nmax_, valenceShell_,
                               maxShell_, HO_labels_, gelfand_labels_);
        merge_piece(NN.expand(), 1.0);
      }

      pindex.clear();
      for (auto& t : tensors) t.shrink_to_fit();
      tensors.shrink_to_fit();
      return tensors;
    }
  }

  U3xU4::MultiShellTensors_ShareGammas_phys Operator::expand()
  {
    U3xU4::MultiShellTensors_ShareGammas_phys tensors;
    GammasIndex gindex;

    auto merge_piece = [&](U3xU4::MultiShellTensors_phys&& src, bool drop_upper,
                           double scale)
    {
      for (auto& t : src)
      {
        if (drop_upper && t.is_upper_triangle_only()) continue;
        if (scale != 1.0) t.enhanceStrengths(scale);
        gindex.merge_into(tensors, std::move(t));
      }
    };

    if (one_body.count(name_))
    {
      JT::OneBodyOperator op(name_, hw_, Nmax_, valenceShell_, maxShell_,
                             HO_labels_, gelfand_labels_);
      merge_piece(op.expand(), /*drop_upper=*/false, 1.0);
    }
    else if (two_body.count(name_))
    {
      JT::TwoBodyOperator op(name_, hw_, Nmax_, valenceShell_, maxShell_,
                             HO_labels_, gelfand_labels_);
      merge_piece(op.expand(), /*drop_upper=*/true, 1.0);
    }
    else if (one_plus_two_body.count(name_))
    {
      if (name_ == "GamowTellerPlus_2B_N3LO_EM500_bare")
        throw std::runtime_error("Expansion unavailable");
      else if (name_ == "GamowTellerMinus_2B_N3LO_EM500_bare")
      {
        {
          JT::OneBodyOperator op1("GamowTellerMinus", hw_, Nmax_, valenceShell_,
                                  maxShell_, HO_labels_, gelfand_labels_);
          merge_piece(op1.expand(), /*drop_upper=*/false, 1.0);
        }
        {
          JT::TwoBodyOperator op2(name_, hw_, Nmax_, valenceShell_, maxShell_,
                                  HO_labels_, gelfand_labels_);
          merge_piece(op2.expand(), /*drop_upper=*/false, -SQRT2 / gAx);
        }
      }
      else
      {
        double coeff1 = 0.0, coeff2 = 0.0;
        if (name_ == "L.L" || name_ == "L.S")
        {
          coeff1 = 1.0;
          coeff2 = 1.0;
        }
        else if (name_ == "CoMNumberOp")
        {
          const double A = N_ + Z_;
          coeff1 = 1.0 / A;
          coeff2 = 1.0 / A;
        }
        else if (name_ == "Kinetic")
        {
          const double A = N_ + Z_;
          coeff1 = (A - 1.0) / A;
          coeff2 = 1.0 / A;
        }
        else if (name_ == "Rrel")
        {
          const double A = N_ + Z_;
          coeff1 = (A - 1.0) / A;
          coeff2 = -1.0 / A;
        }

        {
          JT::OneBodyOperator op1(name_, hw_, Nmax_, valenceShell_, maxShell_,
                                  HO_labels_, gelfand_labels_);
          merge_piece(op1.expand(), /*drop_upper=*/true, coeff1);
        }
        {
          JT::TwoBodyOperator op2(name_, hw_, Nmax_, valenceShell_, maxShell_,
                                  HO_labels_, gelfand_labels_);
          merge_piece(op2.expand(), /*drop_upper=*/true, coeff2);
        }
      }
    }
    else if (potential_name_ == "custom_potential")
    {
      const double A = N_ + Z_;
      const double com_coeff = Lawson / A;
      {
        JT::OneBodyOperator CoM1("CoMNumberOp", hw_, Nmax_, valenceShell_,
                                 maxShell_, HO_labels_, gelfand_labels_);
        merge_piece(CoM1.expand(), /*drop_upper=*/true, com_coeff);
      }
      {
        JT::OneBodyOperator V1(name_, hw_, Nmax_, valenceShell_, maxShell_,
                               HO_labels_, gelfand_labels_);
        merge_piece(V1.expand(), /*drop_upper=*/true, 1.0);
      }
      {
        JT::TwoBodyOperator CoM2("CoMNumberOp", hw_, Nmax_, valenceShell_,
                                 maxShell_, HO_labels_, gelfand_labels_);
        merge_piece(CoM2.expand(), /*drop_upper=*/true, com_coeff);
      }
      {
        JT::TwoBodyOperator V2(name_, hw_, Nmax_, valenceShell_, maxShell_,
                               HO_labels_, gelfand_labels_);
        merge_piece(V2.expand(), /*drop_upper=*/true, 1.0);
      }
    }
    else // Hamiltonian with known potential
    {
      // For Hamiltonian-type operators, the matrix is computed only in
      // the lower triangle (bra_id >= ket_id, hence bra_dist_id >= ket_dist_id).
      // Because ManyNucleonBasis orders distributions by (Nhw, lexicographic
      // shell occupancy), any tensor with shift_quanta() < 0 or
      // (shift_quanta() == 0 && shift_dist_dir() < 0) can only connect
      // bra_dist_id < ket_dist_id and never contributes to the lower triangle.
      //
      // Each operator component is loaded, filtered, merged, and destroyed in
      // its own scope so peak memory stays bounded to one raw component + the
      // merged ShareGammas table instead of all five raw vectors at once.
      const double A = N_ + Z_;
      const double com_coeff = Lawson / A;
      const double ke1_coeff = (A - 1.0) / A;
      const double ke2_coeff = 1.0 / A;

      {
        JT::OneBodyOperator CoM1("CoMNumberOp", hw_, Nmax_, valenceShell_,
                                 maxShell_, HO_labels_, gelfand_labels_);
        merge_piece(CoM1.expand(), /*drop_upper=*/true, com_coeff);
      }
      {
        JT::OneBodyOperator KE1("Kinetic", hw_, Nmax_, valenceShell_, maxShell_,
                                HO_labels_, gelfand_labels_);
        merge_piece(KE1.expand(), /*drop_upper=*/true, ke1_coeff);
      }
      {
        JT::TwoBodyOperator CoM2("CoMNumberOp", hw_, Nmax_, valenceShell_,
                                 maxShell_, HO_labels_, gelfand_labels_);
        merge_piece(CoM2.expand(), /*drop_upper=*/true, com_coeff);
      }
      {
        JT::TwoBodyOperator KE2("Kinetic", hw_, Nmax_, valenceShell_, maxShell_,
                                HO_labels_, gelfand_labels_);
        merge_piece(KE2.expand(), /*drop_upper=*/true, ke2_coeff);
      }
      {
        JT::TwoBodyOperator NN(potential_name_, hw_, Nmax_, valenceShell_,
                               maxShell_, HO_labels_, gelfand_labels_);
        merge_piece(NN.expand(), /*drop_upper=*/true, 1.0);
      }
    }

    gindex.clear();
    for (auto& t : tensors) t.shrink_to_fit();
    tensors.shrink_to_fit();
    return tensors;
  }

} // namespace JT
