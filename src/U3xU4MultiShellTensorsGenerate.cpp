#include <U3xU4MultiShellTensors.h>

namespace U3xU4
{
  namespace
  {
    void generate_multishell_dfs(
        const std::vector<U3xU4::SingleShellTensors>& Tadat_lists,
        size_t depth,
        U3xU4::SingleShellTensors& Tadat_choices,
        U3xU4::irreps& coupled_irreps,
        std::vector<int>& rhomax_list,
        std::vector<int>& etamax_list,
        std::vector<CouplingPath>& all_results)
    {
      if (depth == Tadat_lists.size())
      {
        U3xU4::OmegaElements coupling_data;
        coupling_data.reserve(coupled_irreps.size());
        for (size_t i = 0; i < coupled_irreps.size(); ++i)
          coupling_data.emplace_back(rhomax_list[i], coupled_irreps[i].u3(),
                                     etamax_list[i], coupled_irreps[i].u4());

        all_results.emplace_back(Tadat_choices, std::move(coupling_data));
        return;
      }

      const auto& current_list = Tadat_lists[depth];

      if (Tadat_choices.empty())
      {
        for (const auto& Tadat : current_list)
        {
          Tadat_choices.push_back(Tadat);
          generate_multishell_dfs(Tadat_lists, depth + 1, Tadat_choices,
                                  coupled_irreps, rhomax_list, etamax_list,
                                  all_results);
          Tadat_choices.pop_back();
        }
      }
      else
      {
        for (const auto& Tadat : current_list)
        {
          const U3xU4::irrep prev_irrep = coupled_irreps.empty()
                                              ? Tadat_choices.back().T()
                                              : coupled_irreps.back();
          const int prev_rhomax = rhomax_list.empty()
                                      ? Tadat_choices.back().rho0max()
                                      : rhomax_list.back();
          const int prev_etamax = etamax_list.empty()
                                      ? Tadat_choices.back().eta0max()
                                      : etamax_list.back();

          auto [new_irreps, rhomaxs, etamaxs] =
              U3xU4::decomposition(prev_irrep, Tadat.T());

          Tadat_choices.push_back(Tadat);
          for (size_t i = 0; i < new_irreps.size(); i++)
          {
            coupled_irreps.push_back(new_irreps[i]);
            rhomax_list.push_back(prev_rhomax * rhomaxs[i]);
            etamax_list.push_back(prev_etamax * etamaxs[i]);

            generate_multishell_dfs(Tadat_lists, depth + 1, Tadat_choices,
                                    coupled_irreps, rhomax_list, etamax_list,
                                    all_results);

            coupled_irreps.pop_back();
            rhomax_list.pop_back();
            etamax_list.pop_back();
          }
          Tadat_choices.pop_back();
        }
      }
    }
  } // namespace

  void GenerateMultiShellTensors(
      const std::vector<U3xU4::SingleShellTensors>&
                                        Tadat_lists,// list of lists of Tadat
      size_t depth,                                 // recursion depth
      U3xU4::SingleShellTensors Tadat_choices,      // current choices
      U3xU4::irreps coupled_irreps,                 // current coupled irreps
      std::vector<int> rhomax_list,                 // rhomax values
      std::vector<int> etamax_list,                 // etamax values
      std::vector<CouplingPath>& all_results)       // final results
  {
    const size_t n = Tadat_lists.size();
    Tadat_choices.reserve(n);
    if (n > 1)
    {
      coupled_irreps.reserve(n - 1);
      rhomax_list.reserve(n - 1);
      etamax_list.reserve(n - 1);
    }
    generate_multishell_dfs(Tadat_lists, depth, Tadat_choices, coupled_irreps,
                            rhomax_list, etamax_list, all_results);
  }
} // namespace U3xU4
