// Dimensions of U3xU4::ManyNucleonBasis for nuclei whose protons and
// neutrons fill different shells.
//
// Nmax counts the HO quanta above the lowest configuration, with protons and
// neutrons each filling their own shells, (n+1)(n+2) per shell. In 14Be
// (Z = 4, N = 10) and 15C (Z = 6, N = 9) the neutrons go beyond the p shell:
//   14Be: protons s^2 p^2, neutrons s^2 p^6 sd^2 -> s^4 p^8 sd^2, Q0 = 12
//   15C:  protons s^2 p^4, neutrons s^2 p^6 sd^1 -> s^4 p^10 sd^1, Q0 = 12
// so the valence shell is sd. Filling the A nucleons 2(n+1)(n+2) per shell
// instead (s^4 p^10 and s^4 p^11, Q0 = 10 and 11) leaves no state with
// T >= |M_T| below Nmax = 2 in 14Be and Nmax = 1 in 15C, and shifts Nmax.
//
// Checked at Nmax = 0, 1, 2 (both parities): the 0hw quanta, the valence
// shell, maxShell = sd + Nmax, and the dimension, which equals that of the
// physical Nmax space counted independently in the M scheme (proton x
// neutron Slater determinants with Q - Q0 <= Nmax of the parity of Nmax,
// dim_J = D(M = J) - D(M = J + 1)).

#include <string>
#include <vector>

#include <sam.h>

#include <U3xU4ManyNucleonBasis.h>

#include "test_helpers.h"

namespace
{
  struct Nucleus
  {
    std::string name;
    int Z, N, JJ;
    int quanta0hw;
    std::vector<size_t> dims; // at Nmax = 0, 1, 2, ...
  };
} // namespace

int main(int argc, char* argv[])
{
  sam::initialize(&argc, &argv);
  test::Suite suite;

  const int sd = 2; // the valence shell of both nuclei

  for (const auto& x : std::vector<Nucleus>{
         {"14Be, J = 0", 4, 10, 0, 12, {18, 288, 3296}},
         {"15C, J = 1/2", 6, 9, 1, 12, {8, 213, 3148}}})
  {
    suite.run(x.name + ": Nmax = 0, 1, 2 from the lowest configuration "
              "(neutrons in sd)", [&]
    {
      test::require(HO::quanta0hw(x.Z, x.N) == x.quanta0hw,
                    "HO::quanta0hw");
      test::require(HO::valenceShell(x.Z, x.N) == sd, "HO::valenceShell");

      for (int Nmax = 0; Nmax < static_cast<int>(x.dims.size()); Nmax++)
      {
        const std::string at = ", Nmax = " + std::to_string(Nmax);
        U3xU4::ManyNucleonBasis basis(x.N, x.Z, Nmax, x.JJ);
        basis.construct();

        test::require(basis.quanta0hw() == x.quanta0hw, "0hw quanta" + at);
        test::require(basis.valenceShell() == sd, "valence shell" + at);
        test::require(basis.maxShell() == sd + Nmax, "maxShell" + at);
        test::require(basis.dim() == x.dims[Nmax],
                      "dimension" + at + ": got " +
                      std::to_string(basis.dim()) + ", expected " +
                      std::to_string(x.dims[Nmax]));
      }
    });
  }

  sam::finalize();
  return suite.result();
}
