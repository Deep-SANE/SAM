#pragma once

#include <cstdint>
#include <vector>

#include <GlobalConstants.h>

namespace HO
{
  /////////////// DETERMINING VALENCE SHELL ///////////////
  int valenceShell(int A);

  // Lowest HO configuration of Z protons and N neutrons, each species filled
  // on its own, (n+1)(n+2) per shell: element n is the number of nucleons
  // (protons + neutrons) in shell n. It is the reference of Nmax: its total
  // quanta are the 0hw quanta, its last shell the valence shell.
  std::vector<int> lowestConfiguration(int Z, int N);

  // Highest shell occupied in lowestConfiguration(Z, N).
  int valenceShell(int Z, int N);

  // Total HO quanta of lowestConfiguration(Z, N): the 0hw quanta. Two nuclei
  // whose spaces must hold the same quanta (e.g. the initial and final nuclei
  // of a beta decay) need Nmax that differ by the difference of these.
  int quanta0hw(int Z, int N);

  /////////////// DETERMINING OSCILLATOR STRENGTH ///////////////
  
  // mmt = 1 for neutron, -1 for proton
  double oscilatorLength2(int hw, int mmt); // squared
  double oscilatorLength(int hw, int mmt);

  /////////////// RME OF BOSON OPERATORS ///////////////

  // < na lla || b+ || nb llb >
  double bosonCreatorRME(int na, int lla, int nb, int llb);

  // < na lla jja || b+ || nb llb jjb >
  double bosonCreatorRME(int na, int lla, int jja, 
    int nb, int llb, int jjb);

  // < na lla || b- || nb llb >
  double bosonAnnihilatorRME(int na, int lla, int nb, int llb);

  // < na lla jja || b- || nb llb jjb >
  double bosonAnnihilatorRME(int na, int lla, int jja, 
    int nb, int llb, int jjb);

  /////////////// RME OF POSITION & MOMENTUM OPERATORS ///////////////

  // mmt = 1 for neutron, -1 for proton

  // < na lla || r || nb llb >
  double rRME(int hw, int na, int lla, int nb, int llb, int mmt);

  // < na lla jja || r || nb llb jjb >
  double rRME(int hw, int na, int lla, int jja, 
    int nb, int llb, int jjb, int mmt);

  // < na lla || p || nb llb > defined without i
  double pRME(int hw, int na, int lla, int nb, int llb, int mmt);

  // < na lla jja || p || nb llb jjb > defined without i
  double pRME(int hw, int na, int lla, int jja, 
    int nb, int llb, int jjb, int mmt);
} // namespace HO
