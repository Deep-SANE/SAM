#include <array>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

#include <convert.h>
#include <ND.h>

#include <U3_U9Coeffs.h>
#include <U4_U9Coeffs.h>

#include <RME.h>
#include <sam.h>
#include <U3xU4irrep.h>
#include <U3xU4MultiShellTensors.h>
#include <U3xU4MultiShellTensorsRME_contract.h>
#include <U3xU4MultiShellTensorsRME_u9cache.h>

#define FRONT_CREATE // same as lsu3shell
//#define REAR_CREATE

namespace U3xU4
{
  // Adaptation from lsu3shell
  static int8_t uncoupling_phase(const U3xU4::SingleShellTensors& Gammas,
                                 const ManyNucleonBasis::Irrep& bra,
                                 const ManyNucleonBasis::Irrep& ket)
  {
    if (bra.omega.empty())
      return 1;

    int G1 = Gammas[0].num_ads() + Gammas[0].num_ats(),
        G2 = Gammas[1].num_ads() + Gammas[1].num_ats(),
        g1_ket = ket.gamma[0].particles(), g2_ket = ket.gamma[1].particles(),
        g1_bra = bra.gamma[0].particles(), g2_bra = bra.gamma[1].particles();

#ifdef FRONT_CREATE
    int phi = g1_ket * G2 + g2_bra * (G1 + g1_ket + g1_bra);
    int8_t phase = (phi % 2 == 0) ? 1 : -1;
#endif
#ifdef REAR_CREATE
    int phi = g2_bra * G1 + g1_ket * (G2 + g2_ket + g2_bra);
    int8_t phase = (phi % 2 == 0) ? 1 : -1;
#endif

    for (size_t i = 2; i < bra.gamma.size(); i++)
    {
      g1_bra += g2_bra;
      G1 += G2;
      g1_ket += g2_ket;

      g2_bra = bra.gamma[i].particles();
      G2 = Gammas[i].num_ads() + Gammas[i].num_ats();
      g2_ket = ket.gamma[i].particles();

#ifdef FRONT_CREATE
      int phi = g1_ket * G2 + g2_bra * (G1 + g1_ket + g1_bra);
      phase *= (phi % 2 == 0) ? 1 : -1;
#endif
#ifdef REAR_CREATE
      int phi = g2_bra * G1 + g1_ket * (G2 + g2_ket + g2_bra);
      phase *= (phi % 2 == 0) ? 1 : -1;
#endif
    }

    assert((phase == 1) || (phase == -1));

    return phase;
  }

  bool MultiShellTensor::RME_exist(const ManyNucleonBasis::Irrep& bra,
                                   const ManyNucleonBasis::Irrep& ket) const
  {
    // (1) everything must already be unified:

    assert(bra.gamma.size() == ket.gamma.size());
    assert(Gammas_.size() == ket.gamma.size());

    assert(bra.omega.size() == ket.omega.size());
    assert(Omegas_.size() == bra.omega.size());

    assert(ket.gamma.size() == ket.omega.size() + 1);

    // (2) check if ALL single-shell RMEs exist 
    // AND if ALL recoupling coefficients exist

    for (size_t k = 0; k < ket.gamma.size(); k++)
    {
      const U3xU4::SingleShellTensor& T = Gammas_[k];
      const auto& f = bra.gamma[k];
      const auto& i = ket.gamma[k];

      // check unified shells:
      assert(T.shell() == f.shell());
      assert(T.shell() == i.shell());

      // if one of them doesn't exist, it returns immediately
      if (T.RME_exist(f, i) == false) return false;

      if (k > 0)
      {
        if (u3::Rho(ket.omega[k - 1].u3(), 
                    Omegas_[k - 1].u3(), 
                    bra.omega[k - 1].u3()) == 0)
          return false;

        if (u4::Eta(ket.omega[k - 1].u4(), 
                    Omegas_[k - 1].u4(),
                    bra.omega[k - 1].u4()) == 0)
          return false;
      }
    }

    // std::cout << "Multi-shell RME exists" << std::endl;
    return true;
  }

  sam::RME MultiShellTensor::RME(const ManyNucleonBasis::Irrep& bra,
                                 const ManyNucleonBasis::Irrep& ket) const
  {
    // (1) check if RMEs exist

    if (RME_exist(bra, ket) == false) return {};

    // (2) calculate phase:

    auto phase = uncoupling_phase(Gammas_, bra, ket);

    // (3) calculate RMEs:

    sam::RME RMEsL; // left part

    for (size_t k = 0; k < ket.gamma.size(); k++)
    {
      // (I) next single-shell RMEs:

      const U3xU4::SingleShellTensor& T = Gammas_[k];
      const auto& f = bra.gamma[k];
      const auto& i = ket.gamma[k];

      // check unified shells:
      // assert(T.shell() == f.shell());
      // assert(T.shell() == i.shell());

      //std::size_t rhomax_temp, etamax_temp; // multi for Wigner-Eckart theorem
      //auto RMEsR = T.RME(f, i, rhomax_temp, etamax_temp); // right part
      auto RMEsR = T.RME(f, i);
      if (RMEsR.empty()) return {};

      // nothing more to do in first iteration:
      if (k == 0)
      {
        RMEsL = std::move(RMEsR);
        continue;
      }

      // (II) 9-recoupling coefficients:

      const U3xU4::irrep& A =
          (k > 1) ? ket.omega[k - 2].u3u4() : ket.gamma[0].u3u4();
      const U3xU4::irrep& B = 
          (k > 1) ? Omegas_[k - 2].u3u4() : Gammas_[0].u3u4();
      const U3xU4::irrep& AB =
          (k > 1) ? bra.omega[k - 2].u3u4() : bra.gamma[0].u3u4();

      const U3xU4::irrep& C = i;
      const U3xU4::irrep& D = T;
      const U3xU4::irrep& CD = f;

      const U3xU4::irrep& AC = ket.omega[k - 1];
      const U3xU4::irrep& BD = Omegas_[k - 1];
      const U3xU4::irrep& ABCD = bra.omega[k - 1];

      // 9-U(3) recoupling coefficients:

      auto rhoACmax = ket.omega[k - 1].rhomax();
      auto rhoBDmax = Omegas_[k - 1].rhomax();
      auto rhoABCDmax = bra.omega[k - 1].rhomax();
      auto rhoABmax = RMEsL.rhomax();
      auto rhoCDmax = RMEsR.rhomax();
      auto rhoACBDmax = u3::Rho(AC.u3(), BD.u3(), ABCD.u3());

      /*
      if (rhoACmax == 0 || rhoBDmax == 0 || rhoABCDmax == 0 ||
          rhoABmax == 0 || rhoCDmax == 0 || rhoACBDmax == 0)
        return {};
      */

      const auto U3U9 =
          u3::u3u9db().get_U3U9(A.u3(), B.u3(), C.u3(), D.u3(), AB.u3(), CD.u3(),
                              AC.u3(), BD.u3(), ABCD.u3(), rhoACmax, rhoBDmax,
                              rhoABCDmax, rhoABmax, rhoCDmax, rhoACBDmax);

      if (U3U9.empty())
        return {};

      // 9-U(4) recoupling coefficients:

      auto etaACmax = ket.omega[k - 1].etamax();
      auto etaBDmax = Omegas_[k - 1].etamax();
      auto etaABCDmax = bra.omega[k - 1].etamax();
      auto etaABmax = RMEsL.etamax();
      auto etaCDmax = RMEsR.etamax();
      auto etaACBDmax = u4::Eta(AC.u4(), BD.u4(), ABCD.u4());

      /*
      if (etaACmax == 0 || etaBDmax == 0 || etaABCDmax == 0 ||
          etaABmax == 0 || etaCDmax == 0 || etaACBDmax == 0)
        return {};
      */

      const auto U4U9 =
          u4::u4u9db().get_U4U9(A.u4(), B.u4(), C.u4(), D.u4(), AB.u4(), CD.u4(),
                              AC.u4(), BD.u4(), ABCD.u4(), etaACmax, etaBDmax,
                              etaABCDmax, etaABmax, etaCDmax, etaACBDmax);

      if (U4U9.empty())
        return {};

      // (III) combine RMEsL, RMEsR, U3U9coeff, and U4U9coeff into RMEs:

      // multiplicities for calculated RMEs:
      utils::NDIndex14 ndi_res;
      //std::cout << "Start adding dimensions" << std::endl;
      ndi_res.add_dimensions(RMEsL.afmax(), RMEsR.afmax(), rhoABCDmax,
                             etaABCDmax, RMEsL.aimax(), RMEsR.aimax(), rhoACmax,
                             etaACmax, RMEsL.a0max(), RMEsR.a0max(), rhoBDmax,
                             etaBDmax, rhoACBDmax, etaACBDmax);
      //std::cout << "Finish adding dimensions" << std::endl;
      size_t n = ndi_res.cardinality();

      std::vector<double> rmes(n);

      for (size_t j = 0; j < n; j++)
      {
        std::array<size_t, 14> multi_res;
        ndi_res.to_multi(j, multi_res);

        auto rhoAC = multi_res[6];
        auto rhoBD = multi_res[10];
        auto rhoABCD = multi_res[2];
        auto rhoACBD = multi_res[12];

        auto etaAC = multi_res[7];
        auto etaBD = multi_res[11];
        auto etaABCD = multi_res[3];
        auto etaACBD = multi_res[13];

        auto aLf = multi_res[0];
        auto aLi = multi_res[4];
        auto aL0 = multi_res[8];

        auto aRf = multi_res[1];
        auto aRi = multi_res[5];
        auto aR0 = multi_res[9];

        for (size_t rhoAB = 0; rhoAB < rhoABmax; rhoAB++)
          for (size_t rhoCD = 0; rhoCD < rhoCDmax; rhoCD++)
          {
            auto u3u9 = U3U9(rhoAC, rhoBD, rhoABCD, rhoAB, rhoCD, rhoACBD);

            for (size_t etaAB = 0; etaAB < etaABmax; etaAB++)
              for (size_t etaCD = 0; etaCD < etaCDmax; etaCD++)
              {
                auto u4u9 = U4U9(etaAC, etaBD, etaABCD, etaAB, etaCD, etaACBD);
                auto rmeL = RMEsL(aLf, aLi, aL0, rhoAB, etaAB);
                auto rmeR = RMEsR(aRf, aRi, aR0, rhoCD, etaCD);

                rmes[j] += u3u9 * u4u9 * rmeL * rmeR;
              }
          }
      }

      // resolve multiplicities of resulting RMEs:

      size_t af_max = ndi_res.dimension(0) * ndi_res.dimension(1) *
                      ndi_res.dimension(2) * ndi_res.dimension(3);
      size_t ai_max = ndi_res.dimension(4) * ndi_res.dimension(5) *
                      ndi_res.dimension(6) * ndi_res.dimension(7);
      size_t a0_max = ndi_res.dimension(8) * ndi_res.dimension(9) *
                      ndi_res.dimension(10) * ndi_res.dimension(11);

      RMEsL = {std::move(rmes),
               af_max,
               ai_max,
               a0_max,
               static_cast<size_t>(rhoACBDmax),
               static_cast<size_t>(etaACBDmax)};
    }

    // check multiplicities:
    assert(RMEsL.afmax() == alphamax(bra.gamma, bra.omega));
    assert(RMEsL.aimax() == alphamax(ket.gamma, ket.omega));
    assert(RMEsL.a0max() == alphamax(Gammas_, Omegas_));

    // apply phase factor:
    RMEsL.phase(phase);

    return RMEsL;
  }

  sam::RME MultiShellTensor::RME(const ManyNucleonBasis::Irrep& bra,
                                 const ManyNucleonBasis::Irrep& ket,
                                 const U3xU4::Table_gelfand& labels) const
  {
    // (1) check if RMEs exist

    if (RME_exist(bra, ket) == false) return {};

    // (2) calculate phase:

    auto phase = uncoupling_phase(Gammas_, bra, ket);

    // (3) calculate RMEs:
    U3xU4::RME_db RMEdb;

    sam::RME RMEsL; // left part

    for (size_t k = 0; k < ket.gamma.size(); k++)
    {
      // (I) next single-shell RMEs:

      const U3xU4::SingleShellTensor& T = Gammas_[k];
      const auto& f = bra.gamma[k];
      const auto& i = ket.gamma[k];

      // check unified shells:
      // assert(T.shell() == f.shell());
      // assert(T.shell() == i.shell());

      // std::size_t rhomax_temp, etamax_temp; // multi for Wigner-Eckart theorem
      // auto RMEsR = T.RME(f, i, rhomax_temp, etamax_temp); // right part
      // auto RMEsR = T.RME(f, i, labels);
      auto RMEsR = RMEdb.get(T, f, i, labels);
      if (RMEsR.empty()) return {};

      // nothing more to do in first iteration:
      if (k == 0)
      {
        RMEsL = std::move(RMEsR);
        continue;
      }

      // (II) 9-recoupling coefficients:

      const U3xU4::irrep& A =
          (k > 1) ? ket.omega[k - 2].u3u4() : ket.gamma[0].u3u4();
      const U3xU4::irrep& B = 
          (k > 1) ? Omegas_[k - 2].u3u4() : Gammas_[0].u3u4();
      const U3xU4::irrep& AB =
          (k > 1) ? bra.omega[k - 2].u3u4() : bra.gamma[0].u3u4();

      const U3xU4::irrep& C = i;
      const U3xU4::irrep& D = T;
      const U3xU4::irrep& CD = f;

      const U3xU4::irrep& AC = ket.omega[k - 1];
      const U3xU4::irrep& BD = Omegas_[k - 1];
      const U3xU4::irrep& ABCD = bra.omega[k - 1];

      // 9-U(3) recoupling coefficients:

      auto rhoACmax = ket.omega[k - 1].rhomax();
      auto rhoBDmax = Omegas_[k - 1].rhomax();
      auto rhoABCDmax = bra.omega[k - 1].rhomax();
      auto rhoABmax = RMEsL.rhomax();
      auto rhoCDmax = RMEsR.rhomax();
      auto rhoACBDmax = u3::Rho(AC.u3(), BD.u3(), ABCD.u3());

      /*
      if (rhoACmax == 0 || rhoBDmax == 0 || rhoABCDmax == 0 ||
          rhoABmax == 0 || rhoCDmax == 0 || rhoACBDmax == 0)
        return {};
      */

      const auto U3U9 =
          u3::u3u9db().get_U3U9(A.u3(), B.u3(), C.u3(), D.u3(), AB.u3(), CD.u3(),
                              AC.u3(), BD.u3(), ABCD.u3(), rhoACmax, rhoBDmax,
                              rhoABCDmax, rhoABmax, rhoCDmax, rhoACBDmax);

      if (U3U9.empty())
        return {};

      // 9-U(4) recoupling coefficients:

      auto etaACmax = ket.omega[k - 1].etamax();
      auto etaBDmax = Omegas_[k - 1].etamax();
      auto etaABCDmax = bra.omega[k - 1].etamax();
      auto etaABmax = RMEsL.etamax();
      auto etaCDmax = RMEsR.etamax();
      auto etaACBDmax = u4::Eta(AC.u4(), BD.u4(), ABCD.u4());

      /*
      if (etaACmax == 0 || etaBDmax == 0 || etaABCDmax == 0 ||
          etaABmax == 0 || etaCDmax == 0 || etaACBDmax == 0)
        return {};
      */

      const auto U4U9 =
          u4::u4u9db().get_U4U9(A.u4(), B.u4(), C.u4(), D.u4(), AB.u4(), CD.u4(),
                              AC.u4(), BD.u4(), ABCD.u4(), etaACmax, etaBDmax,
                              etaABCDmax, etaABmax, etaCDmax, etaACBDmax);

      if (U4U9.empty())
        return {};

      // (III) combine RMEsL, RMEsR, U3U9coeff, and U4U9coeff into RMEs:

      // multiplicities for calculated RMEs:
      utils::NDIndex14 ndi_res;
      //std::cout << "Start adding dimensions" << std::endl;
      ndi_res.add_dimensions(RMEsL.afmax(), RMEsR.afmax(), rhoABCDmax,
                             etaABCDmax, RMEsL.aimax(), RMEsR.aimax(), rhoACmax,
                             etaACmax, RMEsL.a0max(), RMEsR.a0max(), rhoBDmax,
                             etaBDmax, rhoACBDmax, etaACBDmax);
      //std::cout << "Finish adding dimensions" << std::endl;
      size_t n = ndi_res.cardinality();

      std::vector<double> rmes(n);

      for (size_t j = 0; j < n; j++)
      {
        std::array<size_t, 14> multi_res;
        ndi_res.to_multi(j, multi_res);

        auto rhoAC = multi_res[6];
        auto rhoBD = multi_res[10];
        auto rhoABCD = multi_res[2];
        auto rhoACBD = multi_res[12];

        auto etaAC = multi_res[7];
        auto etaBD = multi_res[11];
        auto etaABCD = multi_res[3];
        auto etaACBD = multi_res[13];

        auto aLf = multi_res[0];
        auto aLi = multi_res[4];
        auto aL0 = multi_res[8];

        auto aRf = multi_res[1];
        auto aRi = multi_res[5];
        auto aR0 = multi_res[9];

        for (size_t rhoAB = 0; rhoAB < rhoABmax; rhoAB++)
          for (size_t rhoCD = 0; rhoCD < rhoCDmax; rhoCD++)
          {
            auto u3u9 = U3U9(rhoAC, rhoBD, rhoABCD, rhoAB, rhoCD, rhoACBD);

            for (size_t etaAB = 0; etaAB < etaABmax; etaAB++)
              for (size_t etaCD = 0; etaCD < etaCDmax; etaCD++)
              {
                auto u4u9 = U4U9(etaAC, etaBD, etaABCD, etaAB, etaCD, etaACBD);
                auto rmeL = RMEsL(aLf, aLi, aL0, rhoAB, etaAB);
                auto rmeR = RMEsR(aRf, aRi, aR0, rhoCD, etaCD);

                rmes[j] += u3u9 * u4u9 * rmeL * rmeR;
              }
          }
      }

      // resolve multiplicities of resulting RMEs:

      size_t af_max = ndi_res.dimension(0) * ndi_res.dimension(1) *
                      ndi_res.dimension(2) * ndi_res.dimension(3);
      size_t ai_max = ndi_res.dimension(4) * ndi_res.dimension(5) *
                      ndi_res.dimension(6) * ndi_res.dimension(7);
      size_t a0_max = ndi_res.dimension(8) * ndi_res.dimension(9) *
                      ndi_res.dimension(10) * ndi_res.dimension(11);

      RMEsL = {std::move(rmes),
               af_max,
               ai_max,
               a0_max,
               static_cast<size_t>(rhoACBDmax),
               static_cast<size_t>(etaACBDmax)};
    }

    // check multiplicities:
    assert(RMEsL.afmax() == alphamax(bra.gamma, bra.omega));
    assert(RMEsL.aimax() == alphamax(ket.gamma, ket.omega));
    assert(RMEsL.a0max() == alphamax(Gammas_, Omegas_));

    // apply phase factor:
    RMEsL.phase(phase);
/*
    if (RMEsL.empty())
    {
      std::cout << "Ket: ";
      for (const auto& g : ket.gamma) std::cout << g << "\t";
      std::cout << "\n";
      for (const auto& o : ket.omega) std::cout << "\t" << o;

      std::cout << "\nBra: ";
      for (const auto& g : bra.gamma) std::cout << g << "\t";
      std::cout << "\n";
      for (const auto& o : bra.omega) std::cout << "\t" << o;

      std::cout << "\nTensor: " << *this << std::endl;
    }
*/
    return RMEsL;
  }

  std::vector<sam::RME> MultiShellTensor_ShareGammas_phys::RME(
                                 const ManyNucleonBasis::Irrep& bra,
                                 const ManyNucleonBasis::Irrep& ket,
                                 const U3xU4::Table_gelfand& labels,
                                 U3xU4::RME_db& RMEdb) const
  {
    assert(bra.gamma.size() == ket.gamma.size());
    assert(Gammas_.size() == ket.gamma.size());
    assert(bra.omega.size() == ket.omega.size());
    assert(ket.gamma.size() == ket.omega.size() + 1);

    const size_t ns = ket.gamma.size();
    const auto phase = uncoupling_phase(Gammas_, bra, ket);

    thread_local std::vector<RmeStepBuf> single_bufs;
    thread_local std::vector<RmeStepBuf> prefix_bufs;
    thread_local rme_detail::RmeContractWorkspace ws;
    thread_local uint64_t tl_epoch = 0;
    const uint64_t ep = u9_cache_epoch();
    if (tl_epoch != ep)
    {
      std::vector<RmeStepBuf>{}.swap(single_bufs);
      std::vector<RmeStepBuf>{}.swap(prefix_bufs);
      ws.clear();
      tl_epoch = ep;
    }
    if (single_bufs.size() < ns) single_bufs.resize(ns);
    if (prefix_bufs.size() < ns) prefix_bufs.resize(ns);
    std::vector<RmeStepView> single_views(ns);

    auto get_single = [&](size_t k) -> RmeStepView
    {
      if (!single_views[k].populated())
      {
        const auto& T = Gammas_[k];
        const auto& f = bra.gamma[k];
        const auto& i = ket.gamma[k];
        const int A_f = f.particles();
        const int A_i = i.particles();
        const bool special =
            T.identity() || (A_i == 0 && (A_f == 1 || A_f == 2)) ||
            (A_f == 0 && (A_i == 1 || A_i == 2));
        if (special)
        {
          auto rme = RMEdb.get(T, f, i, labels);
          assert(!rme.empty());
          auto& sb = single_bufs[k];
          sb.af = rme.afmax();
          sb.ai = rme.aimax();
          sb.a0 = rme.a0max();
          sb.rho = rme.rhomax();
          sb.eta = rme.etamax();
          sb.data.assign(rme.data().begin(), rme.data().end());
          single_views[k] = sb;
        }
        else
        {
          const RmeDataView v = RMEdb.get_view(T, f, i, labels);
          assert(!v.empty());
          single_views[k] = {v.data,
                             static_cast<uint32_t>(v.af),
                             static_cast<uint32_t>(v.ai),
                             static_cast<uint32_t>(v.a0),
                             static_cast<uint32_t>(v.rho),
                             static_cast<uint32_t>(v.eta),
                             static_cast<uint8_t>(
                                 RmeStepView::kPopulated |
                                 (v.is_zero ? RmeStepView::kZero : 0u))};
        }
      }
      return single_views[k];
    };

    std::vector<sam::RME> RMEs;
    RMEs.reserve(Omegas_LLSSTTstrengths_.size());

    const size_t bra_amax = alphamax(bra.gamma, bra.omega);
    const size_t ket_amax = alphamax(ket.gamma, ket.omega);
    auto make_zero_rme = [&](const auto& Omegas_) -> sam::RME
    {
      const size_t a0 = alphamax(Gammas_, Omegas_);
      const auto& last_b =
          bra.omega.empty() ? bra.gamma[0].u3u4() : bra.omega.back().u3u4();
      const auto& last_k =
          ket.omega.empty() ? ket.gamma[0].u3u4() : ket.omega.back().u3u4();
      const auto& last_o =
          Omegas_.empty() ? Gammas_[0].u3u4() : Omegas_.back().u3u4();
      const size_t rho =
          static_cast<size_t>(u3::Rho(last_k.u3(), last_o.u3(), last_b.u3()));
      const size_t eta =
          static_cast<size_t>(u4::Eta(last_k.u4(), last_o.u4(), last_b.u4()));
      return sam::RME(std::vector<double>(bra_amax * ket_amax * a0 * rho * eta,
                                          0.0),
                      bra_amax, ket_amax, a0, rho, eta);
    };

    bool any_single_zero = false;
    for (size_t k = 0; k < ns; ++k)
    {
      if (Gammas_[k].identity()) continue;
      if (get_single(k).is_zero())
      {
        any_single_zero = true;
        break;
      }
    }
    if (any_single_zero)
    {
      for (const auto& [Omegas_, LLSSTTstrengths_] : Omegas_LLSSTTstrengths_)
      {
        assert(bra.omega.size() == Omegas_.size());
        RMEs.emplace_back(make_zero_rme(Omegas_));
      }
      ws.maybe_shrink();
      for (auto& b : single_bufs) b.maybe_shrink();
      for (auto& b : prefix_bufs) b.maybe_shrink();
      return RMEs;
    }

    for (const auto& [Omegas_, LLSSTTstrengths_] : Omegas_LLSSTTstrengths_)
    {
      assert(bra.omega.size() == Omegas_.size());

      const RmeStepView s0 = get_single(0);
      bool zero_branch = false;

      for (size_t k = 1; k < ns; k++)
      {
        const RmeStepView RMEsR = get_single(k);
        const RmeStepView RMEsL =
            (k == 1) ? s0 : RmeStepView(prefix_bufs[k - 1]);

        const U3xU4::irrep& A =
            (k > 1) ? ket.omega[k - 2].u3u4() : ket.gamma[0].u3u4();
        const U3xU4::irrep& B =
            (k > 1) ? Omegas_[k - 2].u3u4() : Gammas_[0].u3u4();
        const U3xU4::irrep& AB =
            (k > 1) ? bra.omega[k - 2].u3u4() : bra.gamma[0].u3u4();

        const U3xU4::irrep& C = ket.gamma[k];
        const U3xU4::irrep& D = Gammas_[k];
        const U3xU4::irrep& CD = bra.gamma[k];

        const U3xU4::irrep& AC = ket.omega[k - 1];
        const U3xU4::irrep& BD = Omegas_[k - 1];
        const U3xU4::irrep& ABCD = bra.omega[k - 1];

        const int rhoACmax = ket.omega[k - 1].rhomax();
        const int rhoBDmax = Omegas_[k - 1].rhomax();
        const int rhoABCDmax = bra.omega[k - 1].rhomax();
        const int rhoABmax = static_cast<int>(RMEsL.rho);
        const int rhoCDmax = static_cast<int>(RMEsR.rho);
        const int rhoACBDmax = u3::Rho(AC.u3(), BD.u3(), ABCD.u3());

        const double* u3_ptr = rme_detail::fetch_U3U9(
            A.u3(), B.u3(), C.u3(), D.u3(), AB.u3(), CD.u3(),
            AC.u3(), BD.u3(), ABCD.u3(), rhoACmax, rhoBDmax,
            rhoABCDmax, rhoABmax, rhoCDmax, rhoACBDmax);
        if (u3_ptr == nullptr)
        {
          zero_branch = true;
          break;
        }

        const int etaACmax = ket.omega[k - 1].etamax();
        const int etaBDmax = Omegas_[k - 1].etamax();
        const int etaABCDmax = bra.omega[k - 1].etamax();
        const int etaABmax = static_cast<int>(RMEsL.eta);
        const int etaCDmax = static_cast<int>(RMEsR.eta);
        const int etaACBDmax = u4::Eta(AC.u4(), BD.u4(), ABCD.u4());

        const double* u4_ptr = rme_detail::fetch_U4U9(
            A.u4(), B.u4(), C.u4(), D.u4(), AB.u4(), CD.u4(),
            AC.u4(), BD.u4(), ABCD.u4(), etaACmax, etaBDmax,
            etaABCDmax, etaABmax, etaCDmax, etaACBDmax);
        if (u4_ptr == nullptr)
        {
          zero_branch = true;
          break;
        }

        rme_detail::contract_rme_step(
            RMEsL, RMEsR, u3_ptr, u4_ptr,
            static_cast<size_t>(rhoACmax), static_cast<size_t>(rhoBDmax),
            static_cast<size_t>(rhoABCDmax), static_cast<size_t>(rhoACBDmax),
            static_cast<size_t>(etaACmax), static_cast<size_t>(etaBDmax),
            static_cast<size_t>(etaABCDmax), static_cast<size_t>(etaACBDmax),
            ws, prefix_bufs[k]);
      }

      if (zero_branch)
      {
        RMEs.emplace_back(make_zero_rme(Omegas_));
        continue;
      }

      const RmeStepView fin =
          (ns == 1) ? s0 : RmeStepView(prefix_bufs[ns - 1]);
      assert(fin.af == bra_amax);
      assert(fin.ai == ket_amax);
      assert(fin.a0 == alphamax(Gammas_, Omegas_));

      const size_t n_fin = fin.len();
      std::vector<double> rmes_out(n_fin);
      if (phase == -1)
        for (size_t i = 0; i < n_fin; ++i) rmes_out[i] = -fin.data[i];
      else
        std::memcpy(rmes_out.data(), fin.data, n_fin * sizeof(double));
      RMEs.emplace_back(std::move(rmes_out), fin.af, fin.ai, fin.a0,
                        fin.rho, fin.eta);
    }

    ws.maybe_shrink();
    for (auto& b : single_bufs) b.maybe_shrink();
    for (auto& b : prefix_bufs) b.maybe_shrink();

    return RMEs;
  }

} // namespace U3xU4
