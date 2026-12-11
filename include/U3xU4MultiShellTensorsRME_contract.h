#pragma once

// Zero-allocation factored tensor contraction for one multi-shell RME coupling
// step:
//
//   out(aLf, aRf, rABCD, eABCD, aLi, aRi, rAC, eAC, aL0, aR0, rBD, eBD, rACBD, eACBD)
//     = sum_{rAB, rCD, eAB, eCD}
//         L(aLf, aLi, aL0, rAB, eAB) * R(aRf, aRi, aR0, rCD, eCD)
//       * U3(rAC, rBD, rABCD, rAB, rCD, rACBD)
//       * U4(eAC, eBD, eABCD, eAB, eCD, eACBD)
//
// Four specialized paths match the structure of each step:
//   - Path 1: pure scalar 1x1x1x1 (3 multiplies)
//   - Path 2: multiplicity-1 outer product (rAB=rCD=eAB=eCD=1, ~75% of steps)
//   - Path 3: one-sided multiplicity (2-step Tucker GEMM on the nontrivial side)
//   - Path 4: general 4-cycle contraction (3-GEMM factorization, dropping the
//             4-way inner product rAB*rCD*eAB*eCD to pairwise products)

#include <cstddef>
#include <cstring>
#include <vector>

#include <Eigen/Dense>

namespace U3xU4
{
  // Flat reusable buffer holding one intermediate or single-shell RME block.
  struct RmeStepBuf
  {
    std::vector<double> data;
    size_t af = 0, ai = 0, a0 = 0, rho = 0, eta = 0;

    size_t len() const { return af * ai * a0 * rho * eta; }
  };
} // namespace U3xU4

namespace U3xU4::rme_detail
{
  using RowMatXd =
      Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  using RowMatMap = Eigen::Map<RowMatXd>;
  using ConstRowMatMap = Eigen::Map<const RowMatXd>;

  // Row-major C[M x N] = A[M x K] * B[K x N], using Eigen GEMM above a small
  // flop threshold and a direct register loop for tiny matrices.
  inline void matmul_rm(const double* A, const double* B, double* C,
                        size_t M, size_t K, size_t N)
  {
    if (M * K * N >= 128 && M >= 2 && N >= 2 && K >= 2)
    {
      RowMatMap(C, static_cast<Eigen::Index>(M),
                static_cast<Eigen::Index>(N)).noalias() =
          ConstRowMatMap(A, static_cast<Eigen::Index>(M),
                         static_cast<Eigen::Index>(K)) *
          ConstRowMatMap(B, static_cast<Eigen::Index>(K),
                         static_cast<Eigen::Index>(N));
      return;
    }
    for (size_t i = 0; i < M; ++i)
    {
      double* ci = C + i * N;
      const double* ai = A + i * K;
      const double a0 = ai[0];
      const double* b0 = B;
      for (size_t j = 0; j < N; ++j) ci[j] = a0 * b0[j];
      for (size_t k = 1; k < K; ++k)
      {
        const double aik = ai[k];
        const double* bk = B + k * N;
        for (size_t j = 0; j < N; ++j) ci[j] += aik * bk[j];
      }
    }
  }

  // Row-major C[M x N] = A[M x K] * B[N x K]^T.
  inline void matmul_rm_bt(const double* A, const double* B, double* C,
                           size_t M, size_t K, size_t N)
  {
    if (M * K * N >= 128 && M >= 2 && N >= 2 && K >= 2)
    {
      RowMatMap(C, static_cast<Eigen::Index>(M),
                static_cast<Eigen::Index>(N)).noalias() =
          ConstRowMatMap(A, static_cast<Eigen::Index>(M),
                         static_cast<Eigen::Index>(K)) *
          ConstRowMatMap(B, static_cast<Eigen::Index>(N),
                         static_cast<Eigen::Index>(K)).transpose();
      return;
    }
    for (size_t i = 0; i < M; ++i)
    {
      const double* ai = A + i * K;
      double* ci = C + i * N;
      for (size_t j = 0; j < N; ++j)
      {
        const double* bj = B + j * K;
        double s = 0.0;
        for (size_t k = 0; k < K; ++k) s += ai[k] * bj[k];
        ci[j] = s;
      }
    }
  }

  struct RmeContractWorkspace
  {
    std::vector<double> u3_p, u4_p, lp, t1, t1p, t2, ap, bp, c;
  };

  // Shared 2-step Tucker contraction for Path 3 (one-sided multiplicity):
  // contracts S[mS, rS, eS] with U4[e_pre, eS, eACBD] and U3[r_pre, rS, rACBD]
  // into ws.c[mS, nU4, nU3].
  inline void tucker_contract_one_side(
      const double* S_ptr, size_t mS, size_t rS_max, size_t eS_max,
      const double* U3, size_t r_pre_max, size_t rhoACBDmax, size_t nU3,
      const double* U4, size_t e_pre_max, size_t etaACBDmax, size_t nU4,
      RmeContractWorkspace& ws)
  {
    ws.u4_p.resize(eS_max * nU4);
    for (size_t ep = 0; ep < e_pre_max; ++ep)
    {
      const double* src_ep = U4 + ep * (eS_max * etaACBDmax);
      for (size_t eS = 0; eS < eS_max; ++eS)
        std::memcpy(ws.u4_p.data() + eS * nU4 + ep * etaACBDmax,
                    src_ep + eS * etaACBDmax,
                    etaACBDmax * sizeof(double));
    }

    // T1[(mS * rS), nU4] = S[(mS * rS), eS] * u4_p[eS, nU4]
    ws.t1.resize(mS * rS_max * nU4);
    matmul_rm(S_ptr, ws.u4_p.data(), ws.t1.data(), mS * rS_max, eS_max, nU4);

    // Permute T1[mS, rS, nU4] -> T1p[(mS * nU4), rS]
    const double* t1p_ptr = ws.t1.data();
    if (rS_max > 1 && nU4 > 1)
    {
      ws.t1p.resize(mS * nU4 * rS_max);
      for (size_t im = 0; im < mS; ++im)
        for (size_t rS = 0; rS < rS_max; ++rS)
        {
          const double* src = ws.t1.data() + (im * rS_max + rS) * nU4;
          double* d_base = ws.t1p.data() + im * (nU4 * rS_max) + rS;
          for (size_t ie = 0; ie < nU4; ++ie)
            d_base[ie * rS_max] = src[ie];
        }
      t1p_ptr = ws.t1p.data();
    }

    ws.u3_p.resize(rS_max * nU3);
    for (size_t rp = 0; rp < r_pre_max; ++rp)
    {
      const double* src_rp = U3 + rp * (rS_max * rhoACBDmax);
      for (size_t rS = 0; rS < rS_max; ++rS)
        std::memcpy(ws.u3_p.data() + rS * nU3 + rp * rhoACBDmax,
                    src_rp + rS * rhoACBDmax,
                    rhoACBDmax * sizeof(double));
    }

    // C[(mS * nU4), nU3] = T1p[(mS * nU4), rS] * u3_p[rS, nU3]
    ws.c.resize(mS * nU4 * nU3);
    matmul_rm(t1p_ptr, ws.u3_p.data(), ws.c.data(), mS * nU4, rS_max, nU3);
  }

  inline void contract_rme_step(
      const RmeStepBuf& L, const RmeStepBuf& R,
      const double* U3, const double* U4,
      size_t rhoACmax, size_t rhoBDmax, size_t rhoABCDmax, size_t rhoACBDmax,
      size_t etaACmax, size_t etaBDmax, size_t etaABCDmax, size_t etaACBDmax,
      RmeContractWorkspace& ws,
      RmeStepBuf& out)
  {
    const size_t aLf_max = L.af, aLi_max = L.ai, aL0_max = L.a0;
    const size_t rhoABmax = L.rho, etaABmax = L.eta;
    const size_t aRf_max = R.af, aRi_max = R.ai, aR0_max = R.a0;
    const size_t rhoCDmax = R.rho, etaCDmax = R.eta;

    const size_t af_out = aLf_max * aRf_max * rhoABCDmax * etaABCDmax;
    const size_t ai_out = aLi_max * aRi_max * rhoACmax * etaACmax;
    const size_t a0_out = aL0_max * aR0_max * rhoBDmax * etaBDmax;
    const size_t n = af_out * ai_out * a0_out * rhoACBDmax * etaACBDmax;

    out.af = af_out;
    out.ai = ai_out;
    out.a0 = a0_out;
    out.rho = rhoACBDmax;
    out.eta = etaACBDmax;
    out.data.resize(n);

    const double* L_ptr = L.data.data();
    const double* R_ptr = R.data.data();
    double* dst = out.data.data();

    // Path 1: pure scalar 1x1x1x1 step.
    if (n == 1 && rhoABmax == 1 && rhoCDmax == 1 &&
        etaABmax == 1 && etaCDmax == 1)
    {
      dst[0] = U3[0] * U4[0] * L_ptr[0] * R_ptr[0];
      return;
    }

    // Path 2: multiplicity-1 outer product (~75% of all steps).
    if (rhoABmax == 1 && rhoCDmax == 1 && etaABmax == 1 && etaCDmax == 1)
    {
      for (size_t aLf = 0; aLf < aLf_max; ++aLf)
        for (size_t aRf = 0; aRf < aRf_max; ++aRf)
          for (size_t rABCD = 0; rABCD < rhoABCDmax; ++rABCD)
            for (size_t eABCD = 0; eABCD < etaABCDmax; ++eABCD)
              for (size_t aLi = 0; aLi < aLi_max; ++aLi)
                for (size_t aRi = 0; aRi < aRi_max; ++aRi)
                  for (size_t rAC = 0; rAC < rhoACmax; ++rAC)
                    for (size_t eAC = 0; eAC < etaACmax; ++eAC)
                      for (size_t aL0 = 0; aL0 < aL0_max; ++aL0)
                      {
                        const double vL =
                            L_ptr[(aLf * aLi_max + aLi) * aL0_max + aL0];
                        for (size_t aR0 = 0; aR0 < aR0_max; ++aR0)
                        {
                          const double vLR =
                              vL * R_ptr[(aRf * aRi_max + aRi) * aR0_max + aR0];
                          for (size_t rBD = 0; rBD < rhoBDmax; ++rBD)
                          {
                            const double* u3_row = U3 +
                                ((rAC * rhoBDmax + rBD) * rhoABCDmax + rABCD) *
                                    rhoACBDmax;
                            for (size_t eBD = 0; eBD < etaBDmax; ++eBD)
                            {
                              const double* u4_row = U4 +
                                  ((eAC * etaBDmax + eBD) * etaABCDmax + eABCD) *
                                      etaACBDmax;
                              for (size_t rACBD = 0; rACBD < rhoACBDmax; ++rACBD)
                              {
                                const double v3 = vLR * u3_row[rACBD];
                                for (size_t eACBD = 0; eACBD < etaACBDmax; ++eACBD)
                                  *dst++ = v3 * u4_row[eACBD];
                              }
                            }
                          }
                        }
                      }
      return;
    }

    const size_t mL = aLf_max * aLi_max * aL0_max;
    const size_t mR = aRf_max * aRi_max * aR0_max;
    const size_t r_pre_max = rhoACmax * rhoBDmax * rhoABCDmax;
    const size_t e_pre_max = etaACmax * etaBDmax * etaABCDmax;
    const size_t nU3 = r_pre_max * rhoACBDmax;
    const size_t nU4 = e_pre_max * etaACBDmax;

    // Path 3a: one-sided multiplicity on L (rhoCD == 1 && etaCD == 1).
    if (rhoCDmax == 1 && etaCDmax == 1)
    {
      tucker_contract_one_side(L_ptr, mL, rhoABmax, etaABmax,
                               U3, r_pre_max, rhoACBDmax, nU3,
                               U4, e_pre_max, etaACBDmax, nU4, ws);

      for (size_t aLf = 0; aLf < aLf_max; ++aLf)
        for (size_t aRf = 0; aRf < aRf_max; ++aRf)
          for (size_t rABCD = 0; rABCD < rhoABCDmax; ++rABCD)
            for (size_t eABCD = 0; eABCD < etaABCDmax; ++eABCD)
              for (size_t aLi = 0; aLi < aLi_max; ++aLi)
                for (size_t aRi = 0; aRi < aRi_max; ++aRi)
                  for (size_t rAC = 0; rAC < rhoACmax; ++rAC)
                    for (size_t eAC = 0; eAC < etaACmax; ++eAC)
                      for (size_t aL0 = 0; aL0 < aL0_max; ++aL0)
                      {
                        const size_t il = (aLf * aLi_max + aLi) * aL0_max + aL0;
                        const double* c_il = ws.c.data() + il * (nU4 * nU3);
                        for (size_t aR0 = 0; aR0 < aR0_max; ++aR0)
                        {
                          const double vR =
                              R_ptr[(aRf * aRi_max + aRi) * aR0_max + aR0];
                          for (size_t rBD = 0; rBD < rhoBDmax; ++rBD)
                          {
                            const size_t r_base =
                                ((rAC * rhoBDmax + rBD) * rhoABCDmax + rABCD) *
                                rhoACBDmax;
                            for (size_t eBD = 0; eBD < etaBDmax; ++eBD)
                            {
                              const size_t e_base =
                                  ((eAC * etaBDmax + eBD) * etaABCDmax + eABCD) *
                                  etaACBDmax;
                              for (size_t rACBD = 0; rACBD < rhoACBDmax; ++rACBD)
                                for (size_t eACBD = 0; eACBD < etaACBDmax; ++eACBD)
                                  *dst++ = vR *
                                      c_il[(e_base + eACBD) * nU3 + (r_base + rACBD)];
                            }
                          }
                        }
                      }
      return;
    }

    // Path 3b: one-sided multiplicity on R (rhoAB == 1 && etaAB == 1).
    if (rhoABmax == 1 && etaABmax == 1)
    {
      tucker_contract_one_side(R_ptr, mR, rhoCDmax, etaCDmax,
                               U3, r_pre_max, rhoACBDmax, nU3,
                               U4, e_pre_max, etaACBDmax, nU4, ws);

      for (size_t aLf = 0; aLf < aLf_max; ++aLf)
        for (size_t aRf = 0; aRf < aRf_max; ++aRf)
          for (size_t rABCD = 0; rABCD < rhoABCDmax; ++rABCD)
            for (size_t eABCD = 0; eABCD < etaABCDmax; ++eABCD)
              for (size_t aLi = 0; aLi < aLi_max; ++aLi)
                for (size_t aRi = 0; aRi < aRi_max; ++aRi)
                  for (size_t rAC = 0; rAC < rhoACmax; ++rAC)
                    for (size_t eAC = 0; eAC < etaACmax; ++eAC)
                      for (size_t aL0 = 0; aL0 < aL0_max; ++aL0)
                      {
                        const double vL =
                            L_ptr[(aLf * aLi_max + aLi) * aL0_max + aL0];
                        for (size_t aR0 = 0; aR0 < aR0_max; ++aR0)
                        {
                          const size_t ir = (aRf * aRi_max + aRi) * aR0_max + aR0;
                          const double* c_ir = ws.c.data() + ir * (nU4 * nU3);
                          for (size_t rBD = 0; rBD < rhoBDmax; ++rBD)
                          {
                            const size_t r_base =
                                ((rAC * rhoBDmax + rBD) * rhoABCDmax + rABCD) *
                                rhoACBDmax;
                            for (size_t eBD = 0; eBD < etaBDmax; ++eBD)
                            {
                              const size_t e_base =
                                  ((eAC * etaBDmax + eBD) * etaABCDmax + eABCD) *
                                  etaACBDmax;
                              for (size_t rACBD = 0; rACBD < rhoACBDmax; ++rACBD)
                                for (size_t eACBD = 0; eACBD < etaACBDmax; ++eACBD)
                                  *dst++ = vL *
                                      c_ir[(e_base + eACBD) * nU3 + (r_base + rACBD)];
                            }
                          }
                        }
                      }
      return;
    }

    // Path 4: general 4-cycle contraction (3-GEMM factorization).
    ws.u3_p.resize(rhoABmax * nU3 * rhoCDmax);
    for (size_t rp = 0; rp < r_pre_max; ++rp)
    {
      const double* src_rp = U3 + rp * (rhoABmax * rhoCDmax * rhoACBDmax);
      for (size_t rAB = 0; rAB < rhoABmax; ++rAB)
      {
        double* dst_ab = ws.u3_p.data() + rAB * (nU3 * rhoCDmax) +
                         (rp * rhoACBDmax) * rhoCDmax;
        for (size_t rCD = 0; rCD < rhoCDmax; ++rCD)
        {
          const double* s = src_rp + (rAB * rhoCDmax + rCD) * rhoACBDmax;
          for (size_t rACBD = 0; rACBD < rhoACBDmax; ++rACBD)
            dst_ab[rACBD * rhoCDmax + rCD] = s[rACBD];
        }
      }
    }

    const double* lp_ptr = L_ptr;
    if (rhoABmax > 1 && etaABmax > 1)
    {
      ws.lp.resize(mL * etaABmax * rhoABmax);
      for (size_t il = 0; il < mL; ++il)
        for (size_t rAB = 0; rAB < rhoABmax; ++rAB)
        {
          const double* s = L_ptr + (il * rhoABmax + rAB) * etaABmax;
          double* d = ws.lp.data() + il * (etaABmax * rhoABmax) + rAB;
          for (size_t eAB = 0; eAB < etaABmax; ++eAB)
            d[eAB * rhoABmax] = s[eAB];
        }
      lp_ptr = ws.lp.data();
    }

    // GEMM 1: A[(mL * etaAB), (nU3 * rhoCD)] = L_p * U3_p
    const size_t nU3_rCD = nU3 * rhoCDmax;
    ws.t1.resize(mL * etaABmax * nU3_rCD);
    matmul_rm(lp_ptr, ws.u3_p.data(), ws.t1.data(),
              mL * etaABmax, rhoABmax, nU3_rCD);

    const size_t K = etaABmax * rhoCDmax;
    const double* ap_ptr = ws.t1.data();
    if (etaABmax > 1 && nU3 > 1)
    {
      ws.ap.resize(mL * nU3 * K);
      for (size_t il = 0; il < mL; ++il)
        for (size_t eAB = 0; eAB < etaABmax; ++eAB)
        {
          const double* s_base = ws.t1.data() + (il * etaABmax + eAB) * nU3_rCD;
          for (size_t ir3 = 0; ir3 < nU3; ++ir3)
            std::memcpy(ws.ap.data() + (il * nU3 + ir3) * K + eAB * rhoCDmax,
                        s_base + ir3 * rhoCDmax,
                        rhoCDmax * sizeof(double));
        }
      ap_ptr = ws.ap.data();
    }

    // GEMM 2 (zero-copy on R_ptr): B[(mR * rhoCD), (nU4 * etaAB)] = R * U4_p
    const size_t nU4_eAB = nU4 * etaABmax;
    ws.u4_p.resize(etaCDmax * nU4_eAB);
    for (size_t ep = 0; ep < e_pre_max; ++ep)
    {
      const double* src_ep = U4 + ep * (etaABmax * etaCDmax * etaACBDmax);
      for (size_t eAB = 0; eAB < etaABmax; ++eAB)
        for (size_t eCD = 0; eCD < etaCDmax; ++eCD)
        {
          const double* s = src_ep + (eAB * etaCDmax + eCD) * etaACBDmax;
          double* d = ws.u4_p.data() + eCD * nU4_eAB +
                      (ep * etaACBDmax) * etaABmax + eAB;
          for (size_t eACBD = 0; eACBD < etaACBDmax; ++eACBD)
            d[eACBD * etaABmax] = s[eACBD];
        }
    }

    ws.t2.resize(mR * rhoCDmax * nU4_eAB);
    matmul_rm(R_ptr, ws.u4_p.data(), ws.t2.data(),
              mR * rhoCDmax, etaCDmax, nU4_eAB);

    ws.bp.resize(mR * nU4 * K);
    for (size_t ir = 0; ir < mR; ++ir)
      for (size_t rCD = 0; rCD < rhoCDmax; ++rCD)
      {
        const double* s_base = ws.t2.data() + (ir * rhoCDmax + rCD) * nU4_eAB;
        for (size_t ie4 = 0; ie4 < nU4; ++ie4)
        {
          const double* s = s_base + ie4 * etaABmax;
          double* d = ws.bp.data() + (ir * nU4 + ie4) * K + rCD;
          for (size_t eAB = 0; eAB < etaABmax; ++eAB)
            d[eAB * rhoCDmax] = s[eAB];
        }
      }

    // GEMM 3: C[(mL * nU3), (mR * nU4)] = A_p * B_p^T
    const size_t rows = mL * nU3;
    const size_t cols = mR * nU4;
    ws.c.resize(rows * cols);
    matmul_rm_bt(ap_ptr, ws.bp.data(), ws.c.data(), rows, K, cols);

    for (size_t aLf = 0; aLf < aLf_max; ++aLf)
      for (size_t aRf = 0; aRf < aRf_max; ++aRf)
        for (size_t rABCD = 0; rABCD < rhoABCDmax; ++rABCD)
          for (size_t eABCD = 0; eABCD < etaABCDmax; ++eABCD)
            for (size_t aLi = 0; aLi < aLi_max; ++aLi)
              for (size_t aRi = 0; aRi < aRi_max; ++aRi)
                for (size_t rAC = 0; rAC < rhoACmax; ++rAC)
                  for (size_t eAC = 0; eAC < etaACmax; ++eAC)
                    for (size_t aL0 = 0; aL0 < aL0_max; ++aL0)
                    {
                      const size_t il = (aLf * aLi_max + aLi) * aL0_max + aL0;
                      for (size_t aR0 = 0; aR0 < aR0_max; ++aR0)
                      {
                        const size_t ir = (aRf * aRi_max + aRi) * aR0_max + aR0;
                        const size_t col_base = ir * nU4;
                        for (size_t rBD = 0; rBD < rhoBDmax; ++rBD)
                        {
                          const size_t r_base =
                              il * nU3 +
                              ((rAC * rhoBDmax + rBD) * rhoABCDmax + rABCD) *
                                  rhoACBDmax;
                          for (size_t eBD = 0; eBD < etaBDmax; ++eBD)
                          {
                            const size_t e_base =
                                col_base +
                                ((eAC * etaBDmax + eBD) * etaABCDmax + eABCD) *
                                    etaACBDmax;
                            for (size_t rACBD = 0; rACBD < rhoACBDmax; ++rACBD)
                            {
                              const double* c_row =
                                  ws.c.data() + (r_base + rACBD) * cols + e_base;
                              for (size_t eACBD = 0; eACBD < etaACBDmax; ++eACBD)
                                *dst++ = c_row[eACBD];
                            }
                          }
                        }
                      }
                    }
  }
} // namespace U3xU4::rme_detail
