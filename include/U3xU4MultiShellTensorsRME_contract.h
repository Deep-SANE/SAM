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
#include <cstdint>
#include <cstring>
#include <vector>

#include <Eigen/Dense>

namespace U3xU4
{
  // Non-owning view into a single-shell or intermediate RME block (32 B).
  struct RmeStepView
  {
    static constexpr uint8_t kPopulated = 1u;
    static constexpr uint8_t kZero      = 2u;

    const double* data = nullptr;
    uint32_t af = 0, ai = 0, a0 = 0, rho = 0, eta = 0;
    uint8_t flags = 0;

    size_t len() const noexcept
    {
      return static_cast<size_t>(af) * ai * a0 * rho * eta;
    }
    bool populated() const noexcept { return (flags & kPopulated) != 0; }
    bool is_zero() const noexcept { return (flags & kZero) != 0; }
  };
  static_assert(sizeof(RmeStepView) == 32);

  // Flat reusable buffer holding one intermediate or single-shell RME block.
  struct RmeStepBuf
  {
    std::vector<double> data;
    size_t af = 0, ai = 0, a0 = 0, rho = 0, eta = 0;

    size_t len() const { return af * ai * a0 * rho * eta; }

    operator RmeStepView() const noexcept
    {
      return {data.data(),
              static_cast<uint32_t>(af),
              static_cast<uint32_t>(ai),
              static_cast<uint32_t>(a0),
              static_cast<uint32_t>(rho),
              static_cast<uint32_t>(eta),
              RmeStepView::kPopulated};
    }

    void maybe_shrink(size_t max_doubles = 512 * 1024)
    {
      if (data.capacity() > max_doubles) std::vector<double>{}.swap(data);
    }

    void clear() { std::vector<double>{}.swap(data); }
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

  // Aliased contraction workspace: 4 non-overlapping buffers (down from 9)
  // cover all Path 3 and Path 4 stages without copies.
  //   Path 3 (one-axis):   b0 = u_p,              b1 = C
  //   Path 3 (Tucker):     b0 = u4_p -> u3_p,     b2 = t1, b3 = t1p, b1 = C
  //   Path 4 (4-cycle):    b0 = u3_p -> u4_p -> bp
  //                        b1 = lp   -> t2   -> C
  //                        b2 = t1,  b3 = ap (ap_ptr points into b2 or b3)
  struct RmeContractWorkspace
  {
    static constexpr size_t kSpikeDoubles = 512 * 1024; // 4 MiB per buffer
    std::vector<double> b0, b1, b2, b3;
    bool spiked = false;

    void maybe_shrink()
    {
      if (b0.capacity() > kSpikeDoubles) std::vector<double>{}.swap(b0);
      if (b1.capacity() > kSpikeDoubles) std::vector<double>{}.swap(b1);
      if (b2.capacity() > kSpikeDoubles) std::vector<double>{}.swap(b2);
      if (b3.capacity() > kSpikeDoubles) std::vector<double>{}.swap(b3);
      spiked = false;
    }

    void clear()
    {
      std::vector<double>{}.swap(b0);
      std::vector<double>{}.swap(b1);
      std::vector<double>{}.swap(b2);
      std::vector<double>{}.swap(b3);
      spiked = false;
    }
  };

  // Monotonically grow a reusable scratch buffer without zero-filling on
  // subsequent shrink/re-grow cycles (callers overwrite [0, n)).
  inline double* ensure_buf(std::vector<double>& v, size_t n)
  {
    if (v.size() < n) v.resize(n);
    return v.data();
  }

  inline double* ensure_buf(std::vector<double>& v, size_t n,
                            RmeContractWorkspace& ws)
  {
    if (v.size() < n)
    {
      v.resize(n);
      if (v.capacity() > RmeContractWorkspace::kSpikeDoubles) [[unlikely]]
        ws.spiked = true;
    }
    return v.data();
  }

  // Single-axis contraction for Path 3 when only one of (rho, eta) has
  // multiplicity > 1:
  //   C[mS, pre_max, post_max] = sum_k S[mS, k] * U[pre_max, k, post_max]
  // Direct contiguous FMA for small problems (zero packing/transpose); packs
  // U and dispatches to Eigen GEMM above the flop threshold.
  inline double* contract_one_axis(
      const double* S_ptr, size_t mS, size_t kS,
      const double* U, size_t pre_max, size_t post_max, size_t nU,
      RmeContractWorkspace& ws)
  {
    double* C = ensure_buf(ws.b1, mS * nU, ws);
    if (mS * kS * nU >= 128 && mS >= 2 && nU >= 2)
    {
      double* u_p = ensure_buf(ws.b0, kS * nU, ws);
      for (size_t p = 0; p < pre_max; ++p)
      {
        const double* src_p = U + p * (kS * post_max);
        for (size_t k = 0; k < kS; ++k)
          std::memcpy(u_p + k * nU + p * post_max,
                      src_p + k * post_max,
                      post_max * sizeof(double));
      }
      matmul_rm(S_ptr, u_p, C, mS, kS, nU);
      return C;
    }

    for (size_t im = 0; im < mS; ++im)
    {
      const double* sm = S_ptr + im * kS;
      double* cm = C + im * nU;
      for (size_t p = 0; p < pre_max; ++p)
      {
        const double* up = U + p * (kS * post_max);
        double* cp = cm + p * post_max;
        const double s0 = sm[0];
        for (size_t q = 0; q < post_max; ++q) cp[q] = s0 * up[q];
        for (size_t k = 1; k < kS; ++k)
        {
          const double sk = sm[k];
          const double* upk = up + k * post_max;
          for (size_t q = 0; q < post_max; ++q) cp[q] += sk * upk[q];
        }
      }
    }
    return C;
  }

  // Shared 2-step Tucker contraction for Path 3 when both rho > 1 and eta > 1:
  // contracts S[mS, rS, eS] with U4[e_pre, eS, eACBD] and U3[r_pre, rS, rACBD]
  // into ws.b1[mS, nU4, nU3] and returns ws.b1.data().
  inline const double* tucker_contract_one_side(
      const double* S_ptr, size_t mS, size_t rS_max, size_t eS_max,
      const double* U3, size_t r_pre_max, size_t rhoACBDmax, size_t nU3,
      const double* U4, size_t e_pre_max, size_t etaACBDmax, size_t nU4,
      RmeContractWorkspace& ws)
  {
    const double* u4_p_ptr = U4;
    if (e_pre_max > 1)
    {
      double* u4_p = ensure_buf(ws.b0, eS_max * nU4, ws);
      for (size_t ep = 0; ep < e_pre_max; ++ep)
      {
        const double* src_ep = U4 + ep * (eS_max * etaACBDmax);
        for (size_t eS = 0; eS < eS_max; ++eS)
          std::memcpy(u4_p + eS * nU4 + ep * etaACBDmax,
                      src_ep + eS * etaACBDmax,
                      etaACBDmax * sizeof(double));
      }
      u4_p_ptr = u4_p;
    }

    // T1[(mS * rS), nU4] = S[(mS * rS), eS] * u4_p[eS, nU4]
    double* t1 = ensure_buf(ws.b2, mS * rS_max * nU4, ws);
    matmul_rm(S_ptr, u4_p_ptr, t1, mS * rS_max, eS_max, nU4);

    // Permute T1[mS, rS, nU4] -> T1p[(mS * nU4), rS]
    const double* t1p_ptr = t1;
    if (rS_max > 1 && nU4 > 1)
    {
      double* t1p = ensure_buf(ws.b3, mS * nU4 * rS_max, ws);
      for (size_t im = 0; im < mS; ++im)
        for (size_t rS = 0; rS < rS_max; ++rS)
        {
          const double* src = t1 + (im * rS_max + rS) * nU4;
          double* d_base = t1p + im * (nU4 * rS_max) + rS;
          for (size_t ie = 0; ie < nU4; ++ie)
            d_base[ie * rS_max] = src[ie];
        }
      t1p_ptr = t1p;
    }

    const double* u3_p_ptr = U3;
    if (r_pre_max > 1)
    {
      double* u3_p = ensure_buf(ws.b0, rS_max * nU3, ws);
      for (size_t rp = 0; rp < r_pre_max; ++rp)
      {
        const double* src_rp = U3 + rp * (rS_max * rhoACBDmax);
        for (size_t rS = 0; rS < rS_max; ++rS)
          std::memcpy(u3_p + rS * nU3 + rp * rhoACBDmax,
                      src_rp + rS * rhoACBDmax,
                      rhoACBDmax * sizeof(double));
      }
      u3_p_ptr = u3_p;
    }

    // C[(mS * nU4), nU3] = T1p[(mS * nU4), rS] * u3_p[rS, nU3]
    double* c_buf = ensure_buf(ws.b1, mS * nU4 * nU3, ws);
    matmul_rm(t1p_ptr, u3_p_ptr, c_buf, mS * nU4, rS_max, nU3);
    return c_buf;
  }

  inline void contract_rme_step(
      const RmeStepView& L, const RmeStepView& R,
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
    double* dst = ensure_buf(out.data, n, ws);

    const double* L_ptr = L.data;
    const double* R_ptr = R.data;

    // True iff all 12 outer indices (aLf..aR0, rAC..eABCD) have extent 1,
    // so dst has flat layout (rhoACBDmax, etaACBDmax).
    const bool simple_outer = (af_out == 1 && ai_out == 1 && a0_out == 1);

    // Path 1: pure scalar 1x1x1x1 step.
    if (n == 1 && rhoABmax == 1 && rhoCDmax == 1 &&
        etaABmax == 1 && etaCDmax == 1)
    {
      dst[0] = U3[0] * U4[0] * L_ptr[0] * R_ptr[0];
      return;
    }

    // Path 2: multiplicity-1 outer product.
    if (rhoABmax == 1 && rhoCDmax == 1 && etaABmax == 1 && etaCDmax == 1)
    {
      if (simple_outer)
      {
        const double vLR = L_ptr[0] * R_ptr[0];
        if (etaACBDmax == 1)
        {
          const double s = vLR * U4[0];
          for (size_t r = 0; r < rhoACBDmax; ++r) dst[r] = s * U3[r];
        }
        else if (rhoACBDmax == 1)
        {
          const double s = vLR * U3[0];
          for (size_t e = 0; e < etaACBDmax; ++e) dst[e] = s * U4[e];
        }
        else
        {
          for (size_t r = 0; r < rhoACBDmax; ++r)
          {
            const double v3 = vLR * U3[r];
            for (size_t e = 0; e < etaACBDmax; ++e) *dst++ = v3 * U4[e];
          }
        }
        return;
      }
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
      // Pure SU(3) multiplicity on L (etaAB == 1): contract L with U3 only,
      // leaving U4 as an outer-product factor (no u4_p copy / transpose).
      if (etaABmax == 1)
      {
        if (simple_outer)
        {
          const double vR = R_ptr[0];
          if (rhoACBDmax == 1)
          {
            double s = 0.0;
            for (size_t k = 0; k < rhoABmax; ++k) s += L_ptr[k] * U3[k];
            const double v3 = s * vR;
            for (size_t e = 0; e < etaACBDmax; ++e) dst[e] = v3 * U4[e];
            return;
          }
          double c3_stack[64];
          double* c3 = (rhoACBDmax <= 64) ? c3_stack
                                          : ensure_buf(ws.b1, rhoACBDmax, ws);
          const double l0 = L_ptr[0];
          for (size_t r = 0; r < rhoACBDmax; ++r) c3[r] = l0 * U3[r];
          for (size_t k = 1; k < rhoABmax; ++k)
          {
            const double lk = L_ptr[k];
            const double* u3k = U3 + k * rhoACBDmax;
            for (size_t r = 0; r < rhoACBDmax; ++r) c3[r] += lk * u3k[r];
          }
          if (etaACBDmax == 1)
          {
            const double s = vR * U4[0];
            for (size_t r = 0; r < rhoACBDmax; ++r) dst[r] = s * c3[r];
          }
          else
          {
            for (size_t r = 0; r < rhoACBDmax; ++r)
            {
              const double v3 = vR * c3[r];
              for (size_t e = 0; e < etaACBDmax; ++e) *dst++ = v3 * U4[e];
            }
          }
          return;
        }
        const double* C3 = contract_one_axis(
            L_ptr, mL, rhoABmax, U3, r_pre_max, rhoACBDmax, nU3, ws);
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
                          const double* c3_il =
                              C3 + ((aLf * aLi_max + aLi) * aL0_max + aL0) * nU3;
                          for (size_t aR0 = 0; aR0 < aR0_max; ++aR0)
                          {
                            const double vR =
                                R_ptr[(aRf * aRi_max + aRi) * aR0_max + aR0];
                            for (size_t rBD = 0; rBD < rhoBDmax; ++rBD)
                            {
                              const double* c3_row = c3_il +
                                  ((rAC * rhoBDmax + rBD) * rhoABCDmax + rABCD) *
                                      rhoACBDmax;
                              for (size_t eBD = 0; eBD < etaBDmax; ++eBD)
                              {
                                const double* u4_row = U4 +
                                    ((eAC * etaBDmax + eBD) * etaABCDmax + eABCD) *
                                        etaACBDmax;
                                for (size_t rACBD = 0; rACBD < rhoACBDmax; ++rACBD)
                                {
                                  const double v3 = vR * c3_row[rACBD];
                                  for (size_t eACBD = 0; eACBD < etaACBDmax; ++eACBD)
                                    *dst++ = v3 * u4_row[eACBD];
                                }
                              }
                            }
                          }
                        }
        return;
      }

      // Pure SU(4) multiplicity on L (rhoAB == 1): contract L with U4 only.
      if (rhoABmax == 1)
      {
        if (simple_outer)
        {
          const double vR = R_ptr[0];
          if (etaACBDmax == 1)
          {
            double s = 0.0;
            for (size_t k = 0; k < etaABmax; ++k) s += L_ptr[k] * U4[k];
            const double v4 = s * vR;
            for (size_t r = 0; r < rhoACBDmax; ++r) dst[r] = v4 * U3[r];
            return;
          }
          double c4_stack[64];
          double* c4 = (etaACBDmax <= 64) ? c4_stack
                                          : ensure_buf(ws.b1, etaACBDmax, ws);
          const double l0 = L_ptr[0];
          for (size_t e = 0; e < etaACBDmax; ++e) c4[e] = l0 * U4[e];
          for (size_t k = 1; k < etaABmax; ++k)
          {
            const double lk = L_ptr[k];
            const double* u4k = U4 + k * etaACBDmax;
            for (size_t e = 0; e < etaACBDmax; ++e) c4[e] += lk * u4k[e];
          }
          if (rhoACBDmax == 1)
          {
            const double s = vR * U3[0];
            for (size_t e = 0; e < etaACBDmax; ++e) dst[e] = s * c4[e];
          }
          else
          {
            for (size_t r = 0; r < rhoACBDmax; ++r)
            {
              const double v3 = vR * U3[r];
              for (size_t e = 0; e < etaACBDmax; ++e) *dst++ = v3 * c4[e];
            }
          }
          return;
        }
        const double* C4 = contract_one_axis(
            L_ptr, mL, etaABmax, U4, e_pre_max, etaACBDmax, nU4, ws);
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
                          const double* c4_il =
                              C4 + ((aLf * aLi_max + aLi) * aL0_max + aL0) * nU4;
                          for (size_t aR0 = 0; aR0 < aR0_max; ++aR0)
                          {
                            const double vR =
                                R_ptr[(aRf * aRi_max + aRi) * aR0_max + aR0];
                            for (size_t rBD = 0; rBD < rhoBDmax; ++rBD)
                            {
                              const double* u3_row = U3 +
                                  ((rAC * rhoBDmax + rBD) * rhoABCDmax + rABCD) *
                                      rhoACBDmax;
                              for (size_t eBD = 0; eBD < etaBDmax; ++eBD)
                              {
                                const double* c4_row = c4_il +
                                    ((eAC * etaBDmax + eBD) * etaABCDmax + eABCD) *
                                        etaACBDmax;
                                for (size_t rACBD = 0; rACBD < rhoACBDmax; ++rACBD)
                                {
                                  const double v3 = vR * u3_row[rACBD];
                                  for (size_t eACBD = 0; eACBD < etaACBDmax; ++eACBD)
                                    *dst++ = v3 * c4_row[eACBD];
                                }
                              }
                            }
                          }
                        }
        return;
      }

      // Both rhoAB > 1 and etaAB > 1: full 2-step Tucker contraction.
      if (simple_outer)
      {
        const double vR = R_ptr[0];
        if (n == 1)
        {
          double total = 0.0;
          for (size_t rAB = 0; rAB < rhoABmax; ++rAB)
          {
            const double* lr = L_ptr + rAB * etaABmax;
            double s = 0.0;
            for (size_t eAB = 0; eAB < etaABmax; ++eAB) s += lr[eAB] * U4[eAB];
            total += U3[rAB] * s;
          }
          dst[0] = vR * total;
          return;
        }
        double t1_stack[64];
        const size_t t1_len = rhoABmax * etaACBDmax;
        double* t1 = (t1_len <= 64) ? t1_stack : ensure_buf(ws.b2, t1_len, ws);
        matmul_rm(L_ptr, U4, t1, rhoABmax, etaABmax, etaACBDmax);
        if (rhoACBDmax * rhoABmax * etaACBDmax >= 128 &&
            rhoACBDmax >= 2 && etaACBDmax >= 2)
        {
          RowMatMap(dst, static_cast<Eigen::Index>(rhoACBDmax),
                    static_cast<Eigen::Index>(etaACBDmax)).noalias() =
              (vR * ConstRowMatMap(U3, static_cast<Eigen::Index>(rhoABmax),
                                   static_cast<Eigen::Index>(rhoACBDmax))
                        .transpose()) *
              ConstRowMatMap(t1, static_cast<Eigen::Index>(rhoABmax),
                             static_cast<Eigen::Index>(etaACBDmax));
          return;
        }
        for (size_t r = 0; r < rhoACBDmax; ++r)
        {
          double* dst_r = dst + r * etaACBDmax;
          const double u0 = vR * U3[r];
          for (size_t e = 0; e < etaACBDmax; ++e) dst_r[e] = u0 * t1[e];
          for (size_t rAB = 1; rAB < rhoABmax; ++rAB)
          {
            const double uk = vR * U3[rAB * rhoACBDmax + r];
            const double* t1k = t1 + rAB * etaACBDmax;
            for (size_t e = 0; e < etaACBDmax; ++e) dst_r[e] += uk * t1k[e];
          }
        }
        return;
      }

      const double* c_buf = tucker_contract_one_side(
          L_ptr, mL, rhoABmax, etaABmax,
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
                        const double* c_il = c_buf + il * (nU4 * nU3);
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
      // Pure SU(3) multiplicity on R (etaCD == 1): contract R with U3 only.
      if (etaCDmax == 1)
      {
        if (n == 1 && mL == 1 && mR == 1)
        {
          double s = 0.0;
          for (size_t k = 0; k < rhoCDmax; ++k) s += R_ptr[k] * U3[k];
          dst[0] = s * L_ptr[0] * U4[0];
          return;
        }
        const double* C3 = contract_one_axis(
            R_ptr, mR, rhoCDmax, U3, r_pre_max, rhoACBDmax, nU3, ws);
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
                            const double* c3_ir =
                                C3 + ((aRf * aRi_max + aRi) * aR0_max + aR0) * nU3;
                            for (size_t rBD = 0; rBD < rhoBDmax; ++rBD)
                            {
                              const double* c3_row = c3_ir +
                                  ((rAC * rhoBDmax + rBD) * rhoABCDmax + rABCD) *
                                      rhoACBDmax;
                              for (size_t eBD = 0; eBD < etaBDmax; ++eBD)
                              {
                                const double* u4_row = U4 +
                                    ((eAC * etaBDmax + eBD) * etaABCDmax + eABCD) *
                                        etaACBDmax;
                                for (size_t rACBD = 0; rACBD < rhoACBDmax; ++rACBD)
                                {
                                  const double v3 = vL * c3_row[rACBD];
                                  for (size_t eACBD = 0; eACBD < etaACBDmax; ++eACBD)
                                    *dst++ = v3 * u4_row[eACBD];
                                }
                              }
                            }
                          }
                        }
        return;
      }

      // Pure SU(4) multiplicity on R (rhoCD == 1): contract R with U4 only.
      if (rhoCDmax == 1)
      {
        if (n == 1 && mL == 1 && mR == 1)
        {
          double s = 0.0;
          for (size_t k = 0; k < etaCDmax; ++k) s += R_ptr[k] * U4[k];
          dst[0] = s * L_ptr[0] * U3[0];
          return;
        }
        const double* C4 = contract_one_axis(
            R_ptr, mR, etaCDmax, U4, e_pre_max, etaACBDmax, nU4, ws);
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
                            const double* c4_ir =
                                C4 + ((aRf * aRi_max + aRi) * aR0_max + aR0) * nU4;
                            for (size_t rBD = 0; rBD < rhoBDmax; ++rBD)
                            {
                              const double* u3_row = U3 +
                                  ((rAC * rhoBDmax + rBD) * rhoABCDmax + rABCD) *
                                      rhoACBDmax;
                              for (size_t eBD = 0; eBD < etaBDmax; ++eBD)
                              {
                                const double* c4_row = c4_ir +
                                    ((eAC * etaBDmax + eBD) * etaABCDmax + eABCD) *
                                        etaACBDmax;
                                for (size_t rACBD = 0; rACBD < rhoACBDmax; ++rACBD)
                                {
                                  const double v3 = vL * u3_row[rACBD];
                                  for (size_t eACBD = 0; eACBD < etaACBDmax; ++eACBD)
                                    *dst++ = v3 * c4_row[eACBD];
                                }
                              }
                            }
                          }
                        }
        return;
      }

      // Both rhoCD > 1 and etaCD > 1: full 2-step Tucker contraction.
      const double* c_buf = tucker_contract_one_side(
          R_ptr, mR, rhoCDmax, etaCDmax,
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
                          const double* c_ir = c_buf + ir * (nU4 * nU3);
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

    // Path 4: general 4-cycle contraction (3-GEMM factorization, 4 aliased bufs).
    double* u3_p = ensure_buf(ws.b0, rhoABmax * nU3 * rhoCDmax, ws);
    for (size_t rp = 0; rp < r_pre_max; ++rp)
    {
      const double* src_rp = U3 + rp * (rhoABmax * rhoCDmax * rhoACBDmax);
      for (size_t rAB = 0; rAB < rhoABmax; ++rAB)
      {
        double* dst_ab = u3_p + rAB * (nU3 * rhoCDmax) +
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
      double* lp = ensure_buf(ws.b1, mL * etaABmax * rhoABmax, ws);
      for (size_t il = 0; il < mL; ++il)
        for (size_t rAB = 0; rAB < rhoABmax; ++rAB)
        {
          const double* s = L_ptr + (il * rhoABmax + rAB) * etaABmax;
          double* d = lp + il * (etaABmax * rhoABmax) + rAB;
          for (size_t eAB = 0; eAB < etaABmax; ++eAB)
            d[eAB * rhoABmax] = s[eAB];
        }
      lp_ptr = lp;
    }

    // GEMM 1: A[(mL * etaAB), (nU3 * rhoCD)] = L_p * U3_p  (u3_p, lp dead after)
    const size_t nU3_rCD = nU3 * rhoCDmax;
    double* t1 = ensure_buf(ws.b2, mL * etaABmax * nU3_rCD, ws);
    matmul_rm(lp_ptr, u3_p, t1, mL * etaABmax, rhoABmax, nU3_rCD);

    const size_t K = etaABmax * rhoCDmax;
    const double* ap_ptr = t1;
    if (etaABmax > 1 && nU3 > 1)
    {
      double* ap = ensure_buf(ws.b3, mL * nU3 * K, ws);
      for (size_t il = 0; il < mL; ++il)
        for (size_t eAB = 0; eAB < etaABmax; ++eAB)
        {
          const double* s_base = t1 + (il * etaABmax + eAB) * nU3_rCD;
          for (size_t ir3 = 0; ir3 < nU3; ++ir3)
            std::memcpy(ap + (il * nU3 + ir3) * K + eAB * rhoCDmax,
                        s_base + ir3 * rhoCDmax,
                        rhoCDmax * sizeof(double));
        }
      ap_ptr = ap;
    }

    // GEMM 2 (zero-copy on R_ptr): B[(mR * rhoCD), (nU4 * etaAB)] = R * U4_p
    // Reuses b0 for u4_p and b1 for t2 (ap_ptr lives in b2 or b3).
    const size_t nU4_eAB = nU4 * etaABmax;
    double* u4_p = ensure_buf(ws.b0, etaCDmax * nU4_eAB, ws);
    for (size_t ep = 0; ep < e_pre_max; ++ep)
    {
      const double* src_ep = U4 + ep * (etaABmax * etaCDmax * etaACBDmax);
      for (size_t eAB = 0; eAB < etaABmax; ++eAB)
        for (size_t eCD = 0; eCD < etaCDmax; ++eCD)
        {
          const double* s = src_ep + (eAB * etaCDmax + eCD) * etaACBDmax;
          double* d = u4_p + eCD * nU4_eAB +
                      (ep * etaACBDmax) * etaABmax + eAB;
          for (size_t eACBD = 0; eACBD < etaACBDmax; ++eACBD)
            d[eACBD * etaABmax] = s[eACBD];
        }
    }

    double* t2 = ensure_buf(ws.b1, mR * rhoCDmax * nU4_eAB, ws);
    matmul_rm(R_ptr, u4_p, t2, mR * rhoCDmax, etaCDmax, nU4_eAB);

    // Permute t2 (b1) -> bp (b0); t2 dead after.
    double* bp = ensure_buf(ws.b0, mR * nU4 * K, ws);
    for (size_t ir = 0; ir < mR; ++ir)
      for (size_t rCD = 0; rCD < rhoCDmax; ++rCD)
      {
        const double* s_base = t2 + (ir * rhoCDmax + rCD) * nU4_eAB;
        for (size_t ie4 = 0; ie4 < nU4; ++ie4)
        {
          const double* s = s_base + ie4 * etaABmax;
          double* d = bp + (ir * nU4 + ie4) * K + rCD;
          for (size_t eAB = 0; eAB < etaABmax; ++eAB)
            d[eAB * rhoCDmax] = s[eAB];
        }
      }

    // GEMM 3: C[(mL * nU3), (mR * nU4)] = A_p (b2/b3) * B_p (b0)^T -> C (b1)
    const size_t rows = mL * nU3;
    const size_t cols = mR * nU4;
    double* c_buf = ensure_buf(ws.b1, rows * cols, ws);
    matmul_rm_bt(ap_ptr, bp, c_buf, rows, K, cols);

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
                                  c_buf + (r_base + rACBD) * cols + e_base;
                              for (size_t eACBD = 0; eACBD < etaACBDmax; ++eACBD)
                                *dst++ = c_row[eACBD];
                            }
                          }
                        }
                      }
                    }
  }
} // namespace U3xU4::rme_detail
