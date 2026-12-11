#pragma once

// Per-thread flat-hashed U(3) and U(4) 9-irrep recoupling caches with
// analytical scalar-irrep reductions for all 9 irrep positions.
//
// Both fetch_U3U9() and fetch_U4U9() return a raw const double* pointing to a
// contiguous 6D row-major array in standard U3U9 / U4U9 index order:
//   (AC, BD, ABCD, AB, CD, ACBD).
//
// Mathematical shortcuts (matching u3::detail::try_u3u9_zero and
// u4::detail::try_u4u9_zero to < 2e-15):
//   1. Five two-zero scalar pairs (B=D=0, A=C=0, A=B=0, C=D=0, B=C=0) reduce
//      identically to an m x m identity matrix I_m (no hash lookup, no DB call).
//      For A=D=0 with m = 1, returns +/-1 directly via phi3/phi4 (no lookup);
//      m > 1 routes through the D=0 -> Z6 path.
//   2. All nine single-zero positions (D, B, C, A, AB, AC, CD, BD, ABCD) bypass
//      u3u9db/u4u9db and cache directly under 6-irrep keys using 6-irrep U6/Z6
//      reductions. Scalar checks test SU(3) (lam == mu == 0) and SU(4)
//      (P1 == P2 == P3 == 0), so closed shells such as 0s [0,0,0][1,1,1,1]
//      take the fast A=0 path.
//   3. Hot MatrixElements_* paths pass explicit per-thread U3U9ThreadCache and
//      U4U9ThreadCache instances created inside #pragma omp parallel (zero
//      emulated TLS overhead, automatic memory release on region exit).
//      Backward-compatible cacheless overloads use thread_local caches cleared
//      automatically whenever sam::clear() bumps u9_cache_epoch().
//
// Pointer lifetime: a returned pointer into a U(3) flat map stays valid until
// the next fetch_U3U9() call on the same thread (and independently for U(4)),
// so fetching U(3) then U(4) and reading both in contract_rme_step() is safe.

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include <boost/unordered/unordered_flat_map.hpp>

#include <U3_U9Coeffs.h>
#include <U4_U9Coeffs.h>

#include <sam.h>

namespace U3xU4::rme_detail
{
  struct CoeffsVal
  {
    double scalar = 0.0;
    std::vector<double> vec; // empty when size == 1 (stored inline in scalar)

    const double* ptr() const { return vec.empty() ? &scalar : vec.data(); }
  };

  inline uint64_t mix64(uint64_t x)
  {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
  }

  inline uint64_t pack8(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3,
                        uint8_t b4, uint8_t b5, uint8_t b6, uint8_t b7)
  {
    return (uint64_t(b0) << 56) | (uint64_t(b1) << 48) |
           (uint64_t(b2) << 40) | (uint64_t(b3) << 32) |
           (uint64_t(b4) << 24) | (uint64_t(b5) << 16) |
           (uint64_t(b6) << 8)  | uint64_t(b7);
  }

  inline uint32_t pack4(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3)
  {
    return (uint32_t(b0) << 24) | (uint32_t(b1) << 16) |
           (uint32_t(b2) << 8)  | uint32_t(b3);
  }

  inline uint16_t pack2(uint8_t b0, uint8_t b1)
  {
    return static_cast<uint16_t>((uint16_t(b0) << 8) | uint16_t(b1));
  }

  struct KeyU3_6
  {
    uint64_t a;
    uint32_t b;
    bool operator==(const KeyU3_6&) const = default;
  };
  struct HashKeyU3_6
  {
    size_t operator()(const KeyU3_6& k) const noexcept
    {
      return static_cast<size_t>(
          mix64(k.a ^ (static_cast<uint64_t>(k.b) * 0x9e3779b97f4a7c15ULL)));
    }
  };

  struct KeyU3_9
  {
    uint64_t a, b;
    uint16_t c;
    bool operator==(const KeyU3_9&) const = default;
  };
  struct HashKeyU3_9
  {
    size_t operator()(const KeyU3_9& k) const noexcept
    {
      uint64_t h =
          mix64(k.a ^ (static_cast<uint64_t>(k.c) * 0x9e3779b97f4a7c15ULL));
      return static_cast<size_t>(mix64(h ^ k.b));
    }
  };

  struct KeyU4_6
  {
    uint64_t a, b;
    uint16_t c;
    bool operator==(const KeyU4_6&) const = default;
  };
  struct HashKeyU4_6
  {
    size_t operator()(const KeyU4_6& k) const noexcept
    {
      uint64_t h =
          mix64(k.a ^ (static_cast<uint64_t>(k.c) * 0x9e3779b97f4a7c15ULL));
      return static_cast<size_t>(mix64(h ^ k.b));
    }
  };

  struct KeyU4_9
  {
    uint64_t a, b, c;
    uint32_t d;
    bool operator==(const KeyU4_9&) const = default;
  };
  struct HashKeyU4_9
  {
    size_t operator()(const KeyU4_9& k) const noexcept
    {
      uint64_t h =
          mix64(k.a ^ (static_cast<uint64_t>(k.d) * 0x9e3779b97f4a7c15ULL));
      h = mix64(h ^ k.b);
      return static_cast<size_t>(mix64(h ^ k.c));
    }
  };

  // Pointer to a static m x m identity matrix (used by two-zero U9 shortcuts).
  inline const double* identity_matrix_ptr(size_t m)
  {
    static const double kOne = 1.0;
    if (m == 1) return &kOne;

    static const auto kIdentities = []() {
      std::array<std::vector<double>, 65> tbl;
      for (size_t k = 2; k <= 64; ++k)
      {
        tbl[k].assign(k * k, 0.0);
        for (size_t i = 0; i < k; ++i) tbl[k][i * k + i] = 1.0;
      }
      return tbl;
    }();
    if (m <= 64) return kIdentities[m].data();

    thread_local std::vector<double> big_id;
    if (big_id.size() != m * m)
    {
      big_id.assign(m * m, 0.0);
      for (size_t i = 0; i < m; ++i) big_id[i * m + i] = 1.0;
    }
    return big_id.data();
  }

  inline bool is_su3_scalar(const u3::irrep& x)
  {
    return x.lam() == 0 && x.mu() == 0;
  }

  inline bool is_su4_scalar(const u4::irrep& x)
  {
    return x.P1() == 0 && x.P2() == 0 && x.P3() == 0;
  }

  inline KeyU3_6 make_key_u3_6(const u3::irrep& r0, const u3::irrep& r1,
                               const u3::irrep& r2, const u3::irrep& r3,
                               const u3::irrep& r4, const u3::irrep& r5)
  {
    return {
        pack8((uint8_t)r0.lam(), (uint8_t)r0.mu(),
              (uint8_t)r1.lam(), (uint8_t)r1.mu(),
              (uint8_t)r2.lam(), (uint8_t)r2.mu(),
              (uint8_t)r3.lam(), (uint8_t)r3.mu()),
        pack4((uint8_t)r4.lam(), (uint8_t)r4.mu(),
              (uint8_t)r5.lam(), (uint8_t)r5.mu())};
  }

  inline KeyU4_6 make_key_u4_6(const u4::irrep& r0, const u4::irrep& r1,
                               const u4::irrep& r2, const u4::irrep& r3,
                               const u4::irrep& r4, const u4::irrep& r5)
  {
    return {
        pack8((uint8_t)r0.P1(), (uint8_t)r0.P2(), (uint8_t)r0.P3(),
              (uint8_t)r1.P1(), (uint8_t)r1.P2(), (uint8_t)r1.P3(),
              (uint8_t)r2.P1(), (uint8_t)r2.P2()),
        pack8((uint8_t)r2.P3(),
              (uint8_t)r3.P1(), (uint8_t)r3.P2(), (uint8_t)r3.P3(),
              (uint8_t)r4.P1(), (uint8_t)r4.P2(), (uint8_t)r4.P3(),
              (uint8_t)r5.P1()),
        pack2((uint8_t)r5.P2(), (uint8_t)r5.P3())};
  }

  // Permute 4D src(a, c, d, f) -> dst(d, c, a, f) into CoeffsVal.
  inline CoeffsVal perm_acdf_to_dcaf(const double* src,
                                     int a_max, int c_max, int d_max, int f_max)
  {
    CoeffsVal val;
    const size_t total =
        static_cast<size_t>(a_max) * c_max * d_max * f_max;
    if (total == 1)
    {
      val.scalar = src[0];
      return val;
    }
    val.vec.resize(total);
    if (a_max == 1 && d_max == 1)
    {
      std::memcpy(val.vec.data(), src, total * sizeof(double));
      return val;
    }
    for (int d = 0; d < d_max; ++d)
      for (int c = 0; c < c_max; ++c)
        for (int a = 0; a < a_max; ++a)
        {
          const size_t dst_off =
              ((static_cast<size_t>(d) * c_max + c) * a_max + a) * f_max;
          const size_t src_off =
              ((static_cast<size_t>(a) * c_max + c) * d_max + d) * f_max;
          std::memcpy(val.vec.data() + dst_off, src + src_off,
                      static_cast<size_t>(f_max) * sizeof(double));
        }
    return val;
  }

  // Permute 4D src(d, f, b, c) -> dst(d, c, b, f) into CoeffsVal.
  inline CoeffsVal perm_dfbc_to_dcbf(const double* src,
                                     int d_max, int f_max, int b_max, int c_max)
  {
    CoeffsVal val;
    const size_t total =
        static_cast<size_t>(d_max) * f_max * b_max * c_max;
    if (total == 1)
    {
      val.scalar = src[0];
      return val;
    }
    val.vec.resize(total);
    if (f_max == 1 && c_max == 1)
    {
      std::memcpy(val.vec.data(), src, total * sizeof(double));
      return val;
    }
    for (int d = 0; d < d_max; ++d)
      for (int c = 0; c < c_max; ++c)
        for (int b = 0; b < b_max; ++b)
          for (int f = 0; f < f_max; ++f)
          {
            const size_t dst_idx =
                ((static_cast<size_t>(d) * c_max + c) * b_max + b) * f_max + f;
            const size_t src_idx =
                ((static_cast<size_t>(d) * f_max + f) * b_max + b) * c_max + c;
            val.vec[dst_idx] = src[src_idx];
          }
    return val;
  }

  inline const double* scalar_sign_ptr(double s)
  {
    static const double kOne = 1.0;
    static const double kMinusOne = -1.0;
    return (s >= 0.0) ? &kOne : &kMinusOne;
  }

  // Fetch the m x m SU(3) interchange matrix Phi(X, Y; Z) = Z6(X, 0, Z, Y; X, Y).
  inline u3::U3Z6<u3::coeffs_t> get_u3phi(const u3::irrep& X,
                                          const u3::irrep& Y,
                                          const u3::irrep& Z, int m)
  {
    if (m == 1)
    {
      u3::U3Z6<u3::coeffs_t> p(1, 1, 1, 1);
      p[0] = u3::detail::phi3(X, Y, Z);
      return p;
    }
    const u3::irrep z3(0, 0);
    return u3::u3z6db().get_U3Z6(X, z3, Z, Y, X, 1, m, Y, 1, m);
  }

  // Fetch the m x m SU(4) interchange matrix Phi(X, Y; Z) = Z6(X, 0, Z, Y; X, Y).
  inline u4::U4Z6<u4::coeffs_t> get_u4phi(const u4::irrep& X,
                                          const u4::irrep& Y,
                                          const u4::irrep& Z, int m)
  {
    if (m == 1)
    {
      u4::U4Z6<u4::coeffs_t> p(1, 1, 1, 1);
      p[0] = u4::detail::phi4(X, Y, Z);
      return p;
    }
    const u4::irrep z4(0, 0, 0);
    return u4::u4z6db().get_U4Z6(X, z4, Z, Y, X, 1, m, Y, 1, m);
  }

  struct U3U9ThreadCache
  {
    boost::unordered_flat_map<KeyU3_6, CoeffsVal, HashKeyU3_6> d0_z6;
    boost::unordered_flat_map<KeyU3_6, CoeffsVal, HashKeyU3_6> b0_u6;
    boost::unordered_flat_map<KeyU3_6, CoeffsVal, HashKeyU3_6> c0_u6;
    boost::unordered_flat_map<KeyU3_6, CoeffsVal, HashKeyU3_6> a0_z6;
    boost::unordered_flat_map<KeyU3_6, CoeffsVal, HashKeyU3_6> ab0;
    boost::unordered_flat_map<KeyU3_6, CoeffsVal, HashKeyU3_6> ac0;
    boost::unordered_flat_map<KeyU3_6, CoeffsVal, HashKeyU3_6> cd0;
    boost::unordered_flat_map<KeyU3_6, CoeffsVal, HashKeyU3_6> bd0;
    boost::unordered_flat_map<KeyU3_6, CoeffsVal, HashKeyU3_6> abcd0;
    boost::unordered_flat_map<KeyU3_9, CoeffsVal, HashKeyU3_9> general;
    uint64_t epoch = 0;

    void clear()
    {
      d0_z6.clear();
      b0_u6.clear();
      c0_u6.clear();
      a0_z6.clear();
      ab0.clear();
      ac0.clear();
      cd0.clear();
      bd0.clear();
      abcd0.clear();
      general.clear();
    }

    void sync()
    {
      const uint64_t ep = u9_cache_epoch();
      if (ep != epoch)
      {
        clear();
        epoch = ep;
      }
    }
  };

  struct U4U9ThreadCache
  {
    boost::unordered_flat_map<KeyU4_6, CoeffsVal, HashKeyU4_6> d0_z6;
    boost::unordered_flat_map<KeyU4_6, CoeffsVal, HashKeyU4_6> b0_u6;
    boost::unordered_flat_map<KeyU4_6, CoeffsVal, HashKeyU4_6> c0_u6;
    boost::unordered_flat_map<KeyU4_6, CoeffsVal, HashKeyU4_6> a0_z6;
    boost::unordered_flat_map<KeyU4_6, CoeffsVal, HashKeyU4_6> ab0;
    boost::unordered_flat_map<KeyU4_6, CoeffsVal, HashKeyU4_6> ac0;
    boost::unordered_flat_map<KeyU4_6, CoeffsVal, HashKeyU4_6> cd0;
    boost::unordered_flat_map<KeyU4_6, CoeffsVal, HashKeyU4_6> bd0;
    boost::unordered_flat_map<KeyU4_6, CoeffsVal, HashKeyU4_6> abcd0;
    boost::unordered_flat_map<KeyU4_9, CoeffsVal, HashKeyU4_9> general;
    uint64_t epoch = 0;

    void clear()
    {
      d0_z6.clear();
      b0_u6.clear();
      c0_u6.clear();
      a0_z6.clear();
      ab0.clear();
      ac0.clear();
      cd0.clear();
      bd0.clear();
      abcd0.clear();
      general.clear();
    }

    void sync()
    {
      const uint64_t ep = u9_cache_epoch();
      if (ep != epoch)
      {
        clear();
        epoch = ep;
      }
    }
  };

  inline const double* fetch_U3U9(
      U3U9ThreadCache& cache,
      const u3::irrep& A, const u3::irrep& B, const u3::irrep& C,
      const u3::irrep& D, const u3::irrep& AB, const u3::irrep& CD,
      const u3::irrep& AC, const u3::irrep& BD, const u3::irrep& ABCD,
      int rhoACmax, int rhoBDmax, int rhoABCDmax,
      int rhoABmax, int rhoCDmax, int rhoACBDmax)
  {
    const bool zA = is_su3_scalar(A);
    const bool zB = is_su3_scalar(B);
    const bool zC = is_su3_scalar(C);
    const bool zD = is_su3_scalar(D);

    if ((zB && zD) || (zA && zC) || (zA && zB) || (zC && zD) || (zB && zC))
    {
      const size_t m = static_cast<size_t>(
          std::max({rhoACmax, rhoBDmax, rhoABCDmax,
                    rhoABmax, rhoCDmax, rhoACBDmax}));
      assert(static_cast<size_t>(rhoACmax) * rhoBDmax * rhoABCDmax *
                 rhoABmax * rhoCDmax * rhoACBDmax == m * m);
      return identity_matrix_ptr(m);
    }
    if (zA && zD && rhoABCDmax == 1)
      return scalar_sign_ptr(u3::detail::phi3(B, C, ABCD));

    if (zD)
    {
      const KeyU3_6 key = make_key_u3_6(B, A, ABCD, C, AB, AC);
      if (auto it = cache.d0_z6.find(key); it != cache.d0_z6.end())
        return it->second.ptr();
      const auto z6 = u3::u3z6db().get_U3Z6(
          B, A, ABCD, C, AB, rhoABmax, rhoABCDmax, AC, rhoACmax, rhoACBDmax);
      auto [it, _] = cache.d0_z6.emplace(
          key, perm_acdf_to_dcaf(z6.data().data(),
                                 rhoABmax, rhoABCDmax, rhoACmax, rhoACBDmax));
      return it->second.ptr();
    }
    if (zB)
    {
      const KeyU3_6 key = make_key_u3_6(A, C, ABCD, D, AC, CD);
      if (auto it = cache.b0_u6.find(key); it != cache.b0_u6.end())
        return it->second.ptr();
      const auto u6 = u3::u3u6db().get_U3U6(
          A, C, ABCD, D, AC, rhoACmax, rhoACBDmax, CD, rhoCDmax, rhoABCDmax);
      auto [it, _] = cache.b0_u6.emplace(
          key, perm_dfbc_to_dcbf(u6.data().data(),
                                 rhoACmax, rhoACBDmax, rhoCDmax, rhoABCDmax));
      return it->second.ptr();
    }
    if (zC)
    {
      const KeyU3_6 key = make_key_u3_6(A, B, ABCD, D, AB, BD);
      if (auto it = cache.c0_u6.find(key); it != cache.c0_u6.end())
        return it->second.ptr();
      const auto u6 = u3::u3u6db().get_U3U6(
          A, B, ABCD, D, AB, rhoABmax, rhoABCDmax, BD, rhoBDmax, rhoACBDmax);
      auto [it, _] = cache.c0_u6.emplace(
          key, perm_acdf_to_dcaf(u6.data().data(),
                                 rhoABmax, rhoABCDmax, rhoBDmax, rhoACBDmax));
      return it->second.ptr();
    }
    if (zA)
    {
      // A = 0 -> AB = B, AC = C (rhoAB = rhoAC = 1); 1 Z6 conjugated by 4 Phis.
      const KeyU3_6 key = make_key_u3_6(C, D, ABCD, B, CD, BD);
      if (auto it = cache.a0_z6.find(key); it != cache.a0_z6.end())
        return it->second.ptr();
      const auto z6_core = u3::u3z6db().get_U3Z6(
          C, D, ABCD, B, CD, rhoCDmax, rhoABCDmax, BD, rhoBDmax, rhoACBDmax);
      CoeffsVal val;
      const size_t total =
          static_cast<size_t>(rhoBDmax) * rhoABCDmax * rhoCDmax * rhoACBDmax;
      if (total == 1)
      {
        val.scalar = u3::detail::phi3(C, D, CD) *
                     u3::detail::phi3(B, CD, ABCD) *
                     u3::detail::phi3(D, B, BD) *
                     u3::detail::phi3(BD, C, ABCD) * z6_core.data()[0];
      }
      else
      {
        const auto pCD = get_u3phi(C, D, CD, rhoCDmax);
        const auto pBCD = get_u3phi(B, CD, ABCD, rhoABCDmax);
        const auto pDB = get_u3phi(D, B, BD, rhoBDmax);
        const auto pBDC = get_u3phi(BD, C, ABCD, rhoACBDmax);
        val.vec.resize(total);
        for (int e = 0; e < rhoBDmax; ++e)
          for (int c = 0; c < rhoABCDmax; ++c)
            for (int b = 0; b < rhoCDmax; ++b)
              for (int f = 0; f < rhoACBDmax; ++f)
              {
                double s = 0.0;
                for (int bp = 0; bp < rhoCDmax; ++bp)
                  for (int cp = 0; cp < rhoABCDmax; ++cp)
                    for (int ep = 0; ep < rhoBDmax; ++ep)
                      for (int fp = 0; fp < rhoACBDmax; ++fp)
                        s += pCD(0, b, 0, bp) * pBCD(0, c, 0, cp) *
                             z6_core(bp, cp, ep, fp) *
                             pDB(0, ep, 0, e) * pBDC(0, fp, 0, f);
                const size_t idx =
                    ((static_cast<size_t>(e) * rhoABCDmax + c) * rhoCDmax + b) *
                        rhoACBDmax +
                    f;
                val.vec[idx] = s;
              }
      }
      auto [it, _] = cache.a0_z6.emplace(key, std::move(val));
      return it->second.ptr();
    }

    const bool zAB = is_su3_scalar(AB);
    const bool zAC = is_su3_scalar(AC);
    const bool zCD = is_su3_scalar(CD);
    const bool zBD = is_su3_scalar(BD);
    const bool zABCD = is_su3_scalar(ABCD);

    if (zAB || zAC || zCD || zBD || zABCD)
    {
      const u3::irrep z3(0, 0);
      if (zAB)
      {
        const KeyU3_6 key = make_key_u3_6(A, C, D, CD, AC, BD);
        if (auto it = cache.ab0.find(key); it != cache.ab0.end())
          return it->second.ptr();
        const int rAC_B = u3::Rho(AC, B, C);
        const auto z6 = u3::u3z6db().get_U3Z6(
            B, A, C, C, z3, 1, 1, AC, rhoACmax, rAC_B);
        const auto u6 = u3::u3u6db().get_U3U6(
            AC, B, CD, D, C, rAC_B, rhoCDmax, BD, rhoBDmax, rhoACBDmax);
        CoeffsVal val;
        const size_t total =
            static_cast<size_t>(rhoACmax) * rhoBDmax * rhoCDmax * rhoACBDmax;
        if (total == 1)
        {
          double s = 0.0;
          for (int x = 0; x < rAC_B; ++x) s += z6(0, 0, 0, x) * u6(x, 0, 0, 0);
          val.scalar = s;
        }
        else
        {
          val.vec.resize(total);
          for (int d = 0; d < rhoACmax; ++d)
            for (int e = 0; e < rhoBDmax; ++e)
              for (int b = 0; b < rhoCDmax; ++b)
                for (int f = 0; f < rhoACBDmax; ++f)
                {
                  double s = 0.0;
                  for (int x = 0; x < rAC_B; ++x)
                    s += z6(0, 0, d, x) * u6(x, b, e, f);
                  const size_t idx =
                      ((static_cast<size_t>(d) * rhoBDmax + e) * rhoCDmax + b) *
                          rhoACBDmax +
                      f;
                  val.vec[idx] = s;
                }
        }
        auto [it, _] = cache.ab0.emplace(key, std::move(val));
        return it->second.ptr();
      }
      if (zAC)
      {
        const KeyU3_6 key = make_key_u3_6(A, B, D, AB, CD, BD);
        if (auto it = cache.ac0.find(key); it != cache.ac0.end())
          return it->second.ptr();
        const int rAB_C = u3::Rho(AB, C, B);
        const auto z6 = u3::u3z6db().get_U3Z6(
            C, A, B, B, z3, 1, 1, AB, rhoABmax, rAB_C);
        const auto u6 = u3::u3u6db().get_U3U6(
            AB, C, BD, D, B, rAB_C, rhoBDmax, CD, rhoCDmax, rhoABCDmax);
        CoeffsVal val;
        const size_t total =
            static_cast<size_t>(rhoBDmax) * rhoABCDmax * rhoABmax * rhoCDmax;
        if (total == 1)
        {
          double s = 0.0;
          for (int x = 0; x < rAB_C; ++x) s += z6(0, 0, 0, x) * u6(x, 0, 0, 0);
          val.scalar = s;
        }
        else
        {
          val.vec.resize(total);
          for (int e = 0; e < rhoBDmax; ++e)
            for (int c = 0; c < rhoABCDmax; ++c)
              for (int a = 0; a < rhoABmax; ++a)
                for (int b = 0; b < rhoCDmax; ++b)
                {
                  double s = 0.0;
                  for (int x = 0; x < rAB_C; ++x)
                    s += z6(0, 0, a, x) * u6(x, e, b, c);
                  const size_t idx =
                      ((static_cast<size_t>(e) * rhoABCDmax + c) * rhoABmax + a) *
                          rhoCDmax +
                      b;
                  val.vec[idx] = s;
                }
        }
        auto [it, _] = cache.ac0.emplace(key, std::move(val));
        return it->second.ptr();
      }
      if (zCD)
      {
        const KeyU3_6 key = make_key_u3_6(A, B, C, AB, AC, BD);
        if (auto it = cache.cd0.find(key); it != cache.cd0.end())
          return it->second.ptr();
        const int rAC_D = u3::Rho(AC, D, A);
        const auto z6 = u3::u3z6db().get_U3Z6(
            D, C, A, A, z3, 1, 1, AC, rhoACmax, rAC_D);
        const auto u6 = u3::u3u6db().get_U3U6(
            AC, D, AB, B, A, rAC_D, rhoABmax, BD, rhoBDmax, rhoACBDmax);
        const auto pCA = get_u3phi(C, A, AC, rhoACmax);
        const auto pDB = get_u3phi(D, B, BD, rhoBDmax);
        CoeffsVal val;
        const size_t total =
            static_cast<size_t>(rhoACmax) * rhoBDmax * rhoABmax * rhoACBDmax;
        if (total == 1)
        {
          double u_ab0 = 0.0;
          for (int x = 0; x < rAC_D; ++x)
            u_ab0 += z6(0, 0, 0, x) * u6(x, 0, 0, 0);
          val.scalar = pCA(0, 0, 0, 0) * pDB(0, 0, 0, 0) * u_ab0;
        }
        else
        {
          val.vec.resize(total);
          for (int d = 0; d < rhoACmax; ++d)
            for (int e = 0; e < rhoBDmax; ++e)
              for (int a = 0; a < rhoABmax; ++a)
                for (int f = 0; f < rhoACBDmax; ++f)
                {
                  double s = 0.0;
                  for (int dp = 0; dp < rhoACmax; ++dp)
                    for (int ep = 0; ep < rhoBDmax; ++ep)
                    {
                      double u_ab0 = 0.0;
                      for (int x = 0; x < rAC_D; ++x)
                        u_ab0 += z6(0, 0, dp, x) * u6(x, a, ep, f);
                      s += pCA(0, dp, 0, d) * pDB(0, ep, 0, e) * u_ab0;
                    }
                  const size_t idx =
                      ((static_cast<size_t>(d) * rhoBDmax + e) * rhoABmax + a) *
                          rhoACBDmax +
                      f;
                  val.vec[idx] = s;
                }
        }
        auto [it, _] = cache.cd0.emplace(key, std::move(val));
        return it->second.ptr();
      }
      if (zBD)
      {
        const KeyU3_6 key = make_key_u3_6(A, B, C, AB, CD, AC);
        if (auto it = cache.bd0.find(key); it != cache.bd0.end())
          return it->second.ptr();
        const int rAB_D = u3::Rho(AB, D, A);
        const auto z6 = u3::u3z6db().get_U3Z6(
            D, B, A, A, z3, 1, 1, AB, rhoABmax, rAB_D);
        const auto u6 = u3::u3u6db().get_U3U6(
            AB, D, AC, C, A, rAB_D, rhoACmax, CD, rhoCDmax, rhoABCDmax);
        const auto pBA = get_u3phi(B, A, AB, rhoABmax);
        const auto pDC = get_u3phi(D, C, CD, rhoCDmax);
        CoeffsVal val;
        const size_t total =
            static_cast<size_t>(rhoACmax) * rhoABCDmax * rhoABmax * rhoCDmax;
        if (total == 1)
        {
          double u_ab0 = 0.0;
          for (int x = 0; x < rAB_D; ++x)
            u_ab0 += z6(0, 0, 0, x) * u6(x, 0, 0, 0);
          val.scalar = pBA(0, 0, 0, 0) * pDC(0, 0, 0, 0) * u_ab0;
        }
        else
        {
          val.vec.resize(total);
          for (int d = 0; d < rhoACmax; ++d)
            for (int c = 0; c < rhoABCDmax; ++c)
              for (int a = 0; a < rhoABmax; ++a)
                for (int b = 0; b < rhoCDmax; ++b)
                {
                  double s = 0.0;
                  for (int ap = 0; ap < rhoABmax; ++ap)
                    for (int bp = 0; bp < rhoCDmax; ++bp)
                    {
                      double u_ab0 = 0.0;
                      for (int x = 0; x < rAB_D; ++x)
                        u_ab0 += z6(0, 0, ap, x) * u6(x, d, bp, c);
                      s += pBA(0, ap, 0, a) * pDC(0, bp, 0, b) * u_ab0;
                    }
                  const size_t idx =
                      ((static_cast<size_t>(d) * rhoABCDmax + c) * rhoABmax + a) *
                          rhoCDmax +
                      b;
                  val.vec[idx] = s;
                }
        }
        auto [it, _] = cache.bd0.emplace(key, std::move(val));
        return it->second.ptr();
      }
      // ABCD = 0 -> CD = AB*, BD = AC*, unique intermediate ABC = D*.
      {
        const KeyU3_6 key = make_key_u3_6(A, B, C, D, AB, AC);
        if (auto it = cache.abcd0.find(key); it != cache.abcd0.end())
          return it->second.ptr();
        const u3::irrep ABC = D.conjugate();
        const int x_max = u3::Rho(AC, B, ABC);
        const int y_max = u3::Rho(AB, C, ABC);
        const auto u6_1 = u3::u3u6db().get_U3U6(
            AC, B, z3, D, ABC, x_max, 1, BD, rhoBDmax, 1);
        const auto u6_2 = u3::u3u6db().get_U3U6(
            AB, C, z3, D, ABC, y_max, 1, CD, rhoCDmax, 1);
        const auto z6 = u3::u3z6db().get_U3Z6(
            B, A, ABC, C, AB, rhoABmax, y_max, AC, rhoACmax, x_max);
        CoeffsVal val;
        const size_t total =
            static_cast<size_t>(rhoACmax) * rhoBDmax * rhoABmax * rhoCDmax;
        if (total == 1)
        {
          double s = 0.0;
          for (int x = 0; x < x_max; ++x)
            for (int y = 0; y < y_max; ++y)
              s += z6(0, y, 0, x) * u6_1(x, 0, 0, 0) * u6_2(y, 0, 0, 0);
          val.scalar = s;
        }
        else
        {
          val.vec.resize(total);
          for (int d = 0; d < rhoACmax; ++d)
            for (int e = 0; e < rhoBDmax; ++e)
              for (int a = 0; a < rhoABmax; ++a)
                for (int b = 0; b < rhoCDmax; ++b)
                {
                  double s = 0.0;
                  for (int x = 0; x < x_max; ++x)
                    for (int y = 0; y < y_max; ++y)
                      s += z6(a, y, d, x) * u6_1(x, 0, e, 0) * u6_2(y, 0, b, 0);
                  const size_t idx =
                      ((static_cast<size_t>(d) * rhoBDmax + e) * rhoABmax + a) *
                          rhoCDmax +
                      b;
                  val.vec[idx] = s;
                }
        }
        auto [it, _] = cache.abcd0.emplace(key, std::move(val));
        return it->second.ptr();
      }
    }

    const KeyU3_9 key{
        pack8((uint8_t)A.lam(), (uint8_t)A.mu(),
              (uint8_t)B.lam(), (uint8_t)B.mu(),
              (uint8_t)C.lam(), (uint8_t)C.mu(),
              (uint8_t)D.lam(), (uint8_t)D.mu()),
        pack8((uint8_t)AB.lam(), (uint8_t)AB.mu(),
              (uint8_t)CD.lam(), (uint8_t)CD.mu(),
              (uint8_t)AC.lam(), (uint8_t)AC.mu(),
              (uint8_t)BD.lam(), (uint8_t)BD.mu()),
        pack2((uint8_t)ABCD.lam(), (uint8_t)ABCD.mu())};
    if (auto it = cache.general.find(key); it != cache.general.end())
      return it->second.ptr();

    const auto view = u3::u3u9db().get_U3U9(
        A, B, C, D, AB, CD, AC, BD, ABCD,
        rhoACmax, rhoBDmax, rhoABCDmax, rhoABmax, rhoCDmax, rhoACBDmax);
    const auto& d = view.data();
    CoeffsVal val;
    if (d.size() == 1) val.scalar = d[0];
    else val.vec.assign(d.begin(), d.end());
    auto [it, _] = cache.general.emplace(key, std::move(val));
    return it->second.ptr();
  }

  inline const double* fetch_U3U9(
      const u3::irrep& A, const u3::irrep& B, const u3::irrep& C,
      const u3::irrep& D, const u3::irrep& AB, const u3::irrep& CD,
      const u3::irrep& AC, const u3::irrep& BD, const u3::irrep& ABCD,
      int rhoACmax, int rhoBDmax, int rhoABCDmax,
      int rhoABmax, int rhoCDmax, int rhoACBDmax)
  {
    thread_local U3U9ThreadCache cache;
    cache.sync();
    return fetch_U3U9(cache, A, B, C, D, AB, CD, AC, BD, ABCD,
                      rhoACmax, rhoBDmax, rhoABCDmax,
                      rhoABmax, rhoCDmax, rhoACBDmax);
  }

  inline const double* fetch_U4U9(
      U4U9ThreadCache& cache,
      const u4::irrep& A, const u4::irrep& B, const u4::irrep& C,
      const u4::irrep& D, const u4::irrep& AB, const u4::irrep& CD,
      const u4::irrep& AC, const u4::irrep& BD, const u4::irrep& ABCD,
      int etaACmax, int etaBDmax, int etaABCDmax,
      int etaABmax, int etaCDmax, int etaACBDmax)
  {
    const bool zA = is_su4_scalar(A);
    const bool zB = is_su4_scalar(B);
    const bool zC = is_su4_scalar(C);
    const bool zD = is_su4_scalar(D);

    if ((zB && zD) || (zA && zC) || (zA && zB) || (zC && zD) || (zB && zC))
    {
      const size_t m = static_cast<size_t>(
          std::max({etaACmax, etaBDmax, etaABCDmax,
                    etaABmax, etaCDmax, etaACBDmax}));
      assert(static_cast<size_t>(etaACmax) * etaBDmax * etaABCDmax *
                 etaABmax * etaCDmax * etaACBDmax == m * m);
      return identity_matrix_ptr(m);
    }
    if (zA && zD && etaABCDmax == 1)
      return scalar_sign_ptr(u4::detail::phi4(B, C, ABCD));

    if (zD)
    {
      const KeyU4_6 key = make_key_u4_6(B, A, ABCD, C, AB, AC);
      if (auto it = cache.d0_z6.find(key); it != cache.d0_z6.end())
        return it->second.ptr();
      const auto z6 = u4::u4z6db().get_U4Z6(
          B, A, ABCD, C, AB, etaABmax, etaABCDmax, AC, etaACmax, etaACBDmax);
      auto [it, _] = cache.d0_z6.emplace(
          key, perm_acdf_to_dcaf(z6.data().data(),
                                 etaABmax, etaABCDmax, etaACmax, etaACBDmax));
      return it->second.ptr();
    }
    if (zB)
    {
      const KeyU4_6 key = make_key_u4_6(A, C, ABCD, D, AC, CD);
      if (auto it = cache.b0_u6.find(key); it != cache.b0_u6.end())
        return it->second.ptr();
      const auto u6 = u4::u4u6db().get_U4U6(
          A, C, ABCD, D, AC, etaACmax, etaACBDmax, CD, etaCDmax, etaABCDmax);
      auto [it, _] = cache.b0_u6.emplace(
          key, perm_dfbc_to_dcbf(u6.data().data(),
                                 etaACmax, etaACBDmax, etaCDmax, etaABCDmax));
      return it->second.ptr();
    }
    if (zC)
    {
      const KeyU4_6 key = make_key_u4_6(A, B, ABCD, D, AB, BD);
      if (auto it = cache.c0_u6.find(key); it != cache.c0_u6.end())
        return it->second.ptr();
      const auto u6 = u4::u4u6db().get_U4U6(
          A, B, ABCD, D, AB, etaABmax, etaABCDmax, BD, etaBDmax, etaACBDmax);
      auto [it, _] = cache.c0_u6.emplace(
          key, perm_acdf_to_dcaf(u6.data().data(),
                                 etaABmax, etaABCDmax, etaBDmax, etaACBDmax));
      return it->second.ptr();
    }
    if (zA)
    {
      const KeyU4_6 key = make_key_u4_6(C, D, ABCD, B, CD, BD);
      if (auto it = cache.a0_z6.find(key); it != cache.a0_z6.end())
        return it->second.ptr();
      const auto z6_core = u4::u4z6db().get_U4Z6(
          C, D, ABCD, B, CD, etaCDmax, etaABCDmax, BD, etaBDmax, etaACBDmax);
      CoeffsVal val;
      const size_t total =
          static_cast<size_t>(etaBDmax) * etaABCDmax * etaCDmax * etaACBDmax;
      if (total == 1)
      {
        val.scalar = u4::detail::phi4(C, D, CD) *
                     u4::detail::phi4(B, CD, ABCD) *
                     u4::detail::phi4(D, B, BD) *
                     u4::detail::phi4(BD, C, ABCD) * z6_core.data()[0];
      }
      else
      {
        const auto pCD = get_u4phi(C, D, CD, etaCDmax);
        const auto pBCD = get_u4phi(B, CD, ABCD, etaABCDmax);
        const auto pDB = get_u4phi(D, B, BD, etaBDmax);
        const auto pBDC = get_u4phi(BD, C, ABCD, etaACBDmax);
        val.vec.resize(total);
        for (int e = 0; e < etaBDmax; ++e)
          for (int c = 0; c < etaABCDmax; ++c)
            for (int b = 0; b < etaCDmax; ++b)
              for (int f = 0; f < etaACBDmax; ++f)
              {
                double s = 0.0;
                for (int bp = 0; bp < etaCDmax; ++bp)
                  for (int cp = 0; cp < etaABCDmax; ++cp)
                    for (int ep = 0; ep < etaBDmax; ++ep)
                      for (int fp = 0; fp < etaACBDmax; ++fp)
                        s += pCD(0, b, 0, bp) * pBCD(0, c, 0, cp) *
                             z6_core(bp, cp, ep, fp) *
                             pDB(0, ep, 0, e) * pBDC(0, fp, 0, f);
                const size_t idx =
                    ((static_cast<size_t>(e) * etaABCDmax + c) * etaCDmax + b) *
                        etaACBDmax +
                    f;
                val.vec[idx] = s;
              }
      }
      auto [it, _] = cache.a0_z6.emplace(key, std::move(val));
      return it->second.ptr();
    }

    const bool zAB = is_su4_scalar(AB);
    const bool zAC = is_su4_scalar(AC);
    const bool zCD = is_su4_scalar(CD);
    const bool zBD = is_su4_scalar(BD);
    const bool zABCD = is_su4_scalar(ABCD);

    if (zAB || zAC || zCD || zBD || zABCD)
    {
      const u4::irrep z4(0, 0, 0);
      if (zAB)
      {
        const KeyU4_6 key = make_key_u4_6(A, C, D, CD, AC, BD);
        if (auto it = cache.ab0.find(key); it != cache.ab0.end())
          return it->second.ptr();
        const int eAC_B = u4::Eta(AC, B, C);
        const auto z6 = u4::u4z6db().get_U4Z6(
            B, A, C, C, z4, 1, 1, AC, etaACmax, eAC_B);
        const auto u6 = u4::u4u6db().get_U4U6(
            AC, B, CD, D, C, eAC_B, etaCDmax, BD, etaBDmax, etaACBDmax);
        CoeffsVal val;
        const size_t total =
            static_cast<size_t>(etaACmax) * etaBDmax * etaCDmax * etaACBDmax;
        if (total == 1)
        {
          double s = 0.0;
          for (int x = 0; x < eAC_B; ++x) s += z6(0, 0, 0, x) * u6(x, 0, 0, 0);
          val.scalar = s;
        }
        else
        {
          val.vec.resize(total);
          for (int d = 0; d < etaACmax; ++d)
            for (int e = 0; e < etaBDmax; ++e)
              for (int b = 0; b < etaCDmax; ++b)
                for (int f = 0; f < etaACBDmax; ++f)
                {
                  double s = 0.0;
                  for (int x = 0; x < eAC_B; ++x)
                    s += z6(0, 0, d, x) * u6(x, b, e, f);
                  const size_t idx =
                      ((static_cast<size_t>(d) * etaBDmax + e) * etaCDmax + b) *
                          etaACBDmax +
                      f;
                  val.vec[idx] = s;
                }
        }
        auto [it, _] = cache.ab0.emplace(key, std::move(val));
        return it->second.ptr();
      }
      if (zAC)
      {
        const KeyU4_6 key = make_key_u4_6(A, B, D, AB, CD, BD);
        if (auto it = cache.ac0.find(key); it != cache.ac0.end())
          return it->second.ptr();
        const int eAB_C = u4::Eta(AB, C, B);
        const auto z6 = u4::u4z6db().get_U4Z6(
            C, A, B, B, z4, 1, 1, AB, etaABmax, eAB_C);
        const auto u6 = u4::u4u6db().get_U4U6(
            AB, C, BD, D, B, eAB_C, etaBDmax, CD, etaCDmax, etaABCDmax);
        CoeffsVal val;
        const size_t total =
            static_cast<size_t>(etaBDmax) * etaABCDmax * etaABmax * etaCDmax;
        if (total == 1)
        {
          double s = 0.0;
          for (int x = 0; x < eAB_C; ++x) s += z6(0, 0, 0, x) * u6(x, 0, 0, 0);
          val.scalar = s;
        }
        else
        {
          val.vec.resize(total);
          for (int e = 0; e < etaBDmax; ++e)
            for (int c = 0; c < etaABCDmax; ++c)
              for (int a = 0; a < etaABmax; ++a)
                for (int b = 0; b < etaCDmax; ++b)
                {
                  double s = 0.0;
                  for (int x = 0; x < eAB_C; ++x)
                    s += z6(0, 0, a, x) * u6(x, e, b, c);
                  const size_t idx =
                      ((static_cast<size_t>(e) * etaABCDmax + c) * etaABmax + a) *
                          etaCDmax +
                      b;
                  val.vec[idx] = s;
                }
        }
        auto [it, _] = cache.ac0.emplace(key, std::move(val));
        return it->second.ptr();
      }
      if (zCD)
      {
        const KeyU4_6 key = make_key_u4_6(A, B, C, AB, AC, BD);
        if (auto it = cache.cd0.find(key); it != cache.cd0.end())
          return it->second.ptr();
        const int eAC_D = u4::Eta(AC, D, A);
        const auto z6 = u4::u4z6db().get_U4Z6(
            D, C, A, A, z4, 1, 1, AC, etaACmax, eAC_D);
        const auto u6 = u4::u4u6db().get_U4U6(
            AC, D, AB, B, A, eAC_D, etaABmax, BD, etaBDmax, etaACBDmax);
        const auto pCA = get_u4phi(C, A, AC, etaACmax);
        const auto pDB = get_u4phi(D, B, BD, etaBDmax);
        CoeffsVal val;
        const size_t total =
            static_cast<size_t>(etaACmax) * etaBDmax * etaABmax * etaACBDmax;
        if (total == 1)
        {
          double u_ab0 = 0.0;
          for (int x = 0; x < eAC_D; ++x)
            u_ab0 += z6(0, 0, 0, x) * u6(x, 0, 0, 0);
          val.scalar = pCA(0, 0, 0, 0) * pDB(0, 0, 0, 0) * u_ab0;
        }
        else
        {
          val.vec.resize(total);
          for (int d = 0; d < etaACmax; ++d)
            for (int e = 0; e < etaBDmax; ++e)
              for (int a = 0; a < etaABmax; ++a)
                for (int f = 0; f < etaACBDmax; ++f)
                {
                  double s = 0.0;
                  for (int dp = 0; dp < etaACmax; ++dp)
                    for (int ep = 0; ep < etaBDmax; ++ep)
                    {
                      double u_ab0 = 0.0;
                      for (int x = 0; x < eAC_D; ++x)
                        u_ab0 += z6(0, 0, dp, x) * u6(x, a, ep, f);
                      s += pCA(0, dp, 0, d) * pDB(0, ep, 0, e) * u_ab0;
                    }
                  const size_t idx =
                      ((static_cast<size_t>(d) * etaBDmax + e) * etaABmax + a) *
                          etaACBDmax +
                      f;
                  val.vec[idx] = s;
                }
        }
        auto [it, _] = cache.cd0.emplace(key, std::move(val));
        return it->second.ptr();
      }
      if (zBD)
      {
        const KeyU4_6 key = make_key_u4_6(A, B, C, AB, CD, AC);
        if (auto it = cache.bd0.find(key); it != cache.bd0.end())
          return it->second.ptr();
        const int eAB_D = u4::Eta(AB, D, A);
        const auto z6 = u4::u4z6db().get_U4Z6(
            D, B, A, A, z4, 1, 1, AB, etaABmax, eAB_D);
        const auto u6 = u4::u4u6db().get_U4U6(
            AB, D, AC, C, A, eAB_D, etaACmax, CD, etaCDmax, etaABCDmax);
        const auto pBA = get_u4phi(B, A, AB, etaABmax);
        const auto pDC = get_u4phi(D, C, CD, etaCDmax);
        CoeffsVal val;
        const size_t total =
            static_cast<size_t>(etaACmax) * etaABCDmax * etaABmax * etaCDmax;
        if (total == 1)
        {
          double u_ab0 = 0.0;
          for (int x = 0; x < eAB_D; ++x)
            u_ab0 += z6(0, 0, 0, x) * u6(x, 0, 0, 0);
          val.scalar = pBA(0, 0, 0, 0) * pDC(0, 0, 0, 0) * u_ab0;
        }
        else
        {
          val.vec.resize(total);
          for (int d = 0; d < etaACmax; ++d)
            for (int c = 0; c < etaABCDmax; ++c)
              for (int a = 0; a < etaABmax; ++a)
                for (int b = 0; b < etaCDmax; ++b)
                {
                  double s = 0.0;
                  for (int ap = 0; ap < etaABmax; ++ap)
                    for (int bp = 0; bp < etaCDmax; ++bp)
                    {
                      double u_ab0 = 0.0;
                      for (int x = 0; x < eAB_D; ++x)
                        u_ab0 += z6(0, 0, ap, x) * u6(x, d, bp, c);
                      s += pBA(0, ap, 0, a) * pDC(0, bp, 0, b) * u_ab0;
                    }
                  const size_t idx =
                      ((static_cast<size_t>(d) * etaABCDmax + c) * etaABmax + a) *
                          etaCDmax +
                      b;
                  val.vec[idx] = s;
                }
        }
        auto [it, _] = cache.bd0.emplace(key, std::move(val));
        return it->second.ptr();
      }
      // ABCD = 0 -> CD = AB*, BD = AC*, unique intermediate ABC = D*.
      {
        const KeyU4_6 key = make_key_u4_6(A, B, C, D, AB, AC);
        if (auto it = cache.abcd0.find(key); it != cache.abcd0.end())
          return it->second.ptr();
        const u4::irrep ABC = D.conjugate();
        const int x_max = u4::Eta(AC, B, ABC);
        const int y_max = u4::Eta(AB, C, ABC);
        const auto u6_1 = u4::u4u6db().get_U4U6(
            AC, B, z4, D, ABC, x_max, 1, BD, etaBDmax, 1);
        const auto u6_2 = u4::u4u6db().get_U4U6(
            AB, C, z4, D, ABC, y_max, 1, CD, etaCDmax, 1);
        const auto z6 = u4::u4z6db().get_U4Z6(
            B, A, ABC, C, AB, etaABmax, y_max, AC, etaACmax, x_max);
        CoeffsVal val;
        const size_t total =
            static_cast<size_t>(etaACmax) * etaBDmax * etaABmax * etaCDmax;
        if (total == 1)
        {
          double s = 0.0;
          for (int x = 0; x < x_max; ++x)
            for (int y = 0; y < y_max; ++y)
              s += z6(0, y, 0, x) * u6_1(x, 0, 0, 0) * u6_2(y, 0, 0, 0);
          val.scalar = s;
        }
        else
        {
          val.vec.resize(total);
          for (int d = 0; d < etaACmax; ++d)
            for (int e = 0; e < etaBDmax; ++e)
              for (int a = 0; a < etaABmax; ++a)
                for (int b = 0; b < etaCDmax; ++b)
                {
                  double s = 0.0;
                  for (int x = 0; x < x_max; ++x)
                    for (int y = 0; y < y_max; ++y)
                      s += z6(a, y, d, x) * u6_1(x, 0, e, 0) * u6_2(y, 0, b, 0);
                  const size_t idx =
                      ((static_cast<size_t>(d) * etaBDmax + e) * etaABmax + a) *
                          etaCDmax +
                      b;
                  val.vec[idx] = s;
                }
        }
        auto [it, _] = cache.abcd0.emplace(key, std::move(val));
        return it->second.ptr();
      }
    }

    const KeyU4_9 key{
        pack8((uint8_t)A.P1(), (uint8_t)A.P2(), (uint8_t)A.P3(),
              (uint8_t)B.P1(), (uint8_t)B.P2(), (uint8_t)B.P3(),
              (uint8_t)C.P1(), (uint8_t)C.P2()),
        pack8((uint8_t)C.P3(),
              (uint8_t)D.P1(), (uint8_t)D.P2(), (uint8_t)D.P3(),
              (uint8_t)AB.P1(), (uint8_t)AB.P2(), (uint8_t)AB.P3(),
              (uint8_t)CD.P1()),
        pack8((uint8_t)CD.P2(), (uint8_t)CD.P3(),
              (uint8_t)AC.P1(), (uint8_t)AC.P2(), (uint8_t)AC.P3(),
              (uint8_t)BD.P1(), (uint8_t)BD.P2(), (uint8_t)BD.P3()),
        pack4((uint8_t)ABCD.P1(), (uint8_t)ABCD.P2(), (uint8_t)ABCD.P3(), 0)};
    if (auto it = cache.general.find(key); it != cache.general.end())
      return it->second.ptr();

    const auto view = u4::u4u9db().get_U4U9(
        A, B, C, D, AB, CD, AC, BD, ABCD,
        etaACmax, etaBDmax, etaABCDmax, etaABmax, etaCDmax, etaACBDmax);
    const auto& d = view.data();
    CoeffsVal val;
    if (d.size() == 1) val.scalar = d[0];
    else val.vec.assign(d.begin(), d.end());
    auto [it, _] = cache.general.emplace(key, std::move(val));
    return it->second.ptr();
  }

  inline const double* fetch_U4U9(
      const u4::irrep& A, const u4::irrep& B, const u4::irrep& C,
      const u4::irrep& D, const u4::irrep& AB, const u4::irrep& CD,
      const u4::irrep& AC, const u4::irrep& BD, const u4::irrep& ABCD,
      int etaACmax, int etaBDmax, int etaABCDmax,
      int etaABmax, int etaCDmax, int etaACBDmax)
  {
    thread_local U4U9ThreadCache cache;
    cache.sync();
    return fetch_U4U9(cache, A, B, C, D, AB, CD, AC, BD, ABCD,
                      etaACmax, etaBDmax, etaABCDmax,
                      etaABmax, etaCDmax, etaACBDmax);
  }
} // namespace U3xU4::rme_detail
