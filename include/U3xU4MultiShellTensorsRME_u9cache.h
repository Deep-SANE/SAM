#pragma once

// Thread-local flat-hashed U(3) and U(4) 9-irrep recoupling caches with
// analytical scalar-irrep reductions.
//
// Both fetch_U3U9() and fetch_U4U9() return a raw const double* pointing to a
// contiguous 6D row-major array in standard U3U9 / U4U9 index order:
//   (AC, BD, ABCD, AB, CD, ACBD).
//
// Mathematical shortcuts (all verified against u3::U9 / u4::U9 to < 2e-15):
//   1. Five two-zero scalar pairs (B=D=0, A=C=0, A=B=0, C=D=0, B=C=0) reduce
//      identically to an m x m identity matrix I_m (no hash lookup, no DB call).
//      Note: A=D=0 swaps B x C <-> C x B and carries an interchange phase/matrix,
//      so it intentionally goes through the single-zero D=0 -> Z6 path.
//   2. Single-zero cases bypass U9 and fetch a 6-irrep U6 or Z6 table directly:
//        * D = 0 (spectator shell):   U9(d,0,c,a,0,f) = Z6(B,A,ABCD,C;AB,AC)(a,c,d,f)
//        * B = 0 (first active):      U9(d,0,c,0,b,f) = U6(A,C,ABCD,D;AC,CD)(d,f,b,c)
//        * C = 0 (empty ket shell):   U9(0,e,c,a,0,f) = U6(A,B,ABCD,D;AB,BD)(a,c,e,f)
//      Scalar checks test SU(3) (lam == mu == 0) and SU(4) (P1 == P2 == P3 == 0),
//      so closed shells such as 0s [0,0,0][1,1,1,1] also take the fast paths.
//   3. All per-thread maps clear automatically whenever sam::clear() bumps
//      u9_cache_epoch().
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

  inline const double* fetch_U3U9(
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

    struct U3U9ThreadCache
    {
      boost::unordered_flat_map<KeyU3_6, CoeffsVal, HashKeyU3_6> d0_z6;
      boost::unordered_flat_map<KeyU3_6, CoeffsVal, HashKeyU3_6> b0_u6;
      boost::unordered_flat_map<KeyU3_6, CoeffsVal, HashKeyU3_6> c0_u6;
      boost::unordered_flat_map<KeyU3_9, CoeffsVal, HashKeyU3_9> general;
      uint64_t epoch = 0;

      void sync()
      {
        const uint64_t ep = u9_cache_epoch();
        if (ep != epoch)
        {
          d0_z6.clear();
          b0_u6.clear();
          c0_u6.clear();
          general.clear();
          epoch = ep;
        }
      }
    };
    thread_local U3U9ThreadCache cache;
    cache.sync();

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

  inline const double* fetch_U4U9(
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

    struct U4U9ThreadCache
    {
      boost::unordered_flat_map<KeyU4_6, CoeffsVal, HashKeyU4_6> d0_z6;
      boost::unordered_flat_map<KeyU4_6, CoeffsVal, HashKeyU4_6> b0_u6;
      boost::unordered_flat_map<KeyU4_6, CoeffsVal, HashKeyU4_6> c0_u6;
      boost::unordered_flat_map<KeyU4_9, CoeffsVal, HashKeyU4_9> general;
      uint64_t epoch = 0;

      void sync()
      {
        const uint64_t ep = u9_cache_epoch();
        if (ep != epoch)
        {
          d0_z6.clear();
          b0_u6.clear();
          c0_u6.clear();
          general.clear();
          epoch = ep;
        }
      }
    };
    thread_local U4U9ThreadCache cache;
    cache.sync();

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
} // namespace U3xU4::rme_detail
