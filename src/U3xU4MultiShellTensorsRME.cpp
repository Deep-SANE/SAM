#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

#include <Eigen/Dense>
#include <boost/container_hash/hash.hpp>
#include <boost/unordered/unordered_flat_map.hpp>

#include <convert.h>
#include <ND.h>

#include <U3_U9Coeffs.h>
#include <U4_U9Coeffs.h>

#include <RME.h>
#include <sam.h>
#include <U3xU4irrep.h>
#include <U3xU4MultiShellTensors.h>
#include <U3xU4UnifiedShareGammas.h>

#define FRONT_CREATE // same as lsu3shell
//#define REAR_CREATE

namespace U3xU4
{
  // --- U9 recoupling-coefficient caches + analytical scalar reductions ------
  // Each thread keeps flat-hashed owning caches (boost::unordered_flat_map)
  // returning a raw const double* in standard 6D row-major layout
  //   (AC, BD, ABCD, AB, CD, ACBD).
  // Scalar-irrep shortcuts avoid hitting the global U9 databases completely:
  //   - Two-zero pairs (B=D=0, A=C=0, A=B=0, C=D=0, B=C=0) reduce to an m x m
  //     identity matrix (no hash lookup at all).
  //   - Single-zero cases reduce directly to a single 6-irrep U6 or Z6 table:
  //       * D = 0 (spectator shell):   U9(d,0,c,a,0,f) = Z6(B,A,ABCD,C;AB,AC)(a,c,d,f)
  //       * B = 0 (first active):      U9(d,0,c,0,b,f) = U6(A,C,ABCD,D;AC,CD)(d,f,b,c)
  //       * C = 0 (empty ket shell):   U9(0,e,c,a,0,f) = U6(A,B,ABCD,D;AB,BD)(a,c,e,f)
  // Cleared whenever sam::clear() bumps u9_cache_epoch().
  namespace {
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
        return static_cast<size_t>(mix64(k.a ^ (static_cast<uint64_t>(k.b) * 0x9e3779b97f4a7c15ULL)));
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
        uint64_t h = mix64(k.a ^ (static_cast<uint64_t>(k.c) * 0x9e3779b97f4a7c15ULL));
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
        uint64_t h = mix64(k.a ^ (static_cast<uint64_t>(k.c) * 0x9e3779b97f4a7c15ULL));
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
        uint64_t h = mix64(k.a ^ (static_cast<uint64_t>(k.d) * 0x9e3779b97f4a7c15ULL));
        h = mix64(h ^ k.b);
        return static_cast<size_t>(mix64(h ^ k.c));
      }
    };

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

    // Pointer to a static m x m identity matrix (for two-zero U9 shortcuts).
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

      // Five two-zero analytical identity cases (exact delta_ij = I_m).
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

      // Single-zero reductions directly to 6-irrep U6/Z6 tables.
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

      // General 9-irrep lookup.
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

    // --- Reusable buffers + factored GEMM / fast-path RME step contractor ---
    using RowMatXd =
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    using RowMatMap = Eigen::Map<RowMatXd>;
    using ConstRowMatMap = Eigen::Map<const RowMatXd>;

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

    // Contract left partial RME `L` and single-shell RME `R` with 9-U(3) `U3`
    // and 9-U(4) `U4` into `out` (zero heap allocation once buffers warm up).
    //
    // Output layout matches NDIndex14:
    //   (aLf, aRf, rhoABCD, etaABCD,  aLi, aRi, rhoAC, etaAC,
    //    aL0, aR0, rhoBD,   etaBD,    rhoACBD, etaACBD)
    // collapsed into 5D (af_out, ai_out, a0_out, rhoACBD, etaACBD).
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

      // Path 2: multiplicity-1 contraction (~75% of all steps) -> direct
      // sequential outer product, zero divisions and zero temporary buffers.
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
      const size_t nU3 = rhoACmax * rhoBDmax * rhoABCDmax * rhoACBDmax;
      const size_t nU4 = etaACmax * etaBDmax * etaABCDmax * etaACBDmax;

      // Path 3a: one-sided multiplicity on L (rhoCD == 1 && etaCD == 1),
      // e.g. every spectator shell and simple single-shell RME.
      // 2-step Tucker contraction on L with U4 then U3, outer-product with R.
      if (rhoCDmax == 1 && etaCDmax == 1)
      {
        // Pack U4(eAC, eBD, eABCD, eAB, 0, eACBD) -> u4_p[eAB, e_ext]
        ws.u4_p.resize(etaABmax * nU4);
        const size_t e_pre_max = etaACmax * etaBDmax * etaABCDmax;
        for (size_t ep = 0; ep < e_pre_max; ++ep)
        {
          const double* src_ep = U4 + ep * (etaABmax * etaACBDmax);
          for (size_t eAB = 0; eAB < etaABmax; ++eAB)
            std::memcpy(ws.u4_p.data() + eAB * nU4 + ep * etaACBDmax,
                        src_ep + eAB * etaACBDmax,
                        etaACBDmax * sizeof(double));
        }

        // T1[(mL * rhoAB), nU4] = L[(mL * rhoAB), etaAB] * u4_p[etaAB, nU4]
        ws.t1.resize(mL * rhoABmax * nU4);
        matmul_rm(L_ptr, ws.u4_p.data(), ws.t1.data(),
                  mL * rhoABmax, etaABmax, nU4);

        // Permute T1[mL, rhoAB, nU4] -> T1p[(mL * nU4), rhoAB]
        const double* t1p_ptr = ws.t1.data();
        if (rhoABmax > 1 && nU4 > 1)
        {
          ws.t1p.resize(mL * nU4 * rhoABmax);
          for (size_t il = 0; il < mL; ++il)
            for (size_t rAB = 0; rAB < rhoABmax; ++rAB)
            {
              const double* src = ws.t1.data() + (il * rhoABmax + rAB) * nU4;
              double* d_base = ws.t1p.data() + il * (nU4 * rhoABmax) + rAB;
              for (size_t ie = 0; ie < nU4; ++ie)
                d_base[ie * rhoABmax] = src[ie];
            }
          t1p_ptr = ws.t1p.data();
        }

        // Pack U3(rAC, rBD, rABCD, rAB, 0, rACBD) -> u3_p[rAB, r_ext]
        ws.u3_p.resize(rhoABmax * nU3);
        const size_t r_pre_max = rhoACmax * rhoBDmax * rhoABCDmax;
        for (size_t rp = 0; rp < r_pre_max; ++rp)
        {
          const double* src_rp = U3 + rp * (rhoABmax * rhoACBDmax);
          for (size_t rAB = 0; rAB < rhoABmax; ++rAB)
            std::memcpy(ws.u3_p.data() + rAB * nU3 + rp * rhoACBDmax,
                        src_rp + rAB * rhoACBDmax,
                        rhoACBDmax * sizeof(double));
        }

        // C[(mL * nU4), nU3] = T1p[(mL * nU4), rhoAB] * u3_p[rhoAB, nU3]
        ws.c.resize(mL * nU4 * nU3);
        matmul_rm(t1p_ptr, ws.u3_p.data(), ws.c.data(),
                  mL * nU4, rhoABmax, nU3);

        // Scatter C[mL, e_ext, r_ext] * R[mR] into NDIndex14 output order.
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
      // 2-step Tucker contraction on R with U4 then U3, outer-product with L.
      if (rhoABmax == 1 && etaABmax == 1)
      {
        ws.u4_p.resize(etaCDmax * nU4);
        const size_t e_pre_max = etaACmax * etaBDmax * etaABCDmax;
        for (size_t ep = 0; ep < e_pre_max; ++ep)
        {
          const double* src_ep = U4 + ep * (etaCDmax * etaACBDmax);
          for (size_t eCD = 0; eCD < etaCDmax; ++eCD)
            std::memcpy(ws.u4_p.data() + eCD * nU4 + ep * etaACBDmax,
                        src_ep + eCD * etaACBDmax,
                        etaACBDmax * sizeof(double));
        }

        ws.t1.resize(mR * rhoCDmax * nU4);
        matmul_rm(R_ptr, ws.u4_p.data(), ws.t1.data(),
                  mR * rhoCDmax, etaCDmax, nU4);

        const double* t1p_ptr = ws.t1.data();
        if (rhoCDmax > 1 && nU4 > 1)
        {
          ws.t1p.resize(mR * nU4 * rhoCDmax);
          for (size_t ir = 0; ir < mR; ++ir)
            for (size_t rCD = 0; rCD < rhoCDmax; ++rCD)
            {
              const double* src = ws.t1.data() + (ir * rhoCDmax + rCD) * nU4;
              double* d_base = ws.t1p.data() + ir * (nU4 * rhoCDmax) + rCD;
              for (size_t ie = 0; ie < nU4; ++ie)
                d_base[ie * rhoCDmax] = src[ie];
            }
          t1p_ptr = ws.t1p.data();
        }

        ws.u3_p.resize(rhoCDmax * nU3);
        const size_t r_pre_max = rhoACmax * rhoBDmax * rhoABCDmax;
        for (size_t rp = 0; rp < r_pre_max; ++rp)
        {
          const double* src_rp = U3 + rp * (rhoCDmax * rhoACBDmax);
          for (size_t rCD = 0; rCD < rhoCDmax; ++rCD)
            std::memcpy(ws.u3_p.data() + rCD * nU3 + rp * rhoACBDmax,
                        src_rp + rCD * rhoACBDmax,
                        rhoACBDmax * sizeof(double));
        }

        ws.c.resize(mR * nU4 * nU3);
        matmul_rm(t1p_ptr, ws.u3_p.data(), ws.c.data(),
                  mR * nU4, rhoCDmax, nU3);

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

      // Path 4: general 4-cycle contraction (both L and R have multiplicity > 1).
      //   Step 1: A[mL, etaAB, nU3, rhoCD] = sum_{rhoAB} L[mL, rhoAB, etaAB] * U3[nU3, rhoAB, rhoCD]
      //   Step 2: B[mR, rhoCD, nU4, etaAB] = sum_{etaCD} R[mR, rhoCD, etaCD] * U4[nU4, etaAB, etaCD]
      //   Step 3: C[(mL, nU3), (mR, nU4)]  = sum_{etaAB, rhoCD} A * B^T
      const size_t r_pre_max = rhoACmax * rhoBDmax * rhoABCDmax;
      ws.u3_p.resize(rhoABmax * nU3 * rhoCDmax);
      for (size_t rp = 0; rp < r_pre_max; ++rp)
      {
        const double* src_rp =
            U3 + rp * (rhoABmax * rhoCDmax * rhoACBDmax);
        for (size_t rAB = 0; rAB < rhoABmax; ++rAB)
        {
          double* dst_ab = ws.u3_p.data() + rAB * (nU3 * rhoCDmax) +
                           (rp * rhoACBDmax) * rhoCDmax;
          for (size_t rCD = 0; rCD < rhoCDmax; ++rCD)
          {
            const double* s =
                src_rp + (rAB * rhoCDmax + rCD) * rhoACBDmax;
            for (size_t rACBD = 0; rACBD < rhoACBDmax; ++rACBD)
              dst_ab[rACBD * rhoCDmax + rCD] = s[rACBD];
          }
        }
      }

      // Permute L[mL, rhoAB, etaAB] -> lp[(mL * etaAB), rhoAB]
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

      // GEMM 1: t1[(mL * etaAB), (nU3 * rhoCD)] = lp * u3_p
      const size_t nU3_rCD = nU3 * rhoCDmax;
      ws.t1.resize(mL * etaABmax * nU3_rCD);
      matmul_rm(lp_ptr, ws.u3_p.data(), ws.t1.data(),
                mL * etaABmax, rhoABmax, nU3_rCD);

      // Permute t1[mL, etaAB, nU3, rhoCD] -> ap[(mL * nU3), (etaAB * rhoCD)]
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

      // Pack U4(eAC, eBD, eABCD, eAB, eCD, eACBD) -> u4_p[eCD, (nU4 * etaAB)]
      const size_t e_pre_max = etaACmax * etaBDmax * etaABCDmax;
      const size_t nU4_eAB = nU4 * etaABmax;
      ws.u4_p.resize(etaCDmax * nU4_eAB);
      for (size_t ep = 0; ep < e_pre_max; ++ep)
      {
        const double* src_ep =
            U4 + ep * (etaABmax * etaCDmax * etaACBDmax);
        for (size_t eAB = 0; eAB < etaABmax; ++eAB)
          for (size_t eCD = 0; eCD < etaCDmax; ++eCD)
          {
            const double* s =
                src_ep + (eAB * etaCDmax + eCD) * etaACBDmax;
            double* d = ws.u4_p.data() + eCD * nU4_eAB +
                        (ep * etaACBDmax) * etaABmax + eAB;
            for (size_t eACBD = 0; eACBD < etaACBDmax; ++eACBD)
              d[eACBD * etaABmax] = s[eACBD];
          }
      }

      // GEMM 2 (zero-copy on R_ptr): t2[(mR * rhoCD), (nU4 * etaAB)] = R * u4_p
      ws.t2.resize(mR * rhoCDmax * nU4_eAB);
      matmul_rm(R_ptr, ws.u4_p.data(), ws.t2.data(),
                mR * rhoCDmax, etaCDmax, nU4_eAB);

      // Permute t2[mR, rhoCD, nU4, etaAB] -> bp[(mR * nU4), (etaAB * rhoCD)]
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

      // GEMM 3: C[(mL * nU3), (mR * nU4)] = ap * bp^T
      const size_t rows = mL * nU3;
      const size_t cols = mR * nU4;
      ws.c.resize(rows * cols);
      matmul_rm_bt(ap_ptr, ws.bp.data(), ws.c.data(), rows, K, cols);

      // Scatter C[(mL, r_ext), (mR, e_ext)] into NDIndex14 output order.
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
  }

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
    thread_local RmeContractWorkspace ws;
    single_bufs.resize(ns);
    prefix_bufs.resize(ns);
    std::vector<uint8_t> single_ready(ns, 0);

    auto get_single = [&](size_t k) -> const RmeStepBuf&
    {
      if (!single_ready[k])
      {
        auto rme = RMEdb.get(Gammas_[k], bra.gamma[k], ket.gamma[k], labels);
        assert(!rme.empty());
        auto& sb = single_bufs[k];
        sb.af = rme.afmax();
        sb.ai = rme.aimax();
        sb.a0 = rme.a0max();
        sb.rho = rme.rhomax();
        sb.eta = rme.etamax();
        sb.data.assign(rme.data().begin(), rme.data().end());
        single_ready[k] = 1;
      }
      return single_bufs[k];
    };

    std::vector<sam::RME> RMEs;
    RMEs.reserve(Omegas_LLSSTTstrengths_.size());

    for (const auto& [Omegas_, LLSSTTstrengths_] : Omegas_LLSSTTstrengths_)
    {
      assert(bra.omega.size() == Omegas_.size());

      const auto& s0 = get_single(0);
      prefix_bufs[0].af = s0.af;
      prefix_bufs[0].ai = s0.ai;
      prefix_bufs[0].a0 = s0.a0;
      prefix_bufs[0].rho = s0.rho;
      prefix_bufs[0].eta = s0.eta;
      prefix_bufs[0].data.assign(s0.data.begin(), s0.data.end());

      for (size_t k = 1; k < ns; k++)
      {
        const auto& RMEsR = get_single(k);
        const auto& RMEsL = prefix_bufs[k - 1];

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

        const double* u3_ptr = fetch_U3U9(
            A.u3(), B.u3(), C.u3(), D.u3(), AB.u3(), CD.u3(),
            AC.u3(), BD.u3(), ABCD.u3(), rhoACmax, rhoBDmax,
            rhoABCDmax, rhoABmax, rhoCDmax, rhoACBDmax);

        const int etaACmax = ket.omega[k - 1].etamax();
        const int etaBDmax = Omegas_[k - 1].etamax();
        const int etaABCDmax = bra.omega[k - 1].etamax();
        const int etaABmax = static_cast<int>(RMEsL.eta);
        const int etaCDmax = static_cast<int>(RMEsR.eta);
        const int etaACBDmax = u4::Eta(AC.u4(), BD.u4(), ABCD.u4());

        const double* u4_ptr = fetch_U4U9(
            A.u4(), B.u4(), C.u4(), D.u4(), AB.u4(), CD.u4(),
            AC.u4(), BD.u4(), ABCD.u4(), etaACmax, etaBDmax,
            etaABCDmax, etaABmax, etaCDmax, etaACBDmax);

        contract_rme_step(
            RMEsL, RMEsR, u3_ptr, u4_ptr,
            static_cast<size_t>(rhoACmax), static_cast<size_t>(rhoBDmax),
            static_cast<size_t>(rhoABCDmax), static_cast<size_t>(rhoACBDmax),
            static_cast<size_t>(etaACmax), static_cast<size_t>(etaBDmax),
            static_cast<size_t>(etaABCDmax), static_cast<size_t>(etaACBDmax),
            ws, prefix_bufs[k]);
      }

      const auto& fin = prefix_bufs[ns - 1];
      assert(fin.af == alphamax(bra.gamma, bra.omega));
      assert(fin.ai == alphamax(ket.gamma, ket.omega));
      assert(fin.a0 == alphamax(Gammas_, Omegas_));

      std::vector<double> rmes_out(fin.data.size());
      if (phase == -1)
        for (size_t i = 0; i < fin.data.size(); ++i) rmes_out[i] = -fin.data[i];
      else
        std::memcpy(rmes_out.data(), fin.data.data(),
                    fin.data.size() * sizeof(double));
      RMEs.emplace_back(std::move(rmes_out), fin.af, fin.ai, fin.a0,
                        fin.rho, fin.eta);
    }

    return RMEs;
  }

  // Uncoupling phase directly from a zero-copy UnifiedShareGammas view.
  static int8_t uncoupling_phase(const UnifiedShareGammas& uT,
                                 const ManyNucleonBasis::Irrep& bra,
                                 const ManyNucleonBasis::Irrep& ket)
  {
    if (bra.omega.empty())
      return 1;

    auto shell_ops = [&](size_t s) -> int
    {
      if (uT.is_identity_shell(s)) return 0;
      const auto& G = uT.active_gamma(s);
      return G.num_ads() + G.num_ats();
    };

    int G1 = shell_ops(0),
        G2 = shell_ops(1),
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
      G2 = shell_ops(i);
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

  void UnifiedShareGammas::compute_RMEs(const ManyNucleonBasis::Irrep& bra,
                                        const ManyNucleonBasis::Irrep& ket,
                                        const U3xU4::Table_gelfand& labels,
                                        U3xU4::RME_db& RMEdb,
                                        std::vector<sam::RME>& out,
                                        SingleRmeThreadCache* single_cache) const
  {
    assert(bra.gamma.size() == ket.gamma.size());
    assert(n_shells == ket.gamma.size());
    assert(bra.omega.size() == ket.omega.size());
    assert(ket.gamma.size() == ket.omega.size() + 1);

    const size_t n_br = surviving_omega_idx.size();
    const size_t n_omega = bra.omega.size();
    const auto& all_branches = tensor->Omegas_LLSSTTstrengths();

    out.resize(n_br);
    const auto phase = uncoupling_phase(*this, bra, ket);

    thread_local std::vector<RmeStepBuf> single_bufs;
    thread_local std::vector<RmeStepBuf> prefix_bufs;
    thread_local std::vector<uint8_t> single_ready;
    thread_local std::vector<size_t> branch_order;
    thread_local RmeContractWorkspace ws;

    if (single_bufs.size() < n_shells) single_bufs.resize(n_shells);
    if (prefix_bufs.size() < n_shells) prefix_bufs.resize(n_shells);
    single_ready.assign(n_shells, 0);

    constexpr double kSqrt2 = 1.4142135623730950488016887242097;

    auto get_single = [&](size_t k) -> const RmeStepBuf&
    {
      if (!single_ready[k])
      {
        auto& sb = single_bufs[k];
        const auto& f = bra.gamma[k];
        const auto& i = ket.gamma[k];
        if (is_identity_shell(k))
        {
          const size_t amax = f.alphamax();
          assert(f == i);
          sb.af = amax;
          sb.ai = amax;
          sb.a0 = 1;
          sb.rho = 1;
          sb.eta = 1;
          sb.data.assign(amax * amax, 0.0);
          for (size_t a = 0; a < amax; ++a) sb.data[a * amax + a] = 1.0;
        }
        else
        {
          const auto& T = active_gamma(k);
          const int A_f = f.particles();
          const int A_i = i.particles();

          // Analytical vacuum cases (matches RME_db::get special cases 3.1-3.4).
          if (A_f == 1 && A_i == 0)
          {
            sb.af = sb.ai = sb.a0 = sb.rho = sb.eta = 1;
            sb.data.assign(1, 1.0);
          }
          else if (A_f == 0 && A_i == 1)
          {
            const double n = static_cast<double>(T.shell());
            sb.af = sb.ai = sb.a0 = sb.rho = sb.eta = 1;
            sb.data.assign(1, std::sqrt(2.0 * (n + 1.0) * (n + 2.0)));
          }
          else if (A_f == 2 && A_i == 0)
          {
            sb.af = sb.ai = sb.a0 = sb.rho = sb.eta = 1;
            sb.data.assign(1, kSqrt2);
          }
          else if (A_f == 0 && A_i == 2)
          {
            sb.af = sb.ai = sb.a0 = sb.rho = sb.eta = 1;
            sb.data.assign(1, -kSqrt2 * std::sqrt(static_cast<double>(i.dim())));
          }
          else if (single_cache != nullptr)
          {
            const auto& cached = single_cache->get(T, f, i, labels, RMEdb);
            sb.af = cached.af;
            sb.ai = cached.ai;
            sb.a0 = cached.a0;
            sb.rho = cached.rho;
            sb.eta = cached.eta;
            sb.data.assign(cached.data.begin(), cached.data.end());
          }
          else
          {
            auto rme = RMEdb.get(T, f, i, labels);
            assert(!rme.empty());
            sb.af = rme.afmax();
            sb.ai = rme.aimax();
            sb.a0 = rme.a0max();
            sb.rho = rme.rhomax();
            sb.eta = rme.etamax();
            sb.data.assign(rme.data().begin(), rme.data().end());
          }
        }
        single_ready[k] = 1;
      }
      return single_bufs[k];
    };

    // Leading spectator skip:
    // Every shell s < first_active is an identity operator with identical
    // bra/ket gammas and omegas, so the combined prefix RME across shells
    // [0 .. first_active - 1] is identically the P x P identity matrix
    // (skipping all leading U3U9, U4U9, and contraction steps).
    if (first_active == 0)
    {
      const auto& s0 = get_single(0);
      auto& p0 = prefix_bufs[0];
      p0.af = s0.af;
      p0.ai = s0.ai;
      p0.a0 = s0.a0;
      p0.rho = s0.rho;
      p0.eta = s0.eta;
      p0.data.assign(s0.data.begin(), s0.data.end());
    }
    else
    {
      size_t P = 1;
      for (size_t s = 0; s < first_active; ++s) P *= bra.gamma[s].alphamax();
      for (size_t i = 0; i + 1 < first_active; ++i)
      {
        assert(bra.omega[i].rhomax() == ket.omega[i].rhomax());
        assert(bra.omega[i].etamax() == ket.omega[i].etamax());
        P *= static_cast<size_t>(bra.omega[i].rhomax()) *
             static_cast<size_t>(bra.omega[i].etamax());
      }
      auto& p = prefix_bufs[first_active - 1];
      p.af = P;
      p.ai = P;
      p.a0 = 1;
      p.rho = 1;
      p.eta = 1;
      p.data.assign(P * P, 0.0);
      for (size_t a = 0; a < P; ++a) p.data[a * P + a] = 1.0;
    }

    // Order surviving branches lexicographically by their original Omega chain
    // to maximize prefix sharing across branches while writing results back at
    // each branch's original slot out[b].
    branch_order.resize(n_br);
    for (size_t b = 0; b < n_br; ++b) branch_order[b] = b;
    if (n_br > 2)
    {
      std::sort(branch_order.begin(), branch_order.end(),
                [&](size_t ba, size_t bb)
      {
        const auto& oa = all_branches[surviving_omega_idx[ba]].first;
        const auto& ob = all_branches[surviving_omega_idx[bb]].first;
        for (size_t m = 0; m < oa.size(); ++m)
        {
          if (oa[m].u3u4() != ob[m].u3u4()) return oa[m].u3u4() < ob[m].u3u4();
          if (oa[m].rhomax() != ob[m].rhomax()) return oa[m].rhomax() < ob[m].rhomax();
          if (oa[m].etamax() != ob[m].etamax()) return oa[m].etamax() < ob[m].etamax();
        }
        return false;
      });
    }

    const U3xU4::OmegaElements* prev_omega = nullptr;

    for (size_t pos = 0; pos < n_br; ++pos)
    {
      const size_t b = branch_order[pos];
      const uint32_t orig_idx = surviving_omega_idx[b];
      const auto& cur_omega = all_branches[orig_idx].first;
      const size_t br_off = b * n_omega;

      // Determine the first shell step k that differs from the previous branch.
      size_t start_k = (first_active == 0) ? 1 : first_active;
      if (prev_omega != nullptr && n_shells > 1)
      {
        size_t diff_m = 0;
        while (diff_m < cur_omega.size() &&
               cur_omega[diff_m].u3u4() == (*prev_omega)[diff_m].u3u4() &&
               cur_omega[diff_m].rhomax() == (*prev_omega)[diff_m].rhomax() &&
               cur_omega[diff_m].etamax() == (*prev_omega)[diff_m].etamax())
          ++diff_m;

        // Every step k with active_prefix[k] <= diff_m + 1 depends only on
        // cur_omega[0 .. diff_m - 1], so prefix_bufs[k_reuse] is already exact.
        size_t k_reuse = first_active;
        while (k_reuse + 1 < n_shells &&
               static_cast<size_t>(active_prefix[k_reuse + 1]) <= diff_m + 1)
          ++k_reuse;
        start_k = k_reuse + 1;
      }

      for (size_t k = start_k; k < n_shells; ++k)
      {
        const auto& RMEsR = get_single(k);
        const auto& RMEsL = prefix_bufs[k - 1];

        const U3xU4::irrep& A =
            (k > 1) ? ket.omega[k - 2].u3u4() : ket.gamma[0].u3u4();
        const U3xU4::irrep& B =
            (k > 1) ? omega_u3u4(orig_idx, k - 2) : gamma_u3u4(0);
        const U3xU4::irrep& AB =
            (k > 1) ? bra.omega[k - 2].u3u4() : bra.gamma[0].u3u4();

        const U3xU4::irrep& C = ket.gamma[k];
        const U3xU4::irrep& D = gamma_u3u4(k);
        const U3xU4::irrep& CD = bra.gamma[k];

        const U3xU4::irrep& AC = ket.omega[k - 1];
        const U3xU4::irrep& BD = omega_u3u4(orig_idx, k - 1);
        const U3xU4::irrep& ABCD = bra.omega[k - 1];

        const int rhoACmax = ket.omega[k - 1].rhomax();
        const int rhoBDmax = omega_rhomax(orig_idx, k - 1);
        const int rhoABCDmax = bra.omega[k - 1].rhomax();
        const int rhoABmax = static_cast<int>(RMEsL.rho);
        const int rhoCDmax = static_cast<int>(RMEsR.rho);
        const int rhoACBDmax = static_cast<int>(rho_acbd[br_off + (k - 1)]);

        const double* u3_ptr = fetch_U3U9(
            A.u3(), B.u3(), C.u3(), D.u3(), AB.u3(), CD.u3(),
            AC.u3(), BD.u3(), ABCD.u3(), rhoACmax, rhoBDmax,
            rhoABCDmax, rhoABmax, rhoCDmax, rhoACBDmax);

        const int etaACmax = ket.omega[k - 1].etamax();
        const int etaBDmax = omega_etamax(orig_idx, k - 1);
        const int etaABCDmax = bra.omega[k - 1].etamax();
        const int etaABmax = static_cast<int>(RMEsL.eta);
        const int etaCDmax = static_cast<int>(RMEsR.eta);
        const int etaACBDmax = static_cast<int>(eta_acbd[br_off + (k - 1)]);

        const double* u4_ptr = fetch_U4U9(
            A.u4(), B.u4(), C.u4(), D.u4(), AB.u4(), CD.u4(),
            AC.u4(), BD.u4(), ABCD.u4(), etaACmax, etaBDmax,
            etaABCDmax, etaABmax, etaCDmax, etaACBDmax);

        contract_rme_step(
            RMEsL, RMEsR, u3_ptr, u4_ptr,
            static_cast<size_t>(rhoACmax), static_cast<size_t>(rhoBDmax),
            static_cast<size_t>(rhoABCDmax), static_cast<size_t>(rhoACBDmax),
            static_cast<size_t>(etaACmax), static_cast<size_t>(etaBDmax),
            static_cast<size_t>(etaABCDmax), static_cast<size_t>(etaACBDmax),
            ws, prefix_bufs[k]);
      }

      prev_omega = &cur_omega;

      const auto& fin = prefix_bufs[n_shells - 1];
      assert(fin.af == alphamax(bra.gamma, bra.omega));
      assert(fin.ai == alphamax(ket.gamma, ket.omega));
      assert(fin.a0 == tensor_alphamax(orig_idx));

      std::vector<double> rmes_out(fin.data.size());
      if (phase == -1)
        for (size_t i = 0; i < fin.data.size(); ++i) rmes_out[i] = -fin.data[i];
      else
        std::memcpy(rmes_out.data(), fin.data.data(),
                    fin.data.size() * sizeof(double));
      out[b] = sam::RME(std::move(rmes_out), fin.af, fin.ai, fin.a0,
                        fin.rho, fin.eta);
    }
  }

} // namespace U3xU4
