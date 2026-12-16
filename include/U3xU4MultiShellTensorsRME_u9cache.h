#pragma once

// Per-thread flat-hashed U(3) and U(4) 9-irrep recoupling caches with
// analytical scalar-irrep reductions for all 9 irrep positions.
//
// Both fetch_U3U9() and fetch_U4U9() return a raw const double* pointing to a
// contiguous 6D row-major array in standard U3U9 / U4U9 index order:
//   (AC, BD, ABCD, AB, CD, ACBD).
//
// Memory layout:
//   - All 9 single-zero paths (D, B, C, A, AB, AC, CD, BD, ABCD) share one
//     flat map per group using a 4-bit path tag in the 4-byte-aligned key.
//   - Values are stored as uint32_t offsets into one contiguous pool_ vector
//     (zero per-entry std::vector heap allocations; 2-3x smaller map slots).
//   - A configurable soft per-thread byte cap (SAM_U9_CACHE_MB, default 32 MiB
//     total per thread, split 24 MiB U(3) + 8 MiB U(4); 0 = uncapped) bounds peak RSS.
//   - clear() / sync() releases bucket arrays and pool memory via swap().
//
// Pointer lifetime: a returned pointer into a U(3) cache stays valid until
// the next fetch_U3U9() call on the same thread (and independently for U(4)),
// so fetching U(3) then U(4) and reading both in contract_rme_step() is safe.

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

#include <boost/unordered/unordered_flat_map.hpp>

#include <U3_U9Coeffs.h>
#include <U4_U9Coeffs.h>

#include <sam.h>

namespace U3xU4::rme_detail
{
  inline uint64_t mix64(uint64_t x) noexcept
  {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
  }

  inline uint32_t pack4(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3) noexcept
  {
    return (uint32_t(b0) << 24) | (uint32_t(b1) << 16) |
           (uint32_t(b2) << 8)  | uint32_t(b3);
  }

  inline uint16_t pack2(uint8_t b0, uint8_t b1) noexcept
  {
    return static_cast<uint16_t>((uint16_t(b0) << 8) | uint16_t(b1));
  }

  // Soft per-thread total byte cap across U3+U4 (SAM_U9_CACHE_MB, default
  // 32 MiB; 0 = uncapped). Split 3/4 U3 (24 MiB) and 1/4 U4 (8 MiB) because
  // U(3) has ~10x more unique active 9-irrep keys than U(4), eliminating U3
  // evictions at zero additional RAM cost.
  inline size_t u9_cache_total_cap_bytes() noexcept
  {
    static const size_t cap = []() -> size_t {
      constexpr size_t kDefaultTotalMiB = 32;
      const char* env = std::getenv("SAM_U9_CACHE_MB");
      if (env == nullptr || env[0] == '\0')
        return kDefaultTotalMiB * size_t(1024 * 1024);
      char* end = nullptr;
      const unsigned long long mb = std::strtoull(env, &end, 10);
      if (end == env)
        return kDefaultTotalMiB * size_t(1024 * 1024);
      if (mb == 0) return 0; // uncapped
      return static_cast<size_t>(mb) * size_t(1024 * 1024);
    }();
    return cap;
  }

  template <int Group>
  inline size_t u9_cache_cap_bytes() noexcept
  {
    const size_t total = u9_cache_total_cap_bytes();
    if (total == 0) return 0;
    if constexpr (Group == 3) return (total * 3) / 4;
    else return total / 4;
  }

  enum SingleZeroTag : uint8_t
  {
    kTagD0 = 0,
    kTagB0 = 1,
    kTagC0 = 2,
    kTagA0 = 3,
    kTagAB0 = 4,
    kTagAC0 = 5,
    kTagCD0 = 6,
    kTagBD0 = 7,
    kTagABCD0 = 8,
  };

  // 16 B (align 4) -> map slot with uint32_t offset = 20 B (was 48 B)
  struct KeyU3_6
  {
    uint32_t w0, w1, w2;
    uint8_t tag;
    uint8_t pad0 = 0, pad1 = 0, pad2 = 0;
    bool operator==(const KeyU3_6&) const = default;
  };
  struct HashKeyU3_6
  {
    using is_avalanching = void;

    size_t operator()(const KeyU3_6& k) const noexcept
    {
      const uint64_t a = (uint64_t(k.w0) << 32) | k.w1;
      const uint64_t b = (uint64_t(k.w2) << 8) | k.tag;
      return static_cast<size_t>(mix64(a ^ (b * 0x9e3779b97f4a7c15ULL)));
    }
  };

  // 20 B (align 4) -> map slot with uint32_t offset = 24 B (was 56 B)
  struct KeyU3_9
  {
    uint32_t w0, w1, w2, w3;
    uint16_t w4;
    uint16_t pad = 0;
    bool operator==(const KeyU3_9&) const = default;
  };
  struct HashKeyU3_9
  {
    using is_avalanching = void;

    size_t operator()(const KeyU3_9& k) const noexcept
    {
      const uint64_t a = (uint64_t(k.w0) << 32) | k.w1;
      const uint64_t b = (uint64_t(k.w2) << 32) | k.w3;
      uint64_t h = mix64(a ^ (uint64_t(k.w4) * 0x9e3779b97f4a7c15ULL));
      return static_cast<size_t>(mix64(h ^ b));
    }
  };

  // 20 B (align 4) -> map slot with uint32_t offset = 24 B (was 56 B)
  struct KeyU4_6
  {
    uint32_t w0, w1, w2, w3;
    uint16_t w4;
    uint8_t tag;
    uint8_t pad = 0;
    bool operator==(const KeyU4_6&) const = default;
  };
  struct HashKeyU4_6
  {
    using is_avalanching = void;

    size_t operator()(const KeyU4_6& k) const noexcept
    {
      const uint64_t a = (uint64_t(k.w0) << 32) | k.w1;
      const uint64_t b = (uint64_t(k.w2) << 32) | k.w3;
      const uint64_t t = (uint64_t(k.w4) << 8) | k.tag;
      uint64_t h = mix64(a ^ (t * 0x9e3779b97f4a7c15ULL));
      return static_cast<size_t>(mix64(h ^ b));
    }
  };

  // 28 B (align 4) -> map slot with uint32_t offset = 32 B (was 64 B)
  struct KeyU4_9
  {
    uint32_t w0, w1, w2, w3, w4, w5, w6;
    bool operator==(const KeyU4_9&) const = default;
  };
  struct HashKeyU4_9
  {
    using is_avalanching = void;

    size_t operator()(const KeyU4_9& k) const noexcept
    {
      const uint64_t a = (uint64_t(k.w0) << 32) | k.w1;
      const uint64_t b = (uint64_t(k.w2) << 32) | k.w3;
      const uint64_t c = (uint64_t(k.w4) << 32) | k.w5;
      uint64_t h = mix64(a ^ (uint64_t(k.w6) * 0x9e3779b97f4a7c15ULL));
      h = mix64(h ^ b);
      return static_cast<size_t>(mix64(h ^ c));
    }
  };

  // Pointer to a static m x m identity matrix (used by two-zero U9 shortcuts).
  // Templated on Group (3 for U(3), 4 for U(4)) so concurrent U(3)+U(4) fetches
  // in the same contraction step have independent fallback buffers for m > 64.
  template <int Group = 0>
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
    thread_local uint64_t big_id_epoch = 0;
    if (const uint64_t ep = u9_cache_epoch(); ep != big_id_epoch)
    {
      std::vector<double>{}.swap(big_id);
      big_id_epoch = ep;
    }
    if (big_id.size() != m * m)
    {
      big_id.assign(m * m, 0.0);
      for (size_t i = 0; i < m; ++i) big_id[i * m + i] = 1.0;
    }
    return big_id.data();
  }

  inline bool is_su3_scalar(const u3::irrep& x) noexcept
  {
    return x.lam() == 0 && x.mu() == 0;
  }

  inline bool is_su4_scalar(const u4::irrep& x) noexcept
  {
    return x.P1() == 0 && x.P2() == 0 && x.P3() == 0;
  }

  inline KeyU3_6 make_key_u3_6(uint8_t tag,
                               const u3::irrep& r0, const u3::irrep& r1,
                               const u3::irrep& r2, const u3::irrep& r3,
                               const u3::irrep& r4, const u3::irrep& r5) noexcept
  {
    return {
        pack4((uint8_t)r0.lam(), (uint8_t)r0.mu(),
              (uint8_t)r1.lam(), (uint8_t)r1.mu()),
        pack4((uint8_t)r2.lam(), (uint8_t)r2.mu(),
              (uint8_t)r3.lam(), (uint8_t)r3.mu()),
        pack4((uint8_t)r4.lam(), (uint8_t)r4.mu(),
              (uint8_t)r5.lam(), (uint8_t)r5.mu()),
        tag};
  }

  inline KeyU4_6 make_key_u4_6(uint8_t tag,
                               const u4::irrep& r0, const u4::irrep& r1,
                               const u4::irrep& r2, const u4::irrep& r3,
                               const u4::irrep& r4, const u4::irrep& r5) noexcept
  {
    return {
        pack4((uint8_t)r0.P1(), (uint8_t)r0.P2(), (uint8_t)r0.P3(),
              (uint8_t)r1.P1()),
        pack4((uint8_t)r1.P2(), (uint8_t)r1.P3(),
              (uint8_t)r2.P1(), (uint8_t)r2.P2()),
        pack4((uint8_t)r2.P3(),
              (uint8_t)r3.P1(), (uint8_t)r3.P2(), (uint8_t)r3.P3()),
        pack4((uint8_t)r4.P1(), (uint8_t)r4.P2(), (uint8_t)r4.P3(),
              (uint8_t)r5.P1()),
        pack2((uint8_t)r5.P2(), (uint8_t)r5.P3()),
        tag};
  }

  // Permute 4D src(a, c, d, f) -> dst(d, c, a, f) directly into pool slice.
  inline void perm_acdf_to_dcaf_into(const double* src, double* dst,
                                     int a_max, int c_max, int d_max, int f_max)
  {
    const size_t total =
        static_cast<size_t>(a_max) * c_max * d_max * f_max;
    if (total == 1)
    {
      dst[0] = src[0];
      return;
    }
    if (a_max == 1 && d_max == 1)
    {
      std::memcpy(dst, src, total * sizeof(double));
      return;
    }
    for (int d = 0; d < d_max; ++d)
      for (int c = 0; c < c_max; ++c)
        for (int a = 0; a < a_max; ++a)
        {
          const size_t dst_off =
              ((static_cast<size_t>(d) * c_max + c) * a_max + a) * f_max;
          const size_t src_off =
              ((static_cast<size_t>(a) * c_max + c) * d_max + d) * f_max;
          std::memcpy(dst + dst_off, src + src_off,
                      static_cast<size_t>(f_max) * sizeof(double));
        }
  }

  // Permute 4D src(d, f, b, c) -> dst(d, c, b, f) directly into pool slice.
  inline void perm_dfbc_to_dcbf_into(const double* src, double* dst,
                                     int d_max, int f_max, int b_max, int c_max)
  {
    const size_t total =
        static_cast<size_t>(d_max) * f_max * b_max * c_max;
    if (total == 1)
    {
      dst[0] = src[0];
      return;
    }
    if (f_max == 1 && c_max == 1)
    {
      std::memcpy(dst, src, total * sizeof(double));
      return;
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
            dst[dst_idx] = src[src_idx];
          }
  }

  inline const double* scalar_sign_ptr(double s) noexcept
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

  template <typename Key>
  inline Key empty_u9_key() noexcept
  {
    Key k{};
    if constexpr (std::is_same_v<Key, KeyU3_6> || std::is_same_v<Key, KeyU4_6>)
      k.tag = 0xFFu;
    else if constexpr (std::is_same_v<Key, KeyU3_9>)
      k.pad = 1u;
    else if constexpr (std::is_same_v<Key, KeyU4_9>)
      k.w6 = 0xFFu;
    return k;
  }

  template <int Group, typename Key6, typename Hash6, typename Key9,
            typename Hash9>
  struct U9ThreadCacheBase
  {
    static constexpr uint32_t kZeroOffset   = 0xFFFFFFFFu;
    static constexpr uint32_t kInlineScalar = 0xFFFFFFFEu;
    static constexpr uint32_t kScalarBit    = 0x80000000u;
    static constexpr uint32_t kOffMask      = 0x7FFFFFFFu;
    static constexpr double kZeroTol = 1e-14;

    static constexpr size_t kSzL1Size  = 1024; // 32 KiB per group
    static constexpr size_t kSzL1Mask  = kSzL1Size - 1;
    static constexpr size_t kGenL1Size = 512;  // 16-20 KiB per group
    static constexpr size_t kGenL1Mask = kGenL1Size - 1;

    struct SzSlot
    {
      Key6 key = empty_u9_key<Key6>();
      uint32_t off = kZeroOffset;
      double scalar = 0.0;
    };

    struct GenSlot
    {
      Key9 key = empty_u9_key<Key9>();
      uint32_t off = kZeroOffset;
      double scalar = 0.0;
    };

    std::unique_ptr<SzSlot[]> sz_l1;
    std::unique_ptr<GenSlot[]> gen_l1;
    boost::unordered_flat_map<Key6, uint32_t, Hash6> single_zero;
    boost::unordered_flat_map<Key9, uint32_t, Hash9> general;
    std::vector<double> pool_;
    uint64_t epoch = 0;

    void reset_l1() noexcept
    {
      if (sz_l1)
      {
        const Key6 ek = empty_u9_key<Key6>();
        for (size_t i = 0; i < kSzL1Size; ++i) sz_l1[i].key = ek;
      }
      if (gen_l1)
      {
        const Key9 ek = empty_u9_key<Key9>();
        for (size_t i = 0; i < kGenL1Size; ++i) gen_l1[i].key = ek;
      }
    }

#if defined(__GNUC__) || defined(__clang__)
    __attribute__((noinline))
#endif
    void init_sz_l1()
    {
      sz_l1 = std::make_unique<SzSlot[]>(kSzL1Size);
    }

#if defined(__GNUC__) || defined(__clang__)
    __attribute__((noinline))
#endif
    void init_gen_l1()
    {
      gen_l1 = std::make_unique<GenSlot[]>(kGenL1Size);
    }

    static bool is_zero_block(const double* p, size_t n) noexcept
    {
      for (size_t i = 0; i < n; ++i)
        if (std::fabs(p[i]) >= kZeroTol) return false;
      return true;
    }

    size_t used_bytes() const noexcept
    {
      return single_zero.size() *
                 (sizeof(std::pair<const Key6, uint32_t>) + 1) +
             general.size() *
                 (sizeof(std::pair<const Key9, uint32_t>) + 1) +
             pool_.size() * sizeof(double);
    }

    size_t approx_bytes() const noexcept
    {
      return single_zero.bucket_count() *
                 (sizeof(std::pair<const Key6, uint32_t>) + 1) +
             general.bucket_count() *
                 (sizeof(std::pair<const Key9, uint32_t>) + 1) +
             pool_.capacity() * sizeof(double);
    }

    void clear()
    {
      sz_l1.reset();
      gen_l1.reset();
      decltype(single_zero){}.swap(single_zero);
      decltype(general){}.swap(general);
      std::vector<double>{}.swap(pool_);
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

    // Enforce the soft per-thread byte cap before inserting a zero sentinel
    // (0 pool bytes, map slot only).
    void maybe_evict_for_zero()
    {
      const size_t cap = u9_cache_cap_bytes<Group>();
      const size_t used_limit = (cap * 2) / 3;
      if (cap != 0 && used_bytes() > used_limit &&
          (!single_zero.empty() || !general.empty()))
      {
        if (approx_bytes() > cap)
        {
          clear();
        }
        else
        {
          reset_l1();
          single_zero.clear();
          general.clear();
          pool_.clear();
        }
      }
    }

    // Reserve a contiguous slice of `total` doubles in pool_, enforcing the
    // soft per-thread byte cap before appending.
    double* alloc_entry(size_t total, uint32_t& out_off)
    {
      const size_t cap = u9_cache_cap_bytes<Group>();
      const size_t used_limit = (cap * 2) / 3;
      if ((cap != 0 && used_bytes() + total * sizeof(double) > used_limit &&
           (!pool_.empty() || !single_zero.empty() || !general.empty())) ||
          pool_.size() + total >= static_cast<size_t>(kScalarBit))
      {
        if (cap != 0 && approx_bytes() > cap)
        {
          clear();
        }
        else
        {
          reset_l1();
          single_zero.clear();
          general.clear();
          pool_.clear();
        }
      }
      out_off = static_cast<uint32_t>(pool_.size());
      pool_.resize(pool_.size() + total);
      return pool_.data() + out_off;
    }

    // Reclaim a just-allocated slice if all entries vanish (< kZeroTol),
    // returning kZeroOffset (0 pool bytes) or `off` unchanged.
    uint32_t finalize_entry(uint32_t off, size_t total) noexcept
    {
      assert(pool_.size() == static_cast<size_t>(off) + total);
      if (is_zero_block(pool_.data() + off, total))
      {
        pool_.resize(off);
        return kZeroOffset;
      }
      return off;
    }

    // L1-front lookup for single-zero keys. Sets `found = true` on hit (either
    // L1 or backing flat map); returns nullptr for cached zero blocks.
    inline const double* find_sz(const Key6& key, bool& found)
    {
      const size_t h = Hash6{}(key);
      if (!sz_l1) [[unlikely]] init_sz_l1();
      SzSlot& slot = sz_l1[h & kSzL1Mask];
      if (slot.key == key) [[likely]]
      {
        found = true;
        if (slot.off == kInlineScalar) return &slot.scalar;
        if (slot.off == kZeroOffset) return nullptr;
        return pool_.data() + slot.off;
      }
      if (auto it = single_zero.find(key); it != single_zero.end())
      {
        found = true;
        const uint32_t enc = it->second;
        slot.key = key;
        if (enc == kZeroOffset)
        {
          slot.off = kZeroOffset;
          return nullptr;
        }
        if (enc & kScalarBit)
        {
          const double v = pool_[enc & kOffMask];
          slot.off = kInlineScalar;
          slot.scalar = v;
          return &slot.scalar;
        }
        slot.off = enc;
        return pool_.data() + enc;
      }
      found = false;
      return nullptr;
    }

    // Insert a freshly built single-zero entry into both flat map and L1 slot.
    inline const double* store_sz(const Key6& key, uint32_t off, size_t total)
    {
      const uint32_t enc = (off == kZeroOffset)
                               ? kZeroOffset
                               : ((total == 1) ? (off | kScalarBit) : off);
      single_zero.emplace(key, enc);
      if (!sz_l1) [[unlikely]] init_sz_l1();
      SzSlot& slot = sz_l1[Hash6{}(key) & kSzL1Mask];
      slot.key = key;
      if (off == kZeroOffset)
      {
        slot.off = kZeroOffset;
        return nullptr;
      }
      if (total == 1)
      {
        slot.off = kInlineScalar;
        slot.scalar = pool_[off];
        return &slot.scalar;
      }
      slot.off = off;
      return pool_.data() + off;
    }

    // L1-front lookup for general 9-irrep keys.
    inline const double* find_gen(const Key9& key, bool& found)
    {
      const size_t h = Hash9{}(key);
      if (!gen_l1) [[unlikely]] init_gen_l1();
      GenSlot& slot = gen_l1[h & kGenL1Mask];
      if (slot.key == key) [[likely]]
      {
        found = true;
        if (slot.off == kInlineScalar) return &slot.scalar;
        if (slot.off == kZeroOffset) return nullptr;
        return pool_.data() + slot.off;
      }
      if (auto it = general.find(key); it != general.end())
      {
        found = true;
        const uint32_t enc = it->second;
        slot.key = key;
        if (enc == kZeroOffset)
        {
          slot.off = kZeroOffset;
          return nullptr;
        }
        if (enc & kScalarBit)
        {
          const double v = pool_[enc & kOffMask];
          slot.off = kInlineScalar;
          slot.scalar = v;
          return &slot.scalar;
        }
        slot.off = enc;
        return pool_.data() + enc;
      }
      found = false;
      return nullptr;
    }

    // Insert a freshly built general 9-irrep entry into both flat map and L1.
    inline const double* store_gen(const Key9& key, uint32_t off, size_t total)
    {
      const uint32_t enc = (off == kZeroOffset)
                               ? kZeroOffset
                               : ((total == 1) ? (off | kScalarBit) : off);
      general.emplace(key, enc);
      if (!gen_l1) [[unlikely]] init_gen_l1();
      GenSlot& slot = gen_l1[Hash9{}(key) & kGenL1Mask];
      slot.key = key;
      if (off == kZeroOffset)
      {
        slot.off = kZeroOffset;
        return nullptr;
      }
      if (total == 1)
      {
        slot.off = kInlineScalar;
        slot.scalar = pool_[off];
        return &slot.scalar;
      }
      slot.off = off;
      return pool_.data() + off;
    }

    const double* at(uint32_t off) const noexcept
    {
      return (off == kZeroOffset) ? nullptr : (pool_.data() + (off & kOffMask));
    }
  };

  using U3U9ThreadCache =
      U9ThreadCacheBase<3, KeyU3_6, HashKeyU3_6, KeyU3_9, HashKeyU3_9>;
  using U4U9ThreadCache =
      U9ThreadCacheBase<4, KeyU4_6, HashKeyU4_6, KeyU4_9, HashKeyU4_9>;

  // Cold miss paths for fetch_U3U9() (outlined so the hot lookup path stays
  // compact and I-cache friendly inside compute_RMEs_stream()).
#if defined(__GNUC__) || defined(__clang__)
  __attribute__((noinline))
#endif
  inline const double* fetch_U3U9_sz_miss(
      U3U9ThreadCache& cache, const KeyU3_6& key,
      const u3::irrep& A, const u3::irrep& B, const u3::irrep& C,
      const u3::irrep& D, const u3::irrep& AB, const u3::irrep& CD,
      const u3::irrep& AC, const u3::irrep& BD, const u3::irrep& ABCD,
      int rhoACmax, int rhoBDmax, int rhoABCDmax,
      int rhoABmax, int rhoCDmax, int rhoACBDmax)
  {
    const u3::irrep z3(0, 0);
    switch (key.tag)
    {
      case kTagC0:
      {
        const auto u6 = u3::u3u6db().get_U3U6(
            A, B, ABCD, D, AB, rhoABmax, rhoABCDmax, BD, rhoBDmax, rhoACBDmax);
        const size_t total =
            static_cast<size_t>(rhoABmax) * rhoABCDmax * rhoBDmax * rhoACBDmax;
        if (U3U9ThreadCache::is_zero_block(u6.data().data(), total))
        {
          cache.maybe_evict_for_zero();
          return cache.store_sz(key, U3U9ThreadCache::kZeroOffset, 0);
        }
        uint32_t off = 0;
        double* dst = cache.alloc_entry(total, off);
        perm_acdf_to_dcaf_into(u6.data().data(), dst,
                               rhoABmax, rhoABCDmax, rhoBDmax, rhoACBDmax);
        return cache.store_sz(key, off, total);
      }
      case kTagD0:
      {
        const auto z6 = u3::u3z6db().get_U3Z6(
            B, A, ABCD, C, AB, rhoABmax, rhoABCDmax, AC, rhoACmax, rhoACBDmax);
        const size_t total =
            static_cast<size_t>(rhoABmax) * rhoABCDmax * rhoACmax * rhoACBDmax;
        if (U3U9ThreadCache::is_zero_block(z6.data().data(), total))
        {
          cache.maybe_evict_for_zero();
          return cache.store_sz(key, U3U9ThreadCache::kZeroOffset, 0);
        }
        uint32_t off = 0;
        double* dst = cache.alloc_entry(total, off);
        perm_acdf_to_dcaf_into(z6.data().data(), dst,
                               rhoABmax, rhoABCDmax, rhoACmax, rhoACBDmax);
        return cache.store_sz(key, off, total);
      }
      case kTagB0:
      {
        const auto u6 = u3::u3u6db().get_U3U6(
            A, C, ABCD, D, AC, rhoACmax, rhoACBDmax, CD, rhoCDmax, rhoABCDmax);
        const size_t total =
            static_cast<size_t>(rhoACmax) * rhoACBDmax * rhoCDmax * rhoABCDmax;
        if (U3U9ThreadCache::is_zero_block(u6.data().data(), total))
        {
          cache.maybe_evict_for_zero();
          return cache.store_sz(key, U3U9ThreadCache::kZeroOffset, 0);
        }
        uint32_t off = 0;
        double* dst = cache.alloc_entry(total, off);
        perm_dfbc_to_dcbf_into(u6.data().data(), dst,
                               rhoACmax, rhoACBDmax, rhoCDmax, rhoABCDmax);
        return cache.store_sz(key, off, total);
      }
      case kTagA0:
      {
        const auto z6_core = u3::u3z6db().get_U3Z6(
            C, D, ABCD, B, CD, rhoCDmax, rhoABCDmax, BD, rhoBDmax, rhoACBDmax);
        const size_t total =
            static_cast<size_t>(rhoBDmax) * rhoABCDmax * rhoCDmax * rhoACBDmax;
        if (U3U9ThreadCache::is_zero_block(z6_core.data().data(),
                                           z6_core.data().size()))
        {
          cache.maybe_evict_for_zero();
          return cache.store_sz(key, U3U9ThreadCache::kZeroOffset, 0);
        }
        uint32_t off = 0;
        if (total == 1)
        {
          const double val = u3::detail::phi3(C, D, CD) *
                             u3::detail::phi3(B, CD, ABCD) *
                             u3::detail::phi3(D, B, BD) *
                             u3::detail::phi3(BD, C, ABCD) * z6_core.data()[0];
          if (std::fabs(val) < U3U9ThreadCache::kZeroTol)
          {
            cache.maybe_evict_for_zero();
            return cache.store_sz(key, U3U9ThreadCache::kZeroOffset, 0);
          }
          double* dst = cache.alloc_entry(1, off);
          dst[0] = val;
        }
        else
        {
          double* dst = cache.alloc_entry(total, off);
          const auto pCD = get_u3phi(C, D, CD, rhoCDmax);
          const auto pBCD = get_u3phi(B, CD, ABCD, rhoABCDmax);
          const auto pDB = get_u3phi(D, B, BD, rhoBDmax);
          const auto pBDC = get_u3phi(BD, C, ABCD, rhoACBDmax);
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
                  dst[idx] = s;
                }
          off = cache.finalize_entry(off, total);
        }
        return cache.store_sz(key, off, total);
      }
      case kTagCD0:
      {
        const int rAC_D = u3::Rho(AC, D, A);
        const auto z6 = u3::u3z6db().get_U3Z6(
            D, C, A, A, z3, 1, 1, AC, rhoACmax, rAC_D);
        const auto u6 = u3::u3u6db().get_U3U6(
            AC, D, AB, B, A, rAC_D, rhoABmax, BD, rhoBDmax, rhoACBDmax);
        const auto pCA = get_u3phi(C, A, AC, rhoACmax);
        const auto pDB = get_u3phi(D, B, BD, rhoBDmax);
        const size_t total =
            static_cast<size_t>(rhoACmax) * rhoBDmax * rhoABmax * rhoACBDmax;
        uint32_t off = 0;
        if (total == 1)
        {
          double u_ab0 = 0.0;
          for (int x = 0; x < rAC_D; ++x)
            u_ab0 += z6(0, 0, 0, x) * u6(x, 0, 0, 0);
          const double val = pCA(0, 0, 0, 0) * pDB(0, 0, 0, 0) * u_ab0;
          if (std::fabs(val) < U3U9ThreadCache::kZeroTol)
          {
            cache.maybe_evict_for_zero();
            return cache.store_sz(key, U3U9ThreadCache::kZeroOffset, 0);
          }
          double* dst = cache.alloc_entry(1, off);
          dst[0] = val;
        }
        else
        {
          double* dst = cache.alloc_entry(total, off);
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
                  dst[idx] = s;
                }
          off = cache.finalize_entry(off, total);
        }
        return cache.store_sz(key, off, total);
      }
      case kTagAB0:
      {
        const int rAC_B = u3::Rho(AC, B, C);
        const auto z6 = u3::u3z6db().get_U3Z6(
            B, A, C, C, z3, 1, 1, AC, rhoACmax, rAC_B);
        const auto u6 = u3::u3u6db().get_U3U6(
            AC, B, CD, D, C, rAC_B, rhoCDmax, BD, rhoBDmax, rhoACBDmax);
        const size_t total =
            static_cast<size_t>(rhoACmax) * rhoBDmax * rhoCDmax * rhoACBDmax;
        uint32_t off = 0;
        if (total == 1)
        {
          double s = 0.0;
          for (int x = 0; x < rAC_B; ++x) s += z6(0, 0, 0, x) * u6(x, 0, 0, 0);
          if (std::fabs(s) < U3U9ThreadCache::kZeroTol)
          {
            cache.maybe_evict_for_zero();
            return cache.store_sz(key, U3U9ThreadCache::kZeroOffset, 0);
          }
          double* dst = cache.alloc_entry(1, off);
          dst[0] = s;
        }
        else
        {
          double* dst = cache.alloc_entry(total, off);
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
                  dst[idx] = s;
                }
          off = cache.finalize_entry(off, total);
        }
        return cache.store_sz(key, off, total);
      }
      case kTagBD0:
      {
        const int rAB_D = u3::Rho(AB, D, A);
        const auto z6 = u3::u3z6db().get_U3Z6(
            D, B, A, A, z3, 1, 1, AB, rhoABmax, rAB_D);
        const auto u6 = u3::u3u6db().get_U3U6(
            AB, D, AC, C, A, rAB_D, rhoACmax, CD, rhoCDmax, rhoABCDmax);
        const auto pBA = get_u3phi(B, A, AB, rhoABmax);
        const auto pDC = get_u3phi(D, C, CD, rhoCDmax);
        const size_t total =
            static_cast<size_t>(rhoACmax) * rhoABCDmax * rhoABmax * rhoCDmax;
        uint32_t off = 0;
        if (total == 1)
        {
          double u_ab0 = 0.0;
          for (int x = 0; x < rAB_D; ++x)
            u_ab0 += z6(0, 0, 0, x) * u6(x, 0, 0, 0);
          const double val = pBA(0, 0, 0, 0) * pDC(0, 0, 0, 0) * u_ab0;
          if (std::fabs(val) < U3U9ThreadCache::kZeroTol)
          {
            cache.maybe_evict_for_zero();
            return cache.store_sz(key, U3U9ThreadCache::kZeroOffset, 0);
          }
          double* dst = cache.alloc_entry(1, off);
          dst[0] = val;
        }
        else
        {
          double* dst = cache.alloc_entry(total, off);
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
                  dst[idx] = s;
                }
          off = cache.finalize_entry(off, total);
        }
        return cache.store_sz(key, off, total);
      }
      case kTagAC0:
      {
        const int rAB_C = u3::Rho(AB, C, B);
        const auto z6 = u3::u3z6db().get_U3Z6(
            C, A, B, B, z3, 1, 1, AB, rhoABmax, rAB_C);
        const auto u6 = u3::u3u6db().get_U3U6(
            AB, C, BD, D, B, rAB_C, rhoBDmax, CD, rhoCDmax, rhoABCDmax);
        const size_t total =
            static_cast<size_t>(rhoBDmax) * rhoABCDmax * rhoABmax * rhoCDmax;
        uint32_t off = 0;
        if (total == 1)
        {
          double s = 0.0;
          for (int x = 0; x < rAB_C; ++x) s += z6(0, 0, 0, x) * u6(x, 0, 0, 0);
          if (std::fabs(s) < U3U9ThreadCache::kZeroTol)
          {
            cache.maybe_evict_for_zero();
            return cache.store_sz(key, U3U9ThreadCache::kZeroOffset, 0);
          }
          double* dst = cache.alloc_entry(1, off);
          dst[0] = s;
        }
        else
        {
          double* dst = cache.alloc_entry(total, off);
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
                  dst[idx] = s;
                }
          off = cache.finalize_entry(off, total);
        }
        return cache.store_sz(key, off, total);
      }
      default: // kTagABCD0
      {
        const u3::irrep ABC = D.conjugate();
        const int x_max = u3::Rho(AC, B, ABC);
        const int y_max = u3::Rho(AB, C, ABC);
        const auto u6_1 = u3::u3u6db().get_U3U6(
            AC, B, z3, D, ABC, x_max, 1, BD, rhoBDmax, 1);
        const auto u6_2 = u3::u3u6db().get_U3U6(
            AB, C, z3, D, ABC, y_max, 1, CD, rhoCDmax, 1);
        const auto z6 = u3::u3z6db().get_U3Z6(
            B, A, ABC, C, AB, rhoABmax, y_max, AC, rhoACmax, x_max);
        const size_t total =
            static_cast<size_t>(rhoACmax) * rhoBDmax * rhoABmax * rhoCDmax;
        uint32_t off = 0;
        if (total == 1)
        {
          double s = 0.0;
          for (int x = 0; x < x_max; ++x)
            for (int y = 0; y < y_max; ++y)
              s += z6(0, y, 0, x) * u6_1(x, 0, 0, 0) * u6_2(y, 0, 0, 0);
          if (std::fabs(s) < U3U9ThreadCache::kZeroTol)
          {
            cache.maybe_evict_for_zero();
            return cache.store_sz(key, U3U9ThreadCache::kZeroOffset, 0);
          }
          double* dst = cache.alloc_entry(1, off);
          dst[0] = s;
        }
        else
        {
          double* dst = cache.alloc_entry(total, off);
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
                  dst[idx] = s;
                }
          off = cache.finalize_entry(off, total);
        }
        return cache.store_sz(key, off, total);
      }
    }
  }

#if defined(__GNUC__) || defined(__clang__)
  __attribute__((noinline))
#endif
  inline const double* fetch_U3U9_gen_miss(
      U3U9ThreadCache& cache, const KeyU3_9& key,
      const u3::irrep& A, const u3::irrep& B, const u3::irrep& C,
      const u3::irrep& D, const u3::irrep& AB, const u3::irrep& CD,
      const u3::irrep& AC, const u3::irrep& BD, const u3::irrep& ABCD,
      int rhoACmax, int rhoBDmax, int rhoABCDmax,
      int rhoABmax, int rhoCDmax, int rhoACBDmax)
  {
    const auto view = u3::u3u9db().get_U3U9(
        A, B, C, D, AB, CD, AC, BD, ABCD,
        rhoACmax, rhoBDmax, rhoABCDmax, rhoABmax, rhoCDmax, rhoACBDmax);
    const auto& d = view.data();
    if (U3U9ThreadCache::is_zero_block(d.data(), d.size()))
    {
      cache.maybe_evict_for_zero();
      return cache.store_gen(key, U3U9ThreadCache::kZeroOffset, 0);
    }
    uint32_t off = 0;
    double* dst = cache.alloc_entry(d.size(), off);
    std::memcpy(dst, d.data(), d.size() * sizeof(double));
    return cache.store_gen(key, off, d.size());
  }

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
      return identity_matrix_ptr<3>(m);
    }
    if (zA && zD && rhoABCDmax == 1)
      return scalar_sign_ptr(u3::detail::phi3(B, C, ABCD));

    if (zC || zD || zB || zA)
    {
      const KeyU3_6 key =
          zC ? make_key_u3_6(kTagC0, A, B, ABCD, D, AB, BD)
             : (zD ? make_key_u3_6(kTagD0, B, A, ABCD, C, AB, AC)
                   : (zB ? make_key_u3_6(kTagB0, A, C, ABCD, D, AC, CD)
                         : make_key_u3_6(kTagA0, C, D, ABCD, B, CD, BD)));
      bool found = false;
      const double* hit = cache.find_sz(key, found);
      if (found) [[likely]] return hit;
      return fetch_U3U9_sz_miss(
          cache, key, A, B, C, D, AB, CD, AC, BD, ABCD,
          rhoACmax, rhoBDmax, rhoABCDmax, rhoABmax, rhoCDmax, rhoACBDmax);
    }

    const bool zCD = is_su3_scalar(CD);
    const bool zAB = is_su3_scalar(AB);
    const bool zBD = is_su3_scalar(BD);
    const bool zAC = is_su3_scalar(AC);
    const bool zABCD = is_su3_scalar(ABCD);

    if (zCD || zAB || zBD || zAC || zABCD)
    {
      const KeyU3_6 key =
          zCD ? make_key_u3_6(kTagCD0, A, B, C, AB, AC, BD)
              : (zAB ? make_key_u3_6(kTagAB0, A, C, D, CD, AC, BD)
                     : (zBD ? make_key_u3_6(kTagBD0, A, B, C, AB, CD, AC)
                            : (zAC ? make_key_u3_6(kTagAC0, A, B, D, AB, CD, BD)
                                   : make_key_u3_6(kTagABCD0, A, B, C, D, AB, AC))));
      bool found = false;
      const double* hit = cache.find_sz(key, found);
      if (found) [[likely]] return hit;
      return fetch_U3U9_sz_miss(
          cache, key, A, B, C, D, AB, CD, AC, BD, ABCD,
          rhoACmax, rhoBDmax, rhoABCDmax, rhoABmax, rhoCDmax, rhoACBDmax);
    }

    const KeyU3_9 key{
        pack4((uint8_t)A.lam(), (uint8_t)A.mu(),
              (uint8_t)B.lam(), (uint8_t)B.mu()),
        pack4((uint8_t)C.lam(), (uint8_t)C.mu(),
              (uint8_t)D.lam(), (uint8_t)D.mu()),
        pack4((uint8_t)AB.lam(), (uint8_t)AB.mu(),
              (uint8_t)CD.lam(), (uint8_t)CD.mu()),
        pack4((uint8_t)AC.lam(), (uint8_t)AC.mu(),
              (uint8_t)BD.lam(), (uint8_t)BD.mu()),
        pack2((uint8_t)ABCD.lam(), (uint8_t)ABCD.mu())};
    bool found = false;
    const double* hit = cache.find_gen(key, found);
    if (found) [[likely]] return hit;
    return fetch_U3U9_gen_miss(
        cache, key, A, B, C, D, AB, CD, AC, BD, ABCD,
        rhoACmax, rhoBDmax, rhoABCDmax, rhoABmax, rhoCDmax, rhoACBDmax);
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

  // Cold miss paths for fetch_U4U9() (outlined so the hot lookup path stays
  // compact and I-cache friendly inside compute_RMEs_stream()).
#if defined(__GNUC__) || defined(__clang__)
  __attribute__((noinline))
#endif
  inline const double* fetch_U4U9_sz_miss(
      U4U9ThreadCache& cache, const KeyU4_6& key,
      const u4::irrep& A, const u4::irrep& B, const u4::irrep& C,
      const u4::irrep& D, const u4::irrep& AB, const u4::irrep& CD,
      const u4::irrep& AC, const u4::irrep& BD, const u4::irrep& ABCD,
      int etaACmax, int etaBDmax, int etaABCDmax,
      int etaABmax, int etaCDmax, int etaACBDmax)
  {
    const u4::irrep z4(0, 0, 0);
    switch (key.tag)
    {
      case kTagC0:
      {
        const auto u6 = u4::u4u6db().get_U4U6(
            A, B, ABCD, D, AB, etaABmax, etaABCDmax, BD, etaBDmax, etaACBDmax);
        const size_t total =
            static_cast<size_t>(etaABmax) * etaABCDmax * etaBDmax * etaACBDmax;
        if (U4U9ThreadCache::is_zero_block(u6.data().data(), total))
        {
          cache.maybe_evict_for_zero();
          return cache.store_sz(key, U4U9ThreadCache::kZeroOffset, 0);
        }
        uint32_t off = 0;
        double* dst = cache.alloc_entry(total, off);
        perm_acdf_to_dcaf_into(u6.data().data(), dst,
                               etaABmax, etaABCDmax, etaBDmax, etaACBDmax);
        return cache.store_sz(key, off, total);
      }
      case kTagD0:
      {
        const auto z6 = u4::u4z6db().get_U4Z6(
            B, A, ABCD, C, AB, etaABmax, etaABCDmax, AC, etaACmax, etaACBDmax);
        const size_t total =
            static_cast<size_t>(etaABmax) * etaABCDmax * etaACmax * etaACBDmax;
        if (U4U9ThreadCache::is_zero_block(z6.data().data(), total))
        {
          cache.maybe_evict_for_zero();
          return cache.store_sz(key, U4U9ThreadCache::kZeroOffset, 0);
        }
        uint32_t off = 0;
        double* dst = cache.alloc_entry(total, off);
        perm_acdf_to_dcaf_into(z6.data().data(), dst,
                               etaABmax, etaABCDmax, etaACmax, etaACBDmax);
        return cache.store_sz(key, off, total);
      }
      case kTagB0:
      {
        const auto u6 = u4::u4u6db().get_U4U6(
            A, C, ABCD, D, AC, etaACmax, etaACBDmax, CD, etaCDmax, etaABCDmax);
        const size_t total =
            static_cast<size_t>(etaACmax) * etaACBDmax * etaCDmax * etaABCDmax;
        if (U4U9ThreadCache::is_zero_block(u6.data().data(), total))
        {
          cache.maybe_evict_for_zero();
          return cache.store_sz(key, U4U9ThreadCache::kZeroOffset, 0);
        }
        uint32_t off = 0;
        double* dst = cache.alloc_entry(total, off);
        perm_dfbc_to_dcbf_into(u6.data().data(), dst,
                               etaACmax, etaACBDmax, etaCDmax, etaABCDmax);
        return cache.store_sz(key, off, total);
      }
      case kTagA0:
      {
        const auto z6_core = u4::u4z6db().get_U4Z6(
            C, D, ABCD, B, CD, etaCDmax, etaABCDmax, BD, etaBDmax, etaACBDmax);
        const size_t total =
            static_cast<size_t>(etaBDmax) * etaABCDmax * etaCDmax * etaACBDmax;
        if (U4U9ThreadCache::is_zero_block(z6_core.data().data(),
                                           z6_core.data().size()))
        {
          cache.maybe_evict_for_zero();
          return cache.store_sz(key, U4U9ThreadCache::kZeroOffset, 0);
        }
        uint32_t off = 0;
        if (total == 1)
        {
          const double val = u4::detail::phi4(C, D, CD) *
                             u4::detail::phi4(B, CD, ABCD) *
                             u4::detail::phi4(D, B, BD) *
                             u4::detail::phi4(BD, C, ABCD) * z6_core.data()[0];
          if (std::fabs(val) < U4U9ThreadCache::kZeroTol)
          {
            cache.maybe_evict_for_zero();
            return cache.store_sz(key, U4U9ThreadCache::kZeroOffset, 0);
          }
          double* dst = cache.alloc_entry(1, off);
          dst[0] = val;
        }
        else
        {
          double* dst = cache.alloc_entry(total, off);
          const auto pCD = get_u4phi(C, D, CD, etaCDmax);
          const auto pBCD = get_u4phi(B, CD, ABCD, etaABCDmax);
          const auto pDB = get_u4phi(D, B, BD, etaBDmax);
          const auto pBDC = get_u4phi(BD, C, ABCD, etaACBDmax);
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
                  dst[idx] = s;
                }
          off = cache.finalize_entry(off, total);
        }
        return cache.store_sz(key, off, total);
      }
      case kTagCD0:
      {
        const int eAC_D = u4::Eta(AC, D, A);
        const auto z6 = u4::u4z6db().get_U4Z6(
            D, C, A, A, z4, 1, 1, AC, etaACmax, eAC_D);
        const auto u6 = u4::u4u6db().get_U4U6(
            AC, D, AB, B, A, eAC_D, etaABmax, BD, etaBDmax, etaACBDmax);
        const auto pCA = get_u4phi(C, A, AC, etaACmax);
        const auto pDB = get_u4phi(D, B, BD, etaBDmax);
        const size_t total =
            static_cast<size_t>(etaACmax) * etaBDmax * etaABmax * etaACBDmax;
        uint32_t off = 0;
        if (total == 1)
        {
          double u_ab0 = 0.0;
          for (int x = 0; x < eAC_D; ++x)
            u_ab0 += z6(0, 0, 0, x) * u6(x, 0, 0, 0);
          const double val = pCA(0, 0, 0, 0) * pDB(0, 0, 0, 0) * u_ab0;
          if (std::fabs(val) < U4U9ThreadCache::kZeroTol)
          {
            cache.maybe_evict_for_zero();
            return cache.store_sz(key, U4U9ThreadCache::kZeroOffset, 0);
          }
          double* dst = cache.alloc_entry(1, off);
          dst[0] = val;
        }
        else
        {
          double* dst = cache.alloc_entry(total, off);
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
                  dst[idx] = s;
                }
          off = cache.finalize_entry(off, total);
        }
        return cache.store_sz(key, off, total);
      }
      case kTagAB0:
      {
        const int eAC_B = u4::Eta(AC, B, C);
        const auto z6 = u4::u4z6db().get_U4Z6(
            B, A, C, C, z4, 1, 1, AC, etaACmax, eAC_B);
        const auto u6 = u4::u4u6db().get_U4U6(
            AC, B, CD, D, C, eAC_B, etaCDmax, BD, etaBDmax, etaACBDmax);
        const size_t total =
            static_cast<size_t>(etaACmax) * etaBDmax * etaCDmax * etaACBDmax;
        uint32_t off = 0;
        if (total == 1)
        {
          double s = 0.0;
          for (int x = 0; x < eAC_B; ++x) s += z6(0, 0, 0, x) * u6(x, 0, 0, 0);
          if (std::fabs(s) < U4U9ThreadCache::kZeroTol)
          {
            cache.maybe_evict_for_zero();
            return cache.store_sz(key, U4U9ThreadCache::kZeroOffset, 0);
          }
          double* dst = cache.alloc_entry(1, off);
          dst[0] = s;
        }
        else
        {
          double* dst = cache.alloc_entry(total, off);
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
                  dst[idx] = s;
                }
          off = cache.finalize_entry(off, total);
        }
        return cache.store_sz(key, off, total);
      }
      case kTagBD0:
      {
        const int eAB_D = u4::Eta(AB, D, A);
        const auto z6 = u4::u4z6db().get_U4Z6(
            D, B, A, A, z4, 1, 1, AB, etaABmax, eAB_D);
        const auto u6 = u4::u4u6db().get_U4U6(
            AB, D, AC, C, A, eAB_D, etaACmax, CD, etaCDmax, etaABCDmax);
        const auto pBA = get_u4phi(B, A, AB, etaABmax);
        const auto pDC = get_u4phi(D, C, CD, etaCDmax);
        const size_t total =
            static_cast<size_t>(etaACmax) * etaABCDmax * etaABmax * etaCDmax;
        uint32_t off = 0;
        if (total == 1)
        {
          double u_ab0 = 0.0;
          for (int x = 0; x < eAB_D; ++x)
            u_ab0 += z6(0, 0, 0, x) * u6(x, 0, 0, 0);
          const double val = pBA(0, 0, 0, 0) * pDC(0, 0, 0, 0) * u_ab0;
          if (std::fabs(val) < U4U9ThreadCache::kZeroTol)
          {
            cache.maybe_evict_for_zero();
            return cache.store_sz(key, U4U9ThreadCache::kZeroOffset, 0);
          }
          double* dst = cache.alloc_entry(1, off);
          dst[0] = val;
        }
        else
        {
          double* dst = cache.alloc_entry(total, off);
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
                  dst[idx] = s;
                }
          off = cache.finalize_entry(off, total);
        }
        return cache.store_sz(key, off, total);
      }
      case kTagAC0:
      {
        const int eAB_C = u4::Eta(AB, C, B);
        const auto z6 = u4::u4z6db().get_U4Z6(
            C, A, B, B, z4, 1, 1, AB, etaABmax, eAB_C);
        const auto u6 = u4::u4u6db().get_U4U6(
            AB, C, BD, D, B, eAB_C, etaBDmax, CD, etaCDmax, etaABCDmax);
        const size_t total =
            static_cast<size_t>(etaBDmax) * etaABCDmax * etaABmax * etaCDmax;
        uint32_t off = 0;
        if (total == 1)
        {
          double s = 0.0;
          for (int x = 0; x < eAB_C; ++x) s += z6(0, 0, 0, x) * u6(x, 0, 0, 0);
          if (std::fabs(s) < U4U9ThreadCache::kZeroTol)
          {
            cache.maybe_evict_for_zero();
            return cache.store_sz(key, U4U9ThreadCache::kZeroOffset, 0);
          }
          double* dst = cache.alloc_entry(1, off);
          dst[0] = s;
        }
        else
        {
          double* dst = cache.alloc_entry(total, off);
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
                  dst[idx] = s;
                }
          off = cache.finalize_entry(off, total);
        }
        return cache.store_sz(key, off, total);
      }
      default: // kTagABCD0
      {
        const u4::irrep ABC = D.conjugate();
        const int x_max = u4::Eta(AC, B, ABC);
        const int y_max = u4::Eta(AB, C, ABC);
        const auto u6_1 = u4::u4u6db().get_U4U6(
            AC, B, z4, D, ABC, x_max, 1, BD, etaBDmax, 1);
        const auto u6_2 = u4::u4u6db().get_U4U6(
            AB, C, z4, D, ABC, y_max, 1, CD, etaCDmax, 1);
        const auto z6 = u4::u4z6db().get_U4Z6(
            B, A, ABC, C, AB, etaABmax, y_max, AC, etaACmax, x_max);
        const size_t total =
            static_cast<size_t>(etaACmax) * etaBDmax * etaABmax * etaCDmax;
        uint32_t off = 0;
        if (total == 1)
        {
          double s = 0.0;
          for (int x = 0; x < x_max; ++x)
            for (int y = 0; y < y_max; ++y)
              s += z6(0, y, 0, x) * u6_1(x, 0, 0, 0) * u6_2(y, 0, 0, 0);
          if (std::fabs(s) < U4U9ThreadCache::kZeroTol)
          {
            cache.maybe_evict_for_zero();
            return cache.store_sz(key, U4U9ThreadCache::kZeroOffset, 0);
          }
          double* dst = cache.alloc_entry(1, off);
          dst[0] = s;
        }
        else
        {
          double* dst = cache.alloc_entry(total, off);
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
                  dst[idx] = s;
                }
          off = cache.finalize_entry(off, total);
        }
        return cache.store_sz(key, off, total);
      }
    }
  }

#if defined(__GNUC__) || defined(__clang__)
  __attribute__((noinline))
#endif
  inline const double* fetch_U4U9_gen_miss(
      U4U9ThreadCache& cache, const KeyU4_9& key,
      const u4::irrep& A, const u4::irrep& B, const u4::irrep& C,
      const u4::irrep& D, const u4::irrep& AB, const u4::irrep& CD,
      const u4::irrep& AC, const u4::irrep& BD, const u4::irrep& ABCD,
      int etaACmax, int etaBDmax, int etaABCDmax,
      int etaABmax, int etaCDmax, int etaACBDmax)
  {
    const auto view = u4::u4u9db().get_U4U9(
        A, B, C, D, AB, CD, AC, BD, ABCD,
        etaACmax, etaBDmax, etaABCDmax, etaABmax, etaCDmax, etaACBDmax);
    const auto& d = view.data();
    if (U4U9ThreadCache::is_zero_block(d.data(), d.size()))
    {
      cache.maybe_evict_for_zero();
      return cache.store_gen(key, U4U9ThreadCache::kZeroOffset, 0);
    }
    uint32_t off = 0;
    double* dst = cache.alloc_entry(d.size(), off);
    std::memcpy(dst, d.data(), d.size() * sizeof(double));
    return cache.store_gen(key, off, d.size());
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
      return identity_matrix_ptr<4>(m);
    }
    if (zA && zD && etaABCDmax == 1)
      return scalar_sign_ptr(u4::detail::phi4(B, C, ABCD));

    if (zC || zD || zB || zA)
    {
      const KeyU4_6 key =
          zC ? make_key_u4_6(kTagC0, A, B, ABCD, D, AB, BD)
             : (zD ? make_key_u4_6(kTagD0, B, A, ABCD, C, AB, AC)
                   : (zB ? make_key_u4_6(kTagB0, A, C, ABCD, D, AC, CD)
                         : make_key_u4_6(kTagA0, C, D, ABCD, B, CD, BD)));
      bool found = false;
      const double* hit = cache.find_sz(key, found);
      if (found) [[likely]] return hit;
      return fetch_U4U9_sz_miss(
          cache, key, A, B, C, D, AB, CD, AC, BD, ABCD,
          etaACmax, etaBDmax, etaABCDmax, etaABmax, etaCDmax, etaACBDmax);
    }

    const bool zCD = is_su4_scalar(CD);
    const bool zAB = is_su4_scalar(AB);
    const bool zBD = is_su4_scalar(BD);
    const bool zAC = is_su4_scalar(AC);
    const bool zABCD = is_su4_scalar(ABCD);

    if (zCD || zAB || zBD || zAC || zABCD)
    {
      const KeyU4_6 key =
          zCD ? make_key_u4_6(kTagCD0, A, B, C, AB, AC, BD)
              : (zAB ? make_key_u4_6(kTagAB0, A, C, D, CD, AC, BD)
                     : (zBD ? make_key_u4_6(kTagBD0, A, B, C, AB, CD, AC)
                            : (zAC ? make_key_u4_6(kTagAC0, A, B, D, AB, CD, BD)
                                   : make_key_u4_6(kTagABCD0, A, B, C, D, AB, AC))));
      bool found = false;
      const double* hit = cache.find_sz(key, found);
      if (found) [[likely]] return hit;
      return fetch_U4U9_sz_miss(
          cache, key, A, B, C, D, AB, CD, AC, BD, ABCD,
          etaACmax, etaBDmax, etaABCDmax, etaABmax, etaCDmax, etaACBDmax);
    }

    const KeyU4_9 key{
        pack4((uint8_t)A.P1(), (uint8_t)A.P2(), (uint8_t)A.P3(),
              (uint8_t)B.P1()),
        pack4((uint8_t)B.P2(), (uint8_t)B.P3(),
              (uint8_t)C.P1(), (uint8_t)C.P2()),
        pack4((uint8_t)C.P3(),
              (uint8_t)D.P1(), (uint8_t)D.P2(), (uint8_t)D.P3()),
        pack4((uint8_t)AB.P1(), (uint8_t)AB.P2(), (uint8_t)AB.P3(),
              (uint8_t)CD.P1()),
        pack4((uint8_t)CD.P2(), (uint8_t)CD.P3(),
              (uint8_t)AC.P1(), (uint8_t)AC.P2()),
        pack4((uint8_t)AC.P3(),
              (uint8_t)BD.P1(), (uint8_t)BD.P2(), (uint8_t)BD.P3()),
        pack4((uint8_t)ABCD.P1(), (uint8_t)ABCD.P2(), (uint8_t)ABCD.P3(), 0)};
    bool found = false;
    const double* hit = cache.find_gen(key, found);
    if (found) [[likely]] return hit;
    return fetch_U4U9_gen_miss(
        cache, key, A, B, C, D, AB, CD, AC, BD, ABCD,
        etaACmax, etaBDmax, etaABCDmax, etaABmax, etaCDmax, etaACBDmax);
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
