#pragma once

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <new>
#include <tuple>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#endif

#include <HOutilities.h>

namespace U3xU4
{
  ///////////////////// UNCOUPLED EXPANSION STORAGE /////////////////////

  // Stateless allocator using POSIX mmap/munmap for large buffers (>= 256 KiB)
  // and ::operator new/delete for small ones. Guarantees immediate physical
  // page return to the OS when large Expansion buffers are destroyed or
  // evicted (avoiding macOS libmalloc MALLOC_LARGE retention across expansions).
  template <typename T>
  struct MmapLargeAllocator
  {
    using value_type = T;
    static constexpr std::size_t kMmapThreshold = 256 * 1024; // 256 KiB

    constexpr MmapLargeAllocator() noexcept = default;
    template <typename U>
    constexpr MmapLargeAllocator(const MmapLargeAllocator<U>&) noexcept
    { }

    [[nodiscard]] T* allocate(std::size_t n)
    {
      if (n == 0) return nullptr;
      if (n > std::numeric_limits<std::size_t>::max() / sizeof(T))
        throw std::bad_alloc();
      const std::size_t bytes = n * sizeof(T);
#if defined(__unix__) || defined(__APPLE__)
      if (bytes >= kMmapThreshold)
      {
#ifdef MAP_ANON
        constexpr int kFlags = MAP_PRIVATE | MAP_ANON;
#else
        constexpr int kFlags = MAP_PRIVATE | MAP_ANONYMOUS;
#endif
        void* p =
            ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, kFlags, -1, 0);
        if (p == MAP_FAILED) throw std::bad_alloc();
        return static_cast<T*>(p);
      }
#endif
      return static_cast<T*>(::operator new(bytes));
    }

    void deallocate(T* p, std::size_t n) noexcept
    {
      if (!p || n == 0) return;
      const std::size_t bytes = n * sizeof(T);
#if defined(__unix__) || defined(__APPLE__)
      if (bytes >= kMmapThreshold)
      {
        ::munmap(p, bytes);
        return;
      }
#endif
      ::operator delete(p);
    }

    template <typename U>
    bool operator==(const MmapLargeAllocator<U>&) const noexcept
    {
      return true;
    }
  };

  // Flat, row-major matrix of expansion coefficients: one contiguous buffer
  // instead of a heap allocation per row (replaces the old vector<RowVectorXd>).
  struct ExpansionCoeffs
  {
    std::vector<double, MmapLargeAllocator<double>> data; // rows() * ncols, row-major
    uint8_t ncols = 0;          // expansion multiplicity, small

    // Getters
    std::size_t rows() const { return ncols ? data.size() / ncols : 0; }
    bool empty() const { return data.empty(); }
    const double* row(std::size_t i) const { return data.data() + i * ncols; }

    // Row manipulation
    void push_row(const double* src) { data.insert(data.end(), src, src + ncols); }
    void reserve_rows(std::size_t n) { data.reserve(n * ncols); }
    void shrink_to_fit() { data.shrink_to_fit(); }

    // Per-column sum of squares over all rows (a normalization check: each
    // column should sum to ~1 for a properly normalized expansion).
    std::vector<double> norm() const
    {
      std::vector<double> n(ncols, 0.0);
      for (std::size_t r = 0, nr = rows(); r < nr; ++r)
      {
        const double* p = row(r);
        for (uint32_t c = 0; c < ncols; ++c) n[c] += p[c] * p[c];
      }
      return n;
    }
  };

  // Uncoupled expansion shared by every *_phys tensor (Tad/Tat/SingleShell/
  // MultiShell): a flat coefficient matrix plus a row-major list of the
  // operators in each term, stored as packed uint16_t words:
  //   bits 0..14 : Table_nljmjmt index (maxShell <= 20 has <= 3542 << 32768)
  //   bit  15    : 1 = ad (creation), 0 = a~ (annihilation)
  // nops operators per row (uniform). ad_phys/at_phys objects are built only
  // for printing; getStrengths() reads labels straight from the table via
  // op_labels().
  struct Expansion
  {
    static constexpr uint16_t kAdBit   = 0x8000u;
    static constexpr uint16_t kIdxMask = 0x7FFFu;

    ExpansionCoeffs coeffs;          // nrows x ncols
    uint8_t nops = 0;                // operators per row (uniform), <= ~8
    std::vector<uint16_t, MmapLargeAllocator<uint16_t>> op_index; // nrows * nops : packed (is_ad << 15) | idx
    const HO::Table_nljmjmt* labels = nullptr;   // runtime only (not serialized)

    static constexpr uint16_t pack_op(uint16_t idx, bool ad) noexcept
    { return static_cast<uint16_t>((idx & kIdxMask) | (ad ? kAdBit : 0u)); }

    // Getters
    std::size_t rows() const { return coeffs.rows(); }
    uint32_t ncols() const { return coeffs.ncols; }
    bool empty() const { return coeffs.empty(); }
    const double* coeff_row(std::size_t r) const { return coeffs.row(r); }

    // The k-th operator in term r
    uint16_t index(std::size_t r, std::size_t k) const
    { return static_cast<uint16_t>(op_index[r * nops + k] & kIdxMask); }
    bool is_ad(std::size_t r, std::size_t k) const
    { return (op_index[r * nops + k] & kAdBit) != 0; }
    // labels from the table (no object required)
    const auto& op_labels(std::size_t r, std::size_t k) const
    { return labels->getLabels(index(r, k)); }

    // Fill term r's operator labels into the getME() label arrays starting at
    // offset o; returns the new offset. Reads indices -> labels directly.
    int fill_labels(std::size_t r, int o,
                    std::array<int, 4>& ns,  std::array<int, 4>& lls,
                    std::array<int, 4>& jjs, std::array<int, 4>& mmjs,
                    std::array<int, 4>& mmts) const
    {
      for (uint8_t k = 0; k < nops; ++k, ++o)
        std::tie(ns[o], lls[o], jjs[o], mmjs[o], mmts[o]) = op_labels(r, k);
      return o;
    }

    // Builders: one term at a time
    void push_coeff_row(const double* src) { coeffs.push_row(src); }
    void append_op(uint16_t idx, bool ad)
    {
      assert((idx & kAdBit) == 0);
      op_index.push_back(pack_op(idx, ad));
    }
    // append every operator of row r of src (used when combining sub-expansions)
    void append_ops_from(const Expansion& src, std::size_t r)
    {
      const uint16_t* p = src.op_index.data() + r * src.nops;
      op_index.insert(op_index.end(), p, p + src.nops);
    }

    void shrink_to_fit()
    {
      coeffs.shrink_to_fit();
      op_index.shrink_to_fit();
    }

    friend std::ostream& operator<<(std::ostream& s, const Expansion& e);
  };
} // namespace U3xU4
