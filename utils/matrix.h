#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#define SAM_HAS_MMAP 1
#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS MAP_ANON
#endif
#endif

#if defined(__APPLE__)
#include <malloc/malloc.h>
#elif defined(__GLIBC__)
#include <malloc.h>
#endif

#include <Eigen/Dense>
#include <Eigen/Sparse>

#ifdef USE_MPI
#include <mpi.h>
#endif

#ifdef USE_OPENMP
#include <omp.h>
#endif

namespace utils
{
  inline void release_os_memory()
  {
#if defined(__APPLE__)
    malloc_zone_pressure_relief(nullptr, 0);
#elif defined(__GLIBC__)
    malloc_trim(0);
#endif
  }

  inline size_t os_page_size()
  {
#ifdef SAM_HAS_MMAP
    static const size_t ps = []()
    {
      long v = ::sysconf(_SC_PAGESIZE);
      return (v > 0) ? static_cast<size_t>(v) : static_cast<size_t>(4096);
    }();
    return ps;
#else
    return 4096;
#endif
  }

  // Page-backed contiguous buffer allocated directly via POSIX mmap/munmap
  // (bypassing libmalloc / glibc arenas so release() immediately returns
  // physical pages to the OS kernel and unwritten tail pages never fault).
  template <typename T>
  class MmapBuffer
  {
    static_assert(std::is_trivially_copyable_v<T>);

    T* data_ = nullptr;
    size_t size_ = 0;
    size_t cap_ = 0;
    size_t mapped_bytes_ = 0;

  public:
    MmapBuffer() = default;
    ~MmapBuffer() { release(); }

    MmapBuffer(const MmapBuffer&) = delete;
    MmapBuffer& operator=(const MmapBuffer&) = delete;

    MmapBuffer(MmapBuffer&& other) noexcept
      : data_(other.data_),
        size_(other.size_),
        cap_(other.cap_),
        mapped_bytes_(other.mapped_bytes_)
    {
      other.data_ = nullptr;
      other.size_ = 0;
      other.cap_ = 0;
      other.mapped_bytes_ = 0;
    }

    MmapBuffer& operator=(MmapBuffer&& other) noexcept
    {
      if (this != &other)
      {
        release();
        data_ = other.data_;
        size_ = other.size_;
        cap_ = other.cap_;
        mapped_bytes_ = other.mapped_bytes_;
        other.data_ = nullptr;
        other.size_ = 0;
        other.cap_ = 0;
        other.mapped_bytes_ = 0;
      }
      return *this;
    }

    void allocate(size_t min_elems)
    {
      release();
      if (min_elems == 0) return;
      if (min_elems > std::numeric_limits<size_t>::max() / sizeof(T))
        throw std::bad_alloc();
      const size_t raw_bytes = min_elems * sizeof(T);
#ifdef SAM_HAS_MMAP
      const size_t ps = os_page_size();
      const size_t bytes = ((raw_bytes + ps - 1) / ps) * ps;
      void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      if (p == MAP_FAILED) throw std::bad_alloc();
      data_ = static_cast<T*>(p);
      size_ = 0;
      cap_ = bytes / sizeof(T);
      mapped_bytes_ = bytes;
#else
      data_ = new T[min_elems];
      size_ = 0;
      cap_ = min_elems;
      mapped_bytes_ = raw_bytes;
#endif
    }

    void release() noexcept
    {
      if (data_ != nullptr)
      {
#ifdef SAM_HAS_MMAP
        ::munmap(data_, mapped_bytes_);
#else
        delete[] data_;
#endif
        data_ = nullptr;
        size_ = 0;
        cap_ = 0;
        mapped_bytes_ = 0;
      }
    }

    void append(const T* src, size_t n)
    {
      assert(size_ + n <= cap_);
      if (n > 0)
      {
        std::memcpy(data_ + size_, src, n * sizeof(T));
        size_ += n;
      }
    }

    void clear() noexcept { size_ = 0; }
    T* data() noexcept { return data_; }
    const T* data() const noexcept { return data_; }
    size_t size() const noexcept { return size_; }
    size_t capacity() const noexcept { return cap_; }
    bool empty() const noexcept { return size_ == 0; }
  };

  struct CSRMatrix
  {
    using Index = long long;
    using ColIndex = uint32_t;

    // Number of rows. For a square matrix ncols_ == nrows_; for a rectangular
    // (two-basis) matrix nrows_ is the bra dimension and ncols_ the ket dimension.
    Index nrows_;
    Index ncols_;

    struct RowData
    {
      std::vector<ColIndex> cols;  // 4 bytes/entry
      std::vector<double>   vals;  // 8 bytes/entry
    };                               // = 12 bytes/entry, no padding
    std::vector<RowData> rows;

    // Reusable per-thread scratch for finalize_row().
    struct RowSortScratch
    {
      struct Run
      {
        ColIndex first;
        uint32_t start, end;
      };
      std::vector<Run> runs;
      std::vector<ColIndex> tmp_cols;
      std::vector<double> tmp_vals;
      std::vector<std::pair<ColIndex, double>> pairs;
    };

    // Mmap-backed per-thread segmented row accumulator for disjoint term_bra
    // row groups: eliminates per-row std::vector doubling and libmalloc
    // MALLOC_SMALL/MEDIUM arena retention during CSR assembly.
    class RowGroupBuffer
    {
      static constexpr uint32_t kSegCap = 64;
      static constexpr uint32_t kSlabShift = 11; // 2048 segments (~1.59 MiB)
      static constexpr uint32_t kSlabSegs = 1u << kSlabShift;
      static constexpr uint32_t kSlabMask = kSlabSegs - 1u;
      static constexpr uint32_t kNullSeg = std::numeric_limits<uint32_t>::max();

      struct Segment
      {
        uint32_t next;
        uint32_t count;
        ColIndex cols[kSegCap];
        double vals[kSegCap];
      };

      struct RowList
      {
        uint32_t head = kNullSeg;
        uint32_t tail = kNullSeg;
        uint32_t total = 0;
      };

      std::vector<MmapBuffer<Segment>> slabs_;
      std::vector<RowList> row_lists_;
      uint32_t n_segs_ = 0;

      Segment& seg_at(uint32_t id) noexcept
      {
        return slabs_[id >> kSlabShift].data()[id & kSlabMask];
      }

      const Segment& seg_at(uint32_t id) const noexcept
      {
        return slabs_[id >> kSlabShift].data()[id & kSlabMask];
      }

      uint32_t alloc_seg()
      {
        const uint32_t id = n_segs_++;
        const size_t si = static_cast<size_t>(id >> kSlabShift);
        if (si >= slabs_.size())
        {
          slabs_.emplace_back();
          slabs_.back().allocate(kSlabSegs);
        }
        Segment& s = slabs_[si].data()[id & kSlabMask];
        s.next = kNullSeg;
        s.count = 0;
        return id;
      }

    public:
      class RowAppender
      {
        RowGroupBuffer* buf_;
        RowList* rl_;
        Segment* seg_;

        void advance()
        {
          const uint32_t id = buf_->alloc_seg();
          if (rl_->tail == kNullSeg)
            rl_->head = rl_->tail = id;
          else
          {
            seg_->next = id;
            rl_->tail = id;
          }
          seg_ = &buf_->seg_at(id);
        }

      public:
        RowAppender(RowGroupBuffer& buf, uint32_t local_row) noexcept
          : buf_(&buf),
            rl_(&buf.row_lists_[local_row]),
            seg_(rl_->tail == kNullSeg ? nullptr : &buf.seg_at(rl_->tail))
        { }

        void push(ColIndex col, double val)
        {
          if (seg_ == nullptr || seg_->count == kSegCap) advance();
          const uint32_t pos = seg_->count++;
          seg_->cols[pos] = col;
          seg_->vals[pos] = val;
          ++rl_->total;
        }
      };

      void reset(size_t n_rows)
      {
        if (slabs_.size() > 1) slabs_.resize(1);
        n_segs_ = 0;
        row_lists_.assign(n_rows, RowList{});
      }

      void release_excess()
      {
        if (slabs_.size() > 1) slabs_.resize(1);
        n_segs_ = 0;
        if (row_lists_.capacity() > 65536)
          std::vector<RowList>().swap(row_lists_);
        else
          row_lists_.clear();
      }

      RowAppender appender(uint32_t local_row) noexcept
      {
        return RowAppender(*this, local_row);
      }

      uint32_t row_size(uint32_t local_row) const noexcept
      {
        return row_lists_[local_row].total;
      }

      void extract_row(uint32_t local_row, RowData& out) const
      {
        const RowList& rl = row_lists_[local_row];
        out.cols.resize(rl.total);
        out.vals.resize(rl.total);
        if (rl.total == 0) return;
        size_t off = 0;
        for (uint32_t id = rl.head; id != kNullSeg;)
        {
          const Segment& s = seg_at(id);
          std::memcpy(out.cols.data() + off, s.cols,
                      static_cast<size_t>(s.count) * sizeof(ColIndex));
          std::memcpy(out.vals.data() + off, s.vals,
                      static_cast<size_t>(s.count) * sizeof(double));
          off += s.count;
          id = s.next;
        }
        assert(off == rl.total);
      }
    };

    // Striped mmap-backed chunked slab storage used by builders with disjoint
    // row-owner groups (MatrixElements_CSR): avoids allocating 2*dim growable
    // row vectors, bypasses libmalloc empty-arena retention via direct
    // mmap/munmap, and streams col_idx then values stripe-by-stripe in
    // finalize() so physical peak footprint stays near ~1.02x final CSR.
    struct StripeRowRef
    {
      uint32_t row;
      uint32_t count;
      uint32_t chunk_id;
      uint32_t offset;
    };

    struct Stripe
    {
      std::mutex mtx;
      std::vector<StripeRowRef> rows;
      std::vector<MmapBuffer<ColIndex>> col_chunks;
      std::vector<MmapBuffer<double>> val_chunks;
      size_t total_nnz = 0;
    };

    std::vector<std::unique_ptr<Stripe>> stripes_;
    size_t n_stripes_ = 0;

    // final CSR storage
    std::vector<Index> row_ptr;
    std::vector<ColIndex> col_idx;
    std::vector<double> values;

    bool finalized = false;

    // When true, only the lower triangle (including the diagonal) is stored;
    // the transpose entries are reconstructed on the fly during the
    // matrix-vector product. Set automatically by add_symmetric().
    bool symmetric_ = false;

    // Constructor (square: ncols == dim)
    CSRMatrix(Index dim) : nrows_(dim), ncols_(dim), rows(dim) { }
    // Constructor (rectangular: nrows x ncols, e.g. bra_dim x ket_dim)
    CSRMatrix(Index nrows, Index ncols) : nrows_(nrows), ncols_(ncols), rows(nrows) { }
    // Constructor with optional suppression of per-row build buffers (used by
    // readCSRMatrix and striped slab builders).
    CSRMatrix(Index nrows, Index ncols, bool alloc_rows)
      : nrows_(nrows), ncols_(ncols), rows(alloc_rows ? static_cast<size_t>(nrows) : 0)
    { }

    // Enable striped mmap-slab accumulation (must be called before
    // commit_sorted_rows / commit_sorted_flat). Default 64 stripes (~1.5% per
    // stripe during streaming finalize()), scaled down for tiny matrices so
    // small bases do not create unnecessary VM regions.
    void init_striped(size_t max_stripes = 64)
    {
      assert(!finalized);
      std::vector<RowData>().swap(rows);
      if (nrows_ <= 0)
      {
        n_stripes_ = 0;
        stripes_.clear();
        return;
      }
      const size_t adaptive = std::max<size_t>(
          1, static_cast<size_t>(nrows_) / 64);
      n_stripes_ = std::min<size_t>(
          max_stripes, std::min<size_t>(adaptive, static_cast<size_t>(nrows_)));
      stripes_.resize(n_stripes_);
      for (size_t s = 0; s < n_stripes_; ++s)
        stripes_[s] = std::make_unique<Stripe>();
    }

    size_t stripe_of(Index r) const
    {
      assert(n_stripes_ > 0 && r >= 0 && r < nrows_);
      return static_cast<size_t>((r * static_cast<Index>(n_stripes_)) / nrows_);
    }

    Index stripe_row_begin(size_t s) const
    {
      if (n_stripes_ == 0) return 0;
      return (static_cast<Index>(s) * nrows_ +
              static_cast<Index>(n_stripes_) - 1) /
             static_cast<Index>(n_stripes_);
    }

    Index stripe_row_end(size_t s) const
    {
      return stripe_row_begin(s + 1);
    }

    // Sort, merge duplicate columns, and drop |value| <= 1e-10 for one row in
    // place. Shares the column-block run-order fast path with finalize().
    static size_t finalize_row(RowData& row,
                               const std::vector<uint32_t>* col_block,
                               RowSortScratch& sc)
    {
      if (row.cols.empty()) return 0;
      const size_t n = row.cols.size();

      // sorted (or ordered by runs) without duplicate columns?
      bool sorted = (col_block != nullptr);
      if (sorted)
      {
        const auto& blk = *col_block;
        sc.runs.clear();
        uint32_t cur = blk[row.cols[0]];
        sc.runs.push_back({row.cols[0], 0, 0});
        for (size_t k = 1; k < n && sorted; k++)
        {
          const uint32_t b = blk[row.cols[k]];
          if (b != cur)
          {
            sc.runs.back().end = static_cast<uint32_t>(k);
            sc.runs.push_back({row.cols[k], static_cast<uint32_t>(k), 0});
            cur = b;
          }
          else if (row.cols[k] <= row.cols[k - 1])
            sorted = false;
        }
        sc.runs.back().end = static_cast<uint32_t>(n);

        if (sorted && sc.runs.size() > 1)
        {
          std::sort(sc.runs.begin(), sc.runs.end(),
                    [](const RowSortScratch::Run& x,
                       const RowSortScratch::Run& y)
                    { return x.first < y.first; });
          for (size_t r = 0; r + 1 < sc.runs.size() && sorted; r++)
            sorted = row.cols[sc.runs[r].end - 1] < sc.runs[r + 1].first;

          if (sorted)
          {
            if (sc.tmp_cols.size() < n) sc.tmp_cols.resize(n);
            if (sc.tmp_vals.size() < n) sc.tmp_vals.resize(n);
            size_t w = 0;
            for (const auto& run : sc.runs)
              for (uint32_t k = run.start; k < run.end; k++, w++)
              {
                sc.tmp_cols[w] = row.cols[k];
                sc.tmp_vals[w] = row.vals[k];
              }
            assert(w == n);
            std::copy(sc.tmp_cols.begin(), sc.tmp_cols.begin() + n,
                      row.cols.begin());
            std::copy(sc.tmp_vals.begin(), sc.tmp_vals.begin() + n,
                      row.vals.begin());
          }
        }
      }

      size_t write = 0;
      if (sorted)
      {
        // drop negligible values only
        for (size_t k = 0; k < n; k++)
          if (std::fabs(row.vals[k]) > 1e-10)
          {
            row.cols[write] = row.cols[k];
            row.vals[write] = row.vals[k];
            write++;
          }
      }
      else
      {
        // zip into pairs for sorting
        if (sc.pairs.size() < n) sc.pairs.resize(n);
        for (size_t k = 0; k < n; k++)
          sc.pairs[k] = {row.cols[k], row.vals[k]};

        std::sort(sc.pairs.begin(), sc.pairs.begin() + n,
                  [](const auto& a, const auto& b)
                  { return a.first < b.first; });

        // merge duplicates, write back into SoA
        for (size_t k = 0; k < n;)
        {
          ColIndex col = sc.pairs[k].first;
          double val   = sc.pairs[k].second;

          size_t l = k + 1;
          while (l < n && sc.pairs[l].first == col)
          {
            val += sc.pairs[l].second;
            l++;
          }

          if (std::fabs(val) > 1e-10)
          {
            row.cols[write] = col;
            row.vals[write] = val;
            write++;
          }
          k = l;
        }
      }

      row.cols.resize(write);
      row.vals.resize(write);
      return write;
    }

    // Append one sorted row into a locked Stripe's mmap slabs.
    static void append_row_to_stripe(Stripe& st, uint32_t gr,
                                     const ColIndex* cols, const double* vals,
                                     size_t cnt, size_t rem_nnz)
    {
      // 1 MiB cols + 2 MiB vals per full chunk; unwritten tail pages of
      // anonymous mmap chunks consume zero physical RAM.
      constexpr size_t kMinChunkElems = 4096;
      constexpr size_t kTargetChunkElems = 262144;

      if (st.col_chunks.empty() ||
          st.col_chunks.back().size() + cnt > st.col_chunks.back().capacity() ||
          st.val_chunks.back().size() + cnt > st.val_chunks.back().capacity())
      {
        const size_t desired = std::max<size_t>(
            kMinChunkElems,
            std::min<size_t>(kTargetChunkElems,
                             std::max<size_t>(rem_nnz, st.total_nnz)));
        const size_t page_elems = std::max<size_t>(1, os_page_size() / sizeof(ColIndex));
        const size_t raw_cap = std::max<size_t>(cnt, desired);
        const size_t cap = ((raw_cap + page_elems - 1) / page_elems) * page_elems;
        st.col_chunks.emplace_back();
        st.col_chunks.back().allocate(cap);
        st.val_chunks.emplace_back();
        st.val_chunks.back().allocate(cap);
      }

      auto& cc = st.col_chunks.back();
      auto& vc = st.val_chunks.back();
      const uint32_t chunk_id = static_cast<uint32_t>(st.col_chunks.size() - 1);
      const uint32_t off = static_cast<uint32_t>(cc.size());

      cc.append(cols, cnt);
      vc.append(vals, cnt);
      st.rows.push_back({gr, static_cast<uint32_t>(cnt), chunk_id, off});
      st.total_nnz += cnt;
    }

    // Commit a batch of already-finalized (sorted, merged, filtered) rows from
    // a disjoint row-owner group into the striped mmap slabs. Thread-safe.
    void commit_sorted_rows(const uint32_t* global_rows,
                            const RowData* local_rows,
                            size_t n_local)
    {
      if (n_local == 0 || n_stripes_ == 0) return;

      size_t i = 0;
      while (i < n_local)
      {
        if (local_rows[i].cols.empty())
        {
          ++i;
          continue;
        }
        const size_t s = stripe_of(static_cast<Index>(global_rows[i]));
        size_t j = i;
        size_t run_nnz = 0;
        while (j < n_local)
        {
          const size_t cnt = local_rows[j].cols.size();
          if (cnt > 0 && stripe_of(static_cast<Index>(global_rows[j])) != s)
            break;
          run_nnz += cnt;
          ++j;
        }

        Stripe& st = *stripes_[s];
        std::lock_guard<std::mutex> lock(st.mtx);
        size_t rem_nnz = run_nnz;
        for (size_t k = i; k < j; ++k)
        {
          const size_t cnt = local_rows[k].cols.size();
          if (cnt == 0) continue;
          append_row_to_stripe(st, global_rows[k], local_rows[k].cols.data(),
                               local_rows[k].vals.data(), cnt, rem_nnz);
          rem_nnz -= cnt;
        }
        i = j;
      }
    }

    // Commit a flat staging batch of finalized rows (global_rows[0..n_local-1],
    // row_offsets[0..n_local]) into striped mmap slabs. Groups contiguous
    // same-stripe runs so sorted groups acquire each stripe mutex once in
    // O(n_local) time. Thread-safe.
    void commit_sorted_flat(const uint32_t* global_rows,
                            const uint32_t* row_offsets,
                            const ColIndex* flat_cols,
                            const double* flat_vals,
                            size_t n_local)
    {
      if (n_local == 0 || n_stripes_ == 0) return;

      size_t i = 0;
      while (i < n_local)
      {
        const uint32_t cnt0 = row_offsets[i + 1] - row_offsets[i];
        if (cnt0 == 0)
        {
          ++i;
          continue;
        }
        const size_t s = stripe_of(static_cast<Index>(global_rows[i]));
        size_t j = i;
        size_t run_nnz = 0;
        while (j < n_local)
        {
          const uint32_t cnt = row_offsets[j + 1] - row_offsets[j];
          if (cnt > 0 && stripe_of(static_cast<Index>(global_rows[j])) != s)
            break;
          run_nnz += cnt;
          ++j;
        }

        Stripe& st = *stripes_[s];
        std::lock_guard<std::mutex> lock(st.mtx);
        size_t rem_nnz = run_nnz;
        for (size_t k = i; k < j; ++k)
        {
          const uint32_t beg = row_offsets[k];
          const uint32_t cnt = row_offsets[k + 1] - beg;
          if (cnt == 0) continue;
          append_row_to_stripe(st, global_rows[k], flat_cols + beg,
                               flat_vals + beg, cnt, rem_nnz);
          rem_nnz -= cnt;
        }
        i = j;
      }
    }

    // Getters
    const std::vector<Index>& get_row_ptr() const { return row_ptr; }
    const std::vector<ColIndex>& get_col_idx() const { return col_idx; }
    const std::vector<double>& get_values() const { return values; }
    int dim() const { return static_cast<int>(nrows_); }
    Index nrows() const { return nrows_; }
    Index ncols() const { return ncols_; }
    bool is_symmetric() const { return symmetric_; }
    size_t size() const
    {
      assert(finalized);
      return values.size();
    }

    // Add entry
    void add(Index i, Index j, double v)
    {
      rows[i].cols.push_back(static_cast<ColIndex>(j));
      rows[i].vals.push_back(v);
    }

    // Add symmetric entry. Only the lower triangle (row = max, col = min) is
    // stored; the transpose is applied in the symmetric matrix-vector product
    // (symmetric_spmv_lower), halving storage and finalize work.
    void add_symmetric(Index i, Index j, double v)
    {
      symmetric_ = true;
      const Index r = (i >= j) ? i : j;
      const Index c = (i >= j) ? j : i;
      rows[r].cols.push_back(static_cast<ColIndex>(c));
      rows[r].vals.push_back(v);
    }

    // Finalize: sort + merge + CSR build.
    //
    // col_block (optional) gives the block id of every column, for builders
    // that emit each row as runs of strictly increasing columns, one run per
    // (row, column block) contribution (e.g. one run per connected ket irrep).
    // Run boundaries are then exactly the block changes, and when the runs do
    // not overlap, ordering them by their first column sorts the row without
    // an element-wise sort. Rows that do not have this structure (or rows of
    // a matrix finalized without col_block) are sorted and merged entry by
    // entry. The result is the same either way: strictly increasing columns
    // per row, duplicates summed, entries with |value| <= 1e-10 dropped.
    void finalize(const std::vector<uint32_t>* col_block = nullptr)
    {
      if (finalized) return;
      assert(col_block == nullptr ||
             col_block->size() >= static_cast<size_t>(ncols_));

      // Fast low-peak path for striped mmap slabs (rows are already sorted,
      // merged, and threshold-filtered during the compute phase).
      if (n_stripes_ > 0)
      {
        row_ptr.assign(static_cast<size_t>(nrows_) + 1, 0);
        for (size_t s = 0; s < n_stripes_; ++s)
        {
          auto& srows = stripes_[s]->rows;
          // Order each stripe's row refs by ascending global row so Pass 1 and
          // Pass 2 stream sequentially into reserved col_idx / values without
          // upfront zero-fill of physical pages.
          std::sort(srows.begin(), srows.end(),
                    [](const StripeRowRef& a, const StripeRowRef& b)
                    { return a.row < b.row; });
          for (const auto& e : srows)
          {
            assert(row_ptr[e.row + 1] == 0);
            row_ptr[e.row + 1] = static_cast<Index>(e.count);
          }
        }
        for (Index i = 0; i < nrows_; ++i)
          row_ptr[i + 1] += row_ptr[i];

        const size_t nnz = static_cast<size_t>(row_ptr[nrows_]);
        if (nnz > 0)
        {
          // Pass 1: reserve virtual space (0 physical pages faulted upfront),
          // append col_idx sequentially stripe-by-stripe, and immediately
          // munmap() each stripe's col_chunks before faulting the next stripe.
          col_idx.clear();
          col_idx.reserve(nnz);
          for (size_t s = 0; s < n_stripes_; ++s)
          {
            Stripe& st = *stripes_[s];
            for (const auto& e : st.rows)
            {
              assert(col_idx.size() == static_cast<size_t>(row_ptr[e.row]));
              const ColIndex* src = st.col_chunks[e.chunk_id].data() + e.offset;
              col_idx.insert(col_idx.end(), src, src + e.count);
            }
            assert(col_idx.size() ==
                   static_cast<size_t>(row_ptr[stripe_row_end(s)]));
            std::vector<MmapBuffer<ColIndex>>().swap(st.col_chunks);
          }

          // Pass 2: reserve virtual space (0 physical pages faulted upfront),
          // append values sequentially stripe-by-stripe, and immediately
          // munmap() each stripe's val_chunks and release row metadata.
          values.clear();
          values.reserve(nnz);
          for (size_t s = 0; s < n_stripes_; ++s)
          {
            Stripe& st = *stripes_[s];
            for (const auto& e : st.rows)
            {
              assert(values.size() == static_cast<size_t>(row_ptr[e.row]));
              const double* src = st.val_chunks[e.chunk_id].data() + e.offset;
              values.insert(values.end(), src, src + e.count);
            }
            assert(values.size() ==
                   static_cast<size_t>(row_ptr[stripe_row_end(s)]));
            std::vector<MmapBuffer<double>>().swap(st.val_chunks);
            std::vector<StripeRowRef>().swap(st.rows);
          }
        }

        stripes_.clear();
        stripes_.shrink_to_fit();
        n_stripes_ = 0;
        assert(row_ptr[nrows_] == static_cast<Index>(nnz));
        assert(col_idx.size() == nnz);
        assert(values.size() == nnz);
        finalized = true;
        return;
      }

      // Legacy per-row vector path (direct add() / add_symmetric() callers).
      size_t nnz = 0;

      // (I) sort + merge each row (skip shrink_to_fit realloc churn; per-row
      // vectors are freed stripe-by-stripe below).
#ifdef USE_OPENMP
#pragma omp parallel reduction(+:nnz)
#endif
      {
        RowSortScratch sc;

#ifdef USE_OPENMP
#pragma omp for
#endif
        for (Index i = 0; i < nrows_; i++)
        {
          if (rows[i].cols.empty()) continue;
          nnz += finalize_row(rows[i], col_block, sc);
        }
      }

      // (II) build row_ptr from row sizes
      row_ptr.resize(nrows_ + 1);
      row_ptr[0] = 0;
      for (Index i = 0; i < nrows_; i++)
        row_ptr[i + 1] = row_ptr[i] + static_cast<Index>(rows[i].cols.size());

      // (III) stream col_idx then values in row stripes without upfront
      // zero-fill, freeing each row's source vector immediately so cols and
      // vals never double-buffer together.
      if (nnz > 0)
      {
        const size_t n_stripes =
            std::min<size_t>(64, static_cast<size_t>(nrows_));
        auto r_beg = [&](size_t s) -> Index
        {
          return (static_cast<Index>(s) * nrows_ +
                  static_cast<Index>(n_stripes) - 1) /
                 static_cast<Index>(n_stripes);
        };

        col_idx.clear();
        col_idx.reserve(nnz);
        for (size_t s = 0; s < n_stripes; ++s)
        {
          const Index i0 = r_beg(s), i1 = r_beg(s + 1);
          for (Index i = i0; i < i1; ++i)
          {
            auto& c = rows[i].cols;
            if (!c.empty()) col_idx.insert(col_idx.end(), c.begin(), c.end());
            std::vector<ColIndex>().swap(c);
          }
          if (nnz >= 1'000'000) release_os_memory();
        }

        values.clear();
        values.reserve(nnz);
        for (size_t s = 0; s < n_stripes; ++s)
        {
          const Index i0 = r_beg(s), i1 = r_beg(s + 1);
          for (Index i = i0; i < i1; ++i)
          {
            auto& v = rows[i].vals;
            if (!v.empty()) values.insert(values.end(), v.begin(), v.end());
            std::vector<double>().swap(v);
          }
          if (nnz >= 1'000'000) release_os_memory();
        }
      }
      assert(row_ptr[nrows_] == static_cast<Index>(nnz));

      // (IV) free temporary storage
      std::vector<RowData>().swap(rows);

      finalized = true;
    }

    // Clear all storage (both build-time and finalized CSR) and reset state.
    void clear()
    {
      std::vector<RowData>().swap(rows);
      stripes_.clear();
      stripes_.shrink_to_fit();
      n_stripes_ = 0;
      std::vector<Index>().swap(row_ptr);
      std::vector<ColIndex>().swap(col_idx);
      std::vector<double>().swap(values);
      finalized = false;
    }

    // y = A*x for a general (possibly rectangular, non-symmetric) matrix.
    // x has ncols_ entries, y has nrows_ (= nrows) entries. Purely local: when
    // the matrix is MPI-block-distributed, sum y (or the downstream scalar)
    // across ranks separately.
    void spmv(const double* x, double* y) const
    {
      assert(finalized);
#ifdef USE_OPENMP
#pragma omp parallel for schedule(runtime)
#endif
      for (Index i = 0; i < nrows_; i++)
      {
        double sum = 0.0;
        const Index kb = row_ptr[i], ke = row_ptr[i + 1];
        for (Index k = kb; k < ke; k++)
          sum += values[k] * x[col_idx[k]];
        y[i] = sum;
      }
    }

    // left^T * A * right, in a single pass with no temporary vector. left has
    // nrows_ entries, right has ncols_. Local only: for an MPI-block-distributed
    // matrix each rank returns its partial scalar; MPI_Allreduce(sum) them to
    // get the full value.
    //
    // When symmetric_ is set only the lower triangle (col <= row) is stored, so
    // each off-diagonal entry A(i,j) contributes both orientations to the form:
    // left[i] A(i,j) right[j] + left[j] A(i,j) right[i]. All accesses to left[]
    // and right[] are reads, so the transpose term is race-free under the
    // reduction (unlike the symmetric SpMV, which writes y[j]).
    double quadratic_form(const double* left, const double* right) const
    {
      assert(finalized);
      double total = 0.0;
      if (symmetric_)
      {
#ifdef USE_OPENMP
#pragma omp parallel for reduction(+:total) schedule(runtime)
#endif
        for (Index i = 0; i < nrows_; i++)
        {
          const double li = left[i], ri = right[i];
          double s = 0.0;
          const Index kb = row_ptr[i], ke = row_ptr[i + 1];
          for (Index k = kb; k < ke; k++)
          {
            const Index j = col_idx[k];
            const double v = values[k];
            if (j == i) s += li * v * ri;
            else        s += v * (li * right[j] + left[j] * ri);
          }
          total += s;
        }
      }
      else
      {
#ifdef USE_OPENMP
#pragma omp parallel for reduction(+:total) schedule(runtime)
#endif
        for (Index i = 0; i < nrows_; i++)
        {
          double sum = 0.0;
          const Index kb = row_ptr[i], ke = row_ptr[i + 1];
          for (Index k = kb; k < ke; k++)
            sum += values[k] * right[col_idx[k]];
          total += left[i] * sum;
        }
      }
      return total;
    }

    // Convert to Eigen SparseMatrix (RowMajor, long long)
    auto toEigen()
    {
      assert(finalized);
      assert(values.size() <= 100000000);

      Eigen::SparseMatrix<double, Eigen::RowMajor, long long> mat(nrows_, ncols_);
      mat.reserve(values.size());

      for (Index i = 0; i < nrows_; i++)
      {
        for (Index k = row_ptr[i]; k < row_ptr[i + 1]; k++)
        {
          const auto& c = col_idx[k];
          const auto& v = values[k];

          assert (c < static_cast<ColIndex>(ncols_));
          assert(std::isfinite(v));

          mat.insert(i, c) = v;
        }
      }

      mat.makeCompressed();
      return mat;
    }

    // Direct CSR -> compressed ColMajor Eigen::SparseMatrix<double> conversion
    // in one exact allocation (zero triplets, zero sorting). When symmetric_ is
    // true (lower triangle stored with col <= row), mirrors strict lower entries
    // into the upper triangle while preserving strictly increasing row indices
    // within every column.
    Eigen::SparseMatrix<double> toEigenColMajor() const
    {
      static_assert(!Eigen::SparseMatrix<double>::IsRowMajor,
                    "Eigen::SparseMatrix<double> must be ColMajor");
      assert(finalized);

      Eigen::SparseMatrix<double> mat(static_cast<Eigen::Index>(nrows_),
                                      static_cast<Eigen::Index>(ncols_));
      if (nrows_ == 0 || ncols_ == 0 || values.empty()) return mat;

      using StorageIdx = Eigen::SparseMatrix<double>::StorageIndex;
      std::vector<size_t> col_counts(static_cast<size_t>(ncols_), 0);

      if (symmetric_)
      {
        assert(nrows_ == ncols_);
        for (Index i = 0; i < nrows_; ++i)
        {
          const Index kb = row_ptr[i], ke = row_ptr[i + 1];
          for (Index k = kb; k < ke; ++k)
          {
            const uint32_t j = col_idx[k];
            assert(static_cast<Index>(j) <= i);
            col_counts[j]++;
            if (static_cast<Index>(j) < i) col_counts[static_cast<size_t>(i)]++;
          }
        }
      }
      else
      {
        for (size_t k = 0; k < col_idx.size(); ++k)
        {
          assert(static_cast<Index>(col_idx[k]) < ncols_);
          col_counts[col_idx[k]]++;
        }
      }

      size_t total_nnz = 0;
      StorageIdx* outer = mat.outerIndexPtr();
      outer[0] = 0;
      for (Index c = 0; c < ncols_; ++c)
      {
        total_nnz += col_counts[static_cast<size_t>(c)];
        if (total_nnz > static_cast<size_t>(std::numeric_limits<StorageIdx>::max()))
          throw std::overflow_error(
              "CSRMatrix::toEigenColMajor: nnz exceeds Eigen StorageIndex");
        outer[c + 1] = static_cast<StorageIdx>(total_nnz);
      }

      mat.resizeNonZeros(static_cast<Eigen::Index>(total_nnz));
      StorageIdx* inner = mat.innerIndexPtr();
      double* vals = mat.valuePtr();

      std::vector<StorageIdx> write_pos(static_cast<size_t>(ncols_));
      for (Index c = 0; c < ncols_; ++c)
        write_pos[static_cast<size_t>(c)] = outer[c];

      if (symmetric_)
      {
        // Pass 1: upper triangle + diagonal (row = j <= i) for each column i.
        // CSR row i is already strictly increasing in j <= i.
        for (Index i = 0; i < nrows_; ++i)
        {
          StorageIdx pos = write_pos[static_cast<size_t>(i)];
          const Index kb = row_ptr[i], ke = row_ptr[i + 1];
          for (Index k = kb; k < ke; ++k)
          {
            inner[pos] = static_cast<StorageIdx>(col_idx[k]);
            vals[pos] = values[k];
            ++pos;
          }
          write_pos[static_cast<size_t>(i)] = pos;
        }
        // Pass 2: strict lower triangle (row = i > j) for each column j.
        // Ascending i visits strict lower entries of every column in strictly
        // increasing row order.
        for (Index i = 0; i < nrows_; ++i)
        {
          const Index kb = row_ptr[i], ke = row_ptr[i + 1];
          for (Index k = kb; k < ke; ++k)
          {
            const uint32_t j = col_idx[k];
            if (static_cast<Index>(j) < i)
            {
              const StorageIdx pos = write_pos[j]++;
              inner[pos] = static_cast<StorageIdx>(i);
              vals[pos] = values[k];
            }
          }
        }
      }
      else
      {
        // Ascending i fills every column's row indices in strictly increasing
        // order with zero sorting.
        for (Index i = 0; i < nrows_; ++i)
        {
          const Index kb = row_ptr[i], ke = row_ptr[i + 1];
          for (Index k = kb; k < ke; ++k)
          {
            const uint32_t c = col_idx[k];
            const StorageIdx pos = write_pos[c]++;
            inner[pos] = static_cast<StorageIdx>(i);
            vals[pos] = values[k];
          }
        }
      }

#ifndef NDEBUG
      for (Index c = 0; c < ncols_; ++c)
        assert(write_pos[static_cast<size_t>(c)] == outer[c + 1]);
#endif
      return mat;
    }
  };

  // y = A*x for a symmetric matrix whose CSR arrays store only the lower
  // triangle (including the diagonal).
  inline void symmetric_spmv_lower(
      const std::vector<CSRMatrix::Index>& row_ptr,
      const std::vector<CSRMatrix::ColIndex>& col_idx,
      const std::vector<double>& values,
      CSRMatrix::Index dim,
      const double* x, double* y,
      std::vector<std::vector<double>>& tbuf)
  {
    using Index = CSRMatrix::Index;
#ifdef USE_OPENMP
#pragma omp parallel
    {
      const int nt  = omp_get_num_threads();
      const int tid = omp_get_thread_num();

#pragma omp single
      if (tbuf.size() != static_cast<size_t>(nt)) tbuf.resize(nt);

      std::vector<double>& buf = tbuf[tid];
      if (buf.size() != static_cast<size_t>(dim)) buf.assign(dim, 0.0);
      else std::fill(buf.begin(), buf.end(), 0.0);

#pragma omp for schedule(runtime)
      for (Index i = 0; i < dim; i++)
      {
        const double xi = x[i];
        double yi = 0.0;
        const Index kb = row_ptr[i], ke = row_ptr[i + 1];
        for (Index k = kb; k < ke; k++)
        {
          const Index j  = col_idx[k];
          const double v = values[k];
          yi += v * x[j];
          if (j != i) buf[j] += v * xi;   // transpose contribution
        }
        buf[i] += yi;
      }

#pragma omp for schedule(static)
      for (Index t = 0; t < dim; t++)
      {
        double s = 0.0;
        for (int u = 0; u < nt; u++) s += tbuf[u][t];
        y[t] = s;
      }
    }
#else
    std::fill(y, y + dim, 0.0);
    for (Index i = 0; i < dim; i++)
    {
      const double xi = x[i];
      double yi = 0.0;
      for (Index k = row_ptr[i]; k < row_ptr[i + 1]; k++)
      {
        const Index j  = col_idx[k];
        const double v = values[k];
        yi += v * x[j];
        if (j != i) y[j] += v * xi;
      }
      y[i] += yi;
    }
    (void)tbuf;
#endif
  }

  struct CSRMatProd // REQUIRED by Spectra
  {
    using Scalar = double;
    using Index  = CSRMatrix::Index;

    const std::vector<Index>& row_ptr;
    const std::vector<CSRMatrix::ColIndex>& col_idx;
    const std::vector<double>& values;
    Index nrows_;
    bool symmetric_;

    mutable std::vector<std::vector<double>> tbuf_;

    CSRMatProd(const CSRMatrix& csr)
      : row_ptr(csr.get_row_ptr()),
        col_idx(csr.get_col_idx()),
        values(csr.get_values()),
        nrows_(csr.nrows_),
        symmetric_(csr.is_symmetric())
    {}

    int rows() const { return static_cast<int>(nrows_); }
    int cols() const { return static_cast<int>(nrows_); }

    void perform_op(const double* x_in, double* y_out) const
    {
      if (symmetric_)
      {
        symmetric_spmv_lower(row_ptr, col_idx, values, nrows_, x_in, y_out, tbuf_);
      }
      else
      {
#ifdef USE_OPENMP
#pragma omp parallel for schedule(runtime)
#endif
        for (Index i = 0; i < nrows_; i++)
        {
          double sum = 0.0;
          const Index k_start = row_ptr[i];
          const Index k_end = row_ptr[i + 1];
          for (Index k = k_start; k < k_end; k++)
          {
            sum += values[k] * x_in[col_idx[k]];
          }
          y_out[i] = sum;
        }
      }

#ifdef USE_MPI
      MPI_Allreduce(MPI_IN_PLACE, y_out, static_cast<int>(nrows_),
                    MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
    }
  };
} // namespace utils
