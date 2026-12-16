#include <U3xU4OnDemandHamiltonian.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#endif

#if defined(__APPLE__)
#include <malloc/malloc.h>
#elif defined(__GLIBC__)
#include <malloc.h>
#endif

#include <boost/container_hash/hash.hpp>
#include <boost/unordered/unordered_flat_map.hpp>

#ifdef USE_MPI
#include <mpi.h>
#endif

#ifdef USE_OPENMP
#include <omp.h>
#endif

#include <so3Coeffs/SO3_CGC.h>
#include <so3Coeffs/SO3_Fano.h>

#include <U3SO3xU3SO3.h>
#include <U4SU2SU2xU4SU2SU2.h>

#include <OperatorJT.h>
#include <U3xU4MultiShellTensorsME_helpers.h>
#include <U3xU4MultiShellTensorsME_wcache.h>
#include <U3xU4UnifiedShareGammas.h>
#include <sam.h>

namespace U3xU4
{

  namespace
  {
    struct AsmBlockGroup
    {
      uint32_t asm_block_id;
      size_t begin;
      size_t end;
      size_t cost;
    };

    // Compact 16-byte COO triple (33% smaller than {int64_t, int64_t, double}).
    struct RowColVal
    {
      uint32_t row;
      uint32_t col;
      double val;
    };
    static_assert(sizeof(RowColVal) == 16);

    using MmapRCVVec = std::vector<RowColVal, MmapLargeAllocator<RowColVal>>;

    struct PairU32
    {
      uint32_t bra_id;
      uint32_t ket_id;
    };
    static_assert(sizeof(PairU32) == 8 &&
                  std::is_trivially_copyable_v<PairU32>);

    // Fixed-size POSIX mmap-chunked append-only buffer for prep staging:
    //   - zero geometric doubling / memcpy overhead;
    //   - unwritten tail pages in the final chunk never fault;
    //   - release_chunks_before() immediately munmaps finished chunks during
    //     the streaming merge into connected_irreps_ so physical memory stays
    //     at ~1.0x final size (never 2.0x) with zero libmalloc retention.
    template <typename T, unsigned ChunkShift>
    class MmapChunkedVec
    {
      static_assert(std::is_trivially_copyable_v<T>);
      static constexpr size_t kChunkElems = size_t{1} << ChunkShift;
      static constexpr size_t kChunkMask = kChunkElems - 1;
      static constexpr size_t kChunkBytes = kChunkElems * sizeof(T);

      std::vector<T*> chunks_;
      size_t size_ = 0;
      size_t first_live_chunk_ = 0;

      static T* alloc_chunk()
      {
#if defined(__unix__) || defined(__APPLE__)
#ifdef MAP_ANON
        constexpr int kFlags = MAP_PRIVATE | MAP_ANON;
#else
        constexpr int kFlags = MAP_PRIVATE | MAP_ANONYMOUS;
#endif
        void* p = ::mmap(nullptr, kChunkBytes, PROT_READ | PROT_WRITE, kFlags,
                         -1, 0);
        if (p == MAP_FAILED) throw std::bad_alloc();
        return static_cast<T*>(p);
#else
        return new T[kChunkElems];
#endif
      }

      static void free_chunk(T* p) noexcept
      {
        if (!p) return;
#if defined(__unix__) || defined(__APPLE__)
        ::munmap(p, kChunkBytes);
#else
        delete[] p;
#endif
      }

    public:
      MmapChunkedVec() = default;
      ~MmapChunkedVec() { clear_and_release(); }

      MmapChunkedVec(const MmapChunkedVec&) = delete;
      MmapChunkedVec& operator=(const MmapChunkedVec&) = delete;

      MmapChunkedVec(MmapChunkedVec&& other) noexcept
          : chunks_(std::move(other.chunks_)),
            size_(other.size_),
            first_live_chunk_(other.first_live_chunk_)
      {
        other.size_ = 0;
        other.first_live_chunk_ = 0;
      }

      MmapChunkedVec& operator=(MmapChunkedVec&& other) noexcept
      {
        if (this != &other)
        {
          clear_and_release();
          chunks_ = std::move(other.chunks_);
          size_ = other.size_;
          first_live_chunk_ = other.first_live_chunk_;
          other.size_ = 0;
          other.first_live_chunk_ = 0;
        }
        return *this;
      }

      size_t size() const noexcept { return size_; }
      bool empty() const noexcept { return size_ == 0; }

      void push_back(const T& val)
      {
        const size_t c = size_ >> ChunkShift;
        const size_t off = size_ & kChunkMask;
        if (c == chunks_.size()) chunks_.push_back(alloc_chunk());
        chunks_[c][off] = val;
        ++size_;
      }

      void append(const T* src, size_t n)
      {
        size_t pos = 0;
        while (pos < n)
        {
          const size_t c = size_ >> ChunkShift;
          const size_t off = size_ & kChunkMask;
          if (c == chunks_.size()) chunks_.push_back(alloc_chunk());
          const size_t take = std::min(n - pos, kChunkElems - off);
          std::memcpy(chunks_[c] + off, src + pos, take * sizeof(T));
          size_ += take;
          pos += take;
        }
      }

      const T& operator[](size_t idx) const noexcept
      {
        assert(idx < size_);
        assert(chunks_[idx >> ChunkShift] != nullptr);
        return chunks_[idx >> ChunkShift][idx & kChunkMask];
      }

      // Apply fn(const T* ptr, size_t len) over contiguous chunk spans covering
      // [beg, end).
      template <class Fn>
      void for_each_span(size_t beg, size_t end, Fn&& fn) const
      {
        size_t pos = beg;
        while (pos < end)
        {
          const size_t c = pos >> ChunkShift;
          const size_t off = pos & kChunkMask;
          const size_t take = std::min(end - pos, kChunkElems - off);
          assert(chunks_[c] != nullptr);
          fn(chunks_[c] + off, take);
          pos += take;
        }
      }

      // Immediately munmap all chunks strictly before the chunk holding `idx`.
      void release_chunks_before(size_t idx) noexcept
      {
        const size_t keep_from = idx >> ChunkShift;
        const size_t lim = std::min(keep_from, chunks_.size());
        while (first_live_chunk_ < lim)
        {
          free_chunk(chunks_[first_live_chunk_]);
          chunks_[first_live_chunk_] = nullptr;
          ++first_live_chunk_;
        }
      }

      void clear_and_release() noexcept
      {
        for (size_t c = first_live_chunk_; c < chunks_.size(); ++c)
          free_chunk(chunks_[c]);
        std::vector<T*>().swap(chunks_);
        size_ = 0;
        first_live_chunk_ = 0;
      }
    };

    // Return freed heap pages to the OS after large transient phases.
    inline void release_os_heap()
    {
#if defined(__APPLE__)
      malloc_zone_pressure_relief(nullptr, 0);
#elif defined(__GLIBC__)
      malloc_trim(0);
#endif
    }

    // Load basis irrep into a reusable destination (uses zero-alloc IrrepDB::fill
    // when available, falling back cleanly to IrrepDB::operator[]).
    template <class IrrepDB>
    inline void load_irrep(const IrrepDB& irreps, size_t id,
                           ManyNucleonBasis::Irrep& out)
    {
      if constexpr (requires { irreps.fill(size_t{0}, out); })
      {
        irreps.fill(id, out);
      }
      else
      {
        out = irreps[id];
      }
    }

    // Deduplicate per-irrep (L, S, T) decomposition tables into compact uint32_t
    // IDs for WBlockCache keys. Works with both vector-backed and deduplicated
    // proxy views of basis.decomposition().
    template <class BasisT, class LabelsT>
    std::vector<uint32_t> build_label_ids(const BasisT& basis,
                                          const LabelsT& lbls)
    {
      const size_t n = lbls.size();
      std::vector<uint32_t> ids(n);
      if constexpr (requires { basis.llsstt_id(size_t{0}); })
      {
        for (size_t id = 0; id < n; ++id)
          ids[id] = static_cast<uint32_t>(basis.llsstt_id(id));
        return ids;
      }
      else
      {
        using Slice = std::pair<const std::array<int, 6>*, size_t>;
        struct SliceHash
        {
          size_t operator()(const Slice& s) const noexcept
          {
            size_t h = s.second;
            for (size_t i = 0; i < s.second; ++i)
            {
              boost::hash_combine(
                  h, boost::hash_range(s.first[i].begin(), s.first[i].end()));
            }
            return h;
          }
        };
        struct SliceEq
        {
          bool operator()(const Slice& a, const Slice& b) const noexcept
          {
            if (a.second != b.second) return false;
            if (a.first == b.first) return true;
            for (size_t i = 0; i < a.second; ++i)
              if (a.first[i] != b.first[i]) return false;
            return true;
          }
        };
        boost::unordered_flat_map<Slice, uint32_t, SliceHash, SliceEq> seen;
        for (size_t id = 0; id < n; ++id)
        {
          const auto& row = lbls[id];
          const Slice s{row.data(), row.size()};
          auto [it, _] = seen.emplace(s, static_cast<uint32_t>(seen.size()));
          ids[id] = it->second;
        }
        return ids;
      }
    }

#ifdef USE_MPI
    inline void mpi_allreduce_sum_inplace(double* data, size_t count)
    {
      constexpr size_t kMaxChunk = 1ULL << 26; // 67M doubles (~512 MiB)
      size_t off = 0;
      while (off < count)
      {
        const int n = static_cast<int>(std::min(count - off, kMaxChunk));
        MPI_Allreduce(MPI_IN_PLACE, data + off, n, MPI_DOUBLE, MPI_SUM,
                      MPI_COMM_WORLD);
        off += static_cast<size_t>(n);
      }
    }

    // Overflow-safe MPI_Allgatherv using an element datatype (avoids int32 byte
    // overflow) with chunked MPI_Bcast fallback when total elements > INT_MAX.
    template <typename T, typename Alloc>
    void mpi_allgather_vec(const std::vector<T, Alloc>& local,
                           std::vector<T, Alloc>& all, int mpi_rank,
                           int mpi_size)
    {
      const uint64_t local_count = static_cast<uint64_t>(local.size());
      std::vector<uint64_t> counts(static_cast<size_t>(mpi_size), 0);
      MPI_Allgather(&local_count, 1, MPI_UINT64_T, counts.data(), 1,
                    MPI_UINT64_T, MPI_COMM_WORLD);

      uint64_t total_count = 0;
      bool fits_int = true;
      constexpr uint64_t kIntMax =
          static_cast<uint64_t>(std::numeric_limits<int>::max());
      for (int r = 0; r < mpi_size; ++r)
      {
        const uint64_t c = counts[static_cast<size_t>(r)];
        if (c > kIntMax || total_count > kIntMax - c) fits_int = false;
        total_count += c;
      }

      all.resize(static_cast<size_t>(total_count));
      if (total_count == 0) return;

      MPI_Datatype elem_type;
      MPI_Type_contiguous(static_cast<int>(sizeof(T)), MPI_BYTE, &elem_type);
      MPI_Type_commit(&elem_type);

      if (fits_int)
      {
        std::vector<int> rcounts(static_cast<size_t>(mpi_size), 0);
        std::vector<int> displs(static_cast<size_t>(mpi_size), 0);
        int disp = 0;
        for (int r = 0; r < mpi_size; ++r)
        {
          rcounts[static_cast<size_t>(r)] =
              static_cast<int>(counts[static_cast<size_t>(r)]);
          displs[static_cast<size_t>(r)] = disp;
          disp += rcounts[static_cast<size_t>(r)];
        }
        MPI_Allgatherv(local.data(), static_cast<int>(local_count), elem_type,
                       all.data(), rcounts.data(), displs.data(), elem_type,
                       MPI_COMM_WORLD);
      }
      else
      {
        constexpr uint64_t kMaxChunk = 1ULL << 25; // 33M elements (~512 MiB)
        uint64_t dst_off = 0;
        for (int r = 0; r < mpi_size; ++r)
        {
          const uint64_t n = counts[static_cast<size_t>(r)];
          if (r == mpi_rank && n > 0)
          {
            std::copy(local.begin(), local.end(),
                      all.begin() + static_cast<std::ptrdiff_t>(dst_off));
          }
          uint64_t sent = 0;
          while (sent < n)
          {
            const int chunk =
                static_cast<int>(std::min(n - sent, kMaxChunk));
            MPI_Bcast(all.data() + dst_off + sent, chunk, elem_type, r,
                      MPI_COMM_WORLD);
            sent += static_cast<uint64_t>(chunk);
          }
          dst_off += n;
        }
      }

      MPI_Type_free(&elem_type);
    }
#endif
  } // namespace

  // Stack-scoped per-thread scratch & Wave 1 caches for query parallel loops.
  // Destroyed automatically when each query's parallel region exits so caches
  // never leak across queries and SingleRmeThreadCache pointers stay valid.
  struct OnDemandHamiltonian::QueryScratch
  {
    U3xU4::WBlockCache w_cache;
    U3xU4::SingleRmeThreadCache single_rme_cache;
    U3xU4::RmeComputeScratch rme_scratch;
    U3xU4::IrrepUnifier iu;
    U3xU4::UnifiedShareGammas uT_view;
    std::vector<double> MEs;
    uint32_t cached_bra_id = std::numeric_limits<uint32_t>::max();
    ManyNucleonBasis::Irrep bra;
    ManyNucleonBasis::Irrep ket;
  };

  OnDemandHamiltonian::OnDemandHamiltonian(const U3xU4::ManyNucleonBasis& basis,
                                           const std::string& interaction,
                                           int hw, double lawson,
                                           bool clear_after_query)
      : basis_(basis),
        interaction_(interaction),
        hw_(hw),
        lawson_(lawson),
        clear_after_query_(clear_after_query),
        dim_(basis.dim()),
        n_irreps_(basis.irreps().size()),
        JJ_(basis.JJ()),
        MMJ_(basis.JJ()),
        MMT_(basis.MMT()),
        gelfand_labels_(basis.maxShell()),
        rme_db_(basis.maxShell())
  {
    {
      // HO single-particle table is only needed during operator expansion.
      HO::Table_nljmjmt ho_labels(basis_.maxShell());
      JT::Operator op(interaction_, basis_.N(), basis_.Z(), hw_, basis_.Nmax(),
                      ho_labels, gelfand_labels_);
      if (lawson_ != 0.0) op.set_Lawson(lawson_);
      tensors_ = op.expand();
    }
    release_os_heap();

    if (!tensors_.empty())
    {
      JJ_opt_ = tensors_[0].JJ();
      MMJ_opt_ = tensors_[0].MMJ();
      assert(MMJ_opt_ == 0);
      MMT_opt_ = tensors_[0].MMT();
      cgcJ_ = utils::cgcs().get({JJ_, JJ_opt_, JJ_, MMJ_, MMJ_opt_, MMJ_});
    }

    prepare_selection_graph();
  }

  OnDemandHamiltonian::~OnDemandHamiltonian() = default;

  void OnDemandHamiltonian::clear_caches(bool flush_rme)
  {
    sam::clear();
    if (flush_rme)
    {
      if (tensor_shell_info_) tensor_shell_info_->reset_rme_files();
      int finalized = 0;
#ifdef USE_MPI
      MPI_Finalized(&finalized);
#endif
      if (!finalized) rme_db_.finalize();
    }
    release_os_heap();
  }

  uint32_t OnDemandHamiltonian::find_state_irrep(uint64_t s) const
  {
    assert(s < dim_);
    auto it = std::upper_bound(irrep_offset_.begin() + 1, irrep_offset_.end(),
                               s);
    return static_cast<uint32_t>((it - irrep_offset_.begin()) - 1);
  }

  uint32_t OnDemandHamiltonian::asm_block_of_ci(uint32_t ci) const
  {
    assert(ci < connected_irreps_.size());
    auto it = std::upper_bound(asm_block_offsets_.begin() + 1,
                               asm_block_offsets_.end(), ci);
    return static_cast<uint32_t>((it - asm_block_offsets_.begin()) - 1);
  }

  void OnDemandHamiltonian::prepare_selection_graph()
  {
    const auto irreps = basis_.irreps();
    const auto& labels = basis_.decomposition();
    const int D = basis_.maxShell() + 1;

    irrep_offset_.resize(n_irreps_ + 1, 0);
    irrep_amax_.resize(n_irreps_, 0);
    irrep_block_dim_.resize(n_irreps_, 0);
    irrep_dim_.resize(n_irreps_, 0);
    irrep_user_block_.resize(n_irreps_, 0);

    std::vector<std::array<int16_t, 5>> term(n_irreps_);
    std::vector<U3xU4::irrep> term_block_u3u4;

    {
      std::vector<std::array<int16_t, 7>> user_keys(n_irreps_);
      std::vector<U3xU4::irrep> irrep_term_u3u4(n_irreps_);
      ManyNucleonBasis::Irrep irr;

      for (size_t id = 0; id < n_irreps_; ++id)
      {
        load_irrep(irreps, id, irr);
        const auto& irr_labels = labels[id];
        const uint64_t off = irreps.offset(id);
        const uint32_t amax = static_cast<uint32_t>(irr.alphamax());
        const uint32_t bdim = static_cast<uint32_t>(
            irr_labels.back()[5] + irr_labels.back()[0] * irr_labels.back()[2]);
        const uint32_t idim = amax * bdim;

        irrep_offset_[id] = off;
        irrep_amax_[id] = amax;
        irrep_block_dim_[id] = bdim;
        irrep_dim_[id] = idim;

        const U3xU4::irrep& t =
            irr.omega.empty() ? irr.gamma[0].u3u4() : irr.omega.back().u3u4();
        irrep_term_u3u4[id] = t;
        term[id] = {static_cast<int16_t>(t.lam()),
                    static_cast<int16_t>(t.mu()),
                    static_cast<int16_t>(t.P1()),
                    static_cast<int16_t>(t.P2()),
                    static_cast<int16_t>(t.P3())};

        // Match IrrepUnifier::pad(irr, D) terminal label without allocating
        // padded gamma/omega vectors: padding with >= 1 vacuum shell normalizes
        // the terminal irrep iff the top shell D-1 is empty or irr has 1 shell.
        U3xU4::irrep last = t;
        if (D > 1 && (irr.omega.empty() || irr.gamma.back().shell() < D - 1))
        {
          last.normalize();
        }
        user_keys[id] = {static_cast<int16_t>(last.u3().n13()),
                         static_cast<int16_t>(last.u3().n23()),
                         static_cast<int16_t>(last.u3().n33()),
                         static_cast<int16_t>(last.u4().n14()),
                         static_cast<int16_t>(last.u4().n24()),
                         static_cast<int16_t>(last.u4().n34()),
                         static_cast<int16_t>(last.u4().n44())};
      }
      irrep_offset_[n_irreps_] = dim_;

      // Assign terminal-irrep block IDs in lexicographic order of normalized
      // terminal [f1, f2, f3, g1, g2, g3, g4] labels.
      auto unique_keys = user_keys;
      std::sort(unique_keys.begin(), unique_keys.end());
      unique_keys.erase(std::unique(unique_keys.begin(), unique_keys.end()),
                        unique_keys.end());
      n_user_blocks_ = unique_keys.size();
      term_block_u3u4.resize(n_user_blocks_);
      std::vector<uint8_t> term_block_set(n_user_blocks_, 0);

      for (size_t id = 0; id < n_irreps_; ++id)
      {
        auto it = std::lower_bound(unique_keys.begin(), unique_keys.end(),
                                   user_keys[id]);
        const uint32_t ub =
            static_cast<uint32_t>(std::distance(unique_keys.begin(), it));
        irrep_user_block_[id] = ub;
        if (!term_block_set[ub])
        {
          term_block_u3u4[ub] = irrep_term_u3u4[id];
          term_block_set[ub] = 1;
        }
      }
    } // user_keys, unique_keys, irrep_term_u3u4, term_block_set freed here

    diag_pair_ci_.assign(n_irreps_, std::numeric_limits<uint32_t>::max());
    pairs_by_bra_offsets_.assign(n_irreps_ + 1, 0);
    diag_user_block_offsets_.assign(n_user_blocks_ + 1, 0);
    asm_block_offsets_.assign(1, 0);
    connected_tensor_offsets_.assign(1, 0);
    pairs_by_ket_built_ = false;

    if (tensors_.empty() || std::fabs(cgcJ_) == 0.0 || n_irreps_ == 0)
    {
      return;
    }

    tensor_shell_info_ =
        std::make_unique<TensorShellInfo>(precompute_tensor_shell_info(tensors_));
    tensor_shell_info_->bind_rme_db(rme_db_);
    label_ids_ = build_label_ids(basis_, labels);

    // Scope all transient prep tables so they are released before sorting and
    // building the final compact CSR adjacency indices.
    {
      using OpTermKey = std::array<int, 6>; // (lam, mu, n14, n24, n34, n44)
      std::vector<std::pair<u3::irrep, u4::irrep>> unique_op_terms;
      std::vector<uint64_t> tensor_op_bits;
      size_t n_op_terms = 0;
      size_t n_op_words = 0;

      {
        boost::unordered_flat_map<OpTermKey, uint32_t, boost::hash<OpTermKey>>
            op_term_map;
        std::vector<uint32_t> flat_op_ids;
        std::vector<uint32_t> flat_op_off(tensors_.size() + 1, 0);

        auto register_op_term =
            [&](const u3::irrep& u3_irr, const u4::irrep& u4_irr) -> uint32_t
        {
          const OpTermKey key = {u3_irr.lam(), u3_irr.mu(),  u4_irr.n14(),
                                 u4_irr.n24(), u4_irr.n34(), u4_irr.n44()};
          auto [it, inserted] = op_term_map.emplace(
              key, static_cast<uint32_t>(unique_op_terms.size()));
          if (inserted) unique_op_terms.emplace_back(u3_irr, u4_irr);
          return it->second;
        };

        std::vector<uint32_t> tmp_ids;
        for (size_t i = 0; i < tensors_.size(); ++i)
        {
          tmp_ids.clear();
          const auto& gammas = tensors_[i].Gammas();
          if (gammas.size() == 1)
          {
            tmp_ids.push_back(register_op_term(gammas[0].u3(), gammas[0].u4()));
          }
          else
          {
            for (const auto& entry : tensors_[i].Omegas_LLSSTTstrengths())
            {
              const auto& Omega = entry.first;
              if (!Omega.empty())
              {
                const auto& ob = Omega.back();
                tmp_ids.push_back(register_op_term(ob.u3(), ob.u4()));
              }
            }
          }
          std::sort(tmp_ids.begin(), tmp_ids.end());
          tmp_ids.erase(std::unique(tmp_ids.begin(), tmp_ids.end()),
                        tmp_ids.end());
          flat_op_ids.insert(flat_op_ids.end(), tmp_ids.begin(), tmp_ids.end());
          flat_op_off[i + 1] = static_cast<uint32_t>(flat_op_ids.size());
        }

        n_op_terms = unique_op_terms.size();
        n_op_words = (n_op_terms + 63) / 64;
        tensor_op_bits.assign(tensors_.size() * n_op_words, 0);
        for (size_t i = 0; i < tensors_.size(); ++i)
        {
          const size_t base = i * n_op_words;
          for (uint32_t k = flat_op_off[i]; k < flat_op_off[i + 1]; ++k)
          {
            const uint32_t op_id = flat_op_ids[k];
            tensor_op_bits[base + (op_id >> 6)] |=
                (uint64_t{1} << (op_id & 63u));
          }
        }
      } // op_term_map, flat_op_ids, flat_op_off freed here

      // Flatten distribution pairs (bra_dist >= ket_dist)
      const size_t n_dists = basis_.n_distributions();
      std::vector<std::pair<uint32_t, uint32_t>,
                  MmapLargeAllocator<std::pair<uint32_t, uint32_t>>>
          dist_pairs;
      dist_pairs.reserve(n_dists * (n_dists + 1) / 2);
      for (size_t b = 0; b < n_dists; ++b)
      {
        for (size_t k = 0; k <= b; ++k)
        {
          dist_pairs.emplace_back(static_cast<uint32_t>(b),
                                  static_cast<uint32_t>(k));
        }
      }

      // Per-thread mmap-chunked prep accumulators:
      //   - 4 MiB chunks for irrep_pairs (524,288 PairU32 = 4 MiB)
      //   - 1 MiB chunks for tensor_ids / end-offsets (262,144 uint32_t = 1 MiB)
      // Zero geometric doubling, zero libmalloc retention, and instant per-chunk
      // munmap during the streaming merge into connected_irreps_.
      struct PrepThreadBuf
      {
        MmapChunkedVec<uint32_t, 18> tensor_ids;
        MmapChunkedVec<uint32_t, 18> tensor_end_offsets; // size = n_hits
        MmapChunkedVec<PairU32, 19> irrep_pairs;
        MmapChunkedVec<uint32_t, 18> pair_end_offsets; // size = n_hits

        void clear_and_release() noexcept
        {
          tensor_ids.clear_and_release();
          tensor_end_offsets.clear_and_release();
          irrep_pairs.clear_and_release();
          pair_end_offsets.clear_and_release();
        }
      };

      int max_threads = 1;
#ifdef USE_OPENMP
      max_threads = std::max(1, omp_get_max_threads());
#endif
      std::vector<PrepThreadBuf> tbufs(static_cast<size_t>(max_threads));

      // Cap per-thread on-demand (ub_bra, ub_ket) bitmask cache at ~4 MiB
      // instead of allocating an O(n_user_blocks_^2 * n_op_words) dense table.
      const size_t max_term_cache_entries =
          (n_op_words > 0)
              ? std::clamp<size_t>(524'288 / n_op_words, 2048, 65536)
              : 0;

      const auto& tinfo = *tensor_shell_info_;
      const size_t prep_chunk = std::clamp<size_t>(
          dist_pairs.size() / (static_cast<size_t>(max_threads) * 64), 1, 64);

#ifdef USE_OPENMP
#pragma omp parallel
#endif
      {
        int tid = 0;
#ifdef USE_OPENMP
        tid = omp_get_thread_num();
#endif
        PrepThreadBuf& tb = tbufs[static_cast<size_t>(tid)];
        std::vector<uint32_t> tensors1;
        std::vector<uint32_t> tensors2;
        std::vector<int> delta_fallback;
        std::vector<int> bra_dist_to_gamma;
        std::vector<int> ket_dist_to_gamma;
        ShellCouplingMemo coupling_memo(tinfo.shell_checks.size());
        std::vector<uint64_t> tensors2_op_bits(n_op_words, 0);

        boost::unordered_flat_map<uint64_t, size_t> term_cache;
        std::vector<uint64_t, MmapLargeAllocator<uint64_t>> term_bits_pool;

        auto get_term_allowed = [&](uint32_t ub_bra,
                                    uint32_t ub_ket) -> const uint64_t*
        {
          const uint64_t key =
              (static_cast<uint64_t>(ub_bra) << 32) | static_cast<uint64_t>(ub_ket);
          if (auto it = term_cache.find(key); it != term_cache.end())
          {
            return term_bits_pool.data() + it->second;
          }
          if (term_cache.size() >= max_term_cache_entries)
          {
            term_cache.clear();
            term_bits_pool.clear();
          }
          const size_t off = term_bits_pool.size();
          term_bits_pool.resize(off + n_op_words, 0);

          const auto& b_u3 = term_block_u3u4[ub_bra].u3();
          const auto& b_u4 = term_block_u3u4[ub_bra].u4();
          const auto& k_u3 = term_block_u3u4[ub_ket].u3();
          const auto& k_u4 = term_block_u3u4[ub_ket].u4();
          uint64_t* dst = term_bits_pool.data() + off;
          for (size_t op_id = 0; op_id < n_op_terms; ++op_id)
          {
            if (u3::Rho(k_u3, unique_op_terms[op_id].first, b_u3) > 0 &&
                u4::Eta(k_u4, unique_op_terms[op_id].second, b_u4) > 0)
            {
              dst[op_id >> 6] |= (uint64_t{1} << (op_id & 63u));
            }
          }
          term_cache.emplace(key, off);
          return term_bits_pool.data() + off;
        };

#ifdef USE_OPENMP
#pragma omp for schedule(dynamic, prep_chunk)
#endif
        for (size_t p = 0; p < dist_pairs.size(); ++p)
        {
          auto [bra_dist_id, ket_dist_id] = dist_pairs[p];

          auto bra_dist = basis_.distribution(bra_dist_id);
          auto ket_dist = basis_.distribution(ket_dist_id);

          const DistMatchSummary dist_match = filter_dist_pair_tensors(
              tinfo, tensors_, bra_dist, ket_dist, tensors1, delta_fallback);
          if (tensors1.empty()) continue;

          const auto& bra_gamma_irreps_ids = basis_.group_dists[bra_dist_id];
          const auto& ket_gamma_irreps_ids = basis_.group_dists[ket_dist_id];
          fill_positive_order(bra_dist, bra_dist_to_gamma);
          fill_positive_order(ket_dist, ket_dist_to_gamma);

          for (const auto& [bra_gamma_id, bra_irrep_ids] : bra_gamma_irreps_ids)
          {
            auto bra_gamma = basis_.gamma(bra_gamma_id);

            for (const auto& [ket_gamma_id, ket_irrep_ids] :
                 ket_gamma_irreps_ids)
            {
              if (bra_gamma_id < ket_gamma_id) continue;
              auto ket_gamma = basis_.gamma(ket_gamma_id);

              filter_gamma_pair_tensors(
                  tinfo, tensors1, dist_match, bra_dist_to_gamma, bra_gamma,
                  ket_dist_to_gamma, ket_gamma, coupling_memo, tensors2);
              if (tensors2.empty()) continue;

              // Union of terminal operator irreps available in tensors2
              if (n_op_words > 0)
              {
                std::fill(tensors2_op_bits.begin(), tensors2_op_bits.end(), 0);
                for (const uint32_t i : tensors2)
                {
                  const size_t off_t = static_cast<size_t>(i) * n_op_words;
                  for (size_t w = 0; w < n_op_words; ++w)
                    tensors2_op_bits[w] |= tensor_op_bits[off_t + w];
                }
              }

              const size_t pair_start = tb.irrep_pairs.size();
              for (const auto& bra_id : bra_irrep_ids)
              {
                const uint32_t ub_bra = irrep_user_block_[bra_id];
                for (const auto& ket_id : ket_irrep_ids)
                {
                  if (bra_id < ket_id) continue;
                  if (n_op_words > 0)
                  {
                    const uint32_t ub_ket = irrep_user_block_[ket_id];
                    const uint64_t* allowed_bits =
                        get_term_allowed(ub_bra, ub_ket);
                    bool allowed = false;
                    for (size_t w = 0; w < n_op_words; ++w)
                    {
                      if ((tensors2_op_bits[w] & allowed_bits[w]) != 0)
                      {
                        allowed = true;
                        break;
                      }
                    }
                    if (!allowed) continue;
                  }
                  tb.irrep_pairs.push_back(
                      {static_cast<uint32_t>(bra_id),
                       static_cast<uint32_t>(ket_id)});
                }
              }

              if (tb.irrep_pairs.size() > pair_start)
              {
                tb.tensor_ids.append(tensors2.data(), tensors2.size());
                tb.tensor_end_offsets.push_back(
                    static_cast<uint32_t>(tb.tensor_ids.size()));
                tb.pair_end_offsets.push_back(
                    static_cast<uint32_t>(tb.irrep_pairs.size()));
              }
            }
          }
        }
      } // parallel prep region exits; per-thread term_cache freed immediately

      // Release prep inputs before streaming-merge into persistent CSR arrays
      tensor_shell_info_->release_prep_indices();
      decltype(dist_pairs)().swap(dist_pairs);
      std::vector<uint64_t>().swap(tensor_op_bits);
      std::vector<std::pair<u3::irrep, u4::irrep>>().swap(unique_op_terms);
      std::vector<U3xU4::irrep>().swap(term_block_u3u4);
      release_os_heap();

      size_t total_tids = 0;
      size_t total_tsets = 0;
      size_t total_pairs = 0;
      for (const auto& tb : tbufs)
      {
        total_tids += tb.tensor_ids.size();
        total_tsets += tb.tensor_end_offsets.size();
        total_pairs += tb.irrep_pairs.size();
      }
      if (total_tids > std::numeric_limits<uint32_t>::max() ||
          total_tsets > std::numeric_limits<uint32_t>::max() ||
          total_pairs > std::numeric_limits<uint32_t>::max())
      {
        throw std::overflow_error(
            "OnDemandHamiltonian selection graph exceeds uint32_t indexing");
      }

      // Reserve exact mmap-backed persistent buffers (0 physical pages faulted
      // upfront!). As each 4 MiB / 1 MiB chunk of tbufs is drained sequentially,
      // munmap it immediately so physical RAM rises smoothly from ~8 B/pair to
      // 12 B/pair without ever overlapping at 2.0x.
      connected_tensor_ids_.reserve(total_tids);
      connected_tensor_offsets_.reserve(total_tsets + 1);
      connected_irreps_.reserve(total_pairs);

      for (auto& tb : tbufs)
      {
        const size_t n_hits = tb.tensor_end_offsets.size();
        size_t t0 = 0;
        size_t p0 = 0;
        for (size_t h = 0; h < n_hits; ++h)
        {
          const uint32_t tset_id =
              static_cast<uint32_t>(connected_tensor_offsets_.size() - 1);
          const size_t t1 = tb.tensor_end_offsets[h];
          const size_t p1 = tb.pair_end_offsets[h];

          tb.tensor_ids.for_each_span(
              t0, t1,
              [&](const uint32_t* ptr, size_t len)
              {
                connected_tensor_ids_.insert(connected_tensor_ids_.end(), ptr,
                                             ptr + len);
              });
          connected_tensor_offsets_.push_back(
              static_cast<uint32_t>(connected_tensor_ids_.size()));

          tb.irrep_pairs.for_each_span(
              p0, p1,
              [&](const PairU32* ptr, size_t len)
              {
                for (size_t i = 0; i < len; ++i)
                {
                  connected_irreps_.push_back(
                      {ptr[i].bra_id, ptr[i].ket_id, tset_id});
                }
              });

          tb.tensor_ids.release_chunks_before(t1);
          tb.irrep_pairs.release_chunks_before(p1);
          tb.tensor_end_offsets.release_chunks_before(h + 1);
          tb.pair_end_offsets.release_chunks_before(h + 1);
          t0 = t1;
          p0 = p1;
        }
        tb.clear_and_release();
      }
    } // tbufs freed here

    assert(connected_tensor_ids_.size() == connected_tensor_ids_.capacity() ||
           connected_tensor_ids_.empty());
    assert(connected_irreps_.size() == connected_irreps_.capacity() ||
           connected_irreps_.empty());

    // Sort connected_irreps_ by terminal (bra_irr, ket_irr), then (bra_id,
    // ket_id) using zero-extra-RAM in-place bra_rank bucketing + parallel
    // per-bucket sort with L1-resident uint16_t terminal ranks.
    if (!connected_irreps_.empty())
    {
      const TerminalRanks ranks = make_terminal_ranks(term);
      const auto bucket_start =
          partition_by_bra_rank_inplace(connected_irreps_, ranks);
      const size_t n_tb = ranks.n_unique;

      std::vector<size_t> active_tbs;
      active_tbs.reserve(n_tb);
      for (size_t tb = 0; tb < n_tb; ++tb)
        if (bucket_start[tb] < bucket_start[tb + 1]) active_tbs.push_back(tb);
      std::sort(active_tbs.begin(), active_tbs.end(), [&](size_t a, size_t b)
      {
        return (bucket_start[a + 1] - bucket_start[a]) >
               (bucket_start[b + 1] - bucket_start[b]);
      });

      const size_t n_active = active_tbs.size();
      const bool use_u16 = ranks.is_u16();
      const uint16_t* const r16 = use_u16 ? ranks.rank16.data() : nullptr;
      const uint32_t* const r32 = use_u16 ? nullptr : ranks.rank32.data();

#ifdef USE_OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (connected_irreps_.size() >= 16384)
#endif
      for (size_t idx = 0; idx < n_active; ++idx)
      {
        const size_t tb = active_tbs[idx];
        const size_t beg = bucket_start[tb];
        const size_t end = bucket_start[tb + 1];
        if (use_u16)
        {
          std::sort(connected_irreps_.begin() + beg,
                    connected_irreps_.begin() + end,
                    [r16](const CompactPair& a, const CompactPair& b)
          {
            const uint16_t ka = r16[a.ket_id];
            const uint16_t kb = r16[b.ket_id];
            if (ka != kb) return ka < kb;
            if (a.bra_id != b.bra_id) return a.bra_id < b.bra_id;
            return a.ket_id < b.ket_id;
          });
        }
        else
        {
          std::sort(connected_irreps_.begin() + beg,
                    connected_irreps_.begin() + end,
                    [r32](const CompactPair& a, const CompactPair& b)
          {
            const uint32_t ka = r32[a.ket_id];
            const uint32_t kb = r32[b.ket_id];
            if (ka != kb) return ka < kb;
            if (a.bra_id != b.bra_id) return a.bra_id < b.bra_id;
            return a.ket_id < b.ket_id;
          });
        }
      }

      // Record contiguous [begin, end) spans for each distinct
      // (term_bra, term_ket) block instead of storing asm_block_id per pair.
      asm_block_offsets_.clear();
      for (size_t tb = 0; tb < n_tb; ++tb)
      {
        const size_t beg = bucket_start[tb];
        const size_t end = bucket_start[tb + 1];
        if (beg == end) continue;
        asm_block_offsets_.push_back(static_cast<uint32_t>(beg));
        uint32_t prev_k = ranks.at(connected_irreps_[beg].ket_id);
        for (size_t ci = beg + 1; ci < end; ++ci)
        {
          const uint32_t cur_k = ranks.at(connected_irreps_[ci].ket_id);
          if (cur_k != prev_k)
          {
            asm_block_offsets_.push_back(static_cast<uint32_t>(ci));
            prev_k = cur_k;
          }
        }
      }
      asm_block_offsets_.push_back(
          static_cast<uint32_t>(connected_irreps_.size()));
      asm_block_offsets_.shrink_to_fit();
      n_asm_blocks_ = asm_block_offsets_.size() - 1;
    }

    // Free term array before building flat CSR adjacency indices
    std::vector<std::array<int16_t, 5>>().swap(term);

    // 2-pass counting CSR build for pairs_by_bra_ and diag_user_block_cis_
    // (exact 1.0x capacity, zero per-irrep or per-block heap allocations).
    // pairs_by_ket_ is deferred until the first rows() call.
    const size_t n_pairs = connected_irreps_.size();
    for (size_t ci = 0; ci < n_pairs; ++ci)
    {
      const auto& pair = connected_irreps_[ci];
      ++pairs_by_bra_offsets_[pair.bra_id + 1];
      if (pair.bra_id == pair.ket_id)
      {
        diag_pair_ci_[pair.bra_id] = static_cast<uint32_t>(ci);
      }
      const uint32_t ub_bra = irrep_user_block_[pair.bra_id];
      const uint32_t ub_ket = irrep_user_block_[pair.ket_id];
      if (ub_bra == ub_ket)
      {
        ++diag_user_block_offsets_[ub_bra + 1];
      }
    }
    for (size_t id = 0; id < n_irreps_; ++id)
      pairs_by_bra_offsets_[id + 1] += pairs_by_bra_offsets_[id];
    for (size_t b = 0; b < n_user_blocks_; ++b)
      diag_user_block_offsets_[b + 1] += diag_user_block_offsets_[b];

    pairs_by_bra_ci_.resize(n_pairs);
    diag_user_block_cis_.resize(diag_user_block_offsets_[n_user_blocks_]);
    {
      std::vector<uint32_t> bra_cur = pairs_by_bra_offsets_;
      std::vector<uint32_t> ub_cur = diag_user_block_offsets_;
      for (size_t ci = 0; ci < n_pairs; ++ci)
      {
        const uint32_t ci_u32 = static_cast<uint32_t>(ci);
        const auto& pair = connected_irreps_[ci];
        pairs_by_bra_ci_[bra_cur[pair.bra_id]++] = ci_u32;
        const uint32_t ub_bra = irrep_user_block_[pair.bra_id];
        if (ub_bra == irrep_user_block_[pair.ket_id])
        {
          diag_user_block_cis_[ub_cur[ub_bra]++] = ci_u32;
        }
      }
    }

    // Sort each bra row by ket_id so find_pair_ci() can binary-search directly.
    for (size_t id = 0; id < n_irreps_; ++id)
    {
      const uint32_t beg = pairs_by_bra_offsets_[id];
      const uint32_t end = pairs_by_bra_offsets_[id + 1];
      if (end - beg > 1)
      {
        std::sort(pairs_by_bra_ci_.begin() + beg,
                  pairs_by_bra_ci_.begin() + end,
                  [this](uint32_t a, uint32_t b)
                  {
                    return connected_irreps_[a].ket_id <
                           connected_irreps_[b].ket_id;
                  });
      }
    }

    release_os_heap();
  }

  void OnDemandHamiltonian::ensure_pairs_by_ket()
  {
    if (pairs_by_ket_built_) return;

    pairs_by_ket_offsets_.assign(n_irreps_ + 1, 0);
    const size_t n_pairs = connected_irreps_.size();
    for (size_t ci = 0; ci < n_pairs; ++ci)
    {
      const auto& pair = connected_irreps_[ci];
      if (pair.bra_id != pair.ket_id)
      {
        ++pairs_by_ket_offsets_[pair.ket_id + 1];
      }
    }
    for (size_t id = 0; id < n_irreps_; ++id)
      pairs_by_ket_offsets_[id + 1] += pairs_by_ket_offsets_[id];

    pairs_by_ket_ci_.resize(pairs_by_ket_offsets_[n_irreps_]);
    {
      std::vector<uint32_t> ket_cur = pairs_by_ket_offsets_;
      for (size_t ci = 0; ci < n_pairs; ++ci)
      {
        const auto& pair = connected_irreps_[ci];
        if (pair.bra_id != pair.ket_id)
        {
          pairs_by_ket_ci_[ket_cur[pair.ket_id]++] = static_cast<uint32_t>(ci);
        }
      }
    }
    pairs_by_ket_built_ = true;
  }

  uint32_t OnDemandHamiltonian::find_pair_ci(uint32_t bra_id,
                                             uint32_t ket_id) const
  {
    assert(bra_id >= ket_id);
    const uint32_t beg = pairs_by_bra_offsets_[bra_id];
    const uint32_t end = pairs_by_bra_offsets_[bra_id + 1];
    auto it = std::lower_bound(
        pairs_by_bra_ci_.begin() + beg, pairs_by_bra_ci_.begin() + end, ket_id,
        [this](uint32_t ci, uint32_t target_ket)
        { return connected_irreps_[ci].ket_id < target_ket; });
    if (it != pairs_by_bra_ci_.begin() + end &&
        connected_irreps_[*it].ket_id == ket_id)
    {
      return *it;
    }
    return std::numeric_limits<uint32_t>::max();
  }

  void OnDemandHamiltonian::compute_irrep_pair_block(size_t ci,
                                                     uint32_t asm_block_id,
                                                     QueryScratch& qs) const
  {
    const auto& pair = connected_irreps_[ci];
    const uint32_t bra_id = pair.bra_id;
    const uint32_t ket_id = pair.ket_id;

    const size_t bra_amax = irrep_amax_[bra_id];
    const size_t bra_dim = irrep_block_dim_[bra_id];
    const size_t ket_amax = irrep_amax_[ket_id];
    const size_t ket_dim = irrep_block_dim_[ket_id];
    const size_t R = bra_amax * bra_dim;
    const size_t C = ket_amax * ket_dim;

    qs.MEs.assign(R * C, 0.0);
    if (tensors_.empty() || std::fabs(cgcJ_) == 0.0) return;

    qs.w_cache.set_block(asm_block_id);

    const auto irreps = basis_.irreps();
    const auto& labels = basis_.decomposition();
    const auto& bra_labels = labels[bra_id];
    const auto& ket_labels = labels[ket_id];

    if (bra_id != qs.cached_bra_id)
    {
      load_irrep(irreps, bra_id, qs.bra);
      qs.cached_bra_id = bra_id;
    }

    const ManyNucleonBasis::Irrep* ket_ptr = &qs.bra;
    if (ket_id != bra_id)
    {
      load_irrep(irreps, ket_id, qs.ket);
      ket_ptr = &qs.ket;
    }

    const auto& [ubra, uket] = qs.iu.unify(qs.bra, *ket_ptr);
    const uint8_t max_first_shell = compute_max_first_shell(ubra, uket);
    const auto& ket_irr =
        ubra.omega.empty() ? uket.gamma[0].u3u4() : uket.omega.back().u3u4();
    const auto& bra_irr =
        ubra.omega.empty() ? ubra.gamma[0].u3u4() : ubra.omega.back().u3u4();

    auto& cgcs = utils::cgcs();
    auto& racah9 = utils::fanos();
    auto& wigU3SO3db = u3::wigU3SO3db();
    auto& wigU4SU2SU2db = u4::wigU4SU2SU2db();

    accumulate_pair_tensors(
        tensors_, tensor_set(pair.tensor_set_id), *tensor_shell_info_,
        max_first_shell, ubra, uket, bra_irr, ket_irr,
        label_ids_[bra_id], label_ids_[ket_id],
        bra_labels, bra_amax, bra_dim, ket_labels, ket_amax, ket_dim,
        cgcJ_, JJ_, JJ_opt_, JJ_, MMT_, MMT_opt_, MMT_,
        gelfand_labels_, rme_db_,
        cgcs, racah9, wigU3SO3db, wigU4SU2SU2db,
        qs.uT_view, qs.single_rme_cache, qs.rme_scratch, qs.w_cache,
        qs.MEs.data(), /*lazy_zero_me=*/false, pair.tensor_set_id);
  }

  void OnDemandHamiltonian::compute_irrep_pair_diagonal(size_t ci,
                                                        uint32_t asm_block_id,
                                                        QueryScratch& qs,
                                                        double* out_diag) const
  {
    const auto& pair = connected_irreps_[ci];
    assert(pair.bra_id == pair.ket_id);
    const size_t R = irrep_dim_[pair.bra_id];
    if (tensors_.empty() || std::fabs(cgcJ_) == 0.0)
    {
      std::fill(out_diag, out_diag + R, 0.0);
      return;
    }

    compute_irrep_pair_block(ci, asm_block_id, qs);
    for (size_t i = 0; i < R; ++i)
    {
      const double v = qs.MEs[i * R + i];
      out_diag[i] = (std::fabs(v) > ME_ZERO_TOL) ? v : 0.0;
    }
    if (qs.MEs.capacity() > 1'000'000) std::vector<double>().swap(qs.MEs);
  }

  const std::vector<double>& OnDemandHamiltonian::diagonal()
  {
    if (diagonal_cached_) return diagonal_;

    diagonal_.assign(dim_, 0.0);
    if (tensors_.empty() || std::fabs(cgcJ_) == 0.0 || dim_ == 0)
    {
      diagonal_cached_ = true;
      return diagonal_;
    }

    std::vector<uint32_t> active_cis;
    active_cis.reserve(n_irreps_);
    for (size_t id = 0; id < n_irreps_; ++id)
    {
      if (diag_pair_ci_[id] != std::numeric_limits<uint32_t>::max())
      {
        active_cis.push_back(diag_pair_ci_[id]);
      }
    }
    if (active_cis.empty())
    {
      diagonal_cached_ = true;
      return diagonal_;
    }
    std::sort(active_cis.begin(), active_cis.end());

    std::vector<AsmBlockGroup> groups;
    for (size_t idx = 0; idx < active_cis.size();)
    {
      const uint32_t blk = asm_block_of_ci(active_cis[idx]);
      const uint32_t blk_end_ci = asm_block_offsets_[blk + 1];
      size_t end = idx;
      size_t cost = 0;
      while (end < active_cis.size() && active_cis[end] < blk_end_ci)
      {
        const uint32_t id = connected_irreps_[active_cis[end]].bra_id;
        cost += irrep_dim_[id];
        ++end;
      }
      groups.push_back({blk, idx, end, cost});
      idx = end;
    }

    std::vector<size_t> group_order(groups.size());
    for (size_t g = 0; g < groups.size(); ++g) group_order[g] = g;
    std::sort(group_order.begin(), group_order.end(),
              [&](size_t a, size_t b)
              { return groups[a].cost > groups[b].cost; });

    int mpi_rank = 0, mpi_size = 1;
#ifdef USE_MPI
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);
#endif

    if (tensor_shell_info_) tensor_shell_info_->bind_rme_db(rme_db_);
#ifdef USE_OPENMP
#pragma omp parallel
    {
      sam::initialize_thread();
#endif
      QueryScratch qs;

#ifdef USE_OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
      for (size_t gi = 0; gi < group_order.size(); ++gi)
      {
        if (static_cast<int>(gi % static_cast<size_t>(mpi_size)) != mpi_rank)
        {
          continue;
        }
        const auto& grp = groups[group_order[gi]];

        for (size_t idx = grp.begin; idx < grp.end; ++idx)
        {
          const uint32_t ci = active_cis[idx];
          const uint32_t id = connected_irreps_[ci].bra_id;
          compute_irrep_pair_diagonal(ci, grp.asm_block_id, qs,
                                      diagonal_.data() + irrep_offset_[id]);
        }
      }

#ifdef USE_OPENMP
      sam::finalize_thread();
    }
#endif

#ifdef USE_MPI
    if (mpi_size > 1)
    {
      mpi_allreduce_sum_inplace(diagonal_.data(), diagonal_.size());
    }
#endif

    if (clear_after_query_) sam::clear();
    diagonal_cached_ = true;
    return diagonal_;
  }

  std::tuple<std::vector<int64_t>, std::vector<int64_t>, std::vector<double>>
  OnDemandHamiltonian::within_blocks(const std::vector<int32_t>& blocks,
                                     bool lower)
  {
    if (dim_ > std::numeric_limits<uint32_t>::max())
    {
      throw std::overflow_error(
          "Basis dimension exceeds uint32_t in within_blocks()");
    }

    std::vector<uint8_t> requested_user_block(n_user_blocks_, 0);
    for (int32_t b : blocks)
    {
      if (b < 0 || static_cast<size_t>(b) >= n_user_blocks_)
      {
        throw std::out_of_range("Terminal-irrep block index out of range: " +
                                std::to_string(b));
      }
      requested_user_block[static_cast<size_t>(b)] = 1;
    }

    size_t n_active = 0;
    for (size_t b = 0; b < n_user_blocks_; ++b)
    {
      if (requested_user_block[b])
      {
        n_active +=
            diag_user_block_offsets_[b + 1] - diag_user_block_offsets_[b];
      }
    }

    std::vector<uint32_t> active_cis;
    active_cis.reserve(n_active);
    for (size_t b = 0; b < n_user_blocks_; ++b)
    {
      if (!requested_user_block[b]) continue;
      const uint32_t beg = diag_user_block_offsets_[b];
      const uint32_t end = diag_user_block_offsets_[b + 1];
      active_cis.insert(active_cis.end(),
                        diag_user_block_cis_.begin() + beg,
                        diag_user_block_cis_.begin() + end);
    }
    if (active_cis.empty())
    {
      if (clear_after_query_) sam::clear();
      return {{}, {}, {}};
    }
    std::sort(active_cis.begin(), active_cis.end());

    std::vector<AsmBlockGroup> groups;
    for (size_t idx = 0; idx < active_cis.size();)
    {
      const uint32_t blk = asm_block_of_ci(active_cis[idx]);
      const uint32_t blk_end_ci = asm_block_offsets_[blk + 1];
      size_t end = idx;
      size_t cost = 0;
      while (end < active_cis.size() && active_cis[end] < blk_end_ci)
      {
        const auto& pair = connected_irreps_[active_cis[end]];
        cost += static_cast<size_t>(irrep_dim_[pair.bra_id]) *
                static_cast<size_t>(irrep_dim_[pair.ket_id]);
        ++end;
      }
      groups.push_back({blk, idx, end, cost});
      idx = end;
    }

    std::vector<size_t> group_order(groups.size());
    for (size_t g = 0; g < groups.size(); ++g) group_order[g] = g;
    std::sort(group_order.begin(), group_order.end(),
              [&](size_t a, size_t b)
              { return groups[a].cost > groups[b].cost; });

    std::vector<MmapRCVVec> group_triples(groups.size());

    int mpi_rank = 0, mpi_size = 1;
#ifdef USE_MPI
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);
#endif

    if (tensor_shell_info_) tensor_shell_info_->bind_rme_db(rme_db_);
#ifdef USE_OPENMP
#pragma omp parallel
    {
      sam::initialize_thread();
#endif
      QueryScratch qs;

#ifdef USE_OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
      for (size_t gi = 0; gi < group_order.size(); ++gi)
      {
        if (static_cast<int>(gi % static_cast<size_t>(mpi_size)) != mpi_rank)
        {
          continue;
        }
        const size_t g = group_order[gi];
        const auto& grp = groups[g];
        auto& out = group_triples[g];

        for (size_t idx = grp.begin; idx < grp.end; ++idx)
        {
          const uint32_t ci = active_cis[idx];
          const auto& pair = connected_irreps_[ci];
          const uint32_t bra_off =
              static_cast<uint32_t>(irrep_offset_[pair.bra_id]);
          const uint32_t ket_off =
              static_cast<uint32_t>(irrep_offset_[pair.ket_id]);
          const size_t R = irrep_dim_[pair.bra_id];
          const size_t C = irrep_dim_[pair.ket_id];
          const bool same_irrep = (pair.bra_id == pair.ket_id);

          compute_irrep_pair_block(ci, grp.asm_block_id, qs);

          for (size_t i = 0; i < R; ++i)
          {
            const uint32_t gi_row = bra_off + static_cast<uint32_t>(i);
            const size_t j_end = same_irrep ? (i + 1) : C;
            const double* row_me = qs.MEs.data() + i * C;
            for (size_t j = 0; j < j_end; ++j)
            {
              const double v = row_me[j];
              if (std::fabs(v) <= ME_ZERO_TOL) continue;

              const uint32_t gj_col = ket_off + static_cast<uint32_t>(j);
              const uint32_t r = std::max(gi_row, gj_col);
              const uint32_t c = std::min(gi_row, gj_col);
              out.push_back({r, c, v});
              if (!lower && r != c)
              {
                out.push_back({c, r, v});
              }
            }
          }
          if (qs.MEs.capacity() > 1'000'000) std::vector<double>().swap(qs.MEs);
        }
      }

#ifdef USE_OPENMP
      sam::finalize_thread();
    }
#endif

    // Release scheduling vectors before materializing output arrays
    std::vector<uint32_t>().swap(active_cis);
    std::vector<AsmBlockGroup>().swap(groups);
    std::vector<size_t>().swap(group_order);

    size_t local_count = 0;
    for (const auto& v : group_triples) local_count += v.size();

    std::vector<int64_t> rows_out;
    std::vector<int64_t> cols_out;
    std::vector<double> vals_out;

#ifdef USE_MPI
    if (mpi_size > 1)
    {
      MmapRCVVec local_flat;
      local_flat.reserve(local_count);
      for (auto& v : group_triples)
      {
        local_flat.insert(local_flat.end(), v.begin(), v.end());
        MmapRCVVec().swap(v);
      }
      std::vector<MmapRCVVec>().swap(group_triples);

      MmapRCVVec all_flat;
      mpi_allgather_vec(local_flat, all_flat, mpi_rank, mpi_size);
      MmapRCVVec().swap(local_flat);

      const size_t total = all_flat.size();
      rows_out.resize(total);
      cols_out.resize(total);
      vals_out.resize(total);
      for (size_t k = 0; k < total; ++k)
      {
        rows_out[k] = static_cast<int64_t>(all_flat[k].row);
        cols_out[k] = static_cast<int64_t>(all_flat[k].col);
        vals_out[k] = all_flat[k].val;
      }
      MmapRCVVec().swap(all_flat);
    }
    else
#endif
    {
      rows_out.reserve(local_count);
      cols_out.reserve(local_count);
      vals_out.reserve(local_count);
      for (auto& v : group_triples)
      {
        for (const auto& t : v)
        {
          rows_out.push_back(static_cast<int64_t>(t.row));
          cols_out.push_back(static_cast<int64_t>(t.col));
          vals_out.push_back(t.val);
        }
        MmapRCVVec().swap(v);
      }
      std::vector<MmapRCVVec>().swap(group_triples);
    }

    if (clear_after_query_)
      sam::clear();
    else
      release_os_heap();

    return {std::move(rows_out), std::move(cols_out), std::move(vals_out)};
  }

  std::tuple<std::vector<int64_t>, std::vector<int32_t>, std::vector<double>>
  OnDemandHamiltonian::rows(const std::vector<int64_t>& states)
  {
    const size_t K = states.size();
    std::vector<int64_t> row_ptr(K + 1, 0);
    if (K == 0 || tensors_.empty() || std::fabs(cgcJ_) == 0.0 || dim_ == 0)
    {
      return {std::move(row_ptr), {}, {}};
    }
    if (dim_ > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
        K > std::numeric_limits<uint32_t>::max())
    {
      throw std::overflow_error("Dimension or row count overflow in rows()");
    }

    ensure_pairs_by_ket();

    // Compactly group requested states by basis irrep_id (size <= K, not n_irreps_)
    struct RequestedState
    {
      uint32_t out_row;
      uint32_t local_idx;
    };
    boost::unordered_flat_map<uint32_t, uint32_t> irrep_to_slot;
    irrep_to_slot.reserve(std::min(K, n_irreps_));
    std::vector<uint32_t> touched_irreps;
    touched_irreps.reserve(std::min(K, n_irreps_));
    std::vector<std::vector<RequestedState>> touched_states;
    touched_states.reserve(std::min(K, n_irreps_));

    for (size_t r = 0; r < K; ++r)
    {
      const int64_t s = states[r];
      if (s < 0 || static_cast<size_t>(s) >= dim_)
      {
        throw std::out_of_range("State index out of range in rows(): " +
                                std::to_string(s));
      }
      const uint32_t irrep_id = find_state_irrep(static_cast<uint64_t>(s));
      const uint32_t local_idx = static_cast<uint32_t>(
          static_cast<uint64_t>(s) - irrep_offset_[irrep_id]);
      auto [it, inserted] = irrep_to_slot.emplace(
          irrep_id, static_cast<uint32_t>(touched_irreps.size()));
      if (inserted)
      {
        touched_irreps.push_back(irrep_id);
        touched_states.emplace_back();
      }
      touched_states[it->second].push_back(
          {static_cast<uint32_t>(r), local_idx});
    }

    // Collect all connected canonical irrep pairs incident to any touched irrep
    size_t est_cis = 0;
    for (uint32_t irrep_id : touched_irreps)
    {
      est_cis += (pairs_by_bra_offsets_[irrep_id + 1] -
                  pairs_by_bra_offsets_[irrep_id]) +
                 (pairs_by_ket_offsets_[irrep_id + 1] -
                  pairs_by_ket_offsets_[irrep_id]);
    }
    std::vector<uint32_t> active_cis;
    active_cis.reserve(est_cis);
    for (uint32_t irrep_id : touched_irreps)
    {
      const uint32_t b0 = pairs_by_bra_offsets_[irrep_id];
      const uint32_t b1 = pairs_by_bra_offsets_[irrep_id + 1];
      active_cis.insert(active_cis.end(), pairs_by_bra_ci_.begin() + b0,
                        pairs_by_bra_ci_.begin() + b1);
      const uint32_t k0 = pairs_by_ket_offsets_[irrep_id];
      const uint32_t k1 = pairs_by_ket_offsets_[irrep_id + 1];
      active_cis.insert(active_cis.end(), pairs_by_ket_ci_.begin() + k0,
                        pairs_by_ket_ci_.begin() + k1);
    }
    if (active_cis.empty())
    {
      if (clear_after_query_) sam::clear();
      return {std::move(row_ptr), {}, {}};
    }
    std::sort(active_cis.begin(), active_cis.end());
    active_cis.erase(std::unique(active_cis.begin(), active_cis.end()),
                     active_cis.end());

    std::vector<AsmBlockGroup> groups;
    for (size_t idx = 0; idx < active_cis.size();)
    {
      const uint32_t blk = asm_block_of_ci(active_cis[idx]);
      const uint32_t blk_end_ci = asm_block_offsets_[blk + 1];
      size_t end = idx;
      size_t cost = 0;
      while (end < active_cis.size() && active_cis[end] < blk_end_ci)
      {
        const auto& pair = connected_irreps_[active_cis[end]];
        cost += static_cast<size_t>(irrep_dim_[pair.bra_id]) *
                static_cast<size_t>(irrep_dim_[pair.ket_id]);
        ++end;
      }
      groups.push_back({blk, idx, end, cost});
      idx = end;
    }

    std::vector<size_t> group_order(groups.size());
    for (size_t g = 0; g < groups.size(); ++g) group_order[g] = g;
    std::sort(group_order.begin(), group_order.end(),
              [&](size_t a, size_t b)
              { return groups[a].cost > groups[b].cost; });

    std::vector<MmapRCVVec> group_triples(groups.size());

    int mpi_rank = 0, mpi_size = 1;
#ifdef USE_MPI
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);
#endif

    if (tensor_shell_info_) tensor_shell_info_->bind_rme_db(rme_db_);
#ifdef USE_OPENMP
#pragma omp parallel
    {
      sam::initialize_thread();
#endif
      QueryScratch qs;

#ifdef USE_OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
      for (size_t gi = 0; gi < group_order.size(); ++gi)
      {
        if (static_cast<int>(gi % static_cast<size_t>(mpi_size)) != mpi_rank)
        {
          continue;
        }
        const size_t g = group_order[gi];
        const auto& grp = groups[g];
        auto& out = group_triples[g];

        for (size_t idx = grp.begin; idx < grp.end; ++idx)
        {
          const uint32_t ci = active_cis[idx];
          const auto& pair = connected_irreps_[ci];
          const uint32_t bra_id = pair.bra_id;
          const uint32_t ket_id = pair.ket_id;
          const uint32_t bra_off =
              static_cast<uint32_t>(irrep_offset_[bra_id]);
          const uint32_t ket_off =
              static_cast<uint32_t>(irrep_offset_[ket_id]);
          const size_t R = irrep_dim_[bra_id];
          const size_t C = irrep_dim_[ket_id];
          const bool same_irrep = (bra_id == ket_id);

          compute_irrep_pair_block(ci, grp.asm_block_id, qs);

          // 1. Requested rows belonging to bra_id
          if (auto it = irrep_to_slot.find(bra_id); it != irrep_to_slot.end())
          {
            for (const auto& req : touched_states[it->second])
            {
              const size_t local_i = req.local_idx;
              for (size_t local_j = 0; local_j < C; ++local_j)
              {
                const double v = (same_irrep && local_i < local_j)
                                     ? qs.MEs[local_j * C + local_i]
                                     : qs.MEs[local_i * C + local_j];
                if (std::fabs(v) > ME_ZERO_TOL)
                {
                  out.push_back(
                      {req.out_row, ket_off + static_cast<uint32_t>(local_j), v});
                }
              }
            }
          }

          // 2. Requested rows belonging to ket_id (when ket_id != bra_id)
          if (!same_irrep)
          {
            if (auto it = irrep_to_slot.find(ket_id); it != irrep_to_slot.end())
            {
              for (const auto& req : touched_states[it->second])
              {
                const size_t local_j = req.local_idx;
                for (size_t local_i = 0; local_i < R; ++local_i)
                {
                  const double v = qs.MEs[local_i * C + local_j];
                  if (std::fabs(v) > ME_ZERO_TOL)
                  {
                    out.push_back({req.out_row,
                                   bra_off + static_cast<uint32_t>(local_i), v});
                  }
                }
              }
            }
          }

          if (qs.MEs.capacity() > 1'000'000) std::vector<double>().swap(qs.MEs);
        }
      }

#ifdef USE_OPENMP
      sam::finalize_thread();
    }
#endif

    // Release query scheduling/grouping metadata before CSR assembly
    decltype(irrep_to_slot)().swap(irrep_to_slot);
    std::vector<uint32_t>().swap(touched_irreps);
    std::vector<std::vector<RequestedState>>().swap(touched_states);
    std::vector<uint32_t>().swap(active_cis);
    std::vector<AsmBlockGroup>().swap(groups);
    std::vector<size_t>().swap(group_order);

    // Direct 2-pass CSR assembly (eliminates intermediate per_row vectors and
    // swap-frees each stage immediately so buffers never overlap).
    std::vector<int32_t> col_idx;
    std::vector<double> values;

#ifdef USE_MPI
    if (mpi_size > 1)
    {
      size_t local_count = 0;
      for (const auto& v : group_triples) local_count += v.size();
      MmapRCVVec local_flat;
      local_flat.reserve(local_count);
      for (auto& v : group_triples)
      {
        local_flat.insert(local_flat.end(), v.begin(), v.end());
        MmapRCVVec().swap(v);
      }
      std::vector<MmapRCVVec>().swap(group_triples);

      MmapRCVVec all_flat;
      mpi_allgather_vec(local_flat, all_flat, mpi_rank, mpi_size);
      MmapRCVVec().swap(local_flat);

      for (const auto& t : all_flat) ++row_ptr[static_cast<size_t>(t.row) + 1];
      for (size_t r = 0; r < K; ++r) row_ptr[r + 1] += row_ptr[r];

      const size_t total_nnz = static_cast<size_t>(row_ptr[K]);
      col_idx.resize(total_nnz);
      values.resize(total_nnz);
      std::vector<size_t> cur(K);
      for (size_t r = 0; r < K; ++r) cur[r] = static_cast<size_t>(row_ptr[r]);
      for (const auto& t : all_flat)
      {
        const size_t pos = cur[t.row]++;
        col_idx[pos] = static_cast<int32_t>(t.col);
        values[pos] = t.val;
      }
      MmapRCVVec().swap(all_flat);
    }
    else
#endif
    {
      for (const auto& v : group_triples)
      {
        for (const auto& t : v) ++row_ptr[static_cast<size_t>(t.row) + 1];
      }
      for (size_t r = 0; r < K; ++r) row_ptr[r + 1] += row_ptr[r];

      const size_t total_nnz = static_cast<size_t>(row_ptr[K]);
      col_idx.resize(total_nnz);
      values.resize(total_nnz);
      std::vector<size_t> cur(K);
      for (size_t r = 0; r < K; ++r) cur[r] = static_cast<size_t>(row_ptr[r]);
      for (auto& v : group_triples)
      {
        for (const auto& t : v)
        {
          const size_t pos = cur[t.row]++;
          col_idx[pos] = static_cast<int32_t>(t.col);
          values[pos] = t.val;
        }
        MmapRCVVec().swap(v);
      }
      std::vector<MmapRCVVec>().swap(group_triples);
    }

    // Sort each row's column indices in ascending order using one tiny reusable
    // single-row scratch buffer (O(max_row_nnz) instead of O(total_nnz)).
    std::vector<std::pair<int32_t, double>> row_buf;
    for (size_t r = 0; r < K; ++r)
    {
      const size_t beg = static_cast<size_t>(row_ptr[r]);
      const size_t end = static_cast<size_t>(row_ptr[r + 1]);
      const size_t len = end - beg;
      if (len <= 1) continue;
      row_buf.resize(len);
      for (size_t j = 0; j < len; ++j)
      {
        row_buf[j] = {col_idx[beg + j], values[beg + j]};
      }
      std::sort(row_buf.begin(), row_buf.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });
      for (size_t j = 0; j < len; ++j)
      {
        col_idx[beg + j] = row_buf[j].first;
        values[beg + j] = row_buf[j].second;
      }
    }
    std::vector<std::pair<int32_t, double>>().swap(row_buf);

    if (clear_after_query_)
      sam::clear();
    else
      release_os_heap();

    return {std::move(row_ptr), std::move(col_idx), std::move(values)};
  }

  std::vector<double> OnDemandHamiltonian::elements(
      const std::vector<int64_t>& row_indices,
      const std::vector<int64_t>& col_indices)
  {
    if (row_indices.size() != col_indices.size())
    {
      throw std::invalid_argument(
          "row_indices and col_indices must have the same length in elements()");
    }

    const size_t M = row_indices.size();
    std::vector<double> out(M, 0.0);
    if (M == 0 || tensors_.empty() || std::fabs(cgcJ_) == 0.0 || dim_ == 0)
    {
      return out;
    }

    struct ElementQuery
    {
      uint32_t ci;
      uint32_t query_idx;
      uint32_t local_i;
      uint32_t local_j;
    };
    std::vector<ElementQuery> queries;
    queries.reserve(M);
    bool all_diagonal = true;

    for (size_t m = 0; m < M; ++m)
    {
      const int64_t ri = row_indices[m];
      const int64_t ci_col = col_indices[m];
      if (ri < 0 || static_cast<size_t>(ri) >= dim_ || ci_col < 0 ||
          static_cast<size_t>(ci_col) >= dim_)
      {
        throw std::out_of_range("Index out of range in elements()");
      }

      if (ri == ci_col && diagonal_cached_)
      {
        // Filled after MPI_Allreduce so cached entries are not multiplied by mpi_size.
        continue;
      }

      if (ri != ci_col) all_diagonal = false;

      const uint64_t r = static_cast<uint64_t>(std::max(ri, ci_col));
      const uint64_t c = static_cast<uint64_t>(std::min(ri, ci_col));
      const uint32_t bra_id = find_state_irrep(r);
      const uint32_t ket_id = find_state_irrep(c);
      const uint32_t pair_ci = find_pair_ci(bra_id, ket_id);
      if (pair_ci == std::numeric_limits<uint32_t>::max())
      {
        continue; // Forbidden by U(3)xU(4) selection rules -> 0.0
      }

      const uint32_t local_i = static_cast<uint32_t>(r - irrep_offset_[bra_id]);
      const uint32_t local_j = static_cast<uint32_t>(c - irrep_offset_[ket_id]);
      queries.push_back(
          {pair_ci, static_cast<uint32_t>(m), local_i, local_j});
    }

    if (queries.empty())
    {
      if (diagonal_cached_)
      {
        for (size_t m = 0; m < M; ++m)
        {
          if (row_indices[m] == col_indices[m])
          {
            out[m] = diagonal_[static_cast<size_t>(row_indices[m])];
          }
        }
      }
      return out;
    }

    // Sort queries by ci (which also orders them by asm_block_id)
    std::sort(queries.begin(), queries.end(),
              [](const ElementQuery& a, const ElementQuery& b)
              {
                if (a.ci != b.ci) return a.ci < b.ci;
                return a.query_idx < b.query_idx;
              });

    struct CiSpan
    {
      uint32_t ci;
      size_t q_begin;
      size_t q_end;
    };
    std::vector<CiSpan> ci_spans;
    for (size_t q = 0; q < queries.size();)
    {
      const uint32_t ci = queries[q].ci;
      size_t end = q;
      while (end < queries.size() && queries[end].ci == ci) ++end;
      ci_spans.push_back({ci, q, end});
      q = end;
    }

    std::vector<AsmBlockGroup> groups;
    for (size_t s = 0; s < ci_spans.size();)
    {
      const uint32_t blk = asm_block_of_ci(ci_spans[s].ci);
      const uint32_t blk_end_ci = asm_block_offsets_[blk + 1];
      size_t end = s;
      size_t cost = 0;
      while (end < ci_spans.size() && ci_spans[end].ci < blk_end_ci)
      {
        const auto& pair = connected_irreps_[ci_spans[end].ci];
        cost += all_diagonal
                    ? static_cast<size_t>(irrep_dim_[pair.bra_id])
                    : static_cast<size_t>(irrep_dim_[pair.bra_id]) *
                          static_cast<size_t>(irrep_dim_[pair.ket_id]);
        ++end;
      }
      groups.push_back({blk, s, end, cost});
      s = end;
    }

    std::vector<size_t> group_order(groups.size());
    for (size_t g = 0; g < groups.size(); ++g) group_order[g] = g;
    std::sort(group_order.begin(), group_order.end(),
              [&](size_t a, size_t b)
              { return groups[a].cost > groups[b].cost; });

    int mpi_rank = 0, mpi_size = 1;
#ifdef USE_MPI
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);
#endif

    if (tensor_shell_info_) tensor_shell_info_->bind_rme_db(rme_db_);
#ifdef USE_OPENMP
#pragma omp parallel
    {
      sam::initialize_thread();
#endif
      QueryScratch qs;

#ifdef USE_OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
      for (size_t gi = 0; gi < group_order.size(); ++gi)
      {
        if (static_cast<int>(gi % static_cast<size_t>(mpi_size)) != mpi_rank)
        {
          continue;
        }
        const auto& grp = groups[group_order[gi]];

        for (size_t s = grp.begin; s < grp.end; ++s)
        {
          const auto& span = ci_spans[s];
          const uint32_t ci = span.ci;
          const auto& pair = connected_irreps_[ci];
          const size_t C = irrep_dim_[pair.ket_id];

          compute_irrep_pair_block(ci, grp.asm_block_id, qs);
          for (size_t q = span.q_begin; q < span.q_end; ++q)
          {
            const double v =
                qs.MEs[static_cast<size_t>(queries[q].local_i) * C +
                       static_cast<size_t>(queries[q].local_j)];
            out[queries[q].query_idx] = (std::fabs(v) > ME_ZERO_TOL) ? v : 0.0;
          }
          if (qs.MEs.capacity() > 1'000'000) std::vector<double>().swap(qs.MEs);
        }
      }

#ifdef USE_OPENMP
      sam::finalize_thread();
    }
#endif

#ifdef USE_MPI
    if (mpi_size > 1)
    {
      mpi_allreduce_sum_inplace(out.data(), out.size());
    }
#endif

    if (diagonal_cached_)
    {
      for (size_t m = 0; m < M; ++m)
      {
        if (row_indices[m] == col_indices[m])
        {
          out[m] = diagonal_[static_cast<size_t>(row_indices[m])];
        }
      }
    }

    if (clear_after_query_) sam::clear();
    return out;
  }

  std::tuple<std::vector<uint32_t>, std::vector<uint32_t>,
             std::vector<uint32_t>>
  OnDemandHamiltonian::connected_irrep_pairs() const
  {
    const size_t n = connected_irreps_.size();
    std::vector<uint32_t> bra_ids(n);
    std::vector<uint32_t> ket_ids(n);
    std::vector<uint32_t> block_ids(n);
    for (size_t blk = 0; blk < n_asm_blocks_; ++blk)
    {
      const uint32_t blk_u32 = static_cast<uint32_t>(blk);
      const uint32_t beg = asm_block_offsets_[blk];
      const uint32_t end = asm_block_offsets_[blk + 1];
      for (uint32_t ci = beg; ci < end; ++ci)
      {
        bra_ids[ci] = connected_irreps_[ci].bra_id;
        ket_ids[ci] = connected_irreps_[ci].ket_id;
        block_ids[ci] = blk_u32;
      }
    }
    return {std::move(bra_ids), std::move(ket_ids), std::move(block_ids)};
  }

  std::vector<double> OnDemandHamiltonian::bilinear_irrep_pairs(
      const std::vector<uint32_t>& pair_indices,
      const std::vector<double>& bra_vec,
      const std::vector<double>& ket_vec)
  {
    if (bra_vec.size() != dim_ || ket_vec.size() != dim_)
    {
      throw std::invalid_argument(
          "bra_vec and ket_vec must have length dim() in bilinear_irrep_pairs()");
    }
    return bilinear_irrep_pairs(pair_indices, bra_vec.data(), ket_vec.data());
  }

  std::vector<double> OnDemandHamiltonian::bilinear_irrep_pairs(
      const std::vector<uint32_t>& pair_indices, const double* bra_vec,
      const double* ket_vec)
  {
    const size_t M = pair_indices.size();
    std::vector<double> out(M, 0.0);
    if (M == 0 || tensors_.empty() || std::fabs(cgcJ_) == 0.0 || dim_ == 0)
    {
      return out;
    }
    if (bra_vec == nullptr || ket_vec == nullptr)
    {
      throw std::invalid_argument(
          "Null vector pointer in bilinear_irrep_pairs()");
    }

    const size_t n_pairs = connected_irreps_.size();
    struct PairQuery
    {
      uint32_t ci;
      uint32_t query_idx;
    };
    std::vector<PairQuery> queries;
    queries.reserve(M);
    for (size_t m = 0; m < M; ++m)
    {
      const uint32_t ci = pair_indices[m];
      if (static_cast<size_t>(ci) >= n_pairs)
      {
        throw std::out_of_range(
            "pair index out of range in bilinear_irrep_pairs()");
      }
      queries.push_back({ci, static_cast<uint32_t>(m)});
    }

    // Sort by ci (which also orders by asm_block_id) and deduplicate into spans
    std::sort(queries.begin(), queries.end(),
              [](const PairQuery& a, const PairQuery& b)
              {
                if (a.ci != b.ci) return a.ci < b.ci;
                return a.query_idx < b.query_idx;
              });

    struct CiSpan
    {
      uint32_t ci;
      size_t q_begin;
      size_t q_end;
    };
    std::vector<CiSpan> ci_spans;
    for (size_t q = 0; q < queries.size();)
    {
      const uint32_t ci = queries[q].ci;
      size_t end = q;
      while (end < queries.size() && queries[end].ci == ci) ++end;
      ci_spans.push_back({ci, q, end});
      q = end;
    }

    std::vector<AsmBlockGroup> groups;
    for (size_t s = 0; s < ci_spans.size();)
    {
      const uint32_t blk = asm_block_of_ci(ci_spans[s].ci);
      const uint32_t blk_end_ci = asm_block_offsets_[blk + 1];
      size_t end = s;
      size_t cost = 0;
      while (end < ci_spans.size() && ci_spans[end].ci < blk_end_ci)
      {
        const auto& pair = connected_irreps_[ci_spans[end].ci];
        cost += static_cast<size_t>(irrep_dim_[pair.bra_id]) *
                static_cast<size_t>(irrep_dim_[pair.ket_id]);
        ++end;
      }
      groups.push_back({blk, s, end, cost});
      s = end;
    }

    std::vector<size_t> group_order(groups.size());
    for (size_t g = 0; g < groups.size(); ++g) group_order[g] = g;
    std::sort(group_order.begin(), group_order.end(),
              [&](size_t a, size_t b)
              { return groups[a].cost > groups[b].cost; });

    std::vector<double> span_vals(ci_spans.size(), 0.0);

    int mpi_rank = 0, mpi_size = 1;
#ifdef USE_MPI
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);
#endif

    if (tensor_shell_info_) tensor_shell_info_->bind_rme_db(rme_db_);
#ifdef USE_OPENMP
#pragma omp parallel
    {
      sam::initialize_thread();
#endif
      QueryScratch qs;

#ifdef USE_OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
      for (size_t gi = 0; gi < group_order.size(); ++gi)
      {
        if (static_cast<int>(gi % static_cast<size_t>(mpi_size)) != mpi_rank)
        {
          continue;
        }
        const auto& grp = groups[group_order[gi]];

        for (size_t s = grp.begin; s < grp.end; ++s)
        {
          const uint32_t ci = ci_spans[s].ci;
          const auto& pair = connected_irreps_[ci];
          const uint32_t bra_id = pair.bra_id;
          const uint32_t ket_id = pair.ket_id;
          const uint64_t bra_off = irrep_offset_[bra_id];
          const uint64_t ket_off = irrep_offset_[ket_id];
          const size_t R = irrep_dim_[bra_id];
          const size_t C = irrep_dim_[ket_id];
          const bool same_irrep = (bra_id == ket_id);

          compute_irrep_pair_block(ci, grp.asm_block_id, qs);

          double acc = 0.0;
          const double* b_ptr = bra_vec + bra_off;
          const double* k_ptr = ket_vec + ket_off;
          if (!same_irrep)
          {
            for (size_t i = 0; i < R; ++i)
            {
              const double bi = b_ptr[i];
              if (bi == 0.0) continue;
              const double* row_me = qs.MEs.data() + i * C;
              double row_acc = 0.0;
              for (size_t j = 0; j < C; ++j)
              {
                const double v = row_me[j];
                if (std::fabs(v) > ME_ZERO_TOL) row_acc += v * k_ptr[j];
              }
              acc += bi * row_acc;
            }
          }
          else
          {
            // Symmetric diagonal block: accumulate lower triangle (i >= j)
            for (size_t i = 0; i < R; ++i)
            {
              const double bi = b_ptr[i];
              const double ki = k_ptr[i];
              const double* row_me = qs.MEs.data() + i * C;
              for (size_t j = 0; j < i; ++j)
              {
                const double v = row_me[j];
                if (std::fabs(v) > ME_ZERO_TOL)
                {
                  acc += (bi * k_ptr[j] + b_ptr[j] * ki) * v;
                }
              }
              const double vd = row_me[i];
              if (std::fabs(vd) > ME_ZERO_TOL) acc += bi * ki * vd;
            }
          }
          span_vals[s] = acc;
          if (qs.MEs.capacity() > 1'000'000) std::vector<double>().swap(qs.MEs);
        }
      }

#ifdef USE_OPENMP
      sam::finalize_thread();
    }
#endif

#ifdef USE_MPI
    if (mpi_size > 1)
    {
      mpi_allreduce_sum_inplace(span_vals.data(), span_vals.size());
    }
#endif

    for (size_t s = 0; s < ci_spans.size(); ++s)
    {
      const double val = span_vals[s];
      for (size_t q = ci_spans[s].q_begin; q < ci_spans[s].q_end; ++q)
      {
        out[queries[q].query_idx] = val;
      }
    }

    if (clear_after_query_) sam::clear();
    return out;
  }

} // namespace U3xU4
