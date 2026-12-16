#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <utility>
#include <vector>

#include <boost/container/flat_map.hpp>
#include <boost/unordered/unordered_flat_map.hpp>

#include <readwrite.h>

#include <RME.h>
#include <U3xU4GammaOmega.h>
#include <U3xU4SingleShellTensors.h>

namespace U3xU4
{
  // Zero-copy view into an RME_db record (pointer-stable until finalize()).
  // When is_zero is true, the RME exists and every entry is identically 0.0
  // (0 bytes stored in DoubleArena; data == nullptr while len() > 0).
  struct RmeDataView
  {
    const double* data = nullptr;
    size_t af = 0, ai = 0, a0 = 0, rho = 0, eta = 0;
    bool is_zero = false;

    size_t len() const { return af * ai * a0 * rho * eta; }
    bool empty() const { return len() == 0 || (!is_zero && data == nullptr); }
  };

  class RME_db
  {
  private:
    std::string dir;

    // Compact 12-byte key for RME (lossless for full 32-bit su3 + 64-bit su4)
    struct RMEKey
    {
      uint32_t su3key = 0;
      uint32_t su4_hi = 0;
      uint32_t su4_lo = 0;

      RMEKey() = default;

      RMEKey(uint32_t su3key_, uint64_t su4key_)
        : su3key(su3key_),
          su4_hi(static_cast<uint32_t>(su4key_ >> 32)),
          su4_lo(static_cast<uint32_t>(su4key_ & 0xFFFFFFFFULL))
      { }

      RMEKey(const U3xU4::GammaElement& f, const U3xU4::GammaElement& i);

      uint64_t su4key() const noexcept
      {
        return (static_cast<uint64_t>(su4_hi) << 32) |
               static_cast<uint64_t>(su4_lo);
      }

      auto operator<=>(const RMEKey&) const = default;
    };

    // Non-owning slice into RMEFile's pointer-stable double arena.
    // Distinguishes 3 states in 16 bytes:
    //   ptr == nullptr          -> key not present in RMEFile
    //   ptr == zero_sentinel()  -> present & identically 0.0 (0 arena bytes)
    //   otherwise               -> present & nonzero slice in DoubleArena
    struct RMEView
    {
      const double* ptr = nullptr;
      uint32_t len = 0;

      static const double* zero_sentinel() noexcept
      {
        static constexpr double kZeroDummy = 0.0;
        return &kZeroDummy;
      }

      bool found() const noexcept { return ptr != nullptr; }
      bool is_zero() const noexcept { return ptr == zero_sentinel(); }
    };

    // Pointer-stable chunked arena for RME doubles (never invalidates pointers
    // returned to concurrent readers / SingleRmeThreadCache on subsequent append)
    struct DoubleArena
    {
      struct Chunk
      {
        std::unique_ptr<double[]> data;
        size_t cap = 0;
        size_t used = 0;
      };

      std::vector<Chunk> chunks;
      size_t total_doubles = 0;

      const double* push(const double* src, size_t n)
      {
        if (n == 0) return nullptr;
        if (chunks.empty() || chunks.back().cap - chunks.back().used < n)
        {
          // Grow chunk size gradually (256 -> 4096 doubles) so tiny runtime
          // appends do not waste 32 KiB per small RME file.
          const size_t min_chunk =
              std::min<size_t>(size_t(256) << std::min<size_t>(chunks.size(), 4),
                               size_t(4096));
          const size_t cap = std::max(n, min_chunk);
          chunks.push_back({std::make_unique<double[]>(cap), cap, 0});
        }
        auto& c = chunks.back();
        double* dst = c.data.get() + c.used;
        std::memcpy(dst, src, n * sizeof(double));
        c.used += n;
        total_doubles += n;
        return dst;
      }

      // Allocate one exact-sized chunk for bulk file loading (zero slack)
      double* alloc_exact(size_t n)
      {
        if (n == 0) return nullptr;
        chunks.push_back({std::make_unique<double[]>(n), n, n});
        total_doubles += n;
        return chunks.back().data.get();
      }
    };

  public:
    // Opaque per-SingleShellTensor RME file handle (pointer-stable until
    // RME_db::finalize() or ~RME_db()). Internals are private to RME_db.
    class RMEFile
    {
      friend class RME_db;

      std::string path;

      // Pointer-stable storage for all RME double payloads of this file
      DoubleArena arena;

      // map key -> view into arena (flat sorted array, zero per-record mallocs)
      boost::container::flat_map<RMEKey, RMEView> rmes_map;
      size_t initial_size = 0;
      size_t bytes = 0; // live memory of this file's rme payloads

      mutable std::shared_mutex file_mutex_;

      // constructor
      explicit RMEFile(const std::string& path_);

      // check if key exists
      bool contains(const RMEKey& key) const;

      // zero-copy lookup into arena (ptr == nullptr if absent)
      RMEView get_view_if_exist(const RMEKey& key) const;

      // zero-copy append into arena (existing record wins on race)
      RMEView append_or_get_view(const RMEKey& key,
                                 const std::vector<double>& rmes);

      // get rmes from key (copying compatibility helper)
      std::vector<double> get_if_exist(const RMEKey& key) const;

      // add new key and rmes (copying compatibility helper)
      std::vector<double> append_or_get(const RMEKey& key,
                                        const std::vector<double>& rmes);

    public:
      ~RMEFile() = default;
      RMEFile(const RMEFile&) = delete;
      RMEFile& operator=(const RMEFile&) = delete;
    };

  private:
    // Hash table of files keyed by compact 32-byte structural POD key
    boost::unordered_flat_map<SingleShellTensorKey,
                              std::unique_ptr<RMEFile>,
                              SingleShellTensorKeyHash> cache_;

    mutable std::shared_mutex cache_mutex_;
    std::atomic<uint64_t> epoch_{1};

    RMEFile& getFile(const U3xU4::SingleShellTensor& t);

    RmeDataView get_view_impl(RMEFile& rme_file,
                              const U3xU4::SingleShellTensor& t,
                              const U3xU4::GammaElement& f,
                              const U3xU4::GammaElement& i,
                              const U3xU4::Table_gelfand& labels);

  public:
    RME_db();
    RME_db(int maxShell);

    // Free all in-memory RME data (call after computation is done)
    void finalize();

    // Monotonic generation counter incremented by finalize() so external
    // RMEFile* / DoubleArena pointer caches can detect invalidation.
    uint64_t epoch() const noexcept
    {
      return epoch_.load(std::memory_order_acquire);
    }

    // Diagnostic snapshot for the memory monitor: (#files loaded, #records)
    // currently held, and the live bytes of the in-memory cache.
    std::pair<std::size_t, std::size_t> cache_stats() const;
    std::size_t cache_bytes() const;

    // Obtain a pointer-stable handle to the RMEFile for `t` (valid until
    // finalize() or ~RME_db()). Lazily loads the file on first miss.
    RMEFile* get_file_ptr(const U3xU4::SingleShellTensor& t);

    // Direct zero-copy view lookup on a pre-bound RMEFile* (skips
    // t.structural_key(), cache_mutex_, and cache_ hash lookup).
    RmeDataView get_view_from_file(RMEFile* file,
                                   const U3xU4::SingleShellTensor& t,
                                   const U3xU4::GammaElement& f,
                                   const U3xU4::GammaElement& i,
                                   const U3xU4::Table_gelfand& labels);

    // Zero-copy view for non-trivial general single-shell RMEs (pointer remains
    // valid until finalize()).
    RmeDataView get_view(const U3xU4::SingleShellTensor& t,
                         const U3xU4::GammaElement& f,
                         const U3xU4::GammaElement& i,
                         const U3xU4::Table_gelfand& labels);

    sam::RME get(const U3xU4::SingleShellTensor& t,
                 const U3xU4::GammaElement& f,
                 const U3xU4::GammaElement& i,
                 const U3xU4::Table_gelfand& labels);
  };
} // namespace U3xU4
