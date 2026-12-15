#pragma once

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
  struct RmeDataView
  {
    const double* data = nullptr;
    size_t af = 0, ai = 0, a0 = 0, rho = 0, eta = 0;

    size_t len() const { return af * ai * a0 * rho * eta; }
    bool empty() const { return data == nullptr || len() == 0; }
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

    // Non-owning slice into RMEFile's pointer-stable double arena
    struct RMEView
    {
      const double* ptr = nullptr;
      uint32_t len = 0;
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

    // File for a U3xU4::SingleShellTensor
    struct RMEFile
    {
      std::string path;

      // Pointer-stable storage for all RME double payloads of this file
      DoubleArena arena;

      // map key -> view into arena (flat sorted array, zero per-record mallocs)
      boost::container::flat_map<RMEKey, RMEView> rmes_map;
      size_t initial_size = 0;
      size_t bytes = 0; // live memory of this file's rme payloads

      mutable std::mutex file_mutex_;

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
    };

    // Hash table of files keyed by compact 32-byte structural POD key
    boost::unordered_flat_map<SingleShellTensorKey,
                              std::unique_ptr<RMEFile>,
                              SingleShellTensorKeyHash> cache_;

    mutable std::shared_mutex cache_mutex_;

    RMEFile& getFile(const U3xU4::SingleShellTensor& t);

  public:
    RME_db();
    RME_db(int maxShell);

    // Free all in-memory RME data (call after computation is done)
    void finalize();

    // Diagnostic snapshot for the memory monitor: (#files loaded, #records)
    // currently held, and the live bytes of the in-memory cache.
    std::pair<std::size_t, std::size_t> cache_stats() const;
    std::size_t cache_bytes() const;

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
