#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <mutex>
#include <shared_mutex>
#include <utility>
#include <vector>

#include <DataDirectory.h>
#include <U3xU4SingleShellTensorsRME_Database.h>

#ifdef USE_MPI
#include <mpi.h>
#endif

namespace U3xU4
{
  RME_db::RMEKey::RMEKey(const U3xU4::GammaElement& f,
                         const U3xU4::GammaElement& i)
  {
    // Pack SU(3) labels into 32-bit key
    std::array<utils::UInt8, 4> su3key_safe = {f.lam(), f.mu(),
                                               i.lam(), i.mu()};
    su3key = (uint32_t(su3key_safe[0]) << 24) |
             (uint32_t(su3key_safe[1]) << 16) |
             (uint32_t(su3key_safe[2]) << 8) | uint32_t(su3key_safe[3]);

    // Pack SU(4) labels into 64-bit key (stored split across two uint32_t)
    std::array<utils::UInt8, 6> su4key_safe = {f.P1(), f.P2(), f.P3(),
                                               i.P1(), i.P2(), i.P3()};
    const uint64_t su4 =
        (uint64_t(su4key_safe[0]) << 56) | (uint64_t(su4key_safe[1]) << 48) |
        (uint64_t(su4key_safe[2]) << 40) | (uint64_t(su4key_safe[3]) << 32) |
        (uint64_t(su4key_safe[4]) << 24) | (uint64_t(su4key_safe[5]) << 16);
    su4_hi = static_cast<uint32_t>(su4 >> 32);
    su4_lo = static_cast<uint32_t>(su4 & 0xFFFFFFFFULL);
  }

  RME_db::RMEFile::RMEFile(const std::string& path_)
    : path(path_)
  {
    // Open file if exists
    std::ifstream file(path, std::ios::binary);
    if (!file)
    {
      initial_size = 0;
      return;
    }

    // Load all records into temporary flat buffers, omitting identically-zero
    // blocks from the double arena (0 bytes stored; tracked via zero_sentinel),
    // then build one exact-sized pointer-stable chunk and bulk-load the sorted
    // flat_map (O(R log R), 0 per-record heap allocations).
    struct RawEntry
    {
      RMEKey key;
      size_t offset;
      uint32_t len;
      bool is_zero;
    };
    std::vector<RawEntry> entries;
    std::vector<double> values;
    std::vector<double> tmp_rec;

    file.seekg(0);
    while (true)
    {
      uint32_t su3 = 0;
      utils::readBinary(file, su3);
      if (!file) break;

      uint64_t su4 = 0;
      utils::readBinary(file, su4);

      uint64_t num = 0;
      utils::readBinary(file, num);
      if (!file || num == 0) break;

      tmp_rec.resize(static_cast<size_t>(num));
      file.read(reinterpret_cast<char*>(tmp_rec.data()),
                static_cast<std::streamsize>(num * sizeof(double)));
      if (!file) break;

      bool all_zero = true;
      for (double v : tmp_rec)
      {
        if (v != 0.0)
        {
          all_zero = false;
          break;
        }
      }

      if (all_zero)
      {
        entries.push_back(
            {RMEKey(su3, su4), 0, static_cast<uint32_t>(num), true});
      }
      else
      {
        const size_t off = values.size();
        values.insert(values.end(), tmp_rec.begin(), tmp_rec.end());
        entries.push_back(
            {RMEKey(su3, su4), off, static_cast<uint32_t>(num), false});
      }
    }
    file.close();

    if (!entries.empty())
    {
      double* base = nullptr;
      if (!values.empty())
      {
        base = arena.alloc_exact(values.size());
        std::memcpy(base, values.data(), values.size() * sizeof(double));
        bytes = values.size() * sizeof(double);
      }

      // Sort by key and deduplicate (keeping first occurrence, matching emplace)
      std::stable_sort(entries.begin(), entries.end(),
                       [](const RawEntry& a, const RawEntry& b)
                       { return a.key < b.key; });

      std::vector<std::pair<RMEKey, RMEView>> sorted_kv;
      sorted_kv.reserve(entries.size());
      for (const auto& e : entries)
      {
        if (!sorted_kv.empty() && sorted_kv.back().first == e.key) continue;
        if (e.is_zero)
          sorted_kv.emplace_back(e.key, RMEView{RMEView::zero_sentinel(), e.len});
        else
          sorted_kv.emplace_back(e.key, RMEView{base + e.offset, e.len});
      }

      rmes_map.insert(boost::container::ordered_unique_range,
                      sorted_kv.begin(), sorted_kv.end());
    }

    initial_size = rmes_map.size();
  }

  bool RME_db::RMEFile::contains(const RMEKey& key) const
  {
    std::shared_lock lock(file_mutex_);
    return rmes_map.find(key) != rmes_map.end();
  }

  RME_db::RMEView
  RME_db::RMEFile::get_view_if_exist(const RMEKey& key) const
  {
    std::shared_lock lock(file_mutex_);
    auto it = rmes_map.find(key);
    if (it != rmes_map.end()) return it->second;
    return {};
  }

  RME_db::RMEView
  RME_db::RMEFile::append_or_get_view(const RMEKey& key,
                                      const std::vector<double>& rmes)
  {
    std::unique_lock lock(file_mutex_);
    auto it = rmes_map.find(key);
    if (it != rmes_map.end()) return it->second;

    if (!rmes.empty())
    {
      bool all_zero = true;
      for (double v : rmes)
      {
        if (v != 0.0)
        {
          all_zero = false;
          break;
        }
      }
      if (all_zero)
      {
        RMEView view{RMEView::zero_sentinel(),
                     static_cast<uint32_t>(rmes.size())};
        rmes_map.emplace(key, view);
        return view;
      }
    }

    const double* p = arena.push(rmes.data(), rmes.size());
    RMEView view{p, static_cast<uint32_t>(rmes.size())};
    rmes_map.emplace(key, view);
    bytes += rmes.size() * sizeof(double);
    return view;
  }

  std::vector<double>
  RME_db::RMEFile::get_if_exist(const RMEKey& key) const
  {
    RMEView v = get_view_if_exist(key);
    if (!v.found()) return {};
    if (v.is_zero()) return std::vector<double>(v.len, 0.0);
    return std::vector<double>(v.ptr, v.ptr + v.len);
  }

  // add new key & rmes to map
  std::vector<double> RME_db::RMEFile::append_or_get(
      const RMEKey& key, const std::vector<double>& rmes)
  {
    RMEView v = append_or_get_view(key, rmes);
    if (!v.found()) return {};
    if (v.is_zero()) return std::vector<double>(v.len, 0.0);
    return std::vector<double>(v.ptr, v.ptr + v.len);
  }

  RME_db::RMEFile& RME_db::getFile(const U3xU4::SingleShellTensor& t)
  {
    const SingleShellTensorKey sk = t.structural_key();

    // Fast read lock (zero string formatting or heap allocation on hit)
    {
      std::shared_lock lock(cache_mutex_);
      auto it = cache_.find(sk);
      if (it != cache_.end()) return *(it->second);
    }

    // Format filename & open file OUTSIDE lock (only once per unique file)
    auto path = dir + "/" + t.filename();
    std::unique_ptr<RMEFile> new_file(new RMEFile(path));

    // Exclusive lock to insert
    std::unique_lock lock(cache_mutex_);

    auto it = cache_.find(sk);
    if (it != cache_.end()) return *(it->second);

    auto [it_inserted, inserted] = cache_.emplace(sk, std::move(new_file));
    return *(it_inserted->second);
  }

  RME_db::RME_db()
  {
    dir = sam::data_dir() + "/rmes";

    std::filesystem::create_directories(dir);

    // LAZY: load each file on first access via getFile() (thread-safe).
    cache_.reserve(64);
  }

  RME_db::RME_db(int maxShell)
  {
    dir = sam::data_dir() + "/rmes";

    std::filesystem::create_directories(dir);

    (void)maxShell;
    cache_.reserve(64);
  }

  void RME_db::finalize()
  {
    std::unique_lock cache_lock(cache_mutex_);

    auto write_entry = [](std::ostream& out, const RMEKey& key,
                          const RMEView& view)
    {
      utils::writeBinary(out, key.su3key);
      const uint64_t su4 = key.su4key();
      utils::writeBinary(out, su4);
      const uint64_t num = view.len;
      utils::writeBinary(out, num);
      if (num > 0)
      {
        if (view.is_zero())
        {
          static constexpr double kZeros[256]{};
          size_t rem = static_cast<size_t>(num);
          while (rem > 0)
          {
            const size_t chunk = std::min<size_t>(rem, 256);
            out.write(reinterpret_cast<const char*>(kZeros),
                      static_cast<std::streamsize>(chunk * sizeof(double)));
            rem -= chunk;
          }
        }
        else
        {
          out.write(reinterpret_cast<const char*>(view.ptr),
                    static_cast<std::streamsize>(num * sizeof(double)));
        }
      }
    };

#ifdef USE_MPI
    int mpi_rank, mpi_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);

    if (mpi_rank == 0) std::cerr << "Start destructing RME database" << std::endl;

    for (int turn = 0; turn < mpi_size; turn++)
    {
      // wait for token from previous rank
      if (turn > 0 && mpi_rank == turn)
      {
        int token;
        MPI_Recv(&token, 1, MPI_INT, turn - 1, 0, MPI_COMM_WORLD,
                 MPI_STATUS_IGNORE);
      }

      if (mpi_rank == turn)
      {
        for (auto& [sk, file_ptr] : cache_)
        {
          auto& file = *file_ptr;
          std::unique_lock file_lock(file.file_mutex_);

          if (file.rmes_map.size() == file.initial_size) continue;

          if (turn == 0)
          {
            // rank 0: write full rmes_map with trunc
            std::ofstream out(file.path, std::ios::binary | std::ios::trunc);
            if (!out)
            {
              std::cerr << "Warning: Cannot open RME file for writing: "
                        << file.path << " on rank " << mpi_rank << std::endl;
              continue;
            }
            for (const auto& [key, view] : file.rmes_map)
              write_entry(out, key, view);
          }
          else
          {
            // rank > 0: scan file, erase already-written keys, append remainder
            std::ifstream in(file.path, std::ios::binary);
            if (in)
            {
              while (true)
              {
                uint32_t su3 = 0;
                utils::readBinary(in, su3);
                uint64_t su4 = 0;
                utils::readBinary(in, su4);
                uint64_t num = 0;
                utils::readBinary(in, num);
                if (num == 0 || !in) break;
                in.seekg(static_cast<std::streamoff>(num * sizeof(double)),
                         std::ios::cur);
                file.rmes_map.erase(RMEKey(su3, su4));
              }
              in.close();
            }

            if (file.rmes_map.empty()) continue;

            std::ofstream out(file.path, std::ios::binary | std::ios::app);
            if (!out)
            {
              std::cerr << "Warning: Cannot open RME file for appending: "
                        << file.path << " on rank " << mpi_rank << std::endl;
              continue;
            }
            for (const auto& [key, view] : file.rmes_map)
              write_entry(out, key, view);
          }
        }

        // send token to next rank
        if (turn < mpi_size - 1)
        {
          int token = 1;
          MPI_Send(&token, 1, MPI_INT, turn + 1, 0, MPI_COMM_WORLD);
        }
      }
    }

    if (mpi_rank == 0) std::cerr << "Finish destructing RME database" << std::endl;
#else
    std::cout << "Start destructing RME database" << std::endl;

    for (auto& [sk, file_ptr] : cache_)
    {
      auto& file = *file_ptr;

      std::unique_lock file_lock(file.file_mutex_);

      if (file.rmes_map.size() == file.initial_size) continue;

      std::ofstream out(file.path, std::ios::binary | std::ios::trunc);
      if (!out)
      {
        std::cerr << "Warning: Cannot open RME file for append: "
                  << file.path << std::endl;
        continue;
      }

      for (const auto& [key, view] : file.rmes_map)
        write_entry(out, key, view);
    }
    std::cout << "Finish destructing RME database" << std::endl;
#endif

    decltype(cache_){}.swap(cache_);
    epoch_.fetch_add(1, std::memory_order_release);
  }

  std::pair<std::size_t, std::size_t> RME_db::cache_stats() const
  {
    std::shared_lock lock(cache_mutex_);
    std::size_t files = cache_.size(), records = 0;
    for (const auto& [sk, f] : cache_)
    {
      std::shared_lock flock(f->file_mutex_);
      records += f->rmes_map.size();
    }
    return {files, records};
  }

  std::size_t RME_db::cache_bytes() const
  {
    std::shared_lock lock(cache_mutex_);
    std::size_t b = 0;
    for (const auto& [sk, f] : cache_)
    {
      std::shared_lock flock(f->file_mutex_);
      b += f->bytes;
    }
    return b;
  }

  RME_db::RMEFile* RME_db::get_file_ptr(const U3xU4::SingleShellTensor& t)
  {
    return &getFile(t);
  }

  RmeDataView RME_db::get_view_impl(RMEFile& rme_file,
                                    const U3xU4::SingleShellTensor& t,
                                    const U3xU4::GammaElement& f,
                                    const U3xU4::GammaElement& i,
                                    const U3xU4::Table_gelfand& labels)
  {
    assert(!t.identity());

    const size_t ai_max = i.alphamax();
    const size_t af_max = f.alphamax();
    const size_t t_amax =
        static_cast<size_t>(t.rho0max()) * static_cast<size_t>(t.eta0max());
    const auto [rhomax, etamax] = U3xU4::RhoEta(i, t.T(), f);

    const RMEKey key(f, i);

    if (RMEView v = rme_file.get_view_if_exist(key); v.found())
    {
      if (v.is_zero())
        return {nullptr, af_max, ai_max, t_amax,
                static_cast<size_t>(rhomax), static_cast<size_t>(etamax),
                /*is_zero=*/true};
      return {v.ptr, af_max, ai_max, t_amax,
              static_cast<size_t>(rhomax), static_cast<size_t>(etamax),
              /*is_zero=*/false};
    }

    RMEView final_view;
#pragma omp critical(compute_rme)
    {
      // Re-check under critical in case another thread computed it first.
      final_view = rme_file.get_view_if_exist(key);
      if (!final_view.found())
      {
        auto rmes = t.RME(f, i, labels);
        final_view = rme_file.append_or_get_view(key, rmes.data());
      }
    }
    if (final_view.is_zero())
      return {nullptr, af_max, ai_max, t_amax,
              static_cast<size_t>(rhomax), static_cast<size_t>(etamax),
              /*is_zero=*/true};
    return {final_view.ptr, af_max, ai_max, t_amax,
            static_cast<size_t>(rhomax), static_cast<size_t>(etamax),
            /*is_zero=*/false};
  }

  RmeDataView RME_db::get_view_from_file(RMEFile* file,
                                         const U3xU4::SingleShellTensor& t,
                                         const U3xU4::GammaElement& f,
                                         const U3xU4::GammaElement& i,
                                         const U3xU4::Table_gelfand& labels)
  {
    assert(file != nullptr);
    if (t.RME_exist(f, i) == false) return {};
    return get_view_impl(*file, t, f, i, labels);
  }

  RmeDataView RME_db::get_view(const U3xU4::SingleShellTensor& t,
                               const U3xU4::GammaElement& f,
                               const U3xU4::GammaElement& i,
                               const U3xU4::Table_gelfand& labels)
  {
    if (t.RME_exist(f, i) == false) return {};
    return get_view_impl(getFile(t), t, f, i, labels);
  }

  sam::RME RME_db::get(const U3xU4::SingleShellTensor& t,
                       const U3xU4::GammaElement& f,
                       const U3xU4::GammaElement& i,
                       const U3xU4::Table_gelfand& labels)
  {
    // (1) Check if this RME exists
    if (t.RME_exist(f, i) == false)
      return {};

    size_t ai_max = i.alphamax();
    size_t af_max = f.alphamax();

    // (2) If this is an identity tensor
    if (t.identity() && i == f)
    {
      assert(t.Omega_ads().empty());
      assert(t.Omega_ats().empty());
      assert(t.T() == U3xU4::irrep(0, 0, 0, 0, 0, 0, 0));
      assert(t.rho0max() == 1);
      assert(t.eta0max() == 1);

      std::vector<double> rmes;
      rmes.reserve(af_max * ai_max);
      for (size_t af = 0; af < af_max; af++)
        for (size_t ai = 0; ai < ai_max; ai++)
          rmes.push_back((ai == af) ? 1.0 : 0.0);

      return {std::move(rmes), af_max, ai_max, 1, 1, 1};
    }

    // (3) If this is not an identity tensor

    int A_i = i.particles(), A_f = f.particles(), n = t.shell();

    // (3.1) Special case: <1||a+||0>
    if (A_f == 1 && A_i == 0)
    {
      assert(t.num_ads() == 1);
      assert(t.num_ats() == 0);
      assert(af_max == 1);
      assert(ai_max == 1);

      return {{1.0}, 1, 1, 1, 1, 1};
    }

    // (3.2) Special case: <0||a||1>
    if (A_f == 0 && A_i == 1)
    {
      assert(t.num_ads() == 0);
      assert(t.num_ats() == 1);
      assert(af_max == 1);
      assert(ai_max == 1);

      return {{std::sqrt(2.0 * (n + 1.0) * (n + 2.0))}, 1, 1, 1, 1, 1};
    }

    // (3.3) Special case: <2||a+ a+||0>
    if (A_f == 2 && A_i == 0)
    {
      assert(t.num_ads() == 2);
      assert(t.num_ats() == 0);
      assert(af_max == 1);
      assert(ai_max == 1);

      return {{SQRT2}, 1, 1, 1, 1, 1};
    }

    // (3.4) Special case: <0||a a||2>
    if (A_f == 0 && A_i == 2)
    {
      assert(t.num_ads() == 0);
      assert(t.num_ats() == 2);
      assert(af_max == 1);
      assert(ai_max == 1);

      return {{-SQRT2 * std::sqrt(i.dim())}, 1, 1, 1, 1, 1};
    }

    // (3.5) General case
    const RmeDataView view = get_view(t, f, i, labels);
    if (view.empty()) return {};
    if (view.is_zero)
      return {std::vector<double>(view.len(), 0.0),
              view.af, view.ai, view.a0, view.rho, view.eta};

    std::vector<double> copy(view.data, view.data + view.len());
    return {std::move(copy), view.af, view.ai, view.a0, view.rho, view.eta};
  }
} // namespace U3xU4
