#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include <boost/unordered/unordered_flat_map.hpp>

#include <U3xU4MultiShellTensors.h>

namespace sam
{
  struct strength_stats
  {
    double min;
    double max;
    double mean;
    double stdev;

    strength_stats() = default;
    strength_stats(double min_, double max_, double mean_, double stdev_)
      : min(min_), max(max_), mean(mean_), stdev(stdev_) {}

    friend std::ostream& operator<<(std::ostream& os, const strength_stats& s)
    {
      os << "min: " << s.min << ", "
         << "max: " << s.max << ", "
         << "mean: " << s.mean << ", "
         << "stdev: " << s.stdev;
      return os;
    }
  };

  inline strength_stats compute_stats(const std::vector<double>& vs)
  {
    if (vs.empty())
      return {};

    double sum = 0.0, sum_sq = 0.0, min = vs[0], max = vs[0];
    for (const auto& v : vs)
    {
      sum += v;
      if (min > v)
        min = v;
      if (max < v)
        max = v;
    }

    double mean = sum / vs.size();

    for (const auto& v : vs)
      sum_sq += (v - mean) * (v - mean);

    return {min, max, mean, std::sqrt(sum_sq / (vs.size() - 1.0))};
  }

  namespace detail
  {
    // Streaming Welford accumulator for exact mean/variance/min/max in O(1)
    // memory per group (no duplicate vector of all tensor strengths).
    struct WelfordStats
    {
      std::size_t count = 0;
      double min = 0.0;
      double max = 0.0;
      double mean = 0.0;
      double m2 = 0.0;

      void add(double v)
      {
        if (count == 0)
        {
          min = v;
          max = v;
          mean = v;
          m2 = 0.0;
          count = 1;
          return;
        }
        if (v < min) min = v;
        if (v > max) max = v;
        ++count;
        const double delta = v - mean;
        mean += delta / static_cast<double>(count);
        const double delta2 = v - mean;
        m2 += delta * delta2;
      }

      strength_stats finish() const
      {
        if (count == 0) return {};
        return {min, max, mean,
                std::sqrt(m2 / (static_cast<double>(count) - 1.0))};
      }
    };

    inline uint64_t pack_u3_key(const u3::irrep& u)
    {
      return (static_cast<uint64_t>(static_cast<uint16_t>(u.lam())) << 32) |
             (static_cast<uint64_t>(static_cast<uint16_t>(u.mu())) << 16) |
             static_cast<uint64_t>(static_cast<uint16_t>(u.n33()));
    }

    inline uint64_t pack_u4_key(const u4::irrep& u)
    {
      return (static_cast<uint64_t>(static_cast<uint16_t>(u.P1())) << 48) |
             (static_cast<uint64_t>(static_cast<uint16_t>(u.P2())) << 32) |
             (static_cast<uint64_t>(static_cast<uint16_t>(u.P3())) << 16) |
             static_cast<uint64_t>(static_cast<uint16_t>(u.n44()));
    }
  } // namespace detail

  inline std::vector<std::pair<u3::irrep, strength_stats>>
  U3_tensor_analyzer(const U3xU4::MultiShellTensors_phys& tensors,
                     const std::string& filename)
  {
    std::vector<std::vector<double>> strengths_U3;
    std::vector<u3::irrep> U3s;
    boost::unordered_flat_map<uint64_t, std::size_t> key_to_idx;

    for (const auto& tensor : tensors)
    {
      const auto& U3 = tensor.getLastIrrep().u3();
      const uint64_t key = detail::pack_u3_key(U3);
      auto [it, inserted] = key_to_idx.emplace(key, U3s.size());
      if (inserted)
      {
        U3s.push_back(U3);
        strengths_U3.emplace_back();
      }
      auto& dst = strengths_U3[it->second];
      for (const auto& [k, LL, z, SS, TT, strengths] : tensor.LLSSTTstrengths())
        dst.insert(dst.end(), strengths.begin(), strengths.end());
    }

    std::ofstream file(filename);
    if (!file)
    {
      std::cerr << "Cannot open file for writing.\n";
      return {};
    }

    std::vector<std::pair<u3::irrep, strength_stats>> tensors_stats;
    tensors_stats.reserve(U3s.size());

    for (std::size_t id = 0; id < U3s.size(); ++id)
    {
      auto stats = compute_stats(strengths_U3[id]);
      tensors_stats.emplace_back(U3s[id], stats);

      file << U3s[id].n13() << '\n'
           << U3s[id].n23() << '\n'
           << U3s[id].n33() << '\n'
           << stats.min << '\n'
           << stats.max << '\n'
           << stats.mean << '\n'
           << stats.stdev << '\n'
           << strengths_U3[id].size() << '\n';

      for (const auto& c : strengths_U3[id])
        file << c << '\n';
      file << '\n';
      std::vector<double>().swap(strengths_U3[id]);
    }
    file.close();

    return tensors_stats;
  }

  inline std::vector<std::pair<u3::irrep, strength_stats>>
  U3_tensor_analyzer(const U3xU4::MultiShellTensors_phys& tensors)
  {
    std::vector<u3::irrep> U3s;
    std::vector<detail::WelfordStats> acc;
    boost::unordered_flat_map<uint64_t, std::size_t> key_to_idx;

    for (const auto& tensor : tensors)
    {
      const auto& U3 = tensor.getLastIrrep().u3();
      const uint64_t key = detail::pack_u3_key(U3);
      auto [it, inserted] = key_to_idx.emplace(key, U3s.size());
      if (inserted)
      {
        U3s.push_back(U3);
        acc.emplace_back();
      }
      auto& st = acc[it->second];
      for (const auto& [k, LL, z, SS, TT, strengths] : tensor.LLSSTTstrengths())
        for (double s : strengths) st.add(s);
    }

    std::vector<std::pair<u3::irrep, strength_stats>> tensors_stats;
    tensors_stats.reserve(U3s.size());

    for (std::size_t id = 0; id < U3s.size(); ++id)
      tensors_stats.emplace_back(U3s[id], acc[id].finish());

    return tensors_stats;
  }

  inline std::vector<std::pair<u4::irrep, strength_stats>>
  U4_tensor_analyzer(const U3xU4::MultiShellTensors_phys& tensors,
                     const std::string& filename)
  {
    std::vector<std::vector<double>> strengths_U4;
    std::vector<u4::irrep> U4s;
    boost::unordered_flat_map<uint64_t, std::size_t> key_to_idx;

    for (const auto& tensor : tensors)
    {
      const auto& U4 = tensor.getLastIrrep().u4();
      const uint64_t key = detail::pack_u4_key(U4);
      auto [it, inserted] = key_to_idx.emplace(key, U4s.size());
      if (inserted)
      {
        U4s.push_back(U4);
        strengths_U4.emplace_back();
      }
      auto& dst = strengths_U4[it->second];
      for (const auto& [k, LL, z, SS, TT, strengths] : tensor.LLSSTTstrengths())
        dst.insert(dst.end(), strengths.begin(), strengths.end());
    }

    std::ofstream file(filename);
    if (!file)
    {
      std::cerr << "Cannot open file for writing.\n";
      return {};
    }

    std::vector<std::pair<u4::irrep, strength_stats>> tensors_stats;
    tensors_stats.reserve(U4s.size());

    for (std::size_t id = 0; id < U4s.size(); ++id)
    {
      auto stats = compute_stats(strengths_U4[id]);
      tensors_stats.emplace_back(U4s[id], stats);

      file << U4s[id].n14() << '\n'
           << U4s[id].n24() << '\n'
           << U4s[id].n34() << '\n'
           << U4s[id].n44() << '\n'
           << stats.min << '\n'
           << stats.max << '\n'
           << stats.mean << '\n'
           << stats.stdev << '\n'
           << strengths_U4[id].size() << '\n';

      for (const auto& c : strengths_U4[id])
        file << c << '\n';
      file << '\n';
      std::vector<double>().swap(strengths_U4[id]);
    }
    file.close();

    return tensors_stats;
  }

  inline std::vector<std::pair<u4::irrep, strength_stats>>
  U4_tensor_analyzer(const U3xU4::MultiShellTensors_phys& tensors)
  {
    std::vector<u4::irrep> U4s;
    std::vector<detail::WelfordStats> acc;
    boost::unordered_flat_map<uint64_t, std::size_t> key_to_idx;

    for (const auto& tensor : tensors)
    {
      const auto& U4 = tensor.getLastIrrep().u4();
      const uint64_t key = detail::pack_u4_key(U4);
      auto [it, inserted] = key_to_idx.emplace(key, U4s.size());
      if (inserted)
      {
        U4s.push_back(U4);
        acc.emplace_back();
      }
      auto& st = acc[it->second];
      for (const auto& [k, LL, z, SS, TT, strengths] : tensor.LLSSTTstrengths())
        for (double s : strengths) st.add(s);
    }

    std::vector<std::pair<u4::irrep, strength_stats>> tensors_stats;
    tensors_stats.reserve(U4s.size());

    for (std::size_t id = 0; id < U4s.size(); ++id)
      tensors_stats.emplace_back(U4s[id], acc[id].finish());

    return tensors_stats;
  }

  inline std::vector<std::pair<int, strength_stats>>
  LL_tensor_analyzer(const U3xU4::MultiShellTensors_phys& tensors,
                     const std::string& filename)
  {
    std::vector<std::vector<double>> strengths_LL;
    std::vector<int> LLs;
    boost::unordered_flat_map<int, std::size_t> key_to_idx;

    for (const auto& tensor : tensors)
    {
      for (const auto& [k, LL, z, SS, TT, strengths] : tensor.LLSSTTstrengths())
      {
        const int key = static_cast<int>(LL);
        auto [it, inserted] = key_to_idx.emplace(key, LLs.size());
        if (inserted)
        {
          LLs.push_back(key);
          strengths_LL.emplace_back();
        }
        auto& dst = strengths_LL[it->second];
        dst.insert(dst.end(), strengths.begin(), strengths.end());
      }
    }

    std::ofstream file(filename);
    if (!file)
    {
      std::cerr << "Cannot open file for writing.\n";
      return {};
    }

    std::vector<std::pair<int, strength_stats>> tensors_stats;
    tensors_stats.reserve(LLs.size());

    for (std::size_t id = 0; id < LLs.size(); ++id)
    {
      auto stats = compute_stats(strengths_LL[id]);
      tensors_stats.emplace_back(LLs[id], stats);

      file << LLs[id] << '\n'
           << stats.min << '\n'
           << stats.max << '\n'
           << stats.mean << '\n'
           << stats.stdev << '\n'
           << strengths_LL[id].size() << '\n';

      for (const auto& c : strengths_LL[id])
        file << c << '\n';
      file << '\n';
      std::vector<double>().swap(strengths_LL[id]);
    }
    file.close();

    return tensors_stats;
  }

  inline std::vector<std::pair<int, strength_stats>>
  LL_tensor_analyzer(const U3xU4::MultiShellTensors_phys& tensors)
  {
    std::vector<int> LLs;
    std::vector<detail::WelfordStats> acc;
    boost::unordered_flat_map<int, std::size_t> key_to_idx;

    for (const auto& tensor : tensors)
    {
      for (const auto& [k, LL, z, SS, TT, strengths] : tensor.LLSSTTstrengths())
      {
        const int key = static_cast<int>(LL);
        auto [it, inserted] = key_to_idx.emplace(key, LLs.size());
        if (inserted)
        {
          LLs.push_back(key);
          acc.emplace_back();
        }
        auto& st = acc[it->second];
        for (double s : strengths) st.add(s);
      }
    }

    std::vector<std::pair<int, strength_stats>> tensors_stats;
    tensors_stats.reserve(LLs.size());

    for (std::size_t id = 0; id < LLs.size(); ++id)
      tensors_stats.emplace_back(LLs[id], acc[id].finish());

    return tensors_stats;
  }

  inline std::vector<std::pair<int, strength_stats>>
  SS_tensor_analyzer(const U3xU4::MultiShellTensors_phys& tensors,
                     const std::string& filename)
  {
    std::vector<std::vector<double>> strengths_SS;
    std::vector<int> SSs;
    boost::unordered_flat_map<int, std::size_t> key_to_idx;

    for (const auto& tensor : tensors)
    {
      for (const auto& [k, LL, z, SS, TT, strengths] : tensor.LLSSTTstrengths())
      {
        const int key = static_cast<int>(SS);
        auto [it, inserted] = key_to_idx.emplace(key, SSs.size());
        if (inserted)
        {
          SSs.push_back(key);
          strengths_SS.emplace_back();
        }
        auto& dst = strengths_SS[it->second];
        dst.insert(dst.end(), strengths.begin(), strengths.end());
      }
    }

    std::ofstream file(filename);
    if (!file)
    {
      std::cerr << "Cannot open file for writing.\n";
      return {};
    }

    std::vector<std::pair<int, strength_stats>> tensors_stats;
    tensors_stats.reserve(SSs.size());

    for (std::size_t id = 0; id < SSs.size(); ++id)
    {
      auto stats = compute_stats(strengths_SS[id]);
      tensors_stats.emplace_back(SSs[id], stats);

      file << SSs[id] << '\n'
           << stats.min << '\n'
           << stats.max << '\n'
           << stats.mean << '\n'
           << stats.stdev << '\n'
           << strengths_SS[id].size() << '\n';

      for (const auto& c : strengths_SS[id])
        file << c << '\n';
      file << '\n';
      std::vector<double>().swap(strengths_SS[id]);
    }
    file.close();

    return tensors_stats;
  }

  inline std::vector<std::pair<int, strength_stats>>
  SS_tensor_analyzer(const U3xU4::MultiShellTensors_phys& tensors)
  {
    std::vector<int> SSs;
    std::vector<detail::WelfordStats> acc;
    boost::unordered_flat_map<int, std::size_t> key_to_idx;

    for (const auto& tensor : tensors)
    {
      for (const auto& [k, LL, z, SS, TT, strengths] : tensor.LLSSTTstrengths())
      {
        const int key = static_cast<int>(SS);
        auto [it, inserted] = key_to_idx.emplace(key, SSs.size());
        if (inserted)
        {
          SSs.push_back(key);
          acc.emplace_back();
        }
        auto& st = acc[it->second];
        for (double s : strengths) st.add(s);
      }
    }

    std::vector<std::pair<int, strength_stats>> tensors_stats;
    tensors_stats.reserve(SSs.size());

    for (std::size_t id = 0; id < SSs.size(); ++id)
      tensors_stats.emplace_back(SSs[id], acc[id].finish());

    return tensors_stats;
  }

  inline std::vector<std::pair<int, strength_stats>>
  TT_tensor_analyzer(const U3xU4::MultiShellTensors_phys& tensors,
                     const std::string& filename)
  {
    std::vector<std::vector<double>> strengths_TT;
    std::vector<int> TTs;
    boost::unordered_flat_map<int, std::size_t> key_to_idx;

    for (const auto& tensor : tensors)
    {
      for (const auto& [k, LL, z, SS, TT, strengths] : tensor.LLSSTTstrengths())
      {
        const int key = static_cast<int>(TT);
        auto [it, inserted] = key_to_idx.emplace(key, TTs.size());
        if (inserted)
        {
          TTs.push_back(key);
          strengths_TT.emplace_back();
        }
        auto& dst = strengths_TT[it->second];
        dst.insert(dst.end(), strengths.begin(), strengths.end());
      }
    }

    std::ofstream file(filename);
    if (!file)
    {
      std::cerr << "Cannot open file for writing.\n";
      return {};
    }

    std::vector<std::pair<int, strength_stats>> tensors_stats;
    tensors_stats.reserve(TTs.size());

    for (std::size_t id = 0; id < TTs.size(); ++id)
    {
      auto stats = compute_stats(strengths_TT[id]);
      tensors_stats.emplace_back(TTs[id], stats);

      file << TTs[id] << '\n'
           << stats.min << '\n'
           << stats.max << '\n'
           << stats.mean << '\n'
           << stats.stdev << '\n'
           << strengths_TT[id].size() << '\n';

      for (const auto& c : strengths_TT[id])
        file << c << '\n';
      file << '\n';
      std::vector<double>().swap(strengths_TT[id]);
    }
    file.close();

    return tensors_stats;
  }

  inline std::vector<std::pair<int, strength_stats>>
  TT_tensor_analyzer(const U3xU4::MultiShellTensors_phys& tensors)
  {
    std::vector<int> TTs;
    std::vector<detail::WelfordStats> acc;
    boost::unordered_flat_map<int, std::size_t> key_to_idx;

    for (const auto& tensor : tensors)
    {
      for (const auto& [k, LL, z, SS, TT, strengths] : tensor.LLSSTTstrengths())
      {
        const int key = static_cast<int>(TT);
        auto [it, inserted] = key_to_idx.emplace(key, TTs.size());
        if (inserted)
        {
          TTs.push_back(key);
          acc.emplace_back();
        }
        auto& st = acc[it->second];
        for (double s : strengths) st.add(s);
      }
    }

    std::vector<std::pair<int, strength_stats>> tensors_stats;
    tensors_stats.reserve(TTs.size());

    for (std::size_t id = 0; id < TTs.size(); ++id)
      tensors_stats.emplace_back(TTs[id], acc[id].finish());

    return tensors_stats;
  }

} // namespace sam
