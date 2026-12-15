#pragma once

#include <cstdint>
#if defined(__APPLE__)
#include <malloc/malloc.h>
#elif defined(__GLIBC__)
#include <malloc.h>
#endif

#include <utils.h>
#include <u3lib.h>
#include <u4lib.h>

#include <DataDirectory.h>
#include <HOutilities.h>

namespace U3xU4
{
  inline uint64_t& u9_cache_epoch()
  {
    static uint64_t epoch = 1;
    return epoch;
  }

  inline void clear_u9_caches() { ++u9_cache_epoch(); }
} // namespace U3xU4

namespace sam
{
  // u4::initialize cascades down to u3 and the utils foundation, so we only
  // init the top of the chain here (+ SAM-specific caches).
  inline void initialize(int* argc = nullptr, char*** argv = nullptr)
  {
    u4::initialize(argc, argv);   // cascades: u4 -> u3 -> utils
#ifdef UNCOUPLE_ME_CACHE
    HO::initialize_twbme_cache();
#endif
  }

  inline bool is_initialized() { return u4::is_initialized(); }

  inline void finalize()
  {
#ifdef UNCOUPLE_ME_CACHE
    HO::finalize_twbme_cache();
#endif
    u4::finalize();   // cascades: u4 -> u3 -> utils
  }

  inline void initialize_thread()
  {
    u4::initialize_thread();   // cascades: u4 -> u3 -> utils
  }

  inline void finalize_thread()
  {
#ifdef UNCOUPLE_ME_CACHE
    HO::finalize_twbme_cache_thread();
#endif
    u4::finalize_thread();   // cascades: u4 -> u3 -> utils
  }

  inline void clear() 
  {
    U3xU4::clear_u9_caches();
#ifdef UNCOUPLE_ME_CACHE
    HO::clear_twbme_cache();
#endif
    u4::clear();
    u3::clear();
#if defined(__APPLE__)
    malloc_zone_pressure_relief(nullptr, 0);
#elif defined(__GLIBC__)
    malloc_trim(0);
#endif
  }
} // namespace sam
