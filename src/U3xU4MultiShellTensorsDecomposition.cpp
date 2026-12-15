#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#endif

#include <ND.h>
#include <so3Coeffs/SO3_CGC.h>
#include <so3Coeffs/SO3_Fano.h>

#include <U3SO3xU3SO3.h>
#include <U4SU2SU2xU4SU2SU2.h>

#include <sam.h>
#include <U3xU4MultiShellTensors.h>
#include <U3xU4SingleShellTensors.h>

#ifdef TIME_GETSTRENGTHS
#include <cstdio>
#include <omp.h>
namespace
{
  struct GSStat { double me = 0, acc = 0; unsigned long long getme = 0, terms = 0; };
  GSStat g_gs[256];   // per-thread slots, indexed by omp_get_thread_num()
}
#define GS_ME_BEGIN  double _gs_t0 = omp_get_wtime()
#define GS_ME_END(N) do { _gs.me += omp_get_wtime() - _gs_t0; \
                          _gs.getme += (N); _gs.terms++; } while (0)
#define GS_ACC_BEGIN double _gs_t2 = omp_get_wtime()
#define GS_ACC_END   _gs.acc += omp_get_wtime() - _gs_t2
#else
#define GS_ME_BEGIN
#define GS_ME_END(N)
#define GS_ACC_BEGIN
#define GS_ACC_END
#endif

namespace U3xU4
{
  namespace
  {
    // RAII slab buffer: uses POSIX mmap/munmap for large chunks (>= 256 KiB)
    // so streaming finalization returns physical pages to the OS chunk-by-chunk
    // instead of pinning them in malloc arenas (macOS MALLOC_LARGE/SMALL).
    template <typename T>
    struct ChunkSlab
    {
      T* ptr = nullptr;
      std::size_t cap = 0;
      std::size_t len = 0;
      std::size_t mmap_bytes = 0;

      ChunkSlab() = default;
      explicit ChunkSlab(std::size_t n) : cap(n)
      {
        if (n == 0) return;
        const std::size_t bytes = n * sizeof(T);
#if defined(__unix__) || defined(__APPLE__)
        if (bytes >= 256 * 1024)
        {
#ifdef MAP_ANON
          constexpr int kFlags = MAP_PRIVATE | MAP_ANON;
#else
          constexpr int kFlags = MAP_PRIVATE | MAP_ANONYMOUS;
#endif
          void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, kFlags, -1, 0);
          if (p != MAP_FAILED)
          {
            ptr = static_cast<T*>(p);
            mmap_bytes = bytes;
            return;
          }
        }
#endif
        ptr = new T[n];
      }

      ChunkSlab(const ChunkSlab&) = delete;
      ChunkSlab& operator=(const ChunkSlab&) = delete;

      ChunkSlab(ChunkSlab&& o) noexcept
          : ptr(o.ptr), cap(o.cap), len(o.len), mmap_bytes(o.mmap_bytes)
      {
        o.ptr = nullptr;
        o.cap = o.len = o.mmap_bytes = 0;
      }

      ChunkSlab& operator=(ChunkSlab&& o) noexcept
      {
        if (this != &o)
        {
          release();
          ptr = o.ptr;
          cap = o.cap;
          len = o.len;
          mmap_bytes = o.mmap_bytes;
          o.ptr = nullptr;
          o.cap = o.len = o.mmap_bytes = 0;
        }
        return *this;
      }

      ~ChunkSlab() { release(); }

      void release() noexcept
      {
        if (!ptr) return;
#if defined(__unix__) || defined(__APPLE__)
        if (mmap_bytes > 0)
          munmap(ptr, mmap_bytes);
        else
#endif
          delete[] ptr;
        ptr = nullptr;
        cap = len = mmap_bytes = 0;
      }
    };

    // Chunked Expansion builder: accumulates rows in fixed-size slabs without
    // vector geometric-doubling spikes, then streams Pass 1 (coeffs) and Pass 2
    // (op_index) into exact-reserved Expansion vectors while immediately
    // unmapping each slab (~1.01x exact physical footprint, zero slack).
    struct ExpansionBuilder
    {
      uint8_t ncols = 0;
      uint8_t nops = 0;
      std::size_t total_rows = 0;
      std::size_t cur_chunk_rows = 0;
      std::size_t cur_chunk_cap = 0;
      std::vector<ChunkSlab<double>> coeff_chunks;
      std::vector<ChunkSlab<uint16_t>> op_chunks;

      void configure(uint8_t nc, uint8_t no)
      {
        ncols = nc;
        nops = no;
      }

      void next_chunk()
      {
        const std::size_t rows =
            coeff_chunks.empty()       ? std::size_t(4096)
            : (coeff_chunks.size() == 1 ? std::size_t(16384)
                                        : std::size_t(65536));
        coeff_chunks.emplace_back(rows * ncols);
        op_chunks.emplace_back(rows * nops);
        cur_chunk_rows = 0;
        cur_chunk_cap = rows;
      }

      void push_row(const double* c,
                    const Expansion& e1, std::size_t r1,
                    const Expansion& e2, std::size_t r2)
      {
        if (cur_chunk_rows == cur_chunk_cap) next_chunk();
        auto& cc = coeff_chunks.back();
        auto& oc = op_chunks.back();
        std::memcpy(cc.ptr + cc.len, c, ncols * sizeof(double));
        cc.len += ncols;

        const uint8_t n1 = e1.nops;
        const uint8_t n2 = e2.nops;
        std::memcpy(oc.ptr + oc.len,
                    e1.op_index.data() + r1 * n1,
                    n1 * sizeof(uint16_t));
        std::memcpy(oc.ptr + oc.len + n1,
                    e2.op_index.data() + r2 * n2,
                    n2 * sizeof(uint16_t));
        oc.len += n1 + n2;

        ++cur_chunk_rows;
        ++total_rows;
      }

      Expansion finish(const HO::Table_nljmjmt* labels)
      {
        Expansion out;
        out.labels = labels;
        out.coeffs.ncols = ncols;
        out.nops = nops;
        if (total_rows == 0) return out;

        // Pass 1: stream coeffs into exact-reserved buffer, unmapping per slab.
        out.coeffs.data.reserve(total_rows * ncols);
        for (auto& cc : coeff_chunks)
        {
          out.coeffs.data.insert(out.coeffs.data.end(), cc.ptr, cc.ptr + cc.len);
          cc.release();
        }
        decltype(coeff_chunks){}.swap(coeff_chunks);

        // Pass 2: stream packed op_index into exact-reserved buffer, unmapping.
        out.op_index.reserve(total_rows * nops);
        for (auto& oc : op_chunks)
        {
          out.op_index.insert(out.op_index.end(), oc.ptr, oc.ptr + oc.len);
          oc.release();
        }
        decltype(op_chunks){}.swap(op_chunks);

        return out;
      }
    };
  } // namespace

  void report_getStrengths_timing()
  {
#ifdef TIME_GETSTRENGTHS
    double me = 0, acc = 0; unsigned long long gm = 0, tm = 0;
    for (auto& s : g_gs) { me += s.me; acc += s.acc; gm += s.getme; tm += s.terms; }
    std::printf("[getStrengths] me-phase=%.2fs  accum-phase=%.2fs  "
                "getME_calls=%llu  terms=%llu  (%.2f getME/term)\n",
                me, acc, gm, tm, tm ? double(gm) / double(tm) : 0.0);
    for (auto& s : g_gs) s = GSStat{};
#endif
  }

  //////////////////// TWO-BODY MULTI-SHELL TENSORS ////////////////////

  // Expand into uncoupled products of creation operators (ad)
  // and annihilation operators (a)
  // coeffs have rhomax x etamax x kappamax x zetamax columns, index of each
  // column is
  // ((rho * etamax + eta) * kappamax + kappa) * zetamax + zeta
  Expansion TwoBodyMultiShellTensor::expand(SSTDecomp_phys_db& db) const
  {
    auto& cgcs = utils::cgcs();
    auto& racah9 = utils::fanos();
    auto& wigU3SO3db = u3::wigU3SO3db();
    auto& wigU4SU2SU2db = u4::wigU4SU2SU2db();

    std::vector<double> scratch;   // reused per-row accumulator (one allocation)

    if (Omegas_.size() == 0)
    {
      Expansion result;
      result.labels = &labels_;
      // Delegate to single-shell expansion
      const U3xU4::SingleShellTensor& tadat = Gammas_[0];
      const U3xU4::irreps o_ads(tadat.Omega_ads().begin(),
                                tadat.Omega_ads().end());
      const U3xU4::irreps o_ats(tadat.Omega_ats().begin(),
                                tadat.Omega_ats().end());
      U3xU4::SingleShellTensor_phys tadat_phys(tadat.shell(), tadat.num_ads(),
        tadat.num_ats(), o_ads, o_ats, tadat.T(),
        rhomax(), etamax(), LL(), SS(), TT(), MMT(), JJ(), MMJ(), labels_);

      auto e = db.get_view(tadat_phys);
      result.coeffs.ncols = e->ncols();
      result.nops = e->nops;
      result.coeffs.data = e->coeffs.data;
      result.op_index = e->op_index;
      return result;
    }

    ExpansionBuilder builder;
    if (Omegas_.size() == 1)
    {
      const U3xU4::irrep& T = Omegas_[0];

      // There are two single-shell tensors in this case
      const U3xU4::SingleShellTensor& tadat1 = Gammas_[0], tadat2 = Gammas_[1];

      assert(tadat1.rho0max() == 1 && tadat1.eta0max() == 1);
      assert(tadat2.rho0max() == 1 && tadat2.eta0max() == 1);

      u3::physicalvectors pv3s1 = u3::physicalBasis(tadat1.u3()),
                          pv3s2 = u3::physicalBasis(tadat2.u3());

      u4::physicalvectors pv4s1 = u4::physicalBasis(tadat1.u4()),
                          pv4s2 = u4::physicalBasis(tadat2.u4());

      for (const auto& pv31 : pv3s1)
      {
        int lam1 = pv31.lam(), mu1 = pv31.mu(),
            kappa1 = pv31.kappa(), LL1 = 2 * pv31.L();

        for (const auto& pv32 : pv3s2)
        {
          int lam2 = pv32.lam(), mu2 = pv32.mu(),
              kappa2 = pv32.kappa(), LL2 = 2 * pv32.L();

          const auto cgcU3 = wigU3SO3db.get_U3SO3(lam1, mu1, LL1 / 2, 
            lam2, mu2, LL2 / 2, T.lam(), T.mu(), LL() / 2);

          if (cgcU3.empty()) continue;

          for (const auto& pv41 : pv4s1)
          {
            int P11 = pv41.P1(), P21 = pv41.P2(), P31 = pv41.P3(), 
                zeta1 = pv41.zeta(), SS1 = pv41.SS(), TT1 = pv41.TT();

            for (const auto& pv42 : pv4s2)
            {
              int P12 = pv42.P1(), P22 = pv42.P2(), P32 = pv42.P3(), 
                  zeta2 = pv42.zeta(), SS2 = pv42.SS(), TT2 = pv42.TT();

              const auto cgcU4 = wigU4SU2SU2db.get_U4SU2SU2(
                  P11, P21, P31, SS1, TT1, P12, P22, P32, SS2, TT2,
                  T.P1(), T.P2(), T.P3(), SS(), TT());

              if (cgcU4.empty()) continue;

              for (int JJ1 = LL1 + SS1; JJ1 >= abs(LL1 - SS1); JJ1 -= 2)
              {
                for (int JJ2 = LL2 + SS2; JJ2 >= abs(LL2 - SS2); JJ2 -= 2)
                {
                  if (abs(JJ1 - JJ2) > JJ_ || (JJ1 + JJ2) < JJ_) continue;
                  
                  double U9j = racah9.get({LL1, LL2, LL(),
                                              SS1, SS2, SS(),
                                              JJ1, JJ2, JJ()});

                  for (int MMJ1 = JJ1; MMJ1 >= -JJ1; MMJ1 -= 2)
                  {
                    int MMJ2 = MMJ() - MMJ1;
                    if (abs(MMJ2) > JJ2) continue;

                    double cgcJ = cgcs.get({JJ1, JJ2, JJ(), MMJ1, MMJ2, MMJ()});

                    for (int MMT1 = TT1; MMT1 >= -TT1; MMT1 -= 2)
                    {
                      int MMT2 = MMT() - MMT1;
                      if (abs(MMT2) > TT2) continue;

                      double cgcT = cgcs.get({TT1, TT2, TT(), MMT1, MMT2, MMT()});
                      double cgcU2 = U9j * cgcJ * cgcT;
                      if (std::fabs(cgcU2) < 1e-15) continue;

                      U3xU4::SingleShellTensor_phys tadat_phys1(
                          tadat1, LL1, SS1, TT1, MMT1, JJ1, MMJ1, labels_);
                      auto view1 = db.get_view(tadat_phys1);

                      U3xU4::SingleShellTensor_phys tadat_phys2(
                          tadat2, LL2, SS2, TT2, MMT2, JJ2, MMJ2, labels_);
                      auto view2 = db.get_view(tadat_phys2);

                      const std::size_t ncols =
                          rhomax() * etamax() * kappamax() * zetamax();
                      builder.configure(
                          static_cast<uint8_t>(ncols),
                          static_cast<uint8_t>(view1->nops + view2->nops));

                      for (size_t i = 0; i < view1->rows(); i++)
                      {
                        const double* c1 = view1->coeff_row(i);
                        for (size_t j = 0; j < view2->rows(); j++)
                        {
                          const double* c2 = view2->coeff_row(j);
                          scratch.assign(ncols, 0.0);
                          for (int rho = 0; rho < rhomax(); rho++)
                            for (int eta = 0; eta < etamax(); eta++)
                              for (int k = 0; k < kappamax(); k++)
                                for (int z = 0; z < zetamax(); z++)
                                {
                                  int index =
                                      ((rho * etamax() + eta) * kappamax() + k) *
                                          zetamax() + z;

                                  for (int k1 = 0; k1 < kappa1; k1++)
                                    for (int k2 = 0; k2 < kappa2; k2++)
                                      for (int z1 = 0; z1 < zeta1; z1++)
                                        for (int z2 = 0; z2 < zeta2; z2++)
                                        {
                                          scratch[index] +=
                                              cgcU3(k1, k2, k, rho) *
                                              cgcU4(z1, z2, z, eta) *
                                              cgcU2 *
                                              c1[k1 * zeta1 + z1] *
                                              c2[k2 * zeta2 + z2];
                                        }
                                }

                          double s2 = 0.0;
                          for (double v : scratch) s2 += v * v;
                          if (s2 < 1e-24) continue;

                          builder.push_row(scratch.data(), *view1, i, *view2, j);
                        }
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
    else if (Omegas_.size() >= 2)
    {
      // There are three or more single-shell tensors in this case

      // Extract the last coupled irrep
      const U3xU4::irrep& T = Omegas_.back();
      // Take out the rest
      U3xU4::irreps Omegas_new = Omegas_;
      Omegas_new.pop_back();

      // Extract the last single-shell tensor
      const U3xU4::SingleShellTensor& tadat = Gammas_.back();
      assert(tadat.rho0max() == 1 && tadat.eta0max() == 1);
      // Take out the rest
      U3xU4::SingleShellTensors Gammas_new = Gammas_;
      Gammas_new.pop_back();
      assert(Gammas_new.back().rho0max() == 1 &&
             Gammas_new.back().eta0max() == 1);

      u3::physicalvectors pv3s1 = u3::physicalBasis(Omegas_new.back().u3()),
                          pv3s2 = u3::physicalBasis(tadat.u3());

      u4::physicalvectors pv4s1 = u4::physicalBasis(Omegas_new.back().u4()),
                          pv4s2 = u4::physicalBasis(tadat.u4());

      for (const auto& pv31 : pv3s1)
      {
        int lam1 = pv31.lam(), mu1 = pv31.mu(),
            kappa1 = pv31.kappa(), LL1 = 2 * pv31.L();

        for (const auto& pv32 : pv3s2)
        {
          int lam2 = pv32.lam(), mu2 = pv32.mu(),
              kappa2 = pv32.kappa(), LL2 = 2 * pv32.L();

          const auto cgcU3 = wigU3SO3db.get_U3SO3(lam1, mu1, LL1 / 2, 
                      lam2, mu2, LL2 / 2, T.lam(), T.mu(), LL() / 2);

          if (cgcU3.empty()) continue;

          for (const auto& pv41 : pv4s1)
          {
            int P11 = pv41.P1(), P21 = pv41.P2(), P31 = pv41.P3(),
                zeta1 = pv41.zeta(), SS1 = pv41.SS(), TT1 = pv41.TT();

            for (const auto& pv42 : pv4s2)
            {
              int P12 = pv42.P1(), P22 = pv42.P2(), P32 = pv42.P3(), 
                  zeta2 = pv42.zeta(), SS2 = pv42.SS(), TT2 = pv42.TT();

              const auto cgcU4 = wigU4SU2SU2db.get_U4SU2SU2(
                  P11, P21, P31, SS1, TT1, P12, P22, P32, SS2, TT2,
                  T.P1(), T.P2(), T.P3(), SS(), TT());

              if (cgcU4.empty()) continue;

              for (int JJ1 = LL1 + SS1; JJ1 >= abs(LL1 - SS1); JJ1 -= 2)
              {
                for (int JJ2 = LL2 + SS2; JJ2 >= abs(LL2 - SS2); JJ2 -= 2)
                {
                  if (abs(JJ1 - JJ2) > JJ_ || (JJ1 + JJ2) < JJ_) continue;

                  double U9j = racah9.get({LL1, LL2, LL(),
                                              SS1, SS2, SS(),
                                              JJ1, JJ2, JJ()});

                  for (int MMJ1 = JJ1; MMJ1 >= -JJ1; MMJ1 -= 2)
                  {
                    int MMJ2 = MMJ() - MMJ1;
                    if (abs(MMJ2) > JJ2) continue;

                    double cgcJ = cgcs.get({JJ1, JJ2, JJ(), MMJ1, MMJ2, MMJ()});

                    for (int MMT1 = TT1; MMT1 >= -TT1; MMT1 -= 2)
                    {
                      int MMT2 = MMT() - MMT1;
                      if (abs(MMT2) > TT2) continue;

                      double cgcT = cgcs.get({TT1, TT2, TT(), MMT1, MMT2, MMT()});
                      double cgcU2 = U9j * cgcJ * cgcT;
                      if (std::fabs(cgcU2) < 1e-15) continue;

                      U3xU4::TwoBodyMultiShellTensor new_multi_shell_tensor(
                          Gammas_new, Omegas_new, 1, 1,
                          kappa1, LL1, zeta1, SS1, TT1, MMT1, JJ1, MMJ1, {},
                          labels_);

                      Expansion e1 = new_multi_shell_tensor.expand(db);

                      U3xU4::SingleShellTensor_phys tadat_phys(
                          tadat, LL2, SS2, TT2, MMT2, JJ2, MMJ2, labels_);
                      auto view2 = db.get_view(tadat_phys);

                      const std::size_t ncols =
                          rhomax() * etamax() * kappamax() * zetamax();
                      builder.configure(
                          static_cast<uint8_t>(ncols),
                          static_cast<uint8_t>(e1.nops + view2->nops));

                      for (size_t i = 0; i < e1.rows(); i++)
                      {
                        const double* c1 = e1.coeff_row(i);
                        for (size_t j = 0; j < view2->rows(); j++)
                        {
                          const double* c2 = view2->coeff_row(j);
                          scratch.assign(ncols, 0.0);
                          for (int rho = 0; rho < rhomax(); rho++)
                            for (int eta = 0; eta < etamax(); eta++)
                              for (int k = 0; k < kappamax(); k++)
                                for (int z = 0; z < zetamax(); z++)
                                {
                                  int index =
                                      ((rho * etamax() + eta) * kappamax() + k) *
                                          zetamax() + z;
                                  for (int k1 = 0; k1 < kappa1; k1++)
                                    for (int k2 = 0; k2 < kappa2; k2++)
                                      for (int z1 = 0; z1 < zeta1; z1++)
                                        for (int z2 = 0; z2 < zeta2; z2++)
                                          scratch[index] +=
                                              cgcU3(k1, k2, k, rho) *
                                              cgcU4(z1, z2, z, eta) *
                                              cgcU2 *
                                              c1[k1 * zeta1 + z1] *
                                              c2[k2 * zeta2 + z2];
                                }

                          double s2 = 0.0;
                          for (double v : scratch) s2 += v * v;
                          if (s2 < 1e-24) continue;

                          builder.push_row(scratch.data(), e1, i, *view2, j);
                        }
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
    }

    return builder.finish(&labels_);
  }

  //////////////////// GENERIC MULTI-SHELL TENSORS ////////////////////

  // Expand into uncoupled products of creation operators (ad)
  // and annihilation operators (a)
  Expansion MultiShellTensor_phys::expand(int LL, int SS, int TT,
                                          SSTDecomp_phys_db& db) const
  {
    auto& cgcs = utils::cgcs();
    auto& racah9 = utils::fanos();
    auto& wigU3SO3db = u3::wigU3SO3db();
    auto& wigU4SU2SU2db = u4::wigU4SU2SU2db();

    std::vector<double> scratch;   // reused per-row accumulator (one allocation)

    if (Omegas().size() == 0)
    {
      Expansion result;
      result.labels = &labels_;
      // Delegate to single-shell expansion
      const U3xU4::SingleShellTensor& t = Gammas()[0];
      U3xU4::SingleShellTensor_phys t_phys(t, LL, SS, TT, MMT(), JJ(), MMJ(), labels_);

      auto e = db.get_view(t_phys);
      result.coeffs.ncols = e->ncols();
      result.nops = e->nops;
      result.coeffs.data = e->coeffs.data;
      result.op_index = e->op_index;
      return result;
    }

    ExpansionBuilder builder;
    if (Omegas().size() == 1)
    {
      // Final coupling
      const U3xU4::OmegaElement& T = Omegas()[0];
      int kappamax = u3::Kappa(T.u3(), LL / 2);
      int zetamax = u4::Zeta(T.u4(), SS, TT);

      assert(kappamax > 0 && zetamax > 0);

      // There are two single-shell tensors in this case
      const U3xU4::SingleShellTensor& t1 = Gammas()[0];
      int alphamax1 = t1.rho0max() * t1.eta0max();
      const U3xU4::SingleShellTensor& t2 = Gammas()[1];
      int alphamax2 = t2.rho0max() * t2.eta0max();

      // Multiplicities (pre-decoded once outside the row loops)
      utils::NDIndex6 multis;
      multis.add_dimensions(alphamax1, alphamax2, T.rhomax(), 
                            T.etamax(), kappamax, zetamax);
      size_t n_multis = multis.cardinality();
      std::vector<std::array<size_t, 6>> multi_tbl(n_multis);
      for (size_t k = 0; k < n_multis; ++k) multis.to_multi(k, multi_tbl[k]);

      // Construct physical bases
      u3::physicalvectors pv3s1 = u3::physicalBasis(t1.u3()),
                          pv3s2 = u3::physicalBasis(t2.u3());

      u4::physicalvectors pv4s1 = u4::physicalBasis(t1.u4()),
                          pv4s2 = u4::physicalBasis(t2.u4());      

      for (const auto& pv31 : pv3s1)
      {
        int lam1 = pv31.lam(), mu1 = pv31.mu(),
            kappa1 = pv31.kappa(), LL1 = 2 * pv31.L();

        for (const auto& pv32 : pv3s2)
        {
          int lam2 = pv32.lam(), mu2 = pv32.mu(),
              kappa2 = pv32.kappa(), LL2 = 2 * pv32.L();

          const auto cgcU3 = wigU3SO3db.get_U3SO3(lam1, mu1, LL1 / 2, 
            lam2, mu2, LL2 / 2, T.lam(), T.mu(), LL / 2);

          if (cgcU3.empty()) continue;

          for (const auto& pv41 : pv4s1)
          {
            int P11 = pv41.P1(), P21 = pv41.P2(), P31 = pv41.P3(), 
                zeta1 = pv41.zeta(), SS1 = pv41.SS(), TT1 = pv41.TT();

            for (const auto& pv42 : pv4s2)
            {
              int P12 = pv42.P1(), P22 = pv42.P2(), P32 = pv42.P3(), 
                  zeta2 = pv42.zeta(), SS2 = pv42.SS(), TT2 = pv42.TT();

              const auto cgcU4 = wigU4SU2SU2db.get_U4SU2SU2(
                  P11, P21, P31, SS1, TT1, P12, P22, P32, SS2, TT2,
                  T.P1(), T.P2(), T.P3(), SS, TT);

              if (cgcU4.empty()) continue;

              for (int JJ1 = LL1 + SS1; JJ1 >= abs(LL1 - SS1); JJ1 -= 2)
              {
                for (int MMJ1 = JJ1; MMJ1 >= -JJ1; MMJ1 -= 2) 
                {
                  int MMJ2 = MMJ() - MMJ1;

                  for (int MMT1 = TT1; MMT1 >= -TT1; MMT1 -= 2)
                  {
                    int MMT2 = MMT() - MMT1;
                    if (abs(MMT2) > TT2) continue;
                    double cgcT = cgcs.get({TT1, TT2, TT, MMT1, MMT2, MMT()});
                    if (std::fabs(cgcT) < 1e-15) continue;
                    
                    U3xU4::SingleShellTensor_phys 
                      t1_phys(t1, LL1, SS1, TT1, MMT1, JJ1, MMJ1, labels_);

                    SSTDecomp_phys_db::ExpansionRef view1;
                    bool got1 = false;

                    for (int JJ2 = LL2 + SS2; JJ2 >= abs(LL2 - SS2); JJ2 -= 2)
                    {
                      if (u2::mult(JJ1, JJ2, JJ()) == 0) continue;
                      if (abs(MMJ2) > JJ2) continue;

                      double U9j = racah9.get({LL1, LL2, LL,
                                              SS1, SS2, SS,
                                              JJ1, JJ2, JJ()});

                      double cgcJ = cgcs.get({JJ1, JJ2, JJ(), MMJ1, MMJ2, MMJ()});

                      double cgcU2 = U9j * cgcJ * cgcT;
                      if (std::fabs(cgcU2) < 1e-15) continue;

                      if (!got1)
                      {
                        view1 = db.get_view(t1_phys);
                        got1 = true;
                      }

                      U3xU4::SingleShellTensor_phys
                        t2_phys(t2, LL2, SS2, TT2, MMT2, JJ2, MMJ2, labels_);

                      auto view2 = db.get_view(t2_phys);

                      builder.configure(
                          static_cast<uint8_t>(n_multis),
                          static_cast<uint8_t>(view1->nops + view2->nops));

                      for (size_t i = 0; i < view1->rows(); i++)
                      {
                        const double* c1 = view1->coeff_row(i);
                        for (size_t j = 0; j < view2->rows(); j++)
                        {
                          const double* c2 = view2->coeff_row(j);
                          scratch.assign(n_multis, 0.0);

                          for (size_t k = 0; k < n_multis; k++)
                          {
                            const auto& multi = multi_tbl[k];
                            auto alpha1 = multi[0];
                            auto alpha2 = multi[1];
                            auto rho = multi[2];
                            auto eta = multi[3];
                            auto kappa = multi[4];
                            auto zeta = multi[5];

                            double acc = 0.0;
                            for (int k1 = 0; k1 < kappa1; k1++)
                              for (int k2 = 0; k2 < kappa2; k2++)
                                for (int z1 = 0; z1 < zeta1; z1++)
                                  for (int z2 = 0; z2 < zeta2; z2++)
                                  {
                                    acc +=
                                      cgcU3(k1, k2, kappa, rho) *
                                      cgcU4(z1, z2, zeta, eta) *
                                      cgcU2 *
                                      c1[(alpha1 * kappa1 + k1) * zeta1 + z1] *
                                      c2[(alpha2 * kappa2 + k2) * zeta2 + z2];
                                  }
                            scratch[k] = acc;
                          }

                          double s2 = 0.0;
                          for (double v : scratch) s2 += v * v;
                          if (s2 < 1e-24) continue;

                          builder.push_row(scratch.data(), *view1, i, *view2, j);
                        }
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
    
    else // (Omegas_.size() >= 2)
    {
      // Extract the final coupling
      const U3xU4::OmegaElement& T = Omegas().back();
      int kappamax = u3::Kappa(T.u3(), LL / 2);
      int zetamax = u4::Zeta(T.u4(), SS, TT);

      assert(kappamax > 0 && zetamax > 0);

      // Extract the last single-shell tensor
      const U3xU4::SingleShellTensor& t2 = Gammas().back();
      int alphamax2 = t2.rho0max() * t2.eta0max();

      // Prepare for new multi-shell tensors
      U3xU4::SingleShellTensors Gammas_new = Gammas(); // create a copy
      Gammas_new.pop_back();
      U3xU4::OmegaElements Omegas_new(Omegas().begin(), Omegas().end());
      Omegas_new.pop_back();      

      int alphamax1 = 1;
      for (const auto& G : Gammas_new) alphamax1 *= G.rho0max() * G.eta0max();
      for (const auto& O : Omegas_new) alphamax1 *= O.rhomax() * O.etamax();

      // Multiplicities (pre-decoded once outside the row loops)
      utils::NDIndex6 multis;
      multis.add_dimensions(alphamax1, alphamax2, T.rhomax(), 
                            T.etamax(), kappamax, zetamax);
      size_t n_multis = multis.cardinality();
      std::vector<std::array<size_t, 6>> multi_tbl(n_multis);
      for (size_t k = 0; k < n_multis; ++k) multis.to_multi(k, multi_tbl[k]);

      // Construct physical bases
      u3::physicalvectors pv3s1 = u3::physicalBasis(Omegas_new.back().u3()),
                          pv3s2 = u3::physicalBasis(t2.u3());

      u4::physicalvectors pv4s1 = u4::physicalBasis(Omegas_new.back().u4()),
                          pv4s2 = u4::physicalBasis(t2.u4());

      for (const auto& pv31 : pv3s1)
      {
        int lam1 = pv31.lam(), mu1 = pv31.mu(),
            kappa1 = pv31.kappa(), LL1 = 2 * pv31.L();

        for (const auto& pv32 : pv3s2)
        {
          int lam2 = pv32.lam(), mu2 = pv32.mu(),
              kappa2 = pv32.kappa(), LL2 = 2 * pv32.L();

          const auto cgcU3 = wigU3SO3db.get_U3SO3(lam1, mu1, LL1 / 2, 
                      lam2, mu2, LL2 / 2, T.lam(), T.mu(), LL / 2);

          if (cgcU3.empty()) continue;

          for (const auto& pv41 : pv4s1)
          {
            int P11 = pv41.P1(), P21 = pv41.P2(), P31 = pv41.P3(),
                zeta1 = pv41.zeta(), SS1 = pv41.SS(), TT1 = pv41.TT();

            for (const auto& pv42 : pv4s2)
            {
              int P12 = pv42.P1(), P22 = pv42.P2(), P32 = pv42.P3(), 
                  zeta2 = pv42.zeta(), SS2 = pv42.SS(), TT2 = pv42.TT();

              const auto cgcU4 = wigU4SU2SU2db.get_U4SU2SU2(
                  P11, P21, P31, SS1, TT1, P12, P22, P32, SS2, TT2,
                  T.P1(), T.P2(), T.P3(), SS, TT);

              if (cgcU4.empty()) continue;

              for (int JJ1 = LL1 + SS1; JJ1 >= abs(LL1 - SS1); JJ1 -= 2)
              {
                for (int MMJ1 = JJ1; MMJ1 >= -JJ1; MMJ1 -= 2) 
                {
                  int MMJ2 = MMJ() - MMJ1;
                    
                  for (int MMT1 = TT1; MMT1 >= -TT1; MMT1 -= 2)
                  {
                    int MMT2 = MMT() - MMT1;
                    if (abs(MMT2) > TT2) continue;
                    double cgcT = cgcs.get({TT1, TT2, TT, MMT1, MMT2, MMT()});
                    if (std::fabs(cgcT) < 1e-15) continue;

                    U3xU4::MultiShellTensor_phys 
                      t1_phys(Gammas_new, Omegas_new, MMT1, JJ1, MMJ1, labels_);

                    Expansion e1;
                    
                    for (int JJ2 = LL2 + SS2; JJ2 >= abs(LL2 - SS2); JJ2 -= 2)
                    {
                      if (u2::mult(JJ1, JJ2, JJ_) == 0) continue;
                      if (abs(MMJ2) > JJ2) continue;
                      double cgcJ = cgcs.get({JJ1, JJ2, JJ(), MMJ1, MMJ2, MMJ()});

                      double U9j = racah9.get({LL1, LL2, LL,
                                                SS1, SS2, SS,
                                                JJ1, JJ2, JJ()});

                      double cgcU2 = U9j * cgcJ * cgcT;
                      if (std::fabs(cgcU2) < 1e-15) continue;

                      if (e1.empty())
                        e1 = t1_phys.expand(LL1, SS1, TT1, db);

                      U3xU4::SingleShellTensor_phys 
                        t2_phys(t2, LL2, SS2, TT2, MMT2, JJ2, MMJ2, labels_);

                      auto view2 = db.get_view(t2_phys);

                      builder.configure(
                          static_cast<uint8_t>(n_multis),
                          static_cast<uint8_t>(e1.nops + view2->nops));

                      for (size_t i = 0; i < e1.rows(); i++)
                      {
                        const double* c1 = e1.coeff_row(i);
                        for (size_t j = 0; j < view2->rows(); j++)
                        {
                          const double* c2 = view2->coeff_row(j);
                          scratch.assign(n_multis, 0.0);

                          for (size_t k = 0; k < n_multis; k++)
                          {
                            const auto& multi = multi_tbl[k];
                            auto alpha1 = multi[0];
                            auto alpha2 = multi[1];
                            auto rho = multi[2];
                            auto eta = multi[3];
                            auto kappa = multi[4];
                            auto zeta = multi[5];

                            double acc = 0.0;
                            for (int k1 = 0; k1 < kappa1; k1++)
                              for (int k2 = 0; k2 < kappa2; k2++)
                                for (int z1 = 0; z1 < zeta1; z1++)
                                  for (int z2 = 0; z2 < zeta2; z2++)
                                  {
                                    acc +=
                                      cgcU3(k1, k2, kappa, rho) *
                                      cgcU4(z1, z2, zeta, eta) *
                                      cgcU2 *
                                      c1[(alpha1 * kappa1 + k1) * zeta1 + z1] *
                                      c2[(alpha2 * kappa2 + k2) * zeta2 + z2];
                                  }
                            scratch[k] = acc;
                          }

                          double s2 = 0.0;
                          for (double v : scratch) s2 += v * v;
                          if (s2 < 1e-24) continue;

                          builder.push_row(scratch.data(), e1, i, *view2, j);
                        }
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
    }

    return builder.finish(&labels_);
  }

  // Get two-body strength directly during expand()

  // Restores the original ordering using inverse permutation
  static std::array<int, 4>
  inverse_permutation(const std::array<int, 4>& sorted,
                      const std::vector<int>& inverse)
  {
    std::array<int, 4> restored;
    for (int i = 0; i < 4; ++i)
      restored[i] = sorted[inverse[i]];
    return restored;
  }

  std::vector<double> MultiShellTensor_phys::getStrengths(
    int LL, int SS, int TT,
    const HO::TwBME_scalar& TBME,
    const std::vector<std::vector<int>>& inverse,
    const std::vector<int>& phase,
    SSTDecomp_phys_db& db) const
  {
    auto& cgcs = utils::cgcs();
    auto& racah9 = utils::fanos();
    auto& wigU3SO3db = u3::wigU3SO3db();
    auto& wigU4SU2SU2db = u4::wigU4SU2SU2db();

    // Resolve this thread's m-scheme cache ONCE here, not on every getME call
    // (billions of them) -- a thread_local access is emulated-TLS on macOS.
    auto& mecache = HO::twbme_mscheme_cache();

    // Small per-tensor cache in front of mecache: absorbs the ~9x intra-tensor
    // quad reuse in L2/L3 instead of probing the 2.9GB global table (DRAM) each
    // time. thread_local so its buffer is reused across tensors; cleared per call
    // and released whenever sam::clear() bumps u9_cache_epoch().
    thread_local HO::TwBME_mscheme_cache_t local_cache;
    thread_local uint64_t local_cache_epoch = 0;
    if (const uint64_t ep = U3xU4::u9_cache_epoch(); ep != local_cache_epoch)
    {
      HO::TwBME_mscheme_cache_t{}.swap(local_cache);
      local_cache_epoch = ep;
    }
    else
    {
      local_cache.clear();
    }

#ifdef MEASURE_MSCHEME_REUSE
    HO::MSchemeReuseScope _reuse_scope;  // brackets this tensor's probes
#endif

#ifdef TIME_GETSTRENGTHS
    auto& _gs = g_gs[omp_get_thread_num()];
#endif

    if (Omegas().size() == 0)
    {
      // Delegate to single-shell expansion
      const U3xU4::SingleShellTensor& t = Gammas()[0];
      U3xU4::SingleShellTensor_phys
        t_phys(t, LL, SS, TT, MMT(), JJ(), MMJ(), labels_);

      return t_phys.getStrengths(TBME, db);
    }
    
    else if (Omegas().size() == 1)
    {
      // Final coupling
      const U3xU4::OmegaElement& T = Omegas()[0];
      int kappamax = u3::Kappa(T.u3(), LL / 2);
      int zetamax = u4::Zeta(T.u4(), SS, TT);

      assert(kappamax > 0 && zetamax > 0);

      std::vector<double> strengths(alphamax() * kappamax * zetamax, 0.0);

      // There are two single-shell tensors in this case
      const U3xU4::SingleShellTensor& t1 = Gammas()[0];
      int alphamax1 = t1.rho0max() * t1.eta0max();
      const U3xU4::SingleShellTensor& t2 = Gammas()[1];
      int alphamax2 = t2.rho0max() * t2.eta0max();

      // Multiplicities
      utils::NDIndex6 multis;
      multis.add_dimensions(alphamax1, alphamax2, T.rhomax(), 
                            T.etamax(), kappamax, zetamax);
      size_t n_multis = multis.cardinality();

      // Construct physical bases
      u3::physicalvectors pv3s1 = u3::physicalBasis(t1.u3()),
                          pv3s2 = u3::physicalBasis(t2.u3());

      u4::physicalvectors pv4s1 = u4::physicalBasis(t1.u4()),
                          pv4s2 = u4::physicalBasis(t2.u4());      

      for (const auto& pv31 : pv3s1)
      {
        int lam1 = pv31.lam(), mu1 = pv31.mu(),
            kappa1 = pv31.kappa(), LL1 = 2 * pv31.L();

        for (const auto& pv32 : pv3s2)
        {
          int lam2 = pv32.lam(), mu2 = pv32.mu(),
              kappa2 = pv32.kappa(), LL2 = 2 * pv32.L();

          const auto cgcU3 = wigU3SO3db.get_U3SO3(lam1, mu1, LL1 / 2, 
            lam2, mu2, LL2 / 2, T.lam(), T.mu(), LL / 2);

          if (cgcU3.empty()) continue;

          for (const auto& pv41 : pv4s1)
          {
            int P11 = pv41.P1(), P21 = pv41.P2(), P31 = pv41.P3(), 
                zeta1 = pv41.zeta(), SS1 = pv41.SS(), TT1 = pv41.TT();

            for (const auto& pv42 : pv4s2)
            {
              int P12 = pv42.P1(), P22 = pv42.P2(), P32 = pv42.P3(), 
                  zeta2 = pv42.zeta(), SS2 = pv42.SS(), TT2 = pv42.TT();

              const auto cgcU4 = wigU4SU2SU2db.get_U4SU2SU2(
                  P11, P21, P31, SS1, TT1, P12, P22, P32, SS2, TT2,
                  T.P1(), T.P2(), T.P3(), SS, TT);

              if (cgcU4.empty()) continue;

              for (int JJ1 = LL1 + SS1; JJ1 >= abs(LL1 - SS1); JJ1 -= 2)
              {
                for (int MMJ1 = JJ1; MMJ1 >= -JJ1; MMJ1 -= 2) 
                {
                  int MMJ2 = MMJ() - MMJ1;

                  for (int MMT1 = TT1; MMT1 >= -TT1; MMT1 -= 2)
                  {
                    int MMT2 = MMT() - MMT1;
                    if (abs(MMT2) > TT2) continue;
                    double cgcT = cgcs.get({TT1, TT2, TT, MMT1, MMT2, MMT()});
                    
                    U3xU4::SingleShellTensor_phys 
                      t1_phys(t1, LL1, SS1, TT1, MMT1, JJ1, MMJ1, labels_);

                    SSTDecomp_phys_db::ExpansionRef view1;
                    bool got1 = false;

                    for (int JJ2 = LL2 + SS2; JJ2 >= abs(LL2 - SS2); JJ2 -= 2)
                    {
                      if (u2::mult(JJ1, JJ2, JJ()) == 0) continue;
                      if (abs(MMJ2) > JJ2) continue;

                      double U9j = racah9.get({LL1, LL2, LL,
                                              SS1, SS2, SS,
                                              JJ1, JJ2, JJ()});

                      double cgcJ = cgcs.get({JJ1, JJ2, JJ(), MMJ1, MMJ2, MMJ()});

                      double cgcU2 = U9j * cgcJ * cgcT;

                      if (!got1)
                      {
                        view1 = db.get_view(t1_phys);
                        got1 = true;
                      }

                      U3xU4::SingleShellTensor_phys 
                        t2_phys(t2, LL2, SS2, TT2, MMT2, JJ2, MMJ2, labels_);   

                      auto view2 = db.get_view(t2_phys);

                      for (size_t i = 0; i < view1->rows(); i++)
                      {
                        const double* c1 = view1->coeff_row(i);
                        for (size_t j = 0; j < view2->rows(); j++)
                        {
                          const double* c2 = view2->coeff_row(j);

                          // Extract quantum numbers straight from the table
                          std::array<int, 4> ns, lls, jjs, mmjs, mmts;
                          int o = 0;
                          o = view1->fill_labels(i, o, ns, lls, jjs, mmjs, mmts);
                          o = view2->fill_labels(j, o, ns, lls, jjs, mmjs, mmts);
                          assert(o == 4);

                          // Get matrix elements
                          GS_ME_BEGIN;
                          double me = 0.0;
                          for (int k = 0; k < inverse.size(); k++)
                          {
                            // inverse_permutation is just restored[i]=sorted[p[i]];
                            // index the label arrays directly (no array rebuilds).
                            const auto& p = inverse[k];
                            const int i0 = p[0], i1 = p[1], i2 = p[2], i3 = p[3];

                            // me needs computing with normal ordering (slots 0,1,3,2)
                            me += phase[k] * TBME.getME(local_cache, mecache,
                              ns[i0], lls[i0], jjs[i0], mmjs[i0], mmts[i0],
                              ns[i1], lls[i1], jjs[i1], mmjs[i1], mmts[i1],
                              ns[i3], lls[i3], jjs[i3], mmjs[i3], mmts[i3],
                              ns[i2], lls[i2], jjs[i2], mmjs[i2], mmts[i2]) / 4.0;
                          }
                          GS_ME_END(inverse.size());

                          if (std::fabs(me) < 1e-10) continue;

                          GS_ACC_BEGIN;
                          for (size_t k = 0; k < n_multis; k++)
                          {
                            std::array<size_t, 6> multi;
                            multis.to_multi(k, multi);

                            auto alpha1 = multi[0];
                            auto alpha2 = multi[1];
                            auto rho = multi[2];
                            auto eta = multi[3];
                            auto kappa = multi[4];
                            auto zeta = multi[5];

                            for (int k1 = 0; k1 < kappa1; k1++)
                              for (int k2 = 0; k2 < kappa2; k2++)
                                for (int z1 = 0; z1 < zeta1; z1++)
                                  for (int z2 = 0; z2 < zeta2; z2++)
                                  {
                                    strengths[k] += me *
                                      cgcU3(k1, k2, kappa, rho) *
                                      cgcU4(z1, z2, zeta, eta) *
                                      cgcU2 *
                                      c1[(alpha1 * kappa1 + k1) * zeta1 + z1] *
                                      c2[(alpha2 * kappa2 + k2) * zeta2 + z2];
                                  }
                          }
                          GS_ACC_END;
                        }
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }

      return strengths;
    }
    
    else // (Omegas_.size() >= 2)
    {
      // Extract the final coupling
      const U3xU4::OmegaElement& T = Omegas().back();
      int kappamax = u3::Kappa(T.u3(), LL / 2);
      int zetamax = u4::Zeta(T.u4(), SS, TT);

      assert(kappamax > 0 && zetamax > 0);

      std::vector<double> strengths(alphamax() * kappamax * zetamax, 0.0);

      // Extract the last single-shell tensor
      const U3xU4::SingleShellTensor& t2 = Gammas().back();
      int alphamax2 = t2.rho0max() * t2.eta0max();

      // Prepare for new multi-shell tensors
      U3xU4::SingleShellTensors Gammas_new = Gammas(); // create a copy
      Gammas_new.pop_back();
      U3xU4::OmegaElements Omegas_new(Omegas().begin(), Omegas().end());
      Omegas_new.pop_back();      

      int alphamax1 = 1;
      for (const auto& G : Gammas_new) alphamax1 *= G.rho0max() * G.eta0max();
      for (const auto& O : Omegas_new) alphamax1 *= O.rhomax() * O.etamax();

      // Multiplicities
      utils::NDIndex6 multis;
      multis.add_dimensions(alphamax1, alphamax2, T.rhomax(), 
                            T.etamax(), kappamax, zetamax);
      size_t n_multis = multis.cardinality();

      // Construct physical bases
      u3::physicalvectors pv3s1 = u3::physicalBasis(Omegas_new.back().u3()),
                          pv3s2 = u3::physicalBasis(t2.u3());

      u4::physicalvectors pv4s1 = u4::physicalBasis(Omegas_new.back().u4()),
                          pv4s2 = u4::physicalBasis(t2.u4());

      for (const auto& pv31 : pv3s1)
      {
        int lam1 = pv31.lam(), mu1 = pv31.mu(),
            kappa1 = pv31.kappa(), LL1 = 2 * pv31.L();

        for (const auto& pv32 : pv3s2)
        {
          int lam2 = pv32.lam(), mu2 = pv32.mu(),
              kappa2 = pv32.kappa(), LL2 = 2 * pv32.L();

          const auto cgcU3 = wigU3SO3db.get_U3SO3(lam1, mu1, LL1 / 2, 
                      lam2, mu2, LL2 / 2, T.lam(), T.mu(), LL / 2);

          if (cgcU3.empty()) continue;

          for (const auto& pv41 : pv4s1)
          {
            int P11 = pv41.P1(), P21 = pv41.P2(), P31 = pv41.P3(),
                zeta1 = pv41.zeta(), SS1 = pv41.SS(), TT1 = pv41.TT();

            for (const auto& pv42 : pv4s2)
            {
              int P12 = pv42.P1(), P22 = pv42.P2(), P32 = pv42.P3(), 
                  zeta2 = pv42.zeta(), SS2 = pv42.SS(), TT2 = pv42.TT();

              const auto cgcU4 = wigU4SU2SU2db.get_U4SU2SU2(
                  P11, P21, P31, SS1, TT1, P12, P22, P32, SS2, TT2,
                  T.P1(), T.P2(), T.P3(), SS, TT);

              if (cgcU4.empty()) continue;

              for (int JJ1 = LL1 + SS1; JJ1 >= abs(LL1 - SS1); JJ1 -= 2)
              {
                for (int MMJ1 = JJ1; MMJ1 >= -JJ1; MMJ1 -= 2) 
                {
                  int MMJ2 = MMJ() - MMJ1;
                    
                  for (int MMT1 = TT1; MMT1 >= -TT1; MMT1 -= 2)
                  {
                    int MMT2 = MMT() - MMT1;
                    if (abs(MMT2) > TT2) continue;
                    double cgcT = cgcs.get({TT1, TT2, TT, MMT1, MMT2, MMT()});

                    U3xU4::MultiShellTensor_phys 
                      t1_phys(Gammas_new, Omegas_new, MMT1, JJ1, MMJ1, labels_);

                    Expansion e1;
                    
                    for (int JJ2 = LL2 + SS2; JJ2 >= abs(LL2 - SS2); JJ2 -= 2)
                    {
                      if (u2::mult(JJ1, JJ2, JJ_) == 0) continue;
                      if (abs(MMJ2) > JJ2) continue;
                      double cgcJ = cgcs.get({JJ1, JJ2, JJ(), MMJ1, MMJ2, MMJ()});

                      double U9j = racah9.get({LL1, LL2, LL,
                                                SS1, SS2, SS,
                                                JJ1, JJ2, JJ()});

                      double cgcU2 = U9j * cgcJ * cgcT;

                      if (e1.empty())
                        e1 = t1_phys.expand(LL1, SS1, TT1, db);

                      U3xU4::SingleShellTensor_phys 
                        t2_phys(t2, LL2, SS2, TT2, MMT2, JJ2, MMJ2, labels_);

                      auto view2 = db.get_view(t2_phys);

                      for (size_t i = 0; i < e1.rows(); i++)
                      {
                        const double* c1 = e1.coeff_row(i);
                        for (size_t j = 0; j < view2->rows(); j++)
                        {
                          const double* c2 = view2->coeff_row(j);

                          // Extract quantum numbers straight from the table
                          std::array<int, 4> ns, lls, jjs, mmjs, mmts;
                          int o = 0;
                          o = e1.fill_labels(i, o, ns, lls, jjs, mmjs, mmts);
                          o = view2->fill_labels(j, o, ns, lls, jjs, mmjs, mmts);
                          assert(o == 4);

                          // Get matrix elements
                          GS_ME_BEGIN;
                          double me = 0.0;
                          for (int k = 0; k < inverse.size(); k++)
                          {
                            // inverse_permutation is just restored[i]=sorted[p[i]];
                            // index the label arrays directly (no array rebuilds).
                            const auto& p = inverse[k];
                            const int i0 = p[0], i1 = p[1], i2 = p[2], i3 = p[3];

                            // me needs computing with normal ordering (slots 0,1,3,2)
                            me += phase[k] * TBME.getME(local_cache, mecache,
                              ns[i0], lls[i0], jjs[i0], mmjs[i0], mmts[i0],
                              ns[i1], lls[i1], jjs[i1], mmjs[i1], mmts[i1],
                              ns[i3], lls[i3], jjs[i3], mmjs[i3], mmts[i3],
                              ns[i2], lls[i2], jjs[i2], mmjs[i2], mmts[i2]) / 4.0;
                          }
                          GS_ME_END(inverse.size());

                          if (std::fabs(me) < 1e-10) continue;

                          GS_ACC_BEGIN;
                          for (size_t k = 0; k < n_multis; k++)
                          {
                            std::array<size_t, 6> multi;
                            multis.to_multi(k, multi);

                            auto alpha1 = multi[0];
                            auto alpha2 = multi[1];
                            auto rho = multi[2];
                            auto eta = multi[3];
                            auto kappa = multi[4];
                            auto zeta = multi[5];

                            for (int k1 = 0; k1 < kappa1; k1++)
                              for (int k2 = 0; k2 < kappa2; k2++)
                                for (int z1 = 0; z1 < zeta1; z1++)
                                  for (int z2 = 0; z2 < zeta2; z2++)
                                  {
                                    strengths[k] += me *
                                      cgcU3(k1, k2, kappa, rho) *
                                      cgcU4(z1, z2, zeta, eta) *
                                      cgcU2 *
                                      c1[(alpha1 * kappa1 + k1) * zeta1 + z1] *
                                      c2[(alpha2 * kappa2 + k2) * zeta2 + z2];
                                  }
                          }
                          GS_ACC_END;
                        }
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }

      return strengths;
    }
  }

  std::vector<double> MultiShellTensor_phys::getStrengths(
    int LL, int SS, int TT,
    const HO::TwBME_general& TBME,
    const std::vector<std::vector<int>>& inverse,
    const std::vector<int>& phase,
    SSTDecomp_phys_db& db) const
  {
    auto& cgcs = utils::cgcs();
    auto& racah9 = utils::fanos();
    auto& wigU3SO3db = u3::wigU3SO3db();
    auto& wigU4SU2SU2db = u4::wigU4SU2SU2db();

    // Resolve this thread's m-scheme cache ONCE here, not on every getME call
    // (billions of them) -- a thread_local access is emulated-TLS on macOS.
    auto& mecache = HO::twbme_mscheme_cache();

    // Small per-tensor cache in front of mecache: absorbs the ~9x intra-tensor
    // quad reuse in L2/L3 instead of probing the 2.9GB global table (DRAM) each
    // time. thread_local so its buffer is reused across tensors; cleared per call
    // and released whenever sam::clear() bumps u9_cache_epoch().
    thread_local HO::TwBME_mscheme_cache_t local_cache;
    thread_local uint64_t local_cache_epoch = 0;
    if (const uint64_t ep = U3xU4::u9_cache_epoch(); ep != local_cache_epoch)
    {
      HO::TwBME_mscheme_cache_t{}.swap(local_cache);
      local_cache_epoch = ep;
    }
    else
    {
      local_cache.clear();
    }

#ifdef MEASURE_MSCHEME_REUSE
    HO::MSchemeReuseScope _reuse_scope;  // brackets this tensor's probes
#endif

#ifdef TIME_GETSTRENGTHS
    auto& _gs = g_gs[omp_get_thread_num()];
#endif

    if (Omegas().size() == 0)
    {
      // Delegate to single-shell expansion
      const U3xU4::SingleShellTensor& t = Gammas()[0];
      U3xU4::SingleShellTensor_phys
        t_phys(t, LL, SS, TT, MMT(), JJ(), MMJ(), labels_);

      return t_phys.getStrengths(TBME, db);
    }
    
    else if (Omegas().size() == 1)
    {
      // Final coupling
      const U3xU4::OmegaElement& T = Omegas()[0];
      int kappamax = u3::Kappa(T.u3(), LL / 2);
      int zetamax = u4::Zeta(T.u4(), SS, TT);

      assert(kappamax > 0 && zetamax > 0);

      std::vector<double> strengths(alphamax() * kappamax * zetamax, 0.0);

      // There are two single-shell tensors in this case
      const U3xU4::SingleShellTensor& t1 = Gammas()[0];
      int alphamax1 = t1.rho0max() * t1.eta0max();
      const U3xU4::SingleShellTensor& t2 = Gammas()[1];
      int alphamax2 = t2.rho0max() * t2.eta0max();

      // Multiplicities
      utils::NDIndex6 multis;
      multis.add_dimensions(alphamax1, alphamax2, T.rhomax(), 
                            T.etamax(), kappamax, zetamax);
      size_t n_multis = multis.cardinality();

      // Construct physical bases
      u3::physicalvectors pv3s1 = u3::physicalBasis(t1.u3()),
                          pv3s2 = u3::physicalBasis(t2.u3());

      u4::physicalvectors pv4s1 = u4::physicalBasis(t1.u4()),
                          pv4s2 = u4::physicalBasis(t2.u4());      

      for (const auto& pv31 : pv3s1)
      {
        int lam1 = pv31.lam(), mu1 = pv31.mu(),
            kappa1 = pv31.kappa(), LL1 = 2 * pv31.L();

        for (const auto& pv32 : pv3s2)
        {
          int lam2 = pv32.lam(), mu2 = pv32.mu(),
              kappa2 = pv32.kappa(), LL2 = 2 * pv32.L();

          const auto cgcU3 = wigU3SO3db.get_U3SO3(lam1, mu1, LL1 / 2, 
            lam2, mu2, LL2 / 2, T.lam(), T.mu(), LL / 2);

          if (cgcU3.empty()) continue;

          for (const auto& pv41 : pv4s1)
          {
            int P11 = pv41.P1(), P21 = pv41.P2(), P31 = pv41.P3(), 
                zeta1 = pv41.zeta(), SS1 = pv41.SS(), TT1 = pv41.TT();

            for (const auto& pv42 : pv4s2)
            {
              int P12 = pv42.P1(), P22 = pv42.P2(), P32 = pv42.P3(), 
                  zeta2 = pv42.zeta(), SS2 = pv42.SS(), TT2 = pv42.TT();

              const auto cgcU4 = wigU4SU2SU2db.get_U4SU2SU2(
                  P11, P21, P31, SS1, TT1, P12, P22, P32, SS2, TT2,
                  T.P1(), T.P2(), T.P3(), SS, TT);

              if (cgcU4.empty()) continue;

              for (int JJ1 = LL1 + SS1; JJ1 >= abs(LL1 - SS1); JJ1 -= 2)
              {
                for (int MMJ1 = JJ1; MMJ1 >= -JJ1; MMJ1 -= 2) 
                {
                  int MMJ2 = MMJ() - MMJ1;

                  for (int MMT1 = TT1; MMT1 >= -TT1; MMT1 -= 2)
                  {
                    int MMT2 = MMT() - MMT1;
                    if (abs(MMT2) > TT2) continue;
                    double cgcT = cgcs.get({TT1, TT2, TT, MMT1, MMT2, MMT()});
                    
                    U3xU4::SingleShellTensor_phys 
                      t1_phys(t1, LL1, SS1, TT1, MMT1, JJ1, MMJ1, labels_);

                    SSTDecomp_phys_db::ExpansionRef view1;
                    bool got1 = false;

                    for (int JJ2 = LL2 + SS2; JJ2 >= abs(LL2 - SS2); JJ2 -= 2)
                    {
                      if (u2::mult(JJ1, JJ2, JJ()) == 0) continue;
                      if (abs(MMJ2) > JJ2) continue;

                      double U9j = racah9.get({LL1, LL2, LL,
                                              SS1, SS2, SS,
                                              JJ1, JJ2, JJ()});

                      double cgcJ = cgcs.get({JJ1, JJ2, JJ(), MMJ1, MMJ2, MMJ()});

                      double cgcU2 = U9j * cgcJ * cgcT;

                      if (!got1)
                      {
                        view1 = db.get_view(t1_phys);
                        got1 = true;
                      }

                      U3xU4::SingleShellTensor_phys 
                        t2_phys(t2, LL2, SS2, TT2, MMT2, JJ2, MMJ2, labels_);   

                      auto view2 = db.get_view(t2_phys);

                      for (size_t i = 0; i < view1->rows(); i++)
                      {
                        const double* c1 = view1->coeff_row(i);
                        for (size_t j = 0; j < view2->rows(); j++)
                        {
                          const double* c2 = view2->coeff_row(j);

                          // Extract quantum numbers straight from the table
                          std::array<int, 4> ns, lls, jjs, mmjs, mmts;
                          int o = 0;
                          o = view1->fill_labels(i, o, ns, lls, jjs, mmjs, mmts);
                          o = view2->fill_labels(j, o, ns, lls, jjs, mmjs, mmts);
                          assert(o == 4);

                          // Get matrix elements
                          GS_ME_BEGIN;
                          double me = 0.0;
                          for (int k = 0; k < inverse.size(); k++)
                          {
                            // inverse_permutation is just restored[i]=sorted[p[i]];
                            // index the label arrays directly (no array rebuilds).
                            const auto& p = inverse[k];
                            const int i0 = p[0], i1 = p[1], i2 = p[2], i3 = p[3];

                            // me needs computing with normal ordering (slots 0,1,3,2)
                            me += phase[k] * TBME.getME(local_cache, mecache,
                              ns[i0], lls[i0], jjs[i0], mmjs[i0], mmts[i0],
                              ns[i1], lls[i1], jjs[i1], mmjs[i1], mmts[i1],
                              ns[i3], lls[i3], jjs[i3], mmjs[i3], mmts[i3],
                              ns[i2], lls[i2], jjs[i2], mmjs[i2], mmts[i2]) / 4.0;
                          }
                          GS_ME_END(inverse.size());

                          if (std::fabs(me) < 1e-10) continue;

                          GS_ACC_BEGIN;
                          for (size_t k = 0; k < n_multis; k++)
                          {
                            std::array<size_t, 6> multi;
                            multis.to_multi(k, multi);

                            auto alpha1 = multi[0];
                            auto alpha2 = multi[1];
                            auto rho = multi[2];
                            auto eta = multi[3];
                            auto kappa = multi[4];
                            auto zeta = multi[5];

                            for (int k1 = 0; k1 < kappa1; k1++)
                              for (int k2 = 0; k2 < kappa2; k2++)
                                for (int z1 = 0; z1 < zeta1; z1++)
                                  for (int z2 = 0; z2 < zeta2; z2++)
                                  {
                                    strengths[k] += me *
                                      cgcU3(k1, k2, kappa, rho) *
                                      cgcU4(z1, z2, zeta, eta) *
                                      cgcU2 *
                                      c1[(alpha1 * kappa1 + k1) * zeta1 + z1] *
                                      c2[(alpha2 * kappa2 + k2) * zeta2 + z2];
                                  }
                          }
                          GS_ACC_END;
                        }
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }

      return strengths;
    }
    
    else // (Omegas_.size() >= 2)
    {
      // Extract the final coupling
      const U3xU4::OmegaElement& T = Omegas().back();
      int kappamax = u3::Kappa(T.u3(), LL / 2);
      int zetamax = u4::Zeta(T.u4(), SS, TT);

      assert(kappamax > 0 && zetamax > 0);

      std::vector<double> strengths(alphamax() * kappamax * zetamax, 0.0);

      // Extract the last single-shell tensor
      const U3xU4::SingleShellTensor& t2 = Gammas().back();
      int alphamax2 = t2.rho0max() * t2.eta0max();

      // Prepare for new multi-shell tensors
      U3xU4::SingleShellTensors Gammas_new = Gammas(); // create a copy
      Gammas_new.pop_back();
      U3xU4::OmegaElements Omegas_new(Omegas().begin(), Omegas().end());
      Omegas_new.pop_back();      

      int alphamax1 = 1;
      for (const auto& G : Gammas_new) alphamax1 *= G.rho0max() * G.eta0max();
      for (const auto& O : Omegas_new) alphamax1 *= O.rhomax() * O.etamax();

      // Multiplicities
      utils::NDIndex6 multis;
      multis.add_dimensions(alphamax1, alphamax2, T.rhomax(), 
                            T.etamax(), kappamax, zetamax);
      size_t n_multis = multis.cardinality();

      // Construct physical bases
      u3::physicalvectors pv3s1 = u3::physicalBasis(Omegas_new.back().u3()),
                          pv3s2 = u3::physicalBasis(t2.u3());

      u4::physicalvectors pv4s1 = u4::physicalBasis(Omegas_new.back().u4()),
                          pv4s2 = u4::physicalBasis(t2.u4());

      for (const auto& pv31 : pv3s1)
      {
        int lam1 = pv31.lam(), mu1 = pv31.mu(),
            kappa1 = pv31.kappa(), LL1 = 2 * pv31.L();

        for (const auto& pv32 : pv3s2)
        {
          int lam2 = pv32.lam(), mu2 = pv32.mu(),
              kappa2 = pv32.kappa(), LL2 = 2 * pv32.L();

          const auto cgcU3 = wigU3SO3db.get_U3SO3(lam1, mu1, LL1 / 2, 
                      lam2, mu2, LL2 / 2, T.lam(), T.mu(), LL / 2);

          if (cgcU3.empty()) continue;

          for (const auto& pv41 : pv4s1)
          {
            int P11 = pv41.P1(), P21 = pv41.P2(), P31 = pv41.P3(),
                zeta1 = pv41.zeta(), SS1 = pv41.SS(), TT1 = pv41.TT();

            for (const auto& pv42 : pv4s2)
            {
              int P12 = pv42.P1(), P22 = pv42.P2(), P32 = pv42.P3(), 
                  zeta2 = pv42.zeta(), SS2 = pv42.SS(), TT2 = pv42.TT();

              const auto cgcU4 = wigU4SU2SU2db.get_U4SU2SU2(
                  P11, P21, P31, SS1, TT1, P12, P22, P32, SS2, TT2,
                  T.P1(), T.P2(), T.P3(), SS, TT);

              if (cgcU4.empty()) continue;

              for (int JJ1 = LL1 + SS1; JJ1 >= abs(LL1 - SS1); JJ1 -= 2)
              {
                for (int MMJ1 = JJ1; MMJ1 >= -JJ1; MMJ1 -= 2) 
                {
                  int MMJ2 = MMJ() - MMJ1;
                    
                  for (int MMT1 = TT1; MMT1 >= -TT1; MMT1 -= 2)
                  {
                    int MMT2 = MMT() - MMT1;
                    if (abs(MMT2) > TT2) continue;
                    double cgcT = cgcs.get({TT1, TT2, TT, MMT1, MMT2, MMT()});

                    U3xU4::MultiShellTensor_phys 
                      t1_phys(Gammas_new, Omegas_new, MMT1, JJ1, MMJ1, labels_);

                    Expansion e1;
                    
                    for (int JJ2 = LL2 + SS2; JJ2 >= abs(LL2 - SS2); JJ2 -= 2)
                    {
                      if (u2::mult(JJ1, JJ2, JJ_) == 0) continue;
                      if (abs(MMJ2) > JJ2) continue;
                      double cgcJ = cgcs.get({JJ1, JJ2, JJ(), MMJ1, MMJ2, MMJ()});

                      double U9j = racah9.get({LL1, LL2, LL,
                                                SS1, SS2, SS,
                                                JJ1, JJ2, JJ()});

                      double cgcU2 = U9j * cgcJ * cgcT;

                      if (e1.empty())
                        e1 = t1_phys.expand(LL1, SS1, TT1, db);

                      U3xU4::SingleShellTensor_phys 
                        t2_phys(t2, LL2, SS2, TT2, MMT2, JJ2, MMJ2, labels_);

                      auto view2 = db.get_view(t2_phys);

                      for (size_t i = 0; i < e1.rows(); i++)
                      {
                        const double* c1 = e1.coeff_row(i);
                        for (size_t j = 0; j < view2->rows(); j++)
                        {
                          const double* c2 = view2->coeff_row(j);

                          // Extract quantum numbers straight from the table
                          std::array<int, 4> ns, lls, jjs, mmjs, mmts;
                          int o = 0;
                          o = e1.fill_labels(i, o, ns, lls, jjs, mmjs, mmts);
                          o = view2->fill_labels(j, o, ns, lls, jjs, mmjs, mmts);
                          assert(o == 4);

                          // Get matrix elements
                          GS_ME_BEGIN;
                          double me = 0.0;
                          for (int k = 0; k < inverse.size(); k++)
                          {
                            // inverse_permutation is just restored[i]=sorted[p[i]];
                            // index the label arrays directly (no array rebuilds).
                            const auto& p = inverse[k];
                            const int i0 = p[0], i1 = p[1], i2 = p[2], i3 = p[3];

                            // me needs computing with normal ordering (slots 0,1,3,2)
                            me += phase[k] * TBME.getME(local_cache, mecache,
                              ns[i0], lls[i0], jjs[i0], mmjs[i0], mmts[i0],
                              ns[i1], lls[i1], jjs[i1], mmjs[i1], mmts[i1],
                              ns[i3], lls[i3], jjs[i3], mmjs[i3], mmts[i3],
                              ns[i2], lls[i2], jjs[i2], mmjs[i2], mmts[i2]) / 4.0;
                          }
                          GS_ME_END(inverse.size());

                          if (std::fabs(me) < 1e-10) continue;

                          GS_ACC_BEGIN;
                          for (size_t k = 0; k < n_multis; k++)
                          {
                            std::array<size_t, 6> multi;
                            multis.to_multi(k, multi);

                            auto alpha1 = multi[0];
                            auto alpha2 = multi[1];
                            auto rho = multi[2];
                            auto eta = multi[3];
                            auto kappa = multi[4];
                            auto zeta = multi[5];

                            for (int k1 = 0; k1 < kappa1; k1++)
                              for (int k2 = 0; k2 < kappa2; k2++)
                                for (int z1 = 0; z1 < zeta1; z1++)
                                  for (int z2 = 0; z2 < zeta2; z2++)
                                  {
                                    strengths[k] += me *
                                      cgcU3(k1, k2, kappa, rho) *
                                      cgcU4(z1, z2, zeta, eta) *
                                      cgcU2 *
                                      c1[(alpha1 * kappa1 + k1) * zeta1 + z1] *
                                      c2[(alpha2 * kappa2 + k2) * zeta2 + z2];
                                  }
                          }
                          GS_ACC_END;
                        }
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }

      return strengths;
    }
  }

} // namespace U3xU4
