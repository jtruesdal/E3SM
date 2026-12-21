/********************************************************************************
 * HOMMEXX 1.0: Copyright of Sandia Corporation
 * This software is released under the BSD license
 * See the file 'COPYRIGHT' in the HOMMEXX/src/share/cxx directory
 *******************************************************************************/

#include "Context.hpp"
#include "Elements.hpp"
#include "TimeLevel.hpp"
#include "SimulationParams.hpp"
#include "CamForcing.hpp"
#include "Diagnostics.hpp"
#include "ComposeTransport.hpp"
#include "profiling.hpp"
#ifdef HOMMEXX_BFB_TESTING
#include "Tracers.hpp"
#include "mpi/Comm.hpp"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include <tuple>
#endif

namespace Homme
{

void prim_advance_exp (TimeLevel& tl, const Real dt, const bool compute_diagnostics);
void prim_advec_tracers_observe_velocity (const int step);
void prim_advec_tracers_remap (const Real);
void vertical_remap (const Real);

static void set_tracer_transport_derived_values (
  const SimulationParams& params, const Elements& elements, const TimeLevel& tl)
{
  // ===============
  // initialize mean flux accumulation variables and save some variables at n0
  // for use by advection
  // ===============
  GPTLstart("tl-s deep_copy+derived_dp");
  {
    const auto eta_dot_dpdn = elements.m_derived.m_eta_dot_dpdn;
    const auto derived_vn0 = elements.m_derived.m_vn0;
    const auto omega_p = elements.m_derived.m_omega_p;
    const auto derived_dpdiss_ave = elements.m_derived.m_dpdiss_ave;
    const auto derived_dpdiss_biharmonic = elements.m_derived.m_dpdiss_biharmonic;
    const auto derived_dp = elements.m_derived.m_dp;
    const auto dp3d = elements.m_state.m_dp3d;
    const auto vstar = elements.m_derived.m_vstar;
    const auto v = elements.m_state.m_v;
    const auto n0 = tl.n0;
    Kokkos::parallel_for(Kokkos::RangePolicy<ExecSpace> (0,elements.num_elems()*NP*NP*NUM_LEV),
                         KOKKOS_LAMBDA(const int idx) {
      const int ie   = ((idx / NUM_LEV) / NP) / NP;
      const int igp  = ((idx / NUM_LEV) / NP) % NP;
      const int jgp  =  (idx / NUM_LEV) % NP;
      const int ilev =   idx % NUM_LEV;
      eta_dot_dpdn(ie,igp,jgp,ilev) = 0;
      derived_vn0(ie,0,igp,jgp,ilev) = 0;
      derived_vn0(ie,1,igp,jgp,ilev) = 0;
      omega_p(ie,igp,jgp,ilev) = 0;
      if (params.nu_p>0) {
        derived_dpdiss_ave(ie,igp,jgp,ilev) = 0;
        derived_dpdiss_biharmonic(ie,igp,jgp,ilev) = 0;
      }
      derived_dp(ie,igp,jgp,ilev) = dp3d(ie,n0,igp,jgp,ilev);
      if (params.transport_alg > 0) {
        vstar(ie,0,igp,jgp,ilev) = v(ie,n0,0,igp,jgp,ilev);
        vstar(ie,1,igp,jgp,ilev) = v(ie,n0,1,igp,jgp,ilev);
      }
    });
  }
  Kokkos::fence();
  GPTLstop("tl-s deep_copy+derived_dp");  
}

void prim_step (const Real dt, const bool compute_diagnostics)
{
  GPTLstart("tl-s prim_step");
  // Get control and simulation params
  SimulationParams& params = Context::singleton().get<SimulationParams>();
  assert(params.params_set);

  // Get the elements structure
  Elements& elements = Context::singleton().get<Elements>();

  // Get the time level info
  TimeLevel& tl = Context::singleton().get<TimeLevel>();

  set_tracer_transport_derived_values(params, elements, tl);

  // ===============
  // Dynamical Step
  // ===============
  GPTLstart("tl-s prim_advance_exp-loop");
  prim_advance_exp(tl,dt,compute_diagnostics);
  tl.tevolve += dt;
  for (int n=1; n<params.dt_tracer_factor; ++n) {
    tl.update_dynamics_levels(UpdateType::LEAPFROG);
    prim_advance_exp(tl,dt,false);
    tl.tevolve += dt;
  }
  GPTLstop("tl-s prim_advance_exp-loop");

  // ===============
  // Tracer Advection.
  // in addition, this routine will apply the DSS to:
  //        derived%eta_dot_dpdn    =  mean vertical velocity (used for remap below)
  //        derived%omega           =
  // Tracers are always vertically lagrangian.
  // For rsplit=0:
  //   if tracer scheme needs v on lagrangian levels it has to vertically interpolate
  //   if tracer scheme needs dp3d, it needs to derive it from ps_v
  // ===============
  // Advect tracers if their count is > 0.
  // not be advected.  This will be cleaned up when the physgrid is merged into CAM trunk
  // Currently advecting all species
  GPTLstart("tl-s prim_advec_tracers_remap");
  if (params.qsize>0) {
    prim_advec_tracers_remap(dt*params.dt_tracer_factor);
  }
  GPTLstop("tl-s prim_advec_tracers_remap");
  GPTLstop("tl-s prim_step");
}

#ifdef HOMMEXX_BFB_TESTING
// BFB testing (StormSPEED): exact fingerprint of every tracer's qdp (all elements,
// both qdp time levels) at stages of the step, appended by rank 0 to bfb_hxx.log in
// the run directory as "BFBHASH <stage> <call> q1=<hex> ...".  Same fold as CAM's
// bfb_hash_mod (rotate 7, xor; -0.0 counted as +0.0; MPI_BXOR over ranks), so a CPU
// and a GPU run can be compared stage by stage inside the dycore step.
// Run-time debugging, read once from 'bfb_hash_debug' in the run directory (the same
// control file as CAM's bfb_hash_mod; unknown lines are ignored by each side):
//   hxxranks                                  -> also "BFBRANK <stage> <call> q<iq> <rank> <hex>"
//   hxxdump <stage> <call> <rank> <iq>        -> that rank writes every (ie,i,j,k) of tracer iq's
//      qdp and of dp3d (time levels np1_qdp, np1) to bfb_hxxdump.<stage>.<call>.r<rank>.q<iq>.txt
namespace {
struct BfbHxxDebug {
  bool read = false, ranks = false;
  struct Dump { std::string stage; int call, rank, iq; };
  std::vector<Dump> dumps;
};
BfbHxxDebug& bfb_hxx_debug () {
  static BfbHxxDebug d;
  if (!d.read) {
    d.read = true;
    std::FILE* f = std::fopen("bfb_hash_debug", "r");
    if (f) {
      char line[512];
      while (std::fgets(line, sizeof line, f)) {
        char w1[64] = "", st[64] = "";
        int c, r, q;
        if (std::sscanf(line, "%63s", w1) != 1) continue;
        if (std::strcmp(w1, "hxxranks") == 0) d.ranks = true;
        else if (std::strcmp(w1, "hxxdump") == 0 &&
                 std::sscanf(line, "%63s %63s %d %d %d", w1, st, &c, &r, &q) == 5)
          d.dumps.push_back({st, c, r, q});
      }
      std::fclose(f);
    }
  }
  return d;
}
} // anonymous namespace

void bfb_hash_qdp (const char* stage) {
  // Opt-in: only with 'stages', 'hxxranks' or 'hxxdump' in bfb_hash_debug.
  {
    static int on = -1;
    if (on < 0) {
      on = 0;
      std::FILE* cf = std::fopen("bfb_hash_debug", "r");
      if (cf) {
        char line[512];
        while (std::fgets(line, sizeof line, cf)) {
          char w1[64] = "";
          if (std::sscanf(line, "%63s", w1) == 1 &&
              (std::strcmp(w1, "stages") == 0 || std::strcmp(w1, "hxxranks") == 0 ||
               std::strcmp(w1, "hxxdump") == 0)) on = 1;
        }
        std::fclose(cf);
      }
    }
    if (!on) return;
  }
  static std::map<std::string,int> ncall;
  const int call = ++ncall[stage];
  const auto& params = Context::singleton().get<SimulationParams>();
  auto& tracers = Context::singleton().get<Tracers>();
  const auto& comm = Context::singleton().get<Comm>();
  const auto& dbg = bfb_hxx_debug();
  Kokkos::fence();
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), tracers.qdp);
  const int nq = params.qsize;
  const int n = NP*NP*NUM_LEV*VECTOR_SIZE;
  std::vector<std::uint64_t> hq(nq, 1469598103934665603ULL);
  for (int ie = 0; ie < (int)h.extent(0); ++ie)
    for (int itl = 0; itl < Q_NUM_TIME_LEVELS; ++itl)
      for (int iq = 0; iq < nq; ++iq) {
        const Real* p = reinterpret_cast<const Real*>(&h(ie,itl,iq,0,0,0));
        std::uint64_t x = hq[iq];
        for (int i = 0; i < n; ++i) {
          std::uint64_t b;
          std::memcpy(&b, &p[i], sizeof b);
          if (b == 0x8000000000000000ULL) b = 0;   // -0.0 as +0.0
          x = ((x << 7) | (x >> 57)) ^ b;
        }
        hq[iq] = x;
      }
  // Column dumps requested for this stage/call/rank
  for (const auto& dd : dbg.dumps) {
    if (dd.stage != stage || dd.call != call || dd.rank != comm.rank() ||
        dd.iq < 1 || dd.iq > nq) continue;
    const auto& tl = Context::singleton().get<TimeLevel>();
    auto& state = Context::singleton().get<ElementsState>();
    auto dp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), state.m_dp3d);
    char fn[256];
    std::snprintf(fn, sizeof fn, "bfb_hxxdump.%s.%d.r%d.q%d.txt", stage, call, comm.rank(), dd.iq);
    std::FILE* f = std::fopen(fn, "w");
    if (!f) continue;
    std::fprintf(f, "# ie i j k  qdp_bits qdp  dp3d_bits dp3d   (qdp level %d, dp3d level %d)\n",
                 tl.np1_qdp, tl.np1);
    for (int ie = 0; ie < (int)h.extent(0); ++ie)
      for (int i = 0; i < NP; ++i)
        for (int j = 0; j < NP; ++j)
          for (int k = 0; k < NUM_PHYSICAL_LEV; ++k) {
            const Real q = h(ie,tl.np1_qdp,dd.iq-1,i,j,k/VECTOR_SIZE)[k%VECTOR_SIZE];
            const Real d = dp(ie,tl.np1,i,j,k/VECTOR_SIZE)[k%VECTOR_SIZE];
            std::uint64_t bq, bd;
            std::memcpy(&bq, &q, sizeof bq);
            std::memcpy(&bd, &d, sizeof bd);
            std::fprintf(f, "%d %d %d %d %016llX %.17e %016llX %.17e\n", ie, i, j, k,
                         (unsigned long long)bq, q, (unsigned long long)bd, d);
          }
    std::fclose(f);
  }
  std::vector<std::uint64_t> hall;
  if (dbg.ranks) hall.resize((size_t)nq*comm.size());
  MPI_Allreduce(MPI_IN_PLACE, hq.data(), nq, MPI_UINT64_T, MPI_BXOR, comm.mpi_comm());
  if (dbg.ranks) {
    std::vector<std::uint64_t> mine(nq);
    // recompute this rank's own hashes: hq now holds the global xor, so redo locally
    for (int iq = 0; iq < nq; ++iq) mine[iq] = 1469598103934665603ULL;
    for (int ie = 0; ie < (int)h.extent(0); ++ie)
      for (int itl = 0; itl < Q_NUM_TIME_LEVELS; ++itl)
        for (int iq = 0; iq < nq; ++iq) {
          const Real* p = reinterpret_cast<const Real*>(&h(ie,itl,iq,0,0,0));
          std::uint64_t x = mine[iq];
          for (int i = 0; i < n; ++i) {
            std::uint64_t b;
            std::memcpy(&b, &p[i], sizeof b);
            if (b == 0x8000000000000000ULL) b = 0;
            x = ((x << 7) | (x >> 57)) ^ b;
          }
          mine[iq] = x;
        }
    MPI_Gather(mine.data(), nq, MPI_UINT64_T, hall.data(), nq, MPI_UINT64_T, 0, comm.mpi_comm());
  }
  if (comm.root()) {
    std::FILE* f = std::fopen("bfb_hxx.log", "a");
    if (f) {
      std::fprintf(f, "BFBHASH %s %d", stage, call);
      for (int iq = 0; iq < nq; ++iq)
        std::fprintf(f, " q%d=%016llX", iq+1, (unsigned long long)hq[iq]);
      std::fprintf(f, "\n");
      if (dbg.ranks)
        for (int iq = 0; iq < nq; ++iq)
          for (int r = 0; r < comm.size(); ++r)
            std::fprintf(f, "BFBRANK %s %d q%d %d %016llX\n", stage, call, iq+1, r,
                         (unsigned long long)hall[(size_t)r*nq+iq]);
      std::fclose(f);
    }
  }
}
// Stage fingerprints of the whole dycore state, matching the Fortran theta-l's
// bfb_stage_hash_mod (same stage names, fields and order-independent fold, written to
// bfb_stage.log), so a Fortran and a C++ run can be compared stage by stage.
extern "C" void homme_bfb_stage_fold_acc (std::uint64_t* acc, const double* a, long n);
template <typename V>
static void bfb_stage_fold_view (const V& v, std::uint64_t& acc) {
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), v);
  const long n = (long)(h.span()*sizeof(typename decltype(h)::value_type)/sizeof(double));
  homme_bfb_stage_fold_acc(&acc, reinterpret_cast<const double*>(h.data()), n);
}
void bfb_stage_state (const char* stage) {
  // Opt-in, as the Fortran: only when bfb_hash_debug has a 'stages' (or 'stagedump') line.
  {
    static int on = -1;
    if (on < 0) {
      on = 0;
      std::FILE* cf = std::fopen("bfb_hash_debug", "r");
      if (cf) {
        char line[512];
        while (std::fgets(line, sizeof line, cf)) {
          char w1[64] = "";
          if (std::sscanf(line, "%63s", w1) == 1 &&
              (std::strcmp(w1, "stages") == 0 || std::strcmp(w1, "stagedump") == 0)) on = 1;
        }
        std::fclose(cf);
      }
    }
    if (!on) return;
  }
  // One fingerprint per field and time level (name@level, 1-based), as the Fortran.
  static std::map<std::string,int> ncall;
  const int call = ++ncall[stage];
  const auto& params = Context::singleton().get<SimulationParams>();
  auto& tracers = Context::singleton().get<Tracers>();
  auto& state = Context::singleton().get<ElementsState>();
  const auto& tl = Context::singleton().get<TimeLevel>();
  const auto& comm = Context::singleton().get<Comm>();
  Kokkos::fence();
  const int nq = params.qsize, ntl = NUM_TIME_LEVELS;
  std::vector<std::uint64_t> acc(6*ntl + 2*nq, 0);
  auto per_tl = [&] (const auto& v, const int f, const long blk) {
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), v);
    for (int ie = 0; ie < (int)h.extent(0); ++ie)
      for (int itl = 0; itl < ntl; ++itl)
        homme_bfb_stage_fold_acc(&acc[f*ntl+itl], reinterpret_cast<const double*>(&h(ie,itl,0,0,0)), blk);
  };
  {
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), state.m_v);
    for (int ie = 0; ie < (int)h.extent(0); ++ie)
      for (int itl = 0; itl < ntl; ++itl)
        homme_bfb_stage_fold_acc(&acc[0*ntl+itl], reinterpret_cast<const double*>(&h(ie,itl,0,0,0,0)),
                                 (long)2*NP*NP*NUM_LEV*VECTOR_SIZE);
  }
  per_tl(state.m_w_i,       1, (long)NP*NP*NUM_LEV_P*VECTOR_SIZE);
  per_tl(state.m_vtheta_dp, 2, (long)NP*NP*NUM_LEV*VECTOR_SIZE);
  per_tl(state.m_phinh_i,   3, (long)NP*NP*NUM_LEV_P*VECTOR_SIZE);
  per_tl(state.m_dp3d,      4, (long)NP*NP*NUM_LEV*VECTOR_SIZE);
  {
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), state.m_ps_v);
    for (int ie = 0; ie < (int)h.extent(0); ++ie)
      for (int itl = 0; itl < ntl; ++itl)
        homme_bfb_stage_fold_acc(&acc[5*ntl+itl], &h(ie,itl,0,0), (long)NP*NP);
  }
  auto q = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), tracers.qdp);
  const long nblk = NP*NP*NUM_LEV*VECTOR_SIZE;
  for (int ie = 0; ie < (int)q.extent(0); ++ie)
    for (int itl = 0; itl < Q_NUM_TIME_LEVELS; ++itl)
      for (int iq = 0; iq < nq; ++iq)
        homme_bfb_stage_fold_acc(&acc[6*ntl+2*iq+itl], reinterpret_cast<const double*>(&q(ie,itl,iq,0,0,0)), nblk);
  MPI_Allreduce(MPI_IN_PLACE, acc.data(), (int)acc.size(), MPI_UINT64_T, MPI_BXOR, comm.mpi_comm());
  if (comm.root()) {
    std::FILE* f = std::fopen("bfb_stage.log", "a");
    if (f) {
      static const char* fn[6] = {"v", "w", "th", "phi", "dp", "ps"};
      std::fprintf(f, "BFBSTAGE %s %d n0=%d np1=%d n0q=%d np1q=%d", stage, call,
                   tl.n0+1, tl.np1+1, tl.n0_qdp+1, tl.np1_qdp+1);
      for (int k = 0; k < 6; ++k)
        for (int itl = 0; itl < ntl; ++itl)
          std::fprintf(f, " %s@%d=%016llX", fn[k], itl+1, (unsigned long long)acc[k*ntl+itl]);
      for (int iq = 0; iq < nq; ++iq)
        for (int itl = 0; itl < 2; ++itl)
          std::fprintf(f, " q%d@%d=%016llX", iq+1, itl+1, (unsigned long long)acc[6*ntl+2*iq+itl]);
      std::fprintf(f, "\n");
      std::fclose(f);
    }
  }
  // 'stagedump <stage> <call> <rank> <ie>' (ie 1-based), as the Fortran: one element's
  // state at n0, nm1, np1 in Fortran indexing (i = jgp+1, j = igp+1, k = lev+1).
  {
    static bool read_done = false;
    static std::vector<std::tuple<std::string,int,int,int>> dumps;
    if (!read_done) {
      read_done = true;
      std::FILE* cf = std::fopen("bfb_hash_debug", "r");
      if (cf) {
        char line[512];
        while (std::fgets(line, sizeof line, cf)) {
          char w1[64] = "", st2[64] = ""; int c, r, e;
          if (std::sscanf(line, "%63s %63s %d %d %d", w1, st2, &c, &r, &e) == 5 &&
              std::strcmp(w1, "stagedump") == 0)
            dumps.emplace_back(st2, c, r, e);
        }
        std::fclose(cf);
      }
    }
    for (const auto& d : dumps) {
      if (std::get<0>(d) != stage || std::get<1>(d) != call || std::get<2>(d) != comm.rank()) continue;
      const int ie = std::get<3>(d) - 1;
      char fn[256];
      std::snprintf(fn, sizeof fn, "bfb_stagedump.%s.%d.r%d.e%d.txt", stage, call, comm.rank(), ie+1);
      std::FILE* df = std::fopen(fn, "w");
      if (!df) continue;
      auto hv = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), state.m_v);
      auto ht = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), state.m_vtheta_dp);
      auto hd = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), state.m_dp3d);
      auto hw = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), state.m_w_i);
      auto hp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), state.m_phinh_i);
      auto wr = [&](const char* nm, int l, int i, int j, int k, double x) {
        std::uint64_t b; std::memcpy(&b, &x, sizeof b);
        std::fprintf(df, "%s %d %d %d %d %016llX %.17e\n", nm, l, i, j, k, (unsigned long long)b, x);
      };
      const int lv[3] = {tl.n0, tl.nm1, tl.np1};
      for (int n = 0; n < 3; ++n) {
        const int L = lv[n];
        for (int k = 0; k < NUM_PHYSICAL_LEV; ++k)
          for (int j = 0; j < NP; ++j) for (int i = 0; i < NP; ++i) {
            const int kp = k/VECTOR_SIZE, kv = k%VECTOR_SIZE;
            wr("v1", L+1, i+1, j+1, k+1, hv(ie,L,0,j,i,kp)[kv]);
            wr("v2", L+1, i+1, j+1, k+1, hv(ie,L,1,j,i,kp)[kv]);
            wr("th", L+1, i+1, j+1, k+1, ht(ie,L,j,i,kp)[kv]);
            wr("dp", L+1, i+1, j+1, k+1, hd(ie,L,j,i,kp)[kv]);
          }
        for (int k = 0; k < NUM_PHYSICAL_LEV+1; ++k)
          for (int j = 0; j < NP; ++j) for (int i = 0; i < NP; ++i) {
            const int kp = k/VECTOR_SIZE, kv = k%VECTOR_SIZE;
            wr("w",   L+1, i+1, j+1, k+1, hw(ie,L,j,i,kp)[kv]);
            wr("phi", L+1, i+1, j+1, k+1, hp(ie,L,j,i,kp)[kv]);
          }
      }
      std::fclose(df);
    }
  }
  // Per-level profiles at nm1 for the first two rhs/dirk calls, as the Fortran.
  const std::string st(stage);
  if ((st == "rhs" || st == "dirk") && call <= 2) {
    const int itl = tl.nm1, NL = NUM_PHYSICAL_LEV, NLP = NUM_PHYSICAL_LEV+1;
    std::vector<std::uint64_t> p(5*NLP, 0);
    std::vector<double> buf(2*NP*NP);
    auto hv = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), state.m_v);
    auto hw = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), state.m_w_i);
    auto ht = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), state.m_vtheta_dp);
    auto hp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), state.m_phinh_i);
    auto hd = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), state.m_dp3d);
    for (int ie = 0; ie < (int)hv.extent(0); ++ie) {
      for (int k = 0; k < NLP; ++k) {
        const int kp = k/VECTOR_SIZE, kv = k%VECTOR_SIZE;
        if (k < NL) {
          int n = 0;
          for (int c = 0; c < 2; ++c) for (int i = 0; i < NP; ++i) for (int j = 0; j < NP; ++j)
            buf[n++] = hv(ie,itl,c,i,j,kp)[kv];
          homme_bfb_stage_fold_acc(&p[0*NLP+k], buf.data(), n);
          n = 0; for (int i = 0; i < NP; ++i) for (int j = 0; j < NP; ++j) buf[n++] = ht(ie,itl,i,j,kp)[kv];
          homme_bfb_stage_fold_acc(&p[2*NLP+k], buf.data(), n);
          n = 0; for (int i = 0; i < NP; ++i) for (int j = 0; j < NP; ++j) buf[n++] = hd(ie,itl,i,j,kp)[kv];
          homme_bfb_stage_fold_acc(&p[4*NLP+k], buf.data(), n);
        }
        int n = 0; for (int i = 0; i < NP; ++i) for (int j = 0; j < NP; ++j) buf[n++] = hw(ie,itl,i,j,kp)[kv];
        homme_bfb_stage_fold_acc(&p[1*NLP+k], buf.data(), n);
        n = 0; for (int i = 0; i < NP; ++i) for (int j = 0; j < NP; ++j) buf[n++] = hp(ie,itl,i,j,kp)[kv];
        homme_bfb_stage_fold_acc(&p[3*NLP+k], buf.data(), n);
      }
    }
    MPI_Allreduce(MPI_IN_PLACE, p.data(), (int)p.size(), MPI_UINT64_T, MPI_BXOR, comm.mpi_comm());
    if (comm.root()) {
      std::FILE* f = std::fopen("bfb_stage.log", "a");
      if (f) {
        static const char* fn[5] = {"v", "w", "th", "phi", "dp"};
        for (int fi = 0; fi < 5; ++fi) {
          const int nk = (fi == 1 || fi == 3) ? NLP : NL;
          std::fprintf(f, "BFBPROF %s %d %s@%d", stage, call, fn[fi], itl+1);
          for (int k = 0; k < nk; ++k) std::fprintf(f, " %016llX", (unsigned long long)p[fi*NLP+k]);
          std::fprintf(f, "\n");
        }
        std::fclose(f);
      }
    }
  }
}
#define HOMMEXX_BFB_STAGE(stage) bfb_stage_state(stage)
#define HOMMEXX_BFB_HASH_QDP(stage) bfb_hash_qdp(stage)
#else
#define HOMMEXX_BFB_HASH_QDP(stage)
#define HOMMEXX_BFB_STAGE(stage)
#endif

void prim_step_flexible (const Real dt, const bool compute_diagnostics) {
#ifdef MODEL_THETA_L
  GPTLstart("tl-s prim_step_flexible");
  const auto& context = Context::singleton();
  const SimulationParams& params = context.get<SimulationParams>();
  assert(params.params_set);
  Elements& elements = context.get<Elements>();
  TimeLevel& tl = context.get<TimeLevel>();

  const auto dt_remap = params.dt_remap_factor == 0 ? dt : dt*params.dt_remap_factor;

  tl.update_tracers_levels(params.dt_tracer_factor);
  
  const bool forcing_0or2 = (params.ftype == ForcingAlg::FORCING_0 ||
                             params.ftype == ForcingAlg::FORCING_2);
  bool apply_forcing;

  const auto dt_q =        dt * params.dt_tracer_factor;
  // In standalone HOMME, nsplit=1 always.
  const auto dt_q_nsplit = dt * params.dt_tracer_factor * params.nsplit;
  
  // Decide on tracer forcing.
#if defined(CAM) || defined(SCREAM)
  // CAM + xx supports only ftype 0 and 2.
  apply_forcing = (params.ftype == ForcingAlg::FORCING_0) ||
                  (params.ftype == ForcingAlg::FORCING_2 && params.nsplit_iteration == 1);
#else
  apply_forcing = forcing_0or2;
#endif

  if (apply_forcing) {
    HOMMEXX_BFB_STAGE("pre_forcing");
    if (params.ftype == ForcingAlg::FORCING_0) apply_cam_forcing_tracers(dt_q);
    if (params.ftype == ForcingAlg::FORCING_2) apply_cam_forcing_tracers(dt_q_nsplit);
    HOMMEXX_BFB_STAGE("forcing_q");
  }
  HOMMEXX_BFB_HASH_QDP("hxx_q_forcing");

  set_tracer_transport_derived_values(params, elements, tl);

  for (int n = 0; n < params.dt_tracer_factor; ++n) {
    const bool compute_diagnostics_it = compute_diagnostics && n == 0;
    if (n > 0) tl.update_dynamics_levels(UpdateType::LEAPFROG);

    if (forcing_0or2) {
      // Apply dynamics forcing over the dynamics (vertically Eulerian) or
      // vertical remap time step if we're at reference levels.
      apply_forcing = (params.dt_remap_factor == 0 ||
                       n % params.dt_remap_factor == 0);
      if (apply_forcing) {
        apply_cam_forcing_dynamics(dt_remap);
        HOMMEXX_BFB_STAGE("forcing_dyn");
        if (compute_diagnostics_it)
          context.get<Diagnostics>().run_diagnostics(true, 0);
      }
    }

    prim_advance_exp(tl, dt, compute_diagnostics);
    HOMMEXX_BFB_STAGE("advance");
    tl.tevolve += dt;

    bool observe = false;
    if (params.dt_remap_factor == 0) {
      // Since dt_remap == 0, the only part of vertical_remap that is active is
      // the updates to ps_v(:,:,np1) and dp3d(:,:,:,np1).
      vertical_remap(dt_remap);
      HOMMEXX_BFB_HASH_QDP("hxx_q_remap");
      HOMMEXX_BFB_STAGE("remap");
      observe = true;
    } else if ((n+1) % params.dt_remap_factor == 0) {
      if (compute_diagnostics)
        context.get<Diagnostics>().run_diagnostics(false, 3);
      if (params.prescribed_wind) {
        // Prescribed winds are evaluated on reference levels, not floating
        // levels, so don't remap, just update dp3d.
        Errors::runtime_abort("prim_step_flexible: need to impl prescribed_wind\n",
                              Errors::err_not_implemented);
      } else {
        // Remap dynamics variables but not tracers.
        GPTLstart("tl-sc vertical_remap");
        vertical_remap(dt_remap);
        GPTLstop("tl-sc vertical_remap");
        HOMMEXX_BFB_HASH_QDP("hxx_q_remap");
        HOMMEXX_BFB_STAGE("remap");
      }
      observe = true;
    }
    if (observe)
      prim_advec_tracers_observe_velocity(n);
  }

  if (params.qsize > 0)
    prim_advec_tracers_remap(dt_q);
  HOMMEXX_BFB_HASH_QDP("hxx_q_advect");
  HOMMEXX_BFB_STAGE("advect");

  if (params.dt_remap_factor == 0 && compute_diagnostics)
    context.get<Diagnostics>().run_diagnostics(false, 3);

  // Remap tracers.
#ifdef HOMME_ENABLE_COMPOSE	  
  if (params.qsize > 0)
    Context::singleton().get<ComposeTransport>().remap_q(tl);
#endif
  HOMMEXX_BFB_STAGE("slremap");

  GPTLstop("tl-s prim_step_flexible");
#else
  Errors::runtime_abort("prim_step_flexible not supported in non-theta-l builds.");
#endif
}

} // namespace Homme
