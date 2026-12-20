#ifdef HAVE_CONFIG_H
#include "config.h"
#endif
module bfb_stage_hash_mod
  ! BFB testing (StormSPEED): fingerprints of the dycore state at stages of the Fortran
  ! prim_step_flexible, written by the master rank to bfb_stage.log in the run directory as
  !   BFBSTAGE <stage> <call> v=<hex> w=<hex> th=<hex> phi=<hex> dp=<hex> ps=<hex> q1=<hex> ...
  ! The C++ theta-l_kokkos step writes the same lines (prim_step.cpp, bfb_stage_state), with
  ! the same order-independent fold (bfb_stage_hash.c) over all elements and time levels,
  ! so a Fortran and a C++ run with the same decomposition can be compared stage by stage.
  implicit none
  private
#ifdef HOMMEXX_BFB_TESTING
  public :: bfb_stage_hash
  integer, parameter :: maxst = 16
  character(len=24) :: names(maxst) = ''
  integer           :: ncall(maxst) = 0
  interface
     subroutine homme_bfb_stage_fold_acc(acc, a, n) bind(c, name='homme_bfb_stage_fold_acc')
       use iso_c_binding, only: c_int64_t, c_double, c_long
       integer(c_int64_t), intent(inout) :: acc
       real(c_double),     intent(in)    :: a(*)
       integer(c_long),    value         :: n
     end subroutine homme_bfb_stage_fold_acc
  end interface
contains
  subroutine bfb_stage_hash(stage, elem, nets, nete, hybrid, tl)
    ! One fingerprint per field and time level (name@level, 1-based levels), plus the
    ! current levels, so stale levels can be told apart from the ones in use.
    use iso_c_binding,  only: c_int64_t, c_long
    use element_mod,    only: element_t
    use hybrid_mod,     only: hybrid_t
    use dimensions_mod, only: np, nlev, nlevp, qsize
    use time_mod,       only: TimeLevel_t, timelevel_qdp
    use control_mod,    only: dt_tracer_factor
    use mpi
    character(len=*),  intent(in) :: stage
    type(element_t),   intent(in) :: elem(:)
    integer,           intent(in) :: nets, nete
    type(hybrid_t),    intent(in) :: hybrid
    type(TimeLevel_t), intent(in) :: tl
    integer, parameter :: ntl = 3
    integer(c_int64_t) :: acc(6*ntl+2*qsize), glob(6*ntl+2*qsize)
    integer :: ie, q, itl, l, call, ierr, u, n0q, np1q, nf
    character(len=8192) :: line
    character(len=16)   :: tag
    character(len=4), parameter :: fn(6) = (/ 'v   ', 'w   ', 'th  ', 'phi ', 'dp  ', 'ps  ' /)
    do l = 1, maxst
       if (names(l) == stage .or. names(l) == '') exit
    end do
    l = min(l, maxst)
    if (names(l) == '') names(l) = stage
    ncall(l) = ncall(l) + 1
    call = ncall(l)
    nf = 6*ntl + 2*qsize
    acc = 0
    do ie = nets, nete
       do itl = 1, ntl
          call homme_bfb_stage_fold_acc(acc(0*ntl+itl), elem(ie)%state%v(:,:,:,:,itl),       int(np*np*2*nlev, c_long))
          call homme_bfb_stage_fold_acc(acc(1*ntl+itl), elem(ie)%state%w_i(:,:,:,itl),        int(np*np*nlevp, c_long))
          call homme_bfb_stage_fold_acc(acc(2*ntl+itl), elem(ie)%state%vtheta_dp(:,:,:,itl),  int(np*np*nlev, c_long))
          call homme_bfb_stage_fold_acc(acc(3*ntl+itl), elem(ie)%state%phinh_i(:,:,:,itl),    int(np*np*nlevp, c_long))
          call homme_bfb_stage_fold_acc(acc(4*ntl+itl), elem(ie)%state%dp3d(:,:,:,itl),       int(np*np*nlev, c_long))
          call homme_bfb_stage_fold_acc(acc(5*ntl+itl), elem(ie)%state%ps_v(:,:,itl),         int(np*np, c_long))
       end do
       do q = 1, qsize
          do itl = 1, 2
             call homme_bfb_stage_fold_acc(acc(6*ntl+2*(q-1)+itl), elem(ie)%state%Qdp(:,:,:,q,itl), int(np*np*nlev, c_long))
          end do
       end do
    end do
    call mpi_allreduce(acc, glob, nf, mpi_integer8, mpi_bxor, hybrid%par%comm, ierr)
    if (hybrid%par%masterproc) then
       call TimeLevel_Qdp(tl, dt_tracer_factor, n0q, np1q)
       write(line, '(a,1x,a,1x,i0,a,i0,a,i0,a,i0,a,i0)') 'BFBSTAGE', trim(stage), call, &
            ' n0=', tl%n0, ' np1=', tl%np1, ' n0q=', n0q, ' np1q=', np1q
       do l = 1, 6
          do itl = 1, ntl
             write(tag, '(a,a,i0,a)') trim(fn(l)), '@', itl, '='
             write(line, '(a,1x,a,z16.16)') trim(line), trim(tag), glob((l-1)*ntl+itl)
          end do
       end do
       do q = 1, qsize
          do itl = 1, 2
             write(tag, '(a,i0,a,i0,a)') 'q', q, '@', itl, '='
             write(line, '(a,1x,a,z16.16)') trim(line), trim(tag), glob(6*ntl+2*(q-1)+itl)
          end do
       end do
       open(newunit=u, file='bfb_stage.log', position='append', action='write')
       write(u, '(a)') trim(line)
       close(u)
    end if
    if ((trim(stage) == 'rhs' .or. trim(stage) == 'dirk') .and. call <= 2) &
         call bfb_stage_profile(stage, call, elem, nets, nete, hybrid, tl%nm1)
  end subroutine bfb_stage_hash

  subroutine bfb_stage_profile(stage, call, elem, nets, nete, hybrid, itl)
    ! Per-level fingerprints (k = 1..nlev, and nlevp for interface fields) of v, w, th,
    ! phi, dp at time level itl: "BFBPROF <stage> <call> <field>@<itl> <hex> ... (by k)".
    use iso_c_binding,  only: c_int64_t, c_long
    use element_mod,    only: element_t
    use hybrid_mod,     only: hybrid_t
    use dimensions_mod, only: np, nlev, nlevp
    use mpi
    character(len=*), intent(in) :: stage
    integer,          intent(in) :: call, nets, nete, itl
    type(element_t),  intent(in) :: elem(:)
    type(hybrid_t),   intent(in) :: hybrid
    integer(c_int64_t) :: acc(5,nlevp), glob(5,nlevp)
    integer :: ie, k, f, nk, ierr, u
    character(len=8192) :: line
    character(len=4), parameter :: fn(5) = (/ 'v   ', 'w   ', 'th  ', 'phi ', 'dp  ' /)
    acc = 0
    do ie = nets, nete
       do k = 1, nlev
          call homme_bfb_stage_fold_acc(acc(1,k), elem(ie)%state%v(:,:,:,k,itl),      int(np*np*2, c_long))
          call homme_bfb_stage_fold_acc(acc(3,k), elem(ie)%state%vtheta_dp(:,:,k,itl), int(np*np, c_long))
          call homme_bfb_stage_fold_acc(acc(5,k), elem(ie)%state%dp3d(:,:,k,itl),      int(np*np, c_long))
       end do
       do k = 1, nlevp
          call homme_bfb_stage_fold_acc(acc(2,k), elem(ie)%state%w_i(:,:,k,itl),       int(np*np, c_long))
          call homme_bfb_stage_fold_acc(acc(4,k), elem(ie)%state%phinh_i(:,:,k,itl),   int(np*np, c_long))
       end do
    end do
    call mpi_allreduce(acc, glob, 5*nlevp, mpi_integer8, mpi_bxor, hybrid%par%comm, ierr)
    if (hybrid%par%masterproc) then
       open(newunit=u, file='bfb_stage.log', position='append', action='write')
       do f = 1, 5
          nk = nlev
          if (f == 2 .or. f == 4) nk = nlevp
          write(line, '(a,1x,a,1x,i0,1x,a,a,i0)') 'BFBPROF', trim(stage), call, trim(fn(f)), '@', itl
          do k = 1, nk
             write(line, '(a,1x,z16.16)') trim(line), glob(f,k)
          end do
          write(u, '(a)') trim(line)
       end do
       close(u)
    end if
  end subroutine bfb_stage_profile
#endif
end module bfb_stage_hash_mod
