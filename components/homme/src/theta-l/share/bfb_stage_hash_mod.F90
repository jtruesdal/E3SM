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
  subroutine bfb_stage_hash(stage, elem, nets, nete, hybrid)
    use iso_c_binding,  only: c_int64_t, c_long
    use element_mod,    only: element_t
    use hybrid_mod,     only: hybrid_t
    use dimensions_mod, only: np, nlev, qsize
    use mpi
    character(len=*), intent(in) :: stage
    type(element_t),  intent(in) :: elem(:)
    integer,          intent(in) :: nets, nete
    type(hybrid_t),   intent(in) :: hybrid
    integer(c_int64_t) :: acc(6+qsize), glob(6+qsize)
    integer :: ie, q, itl, l, call, ierr, u
    character(len=4096) :: line
    character(len=8)    :: tag
    do l = 1, maxst
       if (names(l) == stage .or. names(l) == '') exit
    end do
    l = min(l, maxst)
    if (names(l) == '') names(l) = stage
    ncall(l) = ncall(l) + 1
    call = ncall(l)
    acc = 0
    do ie = nets, nete
       call homme_bfb_stage_fold_acc(acc(1), elem(ie)%state%v,         size(elem(ie)%state%v,         kind=c_long))
       call homme_bfb_stage_fold_acc(acc(2), elem(ie)%state%w_i,       size(elem(ie)%state%w_i,       kind=c_long))
       call homme_bfb_stage_fold_acc(acc(3), elem(ie)%state%vtheta_dp, size(elem(ie)%state%vtheta_dp, kind=c_long))
       call homme_bfb_stage_fold_acc(acc(4), elem(ie)%state%phinh_i,   size(elem(ie)%state%phinh_i,   kind=c_long))
       call homme_bfb_stage_fold_acc(acc(5), elem(ie)%state%dp3d,      size(elem(ie)%state%dp3d,      kind=c_long))
       call homme_bfb_stage_fold_acc(acc(6), elem(ie)%state%ps_v,      size(elem(ie)%state%ps_v,      kind=c_long))
       do q = 1, qsize
          do itl = 1, 2
             call homme_bfb_stage_fold_acc(acc(6+q), elem(ie)%state%Qdp(:,:,:,q,itl), int(np*np*nlev, c_long))
          end do
       end do
    end do
    call mpi_allreduce(acc, glob, 6+qsize, mpi_integer8, mpi_bxor, hybrid%par%comm, ierr)
    if (hybrid%par%masterproc) then
       write(line, '(a,1x,a,1x,i0,6(1x,a,z16.16))') 'BFBSTAGE', trim(stage), call, &
            'v=', glob(1), 'w=', glob(2), 'th=', glob(3), 'phi=', glob(4), 'dp=', glob(5), 'ps=', glob(6)
       do q = 1, qsize
          write(tag, '(a,i0,a)') 'q', q, '='
          write(line, '(a,1x,a,z16.16)') trim(line), trim(tag), glob(6+q)
       end do
       open(newunit=u, file='bfb_stage.log', position='append', action='write')
       write(u, '(a)') trim(line)
       close(u)
    end if
  end subroutine bfb_stage_hash
#endif
end module bfb_stage_hash_mod
