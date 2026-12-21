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
  ! Opt-in: fingerprints are taken only when the run directory's bfb_hash_debug contains a
  ! line 'stages' (or a 'stagedump' request); otherwise these routines return at once.
  logical :: ctl_read = .false., stages_on = .false.
  interface
     subroutine homme_bfb_stage_fold_acc(acc, a, n) bind(c, name='homme_bfb_stage_fold_acc')
       use iso_c_binding, only: c_int64_t, c_double, c_long
       integer(c_int64_t), intent(inout) :: acc
       real(c_double),     intent(in)    :: a(*)
       integer(c_long),    value         :: n
     end subroutine homme_bfb_stage_fold_acc
  end interface
contains
  subroutine read_ctl()
    integer :: u, ios
    character(len=256) :: ln
    character(len=32)  :: w1
    ctl_read = .true.
    open(newunit=u, file='bfb_hash_debug', status='old', action='read', iostat=ios)
    if (ios /= 0) return
    do
       read(u, '(a)', iostat=ios) ln
       if (ios /= 0) exit
       w1 = ''
       read(ln, *, iostat=ios) w1
       if (trim(w1) == 'stages' .or. trim(w1) == 'stagedump') stages_on = .true.
    end do
    close(u)
  end subroutine read_ctl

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
    if (.not. ctl_read) call read_ctl()
    if (.not. stages_on) return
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
    call bfb_stage_dump(stage, call, elem, nets, hybrid, tl)
  end subroutine bfb_stage_hash

  subroutine bfb_stage_dump(stage, call, elem, nets, hybrid, tl)
    ! 'stagedump <stage> <call> <rank> <ie>' in bfb_hash_debug (ie: 1-based local element):
    ! that rank writes one element's state at n0, nm1 and np1, its geometry and Dvv to
    ! bfb_stagedump.<stage>.<call>.r<rank>.e<ie>.txt as "name level i j k hexbits value".
    use element_mod,    only: element_t
    use hybrid_mod,     only: hybrid_t
    use time_mod,       only: TimeLevel_t
    use dimensions_mod, only: np, nlev, nlevp
    use derivative_mod, only: derivative_t, derivinit
    use physical_constants, only: scale_factor_inv
    character(len=*),  intent(in) :: stage
    integer,           intent(in) :: call, nets
    type(element_t),   intent(in) :: elem(:)
    type(hybrid_t),    intent(in) :: hybrid
    type(TimeLevel_t), intent(in) :: tl
    logical, save :: read_done = .false.
    integer, save :: nd = 0, dcall(8), drank(8), die(8)
    character(len=32), save :: dstage(8)
    character(len=256) :: ln, fn
    character(len=32)  :: w1, w2
    integer :: u, ios, c, r, e, d, ie, i, j, k, n, lv(3)
    type(derivative_t) :: deriv
    if (.not. read_done) then
       read_done = .true.
       open(newunit=u, file='bfb_hash_debug', status='old', action='read', iostat=ios)
       if (ios == 0) then
          do
             read(u, '(a)', iostat=ios) ln
             if (ios /= 0) exit
             w1 = ''
             read(ln, *, iostat=ios) w1
             if (trim(w1) == 'stagedump' .and. nd < 8) then
                read(ln, *, iostat=ios) w1, w2, c, r, e
                if (ios == 0) then
                   nd = nd + 1; dstage(nd) = w2; dcall(nd) = c; drank(nd) = r; die(nd) = e
                end if
             end if
          end do
          close(u)
       end if
    end if
    do d = 1, nd
       if (trim(dstage(d)) /= trim(stage) .or. dcall(d) /= call .or. drank(d) /= hybrid%par%rank) cycle
       ie = nets - 1 + die(d)
       write(fn, '(a,a,a,i0,a,i0,a,i0,a)') 'bfb_stagedump.', trim(stage), '.', call, '.r', drank(d), '.e', die(d), '.txt'
       open(newunit=u, file=trim(fn), status='replace', action='write')
       lv = (/ tl%n0, tl%nm1, tl%np1 /)
       do n = 1, 3
          do k = 1, nlev
             do j = 1, np
                do i = 1, np
                   call wr(u, 'v1',  lv(n), i, j, k, elem(ie)%state%v(i,j,1,k,lv(n)))
                   call wr(u, 'v2',  lv(n), i, j, k, elem(ie)%state%v(i,j,2,k,lv(n)))
                   call wr(u, 'th',  lv(n), i, j, k, elem(ie)%state%vtheta_dp(i,j,k,lv(n)))
                   call wr(u, 'dp',  lv(n), i, j, k, elem(ie)%state%dp3d(i,j,k,lv(n)))
                end do
             end do
          end do
          do k = 1, nlevp
             do j = 1, np
                do i = 1, np
                   call wr(u, 'w',   lv(n), i, j, k, elem(ie)%state%w_i(i,j,k,lv(n)))
                   call wr(u, 'phi', lv(n), i, j, k, elem(ie)%state%phinh_i(i,j,k,lv(n)))
                end do
             end do
          end do
       end do
       call derivinit(deriv)
       do j = 1, np
          do i = 1, np
             call wr(u, 'metdet',    0, i, j, 0, elem(ie)%metdet(i,j))
             call wr(u, 'rmetdet',   0, i, j, 0, elem(ie)%rmetdet(i,j))
             call wr(u, 'spheremp',  0, i, j, 0, elem(ie)%spheremp(i,j))
             call wr(u, 'rspheremp', 0, i, j, 0, elem(ie)%rspheremp(i,j))
             call wr(u, 'fcor',      0, i, j, 0, elem(ie)%fcor(i,j))
             call wr(u, 'Dinv11', 0, i, j, 0, elem(ie)%Dinv(i,j,1,1)); call wr(u, 'Dinv12', 0, i, j, 0, elem(ie)%Dinv(i,j,1,2))
             call wr(u, 'Dinv21', 0, i, j, 0, elem(ie)%Dinv(i,j,2,1)); call wr(u, 'Dinv22', 0, i, j, 0, elem(ie)%Dinv(i,j,2,2))
             call wr(u, 'D11', 0, i, j, 0, elem(ie)%D(i,j,1,1)); call wr(u, 'D12', 0, i, j, 0, elem(ie)%D(i,j,1,2))
             call wr(u, 'D21', 0, i, j, 0, elem(ie)%D(i,j,2,1)); call wr(u, 'D22', 0, i, j, 0, elem(ie)%D(i,j,2,2))
             call wr(u, 'Dvv',  0, i, j, 0, deriv%Dvv(i,j))
          end do
       end do
       call wr(u, 'scale_factor_inv', 0, 0, 0, 0, scale_factor_inv)
       close(u)
    end do
  contains
    subroutine wr(u, nm, l, i, j, k, x)
      integer, intent(in) :: u, l, i, j, k
      character(len=*), intent(in) :: nm
      real(8), intent(in) :: x
      write(u, '(a,4(1x,i0),1x,z16.16,1x,es25.17)') nm, l, i, j, k, transfer(x, 0_8), x
    end subroutine wr
  end subroutine bfb_stage_dump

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
