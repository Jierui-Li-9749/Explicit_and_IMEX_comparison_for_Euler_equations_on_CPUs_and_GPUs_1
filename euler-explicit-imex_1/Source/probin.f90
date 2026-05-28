subroutine amrex_probinit (init,name,namlen,problo,probhi) bind(C, name="amrex_probinit")
  use amrex_fort_module, only : rt => amrex_real
  implicit none
  integer,  intent(in   ) :: init, namlen
  integer,  intent(in   ) :: name(namlen)
  real(rt), intent(in   ) :: problo(*), probhi(*)
end subroutine amrex_probinit
