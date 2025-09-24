!>======================================================================================================= 
!! UMAT Subroutine, in accordance to Abaqus Documentation.
!! See https://help.3ds.com/2021/english/dssimulia_established/SIMACAESUBRefMap/simasub-c-umat.htm?contextscope=all&id=ceff9ba265314c05800d18fcafbaa9fc
!! 
!! The material properties are used as follows:
!! - PROPS(1): Young Modulus.
!! - PROPS(2): Poisson's ratio.
!!
!! @param[inout] stress: (ntens) Stress tensor at the begining (in) and at the end (out) of the increment.
!!
!! @param[inout] statev: (nstatv) Solution dependent state variables.
!!
!! @param[inout] ddsdde: (ntens, NTENS) Jacobian matrix of the consitutive model.
!!
!! @param[inout] sse:    Specific elastic strain energy.
!!
!! @param[inout] spd:    Specific plastic dissipation.
!!
!! @param[inout] scd:    Specific "creep" dissipation.
!!
!! @param[inout] rpl:    Volumetric heat generation per unit time at the end of the increment caused by 
!!                       mechanical working of the material.
!!
!! @param[inout] ddsddt: (ntens) Variation of the stress increments with respect to the temperature
!!
!! @param[inout] drplde: (ntens) Variation of RPL with respect to the strain increments
!!
!! @param[inout] drpldt: (ntens) Variation of RPL with respect to the temperature
!!
!! @param[in]    stran:  (ntens) An array containing the total strains at the beginning of the increment
!!
!! @param[in]    dstran: (ntens) Array of strain increments.
!!
!! @param[in]    time:   (2) Array with the following information:
!!    - time(1): Value of step time at begining of current increment.
!!    - time(2): Value of total time at the beginning of current increment.
!!
!! @param[in]    dtime:  Time increment
!!
!! @param[in]    temp:   Temperature at the start of the increment
!!
!! @param[in]    dtemp:  Increment of temperature
!!
!! @param[in]    predef: Array of interpolated values of predefined field variables at this point at the 
!!                       start of the increment, based on the values read in at the nodes
!!
!! @param[in]    dpred:  Array of increments of predefined field variables
!!
!! @param[in]    cmname: User-defined material name, left justified. 
!!
!! @param[in]    ndi:    Number of direct stress components at this point.
!!
!! @param[in]    nshr:   Number of engineering shear stress components at this point.
!!
!! @param[in]    ntens:  Size of the stress or strain component array (ndi + nshr).
!!
!! @param[in]    nstatv: Number of solution-dependent state variables that are associated with this 
!!                       material type 
!!
!! @param[in]    props:  (nprops) User-specified array of material constants associated with this user 
!!                       material. For this particular UMAT, the following properties must be defined:
!!                       - props(1): Young Modulus.
!!                       - props(2): Poisson's ratio.
!!
!! @param[in]    nprops: Number of material constants associated with this user material.
!!
!! @param[in]    coords: An array containing the coordinates of this point. 
!!
!! @param[in]    drot:   (3,3) Rotation increment matrix.
!!
!! @param[inout] pnewdt: Ratio of suggested new time increment to the time increment being used.
!!
!! @param[in]    celent: Characteristic element length, which is a typical length of a line across an 
!!                       element for a first-order element; it is half of the same typical length for a 
!!                       second-order element. 
!!
!! @param[in]    dfgrd0: (3,3) Array containing the deformation gradient at the beginning of the increment.
!!
!! @param[in]    dfgrd1: (3,3) Array containing the deformation gradient at the end of the increment.
!!
!! @param[in]    noel:   Element number.
!!
!! @param[in]    npt:    Integration point number.
!!
!! @param[in]    layer:  Layer number.
!!
!! @param[in]    kspt:   Section point number within the current layer.
!!
!! @param[in]    jstep:  (4) Array with the following information:
!!    - jstep(1): Step number.
!!    - jstep(2): Procedure type key.
!!    - jstep(3): 1 if NLGEOM=YES for the current step; 0 otherwise.
!!    - jstep(4): 1 if current step is a linear perturbation procedure; 0 otherwise.
!!
!! @param[in]    kinc:  Increment number.
!!
!!======================================================================================================= 
SUBROUTINE umat( stress, statev, ddsdde, sse, spd, scd, rpl, ddsddt, drplde, drpldt, stran, dstran,    &
   time, dtime, temp, dtemp, predef, dpred, cmname, ndi, nshr, ntens, nstatv, props, nprops, coords,   &
   drot, pnewdt, celent, dfgrd0, dfgrd1, noel, npt, layer, kspt, jstep, kinc)
   
   ! INCLUDE "aba_param.inc"
   
   IMPLICIT NONE

   ! Integer valued inputs
   INTEGER, INTENT(IN) :: ndi, nshr, ntens, nstatv
   INTEGER, INTENT(IN) :: nprops, noel, npt, layer, kspt, jstep(4), kinc

   ! Real valued inputs
   REAL(8), INTENT(INOUT) :: stress(ntens), statev(nstatv), ddsdde(ntens,ntens) 
   REAL(8), INTENT(INOUT) :: ddsddt(ntens), drplde(ntens), drpldt(ntens) 
   REAL(8), INTENT(INOUT) :: sse, spd, scd, rpl, pnewdt
   
   !
   REAL(8), INTENT(IN)    :: stran(ntens), dstran(ntens), props(nprops), time(2)
   REAL(8), INTENT(IN)    :: dtime, temp, dtemp, predef(1), dpred(1), celent
   REAL(8), INTENT(IN)    :: coords(3) ! Number of coordinates is not always 3 in the UEL case.
   CHARACTER(80)       :: cmname
   REAL(8), INTENT(IN)    :: drot(3,3), dfgrd0(3,3), dfgrd1(3,3)
   
   ! Other variables:
   REAL(8) :: E,  nu
   REAL(8) :: mu, lambda, dstress(ntens), sig_const
   INTEGER :: i, j, k
   REAL(8) :: zero=0.0d0, one=1.0d0, two=2.0d0

   ! Example for linear elasticity.
   ! Example code https://github.com/irfancn/Abaqus-UMAT-elastic/blob/master/umat_elastic.for

   ! Define material props:
   E  = props(1)
   nu = props(2)

   ! Define Lame constants.
   lambda =  (E * nu) / ( (one + nu )*( one - two * nu) )
   mu     =  E / ( two * (one + nu) )

   ! Material matrix only required for the case when real analysis is performed.
   ! Material consitutive Matrix Linear elastic
   ddsdde(:,:) = zero

   ! Define Diagonal terms
   DO i = 1, ndi
      DO j = i+1, ndi
         ddsdde(i,j) = lambda
         ddsdde(j,i) = lambda
      END DO
      ddsdde(i,i) = lambda + two * mu
   END DO

   DO i = ndi+ 1, ntens
      ddsdde(i,i) = mu
   END DO

   
   ! Update stress information.
   
   ! This is the contribution to the residual.
   ! Compute stress increment:
   dstress(:) = zero
   ! Calculation of dstress can be done in two ways:
   ! 1. "easy", just compute ddsdde and multiply by dstran.
   !
   ! dstress = MATMUL( ddsdde, dstran )
   ! 
   ! 2. Less "easy", but much more optimal computationally: 
   ! Compute the sum of the main strains.
   
   sig_const = lambda * sum( dstran( 1:ndi ) )

   dstress(   1   : ndi   ) = two * mu * dstran(     1   : ndi   ) + sig_const
   dstress( ndi+1 : ntens ) =       mu * dstran( ndi + 1 : ntens )

   ! Accumulate stress for new model.
   stress = stress + dstress

   ! WRITE(*,'(A35)', advance='NO') "Here in the elemental calculations."
   
   ! IF (noel<=4) THEN

   !    WRITE(6,*)         " D mat: "
   !    WRITE(6,*)         ddsdde(1,:)
   !    WRITE(6,*)         ddsdde(2,:)
   !    WRITE(6,*)         ddsdde(3,:)
   !    WRITE(6,*)         ddsdde(4,:)
   !    WRITE(6,*)         ddsdde(5,:)
   !    WRITE(6,*)         ddsdde(6,:)
   !    WRITE(6, *), " -- "
   ! END IF 
   ! Energies not computed here. UPDATE WHEN AVAILABLE.
   ! dstress can be used for this porpuse.
    
END SUBROUTINE
