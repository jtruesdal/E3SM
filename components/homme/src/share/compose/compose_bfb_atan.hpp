#ifndef INCLUDE_COMPOSE_BFB_ATAN_HPP
#define INCLUDE_COMPOSE_BFB_ATAN_HPP

#include <Kokkos_Core.hpp>

namespace compose {

// bfb_atan: arctangent computed only with IEEE double + - * / and comparisons, so a
// CPU build and a GPU build return identical bits (given no FMA contraction, which
// HOMMEXX_BFB_TESTING builds disable).  std::atan is not required to be correctly
// rounded, and the CPU's libm and CUDA's can differ in the last bit; that made COMPOSE's
// departure-point reference coordinates (cubed_sphere_map = 0) differ between CPU and GPU.
//
// Algorithm and constants: fdlibm s_atan.c (Sun Microsystems, 1993; via FreeBSD msun),
// the implementation Java's StrictMath.atan is specified to reproduce.  Error < 1 ulp.
// The high-word tests of the original are written as the equivalent comparisons of |x|.
//
// ====================================================
// Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//
// Developed at SunPro, a Sun Microsystems, Inc. business.
// Permission to use, copy, modify, and distribute this
// software is freely granted, provided that this notice
// is preserved.
// ====================================================
KOKKOS_INLINE_FUNCTION double bfb_atan (double x) {
  const double atanhi0 = 4.63647609000806093515e-01; // atan(0.5)hi
  const double atanhi1 = 7.85398163397448278999e-01; // atan(1.0)hi
  const double atanhi2 = 9.82793723247329054082e-01; // atan(1.5)hi
  const double atanhi3 = 1.57079632679489655800e+00; // atan(inf)hi
  const double atanlo0 = 2.26987774529616870924e-17;
  const double atanlo1 = 3.06161699786838301793e-17;
  const double atanlo2 = 1.39033110312309984516e-17;
  const double atanlo3 = 6.12323399573676603587e-17;
  const double aT0  =  3.33333333333329318027e-01, aT1  = -1.99999999998764832476e-01,
               aT2  =  1.42857142725034663711e-01, aT3  = -1.11111104054623557880e-01,
               aT4  =  9.09088713343650656196e-02, aT5  = -7.69187620504482999495e-02,
               aT6  =  6.66107313738753120669e-02, aT7  = -5.83357013379057348645e-02,
               aT8  =  4.97687799461593236017e-02, aT9  = -3.65315727442169155270e-02,
               aT10 =  1.62858201153657823623e-02;
  if (x != x) return x + x;                       // NaN
  const bool neg = x < 0;
  const double ax = neg ? -x : x;
  if (ax >= 7.3786976294838206464e19) {           // |x| >= 2^66
    return neg ? -atanhi3 - atanlo3 : atanhi3 + atanlo3;
  }
  int id;
  double t;
  if (ax < 0.4375) {
    if (ax < 7.450580596923828125e-9) return x;   // |x| < 2^-27
    id = -1; t = x;
  } else if (ax < 1.1875) {
    if (ax < 0.6875) { id = 0; t = (2.0*ax - 1.0)/(2.0 + ax); }
    else             { id = 1; t = (ax - 1.0)/(ax + 1.0); }
  } else if (ax < 2.4375) { id = 2; t = (ax - 1.5)/(1.0 + 1.5*ax); }
  else                    { id = 3; t = -1.0/ax; }
  const double z = t*t;
  const double w = z*z;
  const double s1 = z*(aT0+w*(aT2+w*(aT4+w*(aT6+w*(aT8+w*aT10)))));
  const double s2 = w*(aT1+w*(aT3+w*(aT5+w*(aT7+w*aT9))));
  if (id < 0) return t - t*(s1+s2);
  const double hi = id == 0 ? atanhi0 : id == 1 ? atanhi1 : id == 2 ? atanhi2 : atanhi3;
  const double lo = id == 0 ? atanlo0 : id == 1 ? atanlo1 : id == 2 ? atanlo2 : atanlo3;
  const double r = hi - ((t*(s1+s2) - lo) - t);
  return neg ? -r : r;
}

} // namespace compose

#endif
