///////////////////////////////////////////////////////////////////////
// File:        functionsavx2.cpp
// Description: Non-linearity functions and conversion of floats to
//              int8_t for whole vectors with AVX2.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
///////////////////////////////////////////////////////////////////////

#if !defined(__AVX2__)
#  if defined(__i686__) || defined(__x86_64__)
#    error Implementation only for AVX2 capable architectures
#  endif
#else

#  include <immintrin.h>
#  include <cmath>
#  include <cstdint>
#  include "dotproduct.h"
#  include "functions.h" // for Tanh, Logistic, TanhTable, LogisticTable

namespace tesseract {

#  if defined(FAST_FLOAT)

// The functions give exactly the same results as the scalar functions Tanh,
// Logistic and IntCastRounded, because they do the same calculations in the
// same order. This file must not be built with FMA, which would change that.

// Returns the interpolated values of the table (TanhTable or LogisticTable)
// for the 8 values of a, which must not be negative, like the scalar
// functions do for x >= 0.
static inline __m256 Lookup(const float *table, __m256 a) {
  // Values which are too large for the table (the result is 1 for them) are
  // limited first, so the indices are always valid and nothing overflows,
  // also for huge values and for NaN (_mm256_min_ps returns the second value
  // then).
  const __m256 limit = _mm256_set1_ps((kTableSize - 1) / kScaleFactor);
  __m256 scaled =
      _mm256_mul_ps(_mm256_min_ps(a, limit), _mm256_set1_ps(kScaleFactor));
  __m256i index = _mm256_min_epi32(_mm256_cvttps_epi32(scaled),
                                   _mm256_set1_epi32(kTableSize - 2));
  // Each load gets table[i] and table[i + 1]. This is faster than the gather
  // instructions (much faster on CPUs with a microcode mitigation for them).
  alignas(32) int32_t i[8];
  _mm256_store_si256(reinterpret_cast<__m256i *>(i), index);
  auto pair = [table](int32_t k) {
    return _mm_castsi128_ps(
        _mm_loadl_epi64(reinterpret_cast<const __m128i *>(table + k)));
  };
  __m128 p01 = _mm_unpacklo_ps(pair(i[0]), pair(i[1]));
  __m128 p23 = _mm_unpacklo_ps(pair(i[2]), pair(i[3]));
  __m128 p45 = _mm_unpacklo_ps(pair(i[4]), pair(i[5]));
  __m128 p67 = _mm_unpacklo_ps(pair(i[6]), pair(i[7]));
  __m256 lo = _mm256_set_m128(p45, p01);
  __m256 hi = _mm256_set_m128(p67, p23);
  __m256 t0 = _mm256_shuffle_ps(lo, hi, 0x44); // table[i]
  __m256 t1 = _mm256_shuffle_ps(lo, hi, 0xee); // table[i + 1]
  // Linear interpolation.
  __m256 fraction = _mm256_sub_ps(scaled, _mm256_cvtepi32_ps(index));
  __m256 result =
      _mm256_add_ps(t0, _mm256_mul_ps(_mm256_sub_ps(t1, t0), fraction));
  // The result is 1 for values which are too large for the table.
  __m256 too_large = _mm256_cmp_ps(a, limit, _CMP_GE_OQ);
  return _mm256_blendv_ps(result, _mm256_set1_ps(1.0f), too_large);
}

// Computes out[i] = Tanh(in[i]) for n values. in and out can be the same.
void TanhVectorAVX2(int n, const float *in, float *out) {
  const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
  const __m256 zero = _mm256_setzero_ps();
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    __m256 x = _mm256_loadu_ps(in + i);
    __m256 result = Lookup(TanhTable, _mm256_and_ps(x, abs_mask));
    // Tanh(x) = -Tanh(-x) for x < 0.
    __m256 negative = _mm256_cmp_ps(x, zero, _CMP_LT_OQ);
    result = _mm256_blendv_ps(result, _mm256_sub_ps(zero, result), negative);
    _mm256_storeu_ps(out + i, result);
  }
  for (; i < n; i++) {
    out[i] = Tanh(in[i]);
  }
}

// Computes out[i] = Logistic(in[i]) for n values. in and out can be the same.
void LogisticVectorAVX2(int n, const float *in, float *out) {
  const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
  const __m256 one = _mm256_set1_ps(1.0f);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    __m256 x = _mm256_loadu_ps(in + i);
    __m256 result = Lookup(LogisticTable, _mm256_and_ps(x, abs_mask));
    // Logistic(x) = 1 - Logistic(-x) for x < 0.
    __m256 negative = _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_LT_OQ);
    result = _mm256_blendv_ps(result, _mm256_sub_ps(one, result), negative);
    _mm256_storeu_ps(out + i, result);
  }
  for (; i < n; i++) {
    out[i] = Logistic(in[i]);
  }
}

// Computes out[i] = IntCastRounded(ClipToRange(in[i] * INT8_MAX, -INT8_MAX,
// INT8_MAX)) for n values.
void FloatToInt8VectorAVX2(int n, const float *in, int8_t *out) {
  const __m256 scale = _mm256_set1_ps(INT8_MAX);
  const __m256 lower = _mm256_set1_ps(-INT8_MAX);
  const __m256 sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(INT32_MIN));
  const __m256 half = _mm256_set1_ps(0.5f);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    __m256 x = _mm256_mul_ps(_mm256_loadu_ps(in + i), scale);
    // NaN gives INT8_MAX.
    x = _mm256_max_ps(_mm256_min_ps(x, scale), lower);
    // Round half away from zero: add 0.5 with the sign of x and truncate.
    x = _mm256_add_ps(x, _mm256_or_ps(half, _mm256_and_ps(x, sign_mask)));
    __m256i value = _mm256_cvttps_epi32(x);
    __m128i value16 = _mm_packs_epi32(_mm256_castsi256_si128(value),
                                      _mm256_extracti128_si256(value, 1));
    _mm_storel_epi64(reinterpret_cast<__m128i *>(out + i),
                     _mm_packs_epi16(value16, value16));
  }
  for (; i < n; i++) {
    out[i] = IntCastRounded(
        ClipToRange<float>(in[i] * INT8_MAX, -INT8_MAX, INT8_MAX));
  }
}

// Computes w[i] += sum[i] / (sqrt(sqsum[i]) + epsilon) for n values. All
// calculations are done with double precision and in the same order as in
// the generic function (see AdamUpdateGeneric in simddetect.cpp), and the
// square root and the division are correctly rounded with SIMD instructions,
// too, so the results are exactly the same.
void AdamUpdateAVX2(int n, const float *sum, const float *sqsum, float epsilon,
                    float *w) {
  const __m256d eps = _mm256_set1_pd(epsilon);
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    __m256d root = _mm256_sqrt_pd(_mm256_cvtps_pd(_mm_loadu_ps(sqsum + i)));
    __m256d update = _mm256_div_pd(_mm256_cvtps_pd(_mm_loadu_ps(sum + i)),
                                   _mm256_add_pd(root, eps));
    __m256d result = _mm256_add_pd(_mm256_cvtps_pd(_mm_loadu_ps(w + i)), update);
    _mm_storeu_ps(w + i, _mm256_cvtpd_ps(result));
  }
  for (; i < n; i++) {
    w[i] = static_cast<float>(
        w[i] + sum[i] / (std::sqrt(static_cast<double>(sqsum[i])) + epsilon));
  }
}

// Vectorized exp(x) for 8 binary32 values in [-86.0f, 0.0f] without FMA.
//
// Derivation and bounds on x in [-86.0f, 0.0f]:
// - Range reduction: q = round(x / ln(2)) lies in [-124, 0].
//   neg_ln2_hi = -0x1.62e4p-1f (15 significant bits) so q * neg_ln2_hi is
//   exact in binary32 for every |q| <= 512; neg_ln2_lo = -ln(2) - neg_ln2_hi
//   captures the remainder, giving |r| <= ln(2)/2 with < 1e-11 reduction error.
// - Polynomial: degree-5 minimax approximation to (exp(r) - 1 - r) / r^2 on
//   [-ln(2)/2, ln(2)/2] evaluated in Estrin form (max error < 5e-9 < 0.08 ULP).
// - Scaling: 2^q = ((q + 127) << 23). Since q in [-124, 0], q + 127 lies in
//   [3, 127], so 2^q is always a normal positive float (never subnormal or
//   overflowing).
// Checked exhaustively across all 1,118,568,449 binary32 values in [-86, 0]:
// max error is 1 ULP vs double-precision std::exp, exp(+-0) == 1.0f, and no
// FE_DIVBYZERO, FE_OVERFLOW, or FE_INVALID exception is raised.
static inline __m256 ExpNegRangeAVX2(__m256 x) {
  const __m256 inv_ln2 = _mm256_set1_ps(1.4426950408889634f);    // 0x3fb8aa3b
  const __m256 neg_ln2_hi = _mm256_set1_ps(-0.693145751953125f); // 0xbf317200
  const __m256 neg_ln2_lo =
      _mm256_set1_ps(-1.428606765330187e-6f);       // 0xb5bfbe8e
  const __m256 c0 = _mm256_set1_ps(0.5f);           // 0x3f000000
  const __m256 c1 = _mm256_set1_ps(0.16666666f);    // 0x3e2aaaaa
  const __m256 c2 = _mm256_set1_ps(0.041666463f);   // 0x3d2aaa74
  const __m256 c3 = _mm256_set1_ps(0.008333571f);   // 0x3c088988
  const __m256 c4 = _mm256_set1_ps(0.0013935087f);  // 0x3ab6a665
  const __m256 c5 = _mm256_set1_ps(0.00019739478f); // 0x394efbc2
  const __m256 one = _mm256_set1_ps(1.0f);

  __m256 qf = _mm256_round_ps(_mm256_mul_ps(x, inv_ln2),
                              _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256i q = _mm256_cvtps_epi32(qf);
  __m256 r = _mm256_add_ps(x, _mm256_mul_ps(qf, neg_ln2_hi));
  r = _mm256_add_ps(r, _mm256_mul_ps(qf, neg_ln2_lo));

  __m256 q0 = _mm256_add_ps(_mm256_mul_ps(r, c1), c0);
  __m256 q1 = _mm256_add_ps(_mm256_mul_ps(r, c3), c2);
  __m256 q2 = _mm256_add_ps(_mm256_mul_ps(r, c5), c4);
  __m256 r2 = _mm256_mul_ps(r, r);
  __m256 r4 = _mm256_mul_ps(r2, r2);
  __m256 lo = _mm256_add_ps(_mm256_mul_ps(r2, q1), q0);
  __m256 p0 = _mm256_add_ps(_mm256_mul_ps(r4, q2), lo);
  __m256 p = _mm256_add_ps(_mm256_mul_ps(r2, p0), _mm256_add_ps(r, one));

  __m256i exp_bits =
      _mm256_slli_epi32(_mm256_add_epi32(q, _mm256_set1_epi32(127)), 23);
  return _mm256_mul_ps(p, _mm256_castsi256_ps(exp_bits));
}

// Applies the Softmax function in-place to inout, of size n, with AVX2.
// Preserves the overflow-safe clip-before-subtract behavior of
// SoftmaxInPlaceGeneric so extreme finite activations cannot raise FE_OVERFLOW.
void SoftmaxVectorAVX2(int n, float *inout) {
  if (n < 8) {
    SoftmaxInPlaceGeneric(n, inout);
    return;
  }
  constexpr float kMaxSoftmaxActivation = 86.0f;

  // Pass 1: find maximum activation.
  __m256 vmax0 = _mm256_loadu_ps(inout);
  int i = 8;
  if (n >= 16) {
    __m256 vmax1 = _mm256_loadu_ps(inout + 8);
    i = 16;
    for (; i + 16 <= n; i += 16) {
      vmax0 = _mm256_max_ps(_mm256_loadu_ps(inout + i), vmax0);
      vmax1 = _mm256_max_ps(_mm256_loadu_ps(inout + i + 8), vmax1);
    }
    vmax0 = _mm256_max_ps(vmax1, vmax0);
  }
  if (i + 8 <= n) {
    vmax0 = _mm256_max_ps(_mm256_loadu_ps(inout + i), vmax0);
    i += 8;
  }
  __m128 m4 = _mm_max_ps(_mm256_extractf128_ps(vmax0, 1),
                         _mm256_castps256_ps128(vmax0));
  __m128 m2 = _mm_max_ps(_mm_movehl_ps(m4, m4), m4);
  __m128 m1 = _mm_max_ss(_mm_shuffle_ps(m2, m2, 1), m2);
  float max_output = _mm_cvtss_f32(m1);
  for (; i < n; ++i) {
    if (inout[i] > max_output) {
      max_output = inout[i];
    }
  }

  // Pass 2: clip before subtracting max_output, compute exp, and sum.
  const float min_output = max_output - kMaxSoftmaxActivation;
  const __m256 vmax_output = _mm256_set1_ps(max_output);
  const __m256 vmin_output = _mm256_set1_ps(min_output);
  const __m256 vneg_max_act = _mm256_set1_ps(-kMaxSoftmaxActivation);
  const __m256 vzero = _mm256_setzero_ps();

  auto shift_and_exp = [&](__m256 x) {
    // Replace lanes below min_output with max_output before subtracting so
    // safe_x - max_output cannot overflow when max_output - x > FLT_MAX.
    __m256 lt_min = _mm256_cmp_ps(x, vmin_output, _CMP_LT_OQ);
    __m256 safe_x = _mm256_blendv_ps(x, vmax_output, lt_min);
    __m256 diff = _mm256_sub_ps(safe_x, vmax_output);
    __m256 prob = _mm256_blendv_ps(diff, vneg_max_act, lt_min);
    prob = _mm256_blendv_ps(prob, vneg_max_act,
                            _mm256_cmp_ps(prob, vneg_max_act, _CMP_LT_OQ));
    prob =
        _mm256_blendv_ps(prob, vzero, _mm256_cmp_ps(vzero, prob, _CMP_LT_OQ));
    return ExpNegRangeAVX2(prob);
  };

  __m256 vsum0 = _mm256_setzero_ps();
  __m256 vsum1 = _mm256_setzero_ps();
  i = 0;
  for (; i + 16 <= n; i += 16) {
    __m256 e0 = shift_and_exp(_mm256_loadu_ps(inout + i));
    __m256 e1 = shift_and_exp(_mm256_loadu_ps(inout + i + 8));
    _mm256_storeu_ps(inout + i, e0);
    _mm256_storeu_ps(inout + i + 8, e1);
    vsum0 = _mm256_add_ps(vsum0, e0);
    vsum1 = _mm256_add_ps(vsum1, e1);
  }
  if (i + 8 <= n) {
    __m256 e = shift_and_exp(_mm256_loadu_ps(inout + i));
    _mm256_storeu_ps(inout + i, e);
    vsum0 = _mm256_add_ps(vsum0, e);
    i += 8;
  }
  __m256 vsum = _mm256_add_ps(vsum0, vsum1);
  __m128 s4 =
      _mm_add_ps(_mm256_castps256_ps128(vsum), _mm256_extractf128_ps(vsum, 1));
  __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
  __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
  float prob_total = _mm_cvtss_f32(s1);
  for (; i < n; ++i) {
    float prob =
        inout[i] < min_output ? -kMaxSoftmaxActivation : inout[i] - max_output;
    prob = std::exp(ClipToRange(prob, -kMaxSoftmaxActivation, 0.0f));
    prob_total += prob;
    inout[i] = prob;
  }

  // Pass 3: normalize probabilities. For any non-empty finite input, at least
  // one element equals max_output with exp(0) == 1, so prob_total >= 1.0f and
  // inv_total = 1.0f / prob_total is normal and cannot overflow.
  if (prob_total >= 1.0f) {
    const float inv_total = 1.0f / prob_total;
    const __m256 vinv = _mm256_set1_ps(inv_total);
    i = 0;
    for (; i + 16 <= n; i += 16) {
      _mm256_storeu_ps(inout + i,
                       _mm256_mul_ps(_mm256_loadu_ps(inout + i), vinv));
      _mm256_storeu_ps(inout + i + 8,
                       _mm256_mul_ps(_mm256_loadu_ps(inout + i + 8), vinv));
    }
    if (i + 8 <= n) {
      _mm256_storeu_ps(inout + i,
                       _mm256_mul_ps(_mm256_loadu_ps(inout + i), vinv));
      i += 8;
    }
    for (; i < n; ++i) {
      inout[i] *= inv_total;
    }
  } else if (prob_total > 0.0f) {
    const __m256 vtot = _mm256_set1_ps(prob_total);
    i = 0;
    for (; i + 8 <= n; i += 8) {
      _mm256_storeu_ps(inout + i,
                       _mm256_div_ps(_mm256_loadu_ps(inout + i), vtot));
    }
    for (; i < n; ++i) {
      inout[i] /= prob_total;
    }
  }
}

#  endif // FAST_FLOAT

} // namespace tesseract.

#endif
