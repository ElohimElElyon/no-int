// MIT
// Copyright (c) 2026 ElohimElElyon
//
// Subnormal-mantissa zero-HSUB2 INT4/UINT5/UINT6/INT8 -> half2 (HFMA2)
// primitives for GPUs without native INT4/INT8 tensor cores (NV130 sm_60).
//
//   no_uint2x16_to_half2x8_sub_v1_raw     : 9-ALU 1-shift Q2_K -> 8x half2 (2^-24..2^-18)
//   no_uint2x8_to_half2x4_sub_raw         : 8-ALU uniform Q2_0 -> 4x half2 * 2^-24
//   no_uint3x4_q3k_to_half2x2_sub_raw     : 7-ALU Q3_K -> 2x half2 * 2^-24
//   no_uint3x16_q3k_to_half2x8_sub_v1_raw : 25-ALU Q3_K -> 8x half2 (2^-24..2^-18)
//   no_int4x8_to_half2x4_sub_raw          : 4-ALU INT4x8 -> 4x half2 * 2^-18
//   no_int4x8_to_half2x4_sub_v1_raw       : 1-shift INT4x8 -> split 2^-24 / 2^-20 half2
//   no_int8x4_to_half2x2_sub_raw          : 4-ALU LOP3 INT8x4 -> 2x half2 * 2^-22
//   no_int8x4_to_half2x2_sub_p24_raw      : 3-ALU PRMT INT8x4 -> 2x half2 * 2^-24 (0 shifts, 1 Pipe-A)
//   no_int8x4_to_half2x2_sub_p24_io_raw   : 3-ALU in-order PRMT INT8x4 -> 2x half2 * 2^-24 (0 re-shuffle)
//   no_int4x4_{lo,hi}_to_half2x2_sub_raw  : half-byte INT4x4 -> 2x half2 * 2^-18
//   no_uint5x8_q5k_to_half2x4_sub_v1_raw  : 1-shift+LOP3 Q5_K -> split 2^-24 / 2^-20 half2
//   no_uint5x8_q5k_to_half2x4_sub_raw     : Q5_K -> 4x half2 * 2^-19
//   no_uint6x4_to_half2x2_sub_raw         : Q6_K -> 2x half2 * 2^-20
//   no_uint6x4_to_half2x2_sub_p24_raw     : 2-ALU PRMT Q6_K -> 2x half2 * 2^-24 (0 Pipe-A, 0 shifts, +13%)
//   no_uint6x8_q6k_to_half2x4_sub_v1_raw  : 13-ALU direct Q6_K (ql,qh) -> 4x half2 (2^-24/2^-20, +15%)
//   no_shfl_lut16_init_iq4nl_h16          : 1-reg warp-duplicated FP16 LUT for IQ4_NL / IQ4_XS
//   no_shfl_lut16_u4x4_{lo,hi}_to_half2x2 : 9-op zero-AND zero-CVT SHFL-LUT 4-bit -> 2x half2
//   no_hfma2_dot{16,32}                   : 2-way unrolled HFMA2 dot helpers

#pragma once

#include <cuda_fp16.h>
#include <stdint.h>

// ----------------------------------------------------------------------------
// Subnormal-Mantissa Zero-HSUB2 INT4/INT8 -> half2 Primitives for sm_60 (GP100)
//
// Uses IEEE-754 FP16 subnormals (biased_exp == 0, bits 15..10 == 000000),
// which have ZERO implicit 1.0 bias (value = mantissa * 2^-24):
//   - INT4 (0..15)  at bits[9..6] (mask 0x03C003C0): value = q4 * 2^-18
//   - INT8 (u8=0..255) at bits[9..2] (mask 0x03FC03FC): value = u8 * 2^-22
//
// Zero PRMT, zero LOP3, zero HSUB2, zero I2F, full 11-bit FP16 mantissa.
// ----------------------------------------------------------------------------

// ----------------------------------------------------------------------------
// UINT2 (Q2_K / Q2_0, 0..3 into FP16 subnormals, zero HSUB2)
// ----------------------------------------------------------------------------

// 9-ALU 1-shift UINT2x16 unpack (0.56 ALU/weight, zero PRMT, zero HSUB2):
//   u = [b3:b2:b1:b0], each byte holds 4x 2-bit values [q3:q2:q1:q0].
//   Matches Q2_K layout where each bit-pair belongs to a separate 32-elem sub-block:
//     g0_{e,o}: bits[1:0] -> q * 2^-24   (pair with scale * 2^24)
//     g1_{e,o}: bits[3:2] -> q * 2^-22   (pair with scale * 2^22)
//     g2_{e,o}: bits[5:4] -> q * 2^-20   (pair with scale * 2^20)
//     g3_{e,o}: bits[7:6] -> q * 2^-18   (pair with scale * 2^18)
__device__ __forceinline__ void no_uint2x16_to_half2x8_sub_v1_raw(
        uint32_t u,
        half2 & g0_e, half2 & g0_o,
        half2 & g1_e, half2 & g1_o,
        half2 & g2_e, half2 & g2_o,
        half2 & g3_e, half2 & g3_o) {
    const uint32_t t   = u >> 8;
    const uint32_t r0e = u & 0x00030003u, r0o = t & 0x00030003u;
    const uint32_t r1e = u & 0x000C000Cu, r1o = t & 0x000C000Cu;
    const uint32_t r2e = u & 0x00300030u, r2o = t & 0x00300030u;
    const uint32_t r3e = u & 0x00C000C0u, r3o = t & 0x00C000C0u;
    g0_e = *reinterpret_cast<const half2 *>(&r0e); g0_o = *reinterpret_cast<const half2 *>(&r0o);
    g1_e = *reinterpret_cast<const half2 *>(&r1e); g1_o = *reinterpret_cast<const half2 *>(&r1o);
    g2_e = *reinterpret_cast<const half2 *>(&r2e); g2_o = *reinterpret_cast<const half2 *>(&r2o);
    g3_e = *reinterpret_cast<const half2 *>(&r3e); g3_o = *reinterpret_cast<const half2 *>(&r3o);
}

// 8-ALU uniform-scale UINT2x8 unpack (u16 = [b1:b0] -> 4x half2(b0_qk, b1_qk) * 2^-24, zero HSUB2).
__device__ __forceinline__ void no_uint2x8_to_half2x4_sub_raw(
        uint32_t u16, half2 & h0, half2 & h1, half2 & h2, half2 & h3) {
    const uint32_t p  = __byte_perm(u16, 0u, 0x4140u);
    const uint32_t r0 =  p       & 0x00030003u;
    const uint32_t r1 = (p >> 2) & 0x00030003u;
    const uint32_t r2 = (p >> 4) & 0x00030003u;
    const uint32_t r3 = (p >> 6) & 0x00030003u;
    h0 = *reinterpret_cast<const half2 *>(&r0);
    h1 = *reinterpret_cast<const half2 *>(&r1);
    h2 = *reinterpret_cast<const half2 *>(&r2);
    h3 = *reinterpret_cast<const half2 *>(&r3);
}

// Unpack 8 unsigned 4-bit nibbles in uint32_t u ([b3:b2:b1:b0]) into 4 half2s:
//   le = half2(b0_lo, b2_lo) * 2^-18
//   lo = half2(b1_lo, b3_lo) * 2^-18
//   he = half2(b0_hi, b2_hi) * 2^-18
//   ho = half2(b1_hi, b3_hi) * 2^-18
__device__ __forceinline__ void no_int4x8_to_half2x4_sub_raw(
        uint32_t u, half2 & le, half2 & lo, half2 & he, half2 & ho) {
    constexpr uint32_t M_Q4 = 0x03C003C0u;
    const uint32_t r_le = (u << 6) & M_Q4;
    const uint32_t r_lo = (u >> 2) & M_Q4;
    const uint32_t r_he = (u << 2) & M_Q4;
    const uint32_t r_ho = (u >> 6) & M_Q4;
    le = *reinterpret_cast<const half2 *>(&r_le);
    lo = *reinterpret_cast<const half2 *>(&r_lo);
    he = *reinterpret_cast<const half2 *>(&r_he);
    ho = *reinterpret_cast<const half2 *>(&r_ho);
}

// 1-shift INT4x8 unpack into FP16 subnormals (0x000F000F: q*2^-24, 0x00F000F0: q*2^-20).
// Saves 3 half-rate shifts per uint32 on sm_60; consumer must pair with:
//   inv_lo = 32768/amax (for le/lo), inv_hi = 2048/amax (for he/ho), ds.x = 512*amax.
__device__ __forceinline__ void no_int4x8_to_half2x4_sub_v1_raw(
        uint32_t u, half2 & le, half2 & lo, half2 & he, half2 & ho) {
    constexpr uint32_t M0 = 0x000F000Fu;
    constexpr uint32_t M1 = 0x00F000F0u;
    const uint32_t t    = u >> 8;
    const uint32_t r_le = u & M0;
    const uint32_t r_he = u & M1;
    const uint32_t r_lo = t & M0;
    const uint32_t r_ho = t & M1;
    le = *reinterpret_cast<const half2 *>(&r_le);
    lo = *reinterpret_cast<const half2 *>(&r_lo);
    he = *reinterpret_cast<const half2 *>(&r_he);
    ho = *reinterpret_cast<const half2 *>(&r_ho);
}

// Unpack 4 signed int8s in uint32_t s8_4 ([q3:q2:q1:q0]) into 2 half2s:
//   ev = half2(u0, u2) * 2^-22  (where u_k = q_k + 128 in 0..255)
//   od = half2(u1, u3) * 2^-22
__device__ __forceinline__ void no_int8x4_to_half2x2_sub_raw(
        uint32_t s8_4, half2 & ev, half2 & od) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
    // Bit-exact 4-ALU LOP3 (0x6a = (A & B) ^ C): ((s8_4 << 2) & 0x03fc03fc) ^ 0x02000200
    uint32_t r_ev, r_od;
    asm("lop3.b32 %0, %1, 0x03fc03fc, 0x02000200, 0x6a;" : "=r"(r_ev) : "r"(s8_4 << 2));
    asm("lop3.b32 %0, %1, 0x03fc03fc, 0x02000200, 0x6a;" : "=r"(r_od) : "r"(s8_4 >> 6));
#else
    constexpr uint32_t M_Q8 = 0x03FC03FCu;
    const uint32_t u    = s8_4 ^ 0x80808080u;
    const uint32_t r_ev = (u << 2) & M_Q8;
    const uint32_t r_od = (u >> 6) & M_Q8;
#endif
    ev = *reinterpret_cast<const half2 *>(&r_ev);
    od = *reinterpret_cast<const half2 *>(&r_od);
}

// 3-ALU PRMT INT8x4 -> 2x half2 * 2^-24 (0 shifts, only 1 Pipe-A op; +10% faster in HFMA2 loops on sm_60):
//   ev = half2(u0, u2) * 2^-24  (where u_k = q_k + 128 in 0..255)
//   od = half2(u1, u3) * 2^-24
__device__ __forceinline__ void no_int8x4_to_half2x2_sub_p24_raw(
        uint32_t s8_4, half2 & ev, half2 & od) {
    const uint32_t u    = s8_4 ^ 0x80808080u;
    const uint32_t r_ev = __byte_perm(u, 0u, 0x4240u);
    const uint32_t r_od = __byte_perm(u, 0u, 0x4341u);
    ev = *reinterpret_cast<const half2 *>(&r_ev);
    od = *reinterpret_cast<const half2 *>(&r_od);
}

// In-order 3-ALU PRMT INT8x4 -> 2x half2 * 2^-24 (h01 = (u0, u1), h23 = (u2, u3)):
// Eliminates post-unpack re-shuffle PRMTs for linear half2 consumers.
__device__ __forceinline__ void no_int8x4_to_half2x2_sub_p24_io_raw(
        uint32_t s8_4, half2 & h01, half2 & h23) {
    const uint32_t u   = s8_4 ^ 0x80808080u;
    const uint32_t r01 = __byte_perm(u, 0u, 0x4140u);
    const uint32_t r23 = __byte_perm(u, 0u, 0x4342u);
    h01 = *reinterpret_cast<const half2 *>(&r01);
    h23 = *reinterpret_cast<const half2 *>(&r23);
}

// Single-nibble-half INT4 (0..15 at bits[9..6], value = q4 * 2^-18)
__device__ __forceinline__ void no_int4x4_lo_to_half2x2_sub_raw(
        uint32_t u, half2 & le, half2 & lo) {
    constexpr uint32_t M_Q4 = 0x03C003C0u;
    const uint32_t r_le = (u << 6) & M_Q4;
    const uint32_t r_lo = (u >> 2) & M_Q4;
    le = *reinterpret_cast<const half2 *>(&r_le);
    lo = *reinterpret_cast<const half2 *>(&r_lo);
}

__device__ __forceinline__ void no_int4x4_hi_to_half2x2_sub_raw(
        uint32_t u, half2 & he, half2 & ho) {
    constexpr uint32_t M_Q4 = 0x03C003C0u;
    const uint32_t r_he = (u << 2) & M_Q4;
    const uint32_t r_ho = (u >> 6) & M_Q4;
    he = *reinterpret_cast<const half2 *>(&r_he);
    ho = *reinterpret_cast<const half2 *>(&r_ho);
}

__device__ __forceinline__ uint32_t no_lop3_or_and(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); // (a & b) | c
    return r;
#else
    return (a & b) | c;
#endif
}

// ----------------------------------------------------------------------------
// UINT3 (Q3_K, 0..7 into FP16 subnormals, zero HSUB2; signed q3 = u3 - 4)
// ----------------------------------------------------------------------------

// Single-group Q3_K UINT3x4 -> 2x half2 * 2^-24 (7 ALU, 0 PRMT, 0 HSUB2):
//   ql_s: 4 bytes with 2-bit low parts at bits [1:0] (e.g. qs >> (2*(g&3)))
//   hm_s: 4 bytes with 1-bit high parts at bit [0]  (e.g. hmask >> g)
__device__ __forceinline__ void no_uint3x4_q3k_to_half2x2_sub_raw(
        uint32_t ql_s, uint32_t hm_s, half2 & ev, half2 & od) {
    const uint32_t r_ev = no_lop3_or_and(hm_s << 2, 0x00040004u,  ql_s       & 0x00030003u);
    const uint32_t r_od = no_lop3_or_and(hm_s >> 6, 0x00040004u, (ql_s >> 8) & 0x00030003u);
    ev = *reinterpret_cast<const half2 *>(&r_ev);
    od = *reinterpret_cast<const half2 *>(&r_od);
}

// 4-group Q3_K UINT3x16 -> 8x half2 split subnormals (25 ALU = 1.56 ALU/w, 0 HSUB2):
//   ql: 4 bytes of block_q3_K::qs (4 groups at shifts 0, 2, 4, 6)
//   hm: 4 bytes of block_q3_K::hmask (raw for first 128 elems, or >> 4 for second 128 elems)
//   g0_{e,o}: u3 * 2^-24 | g1_{e,o}: u3 * 2^-22 | g2_{e,o}: u3 * 2^-20 | g3_{e,o}: u3 * 2^-18
__device__ __forceinline__ void no_uint3x16_q3k_to_half2x8_sub_v1_raw(
        uint32_t ql, uint32_t hm,
        half2 & g0_e, half2 & g0_o,
        half2 & g1_e, half2 & g1_o,
        half2 & g2_e, half2 & g2_o,
        half2 & g3_e, half2 & g3_o) {
    const uint32_t t   = ql >> 8;
    const uint32_t h0  = hm << 2;
    const uint32_t h1  = hm << 3;
    const uint32_t h2  = hm << 4;
    const uint32_t r0e = no_lop3_or_and(h0,                         0x00040004u, ql & 0x00030003u);
    const uint32_t r0o = no_lop3_or_and(__byte_perm(h0, 0, 0x4341), 0x00040004u, t  & 0x00030003u);
    const uint32_t r1e = no_lop3_or_and(h1,                         0x00100010u, ql & 0x000C000Cu);
    const uint32_t r1o = no_lop3_or_and(__byte_perm(h1, 0, 0x4341), 0x00100010u, t  & 0x000C000Cu);
    const uint32_t r2e = no_lop3_or_and(h2,                         0x00400040u, ql & 0x00300030u);
    const uint32_t r2o = no_lop3_or_and(__byte_perm(h2, 0, 0x4341), 0x00400040u, t  & 0x00300030u);
    const uint32_t r3e = no_lop3_or_and(hm << 5,                    0x01000100u, ql & 0x00C000C0u);
    const uint32_t r3o = no_lop3_or_and(hm >> 3,                    0x01000100u, t  & 0x00C000C0u);
    g0_e = *reinterpret_cast<const half2 *>(&r0e); g0_o = *reinterpret_cast<const half2 *>(&r0o);
    g1_e = *reinterpret_cast<const half2 *>(&r1e); g1_o = *reinterpret_cast<const half2 *>(&r1o);
    g2_e = *reinterpret_cast<const half2 *>(&r2e); g2_o = *reinterpret_cast<const half2 *>(&r2o);
    g3_e = *reinterpret_cast<const half2 *>(&r3e); g3_o = *reinterpret_cast<const half2 *>(&r3o);
}

// UINT5 (Q5_K, 0..31 at bits[9..5], value = q5 * 2^-19)
// Given ql (4 bytes of qs) and h = qh_u32 >> (2 * il)
__device__ __forceinline__ void no_uint5x4_q5k_lo_to_half2x2_sub_raw(
        uint32_t ql, uint32_t h, half2 & le, half2 & lo) {
    constexpr uint32_t M_LO = 0x01E001E0u;
    constexpr uint32_t M_HI = 0x02000200u;
    const uint32_t r_le = no_lop3_or_and(h << 9, M_HI, (ql << 5) & M_LO);
    const uint32_t r_lo = no_lop3_or_and(h << 1, M_HI, (ql >> 3) & M_LO);
    le = *reinterpret_cast<const half2 *>(&r_le);
    lo = *reinterpret_cast<const half2 *>(&r_lo);
}

__device__ __forceinline__ void no_uint5x4_q5k_hi_to_half2x2_sub_raw(
        uint32_t ql, uint32_t h, half2 & he, half2 & ho) {
    constexpr uint32_t M_LO = 0x01E001E0u;
    constexpr uint32_t M_HI = 0x02000200u;
    const uint32_t r_he = no_lop3_or_and(h << 8, M_HI, (ql << 1) & M_LO);
    const uint32_t r_ho = no_lop3_or_and(h,      M_HI, (ql >> 7) & M_LO);
    he = *reinterpret_cast<const half2 *>(&r_he);
    ho = *reinterpret_cast<const half2 *>(&r_ho);
}

// 1-shift+LOP3 Q5_K unpack into split subnormal scales:
//   le/lo at 0x001F001F (q5 * 2^-24, pair with Y*32768/amax)
//   he/ho at 0x01F001F0 (q5 * 2^-20, pair with Y*2048/amax)
// Caller scales final dot by 512.0f (both yield q5*y/amax * 2^-9).
__device__ __forceinline__ void no_uint5x8_q5k_to_half2x4_sub_v1_raw(
        uint32_t ql, uint32_t h, half2 & le, half2 & lo, half2 & he, half2 & ho) {
    const uint32_t t    = ql >> 8;
    const uint32_t r_le = no_lop3_or_and(h << 4, 0x00100010u, ql & 0x000F000Fu);
    const uint32_t r_lo = no_lop3_or_and(h >> 4, 0x00100010u, t  & 0x000F000Fu);
    const uint32_t r_he = no_lop3_or_and(h << 7, 0x01000100u, ql & 0x00F000F0u);
    const uint32_t r_ho = no_lop3_or_and(h >> 1, 0x01000100u, t  & 0x00F000F0u);
    le = *reinterpret_cast<const half2 *>(&r_le);
    lo = *reinterpret_cast<const half2 *>(&r_lo);
    he = *reinterpret_cast<const half2 *>(&r_he);
    ho = *reinterpret_cast<const half2 *>(&r_ho);
}

__device__ __forceinline__ void no_uint5x8_q5k_to_half2x4_sub_raw(
        uint32_t ql, uint32_t h, half2 & le, half2 & lo, half2 & he, half2 & ho) {
    no_uint5x4_q5k_lo_to_half2x2_sub_raw(ql, h, le, lo);
    no_uint5x4_q5k_hi_to_half2x2_sub_raw(ql, h, he, ho);
}

// UINT6 (Q6_K, 0..63 at bits[9..4], value = q6 * 2^-20)
__device__ __forceinline__ void no_uint6x4_to_half2x2_sub_raw(
        uint32_t q6_4, half2 & ev, half2 & od) {
    constexpr uint32_t M_Q6 = 0x03F003F0u;
    const uint32_t r_ev = (q6_4 << 4) & M_Q6;
    const uint32_t r_od = (q6_4 >> 4) & M_Q6;
    ev = *reinterpret_cast<const half2 *>(&r_ev);
    od = *reinterpret_cast<const half2 *>(&r_od);
}

// 2-ALU PRMT Q6_K (0 Pipe-A, 0 Pipe-B, +13-15% in HFMA2 loops on sm_60):
//   Input q6_4: 4 bytes each in 0..63 (upper 2 bits zero) -> 2x half2 * 2^-24.
__device__ __forceinline__ void no_uint6x4_to_half2x2_sub_p24_raw(
        uint32_t q6_4, half2 & ev, half2 & od) {
    const uint32_t r_ev = __byte_perm(q6_4, 0u, 0x4240u);
    const uint32_t r_od = __byte_perm(q6_4, 0u, 0x4341u);
    ev = *reinterpret_cast<const half2 *>(&r_ev);
    od = *reinterpret_cast<const half2 *>(&r_od);
}

// 13-ALU direct Q6_K from raw ggml (ql, qh) -> 4x half2 (skips intermediate byte-pack, +15% on sm_60):
//   ql: 4 bytes of block_q6_K::ql (lo nibbles = group 0, hi nibbles = group 1)
//   qh: 4 bytes of block_q6_K::qh shifted so bits[1:0] = group 0 high bits, bits[3:2] = group 1 high bits
//   Outputs: le/lo = q6 * 2^-24,  he/ho = q6 * 2^-20  (q6 in 0..63; signed = q6 - 32)
__device__ __forceinline__ void no_uint6x8_q6k_to_half2x4_sub_v1_raw(
        uint32_t ql, uint32_t qh, half2 & le, half2 & lo, half2 & he, half2 & ho) {
    const uint32_t t    = ql >> 8;
    const uint32_t r_le = no_lop3_or_and(qh << 4, 0x00300030u, ql & 0x000F000Fu);
    const uint32_t r_lo = no_lop3_or_and(qh >> 4, 0x00300030u, t  & 0x000F000Fu);
    const uint32_t r_he = no_lop3_or_and(qh << 6, 0x03000300u, ql & 0x00F000F0u);
    const uint32_t r_ho = no_lop3_or_and(qh >> 2, 0x03000300u, t  & 0x00F000F0u);
    le = *reinterpret_cast<const half2 *>(&r_le);
    lo = *reinterpret_cast<const half2 *>(&r_lo);
    he = *reinterpret_cast<const half2 *>(&r_he);
    ho = *reinterpret_cast<const half2 *>(&r_ho);
}

// ----------------------------------------------------------------------------
// 1-Register Warp-Duplicated SHFL-LUT (IQ4_NL / IQ4_XS / arbitrary 16-entry FP16 LUT)
//
// Stores 16 FP16 bit patterns in a single uint32_t register duplicated across
// lanes 0..15 and 16..31 (lane & 15). Because hardware SHFL.IDX reads only the
// low 5 bits (idx & 31) and bit 4 selects the identical copy, 4-bit nibbles need
// ZERO masking (& 0xF), ZERO Pipe-A ALU, and ZERO I2F/F2F conversions:
//   4 weights -> 3 SHR + 4 SHFL.IDX + 2 PRMT (9 ops, dual-issues with HFMA2).
//
// Precondition: all 32 lanes of the warp must be active (mask 0xffffffff).
// ----------------------------------------------------------------------------

__device__ __forceinline__ uint32_t no_shfl_lut16_lookup_raw(uint32_t lut_reg, uint32_t idx_low4) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 300
    uint32_t r;
    asm("shfl.sync.idx.b32 %0, %1, %2, 31, 0xffffffff;" : "=r"(r) : "r"(lut_reg), "r"(idx_low4));
    return r;
#else
    return __shfl_sync(0xffffffffu, lut_reg, static_cast<int>(idx_low4 & 15u));
#endif
}

// Initialize 1-reg warp-duplicated FP16 LUT from any 16-entry half/uint16_t table.
__device__ __forceinline__ uint32_t no_shfl_lut16_load_u16(const uint16_t tbl[16]) {
    return static_cast<uint32_t>(tbl[threadIdx.x & 15]);
}

__device__ __forceinline__ uint32_t no_shfl_lut16_load_f16(const half tbl[16]) {
    return static_cast<uint32_t>(__half_as_ushort(tbl[threadIdx.x & 15]));
}

// Built-in exact IEEE-754 FP16 LUT for ggml IQ4_NL / IQ4_XS:
//   {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}
__device__ __forceinline__ uint32_t no_shfl_lut16_init_iq4nl_h16() {
    static constexpr uint16_t kIq4NlH16[16] = {
        0xD7F0u, 0xD680u, 0xD530u, 0xD410u, 0xD220u, 0xD060u, 0xCD80u, 0xC900u,
        0x3C00u, 0x4A80u, 0x4E40u, 0x50C0u, 0x52A0u, 0x5450u, 0x5590u, 0x5710u
    };
    return static_cast<uint32_t>(kIq4NlH16[threadIdx.x & 15]);
}

// Unpack 4 low nibbles [b0_lo, b1_lo, b2_lo, b3_lo] -> in-order half2(b0,b1), half2(b2,b3).
// 9 ops on sm_60: 3 SHR + 4 SHFL.IDX + 2 PRMT (0 AND, 0 Pipe-A, 0 CVT).
__device__ __forceinline__ void no_shfl_lut16_u4x4_lo_to_half2x2(
        uint32_t u, uint32_t lut_h16, half2 & h01, half2 & h23) {
    const uint32_t v0 = no_shfl_lut16_lookup_raw(lut_h16, u);
    const uint32_t v1 = no_shfl_lut16_lookup_raw(lut_h16, u >> 8);
    const uint32_t v2 = no_shfl_lut16_lookup_raw(lut_h16, u >> 16);
    const uint32_t v3 = no_shfl_lut16_lookup_raw(lut_h16, u >> 24);
    const uint32_t r0 = __byte_perm(v0, v1, 0x5410u);
    const uint32_t r1 = __byte_perm(v2, v3, 0x5410u);
    h01 = *reinterpret_cast<const half2 *>(&r0);
    h23 = *reinterpret_cast<const half2 *>(&r1);
}

// Unpack 4 high nibbles [b0_hi, b1_hi, b2_hi, b3_hi] -> in-order half2(b0,b1), half2(b2,b3).
__device__ __forceinline__ void no_shfl_lut16_u4x4_hi_to_half2x2(
        uint32_t u, uint32_t lut_h16, half2 & h01, half2 & h23) {
    const uint32_t v0 = no_shfl_lut16_lookup_raw(lut_h16, u >> 4);
    const uint32_t v1 = no_shfl_lut16_lookup_raw(lut_h16, u >> 12);
    const uint32_t v2 = no_shfl_lut16_lookup_raw(lut_h16, u >> 20);
    const uint32_t v3 = no_shfl_lut16_lookup_raw(lut_h16, u >> 28);
    const uint32_t r0 = __byte_perm(v0, v1, 0x5410u);
    const uint32_t r1 = __byte_perm(v2, v3, 0x5410u);
    h01 = *reinterpret_cast<const half2 *>(&r0);
    h23 = *reinterpret_cast<const half2 *>(&r1);
}

// Even/odd variants: ev = half2(b0, b2), od = half2(b1, b3) (same 9-10 ops, matches eo Y layout).
__device__ __forceinline__ void no_shfl_lut16_u4x4_lo_to_half2x2_eo(
        uint32_t u, uint32_t lut_h16, half2 & ev, half2 & od) {
    const uint32_t v0 = no_shfl_lut16_lookup_raw(lut_h16, u);
    const uint32_t v1 = no_shfl_lut16_lookup_raw(lut_h16, u >> 8);
    const uint32_t v2 = no_shfl_lut16_lookup_raw(lut_h16, u >> 16);
    const uint32_t v3 = no_shfl_lut16_lookup_raw(lut_h16, u >> 24);
    const uint32_t re = __byte_perm(v0, v2, 0x5410u);
    const uint32_t ro = __byte_perm(v1, v3, 0x5410u);
    ev = *reinterpret_cast<const half2 *>(&re);
    od = *reinterpret_cast<const half2 *>(&ro);
}

__device__ __forceinline__ void no_shfl_lut16_u4x4_hi_to_half2x2_eo(
        uint32_t u, uint32_t lut_h16, half2 & ev, half2 & od) {
    const uint32_t v0 = no_shfl_lut16_lookup_raw(lut_h16, u >> 4);
    const uint32_t v1 = no_shfl_lut16_lookup_raw(lut_h16, u >> 12);
    const uint32_t v2 = no_shfl_lut16_lookup_raw(lut_h16, u >> 20);
    const uint32_t v3 = no_shfl_lut16_lookup_raw(lut_h16, u >> 28);
    const uint32_t re = __byte_perm(v0, v2, 0x5410u);
    const uint32_t ro = __byte_perm(v1, v3, 0x5410u);
    ev = *reinterpret_cast<const half2 *>(&re);
    od = *reinterpret_cast<const half2 *>(&ro);
}

// Unpack all 8 nibbles in u32 -> 4 in-order half2s (lo01, lo23, hi01, hi23).
__device__ __forceinline__ void no_shfl_lut16_u4x8_to_half2x4(
        uint32_t u, uint32_t lut_h16, half2 & lo01, half2 & lo23, half2 & hi01, half2 & hi23) {
    no_shfl_lut16_u4x4_lo_to_half2x2(u, lut_h16, lo01, lo23);
    no_shfl_lut16_u4x4_hi_to_half2x2(u, lut_h16, hi01, hi23);
}

// 2-way unrolled half2 dot helpers
__device__ __forceinline__ float no_hfma2_dot16(const half2 w[8], const half2 y[8]) {
    half2 ha0 = __hfma2(w[0], y[0], make_half2(0.0f, 0.0f));
    half2 ha1 = __hfma2(w[1], y[1], make_half2(0.0f, 0.0f));
    ha0 = __hfma2(w[2], y[2], ha0);
    ha1 = __hfma2(w[3], y[3], ha1);
    ha0 = __hfma2(w[4], y[4], ha0);
    ha1 = __hfma2(w[5], y[5], ha1);
    ha0 = __hfma2(w[6], y[6], ha0);
    ha1 = __hfma2(w[7], y[7], ha1);
    const half2 s = __hadd2(ha0, ha1);
    return __low2float(s) + __high2float(s);
}

__device__ __forceinline__ float no_hfma2_dot32(const half2 w[16], const half2 y[16]) {
    half2 ha0 = __hfma2(w[0], y[0], make_half2(0.0f, 0.0f));
    half2 ha1 = __hfma2(w[1], y[1], make_half2(0.0f, 0.0f));
    #pragma unroll
    for (int i = 2; i < 16; i += 2) {
        ha0 = __hfma2(w[i + 0], y[i + 0], ha0);
        ha1 = __hfma2(w[i + 1], y[i + 1], ha1);
    }
    const half2 s = __hadd2(ha0, ha1);
    return __low2float(s) + __high2float(s);
}
