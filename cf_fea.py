"""
FibreSeeker 3 连续碳纤维（X-CCF）3D 逐体素正交各向异性 GPU 有限元、线性屈曲与非线性接触复核

核心方法：
1. 将任意绕 Z 轴（打印平面内）旋转 θ 的 3D 正交各向异性弹性矩阵 D_CFC(θ) 精确分解为 5 个常数基矩阵
   (D0, Dc2, Ds2, Dc4, Ds4)，加上纯塑基体 D_PETG，共 6 个 24×24 单元刚度矩阵（13.8 KB，完整驻留 CUDA 共享内存）。
2. 单精度去平移矩阵无关乘积（消除高刚度比弯曲模态的相消误差）+ 3×3 块 Jacobi 光滑子 +
   材料张量算术粗化的几何多重网格（OrthoMGCG）+ 双精度残差迭代修正（tol <= 1e-6）。
3. 3D 线性屈曲分析（双精度 Rayleigh-Ritz 子空间迭代）与局部纤维坐标系应力 / 层间应力 / Tsai-Wu 失效指数评估。
4. 支撑 17 工况全复核（含 150 N 屈曲）与面板/后横梁 11 工况非线性单向接触复核。

自检:
  .venv/bin/python cf_fea.py --selftest
"""
import argparse
import json
import logging
import os
import time
import numpy as np
import scipy.sparse as sp
import shapely
from shapely.geometry import Polygon, box
from shapely import affinity
import cupy as cp

import params as P
import topopt3d as T3
import topopt3d_noinfill as N3
import link3d as L3
import panel as PN
import cf_params as CP
import cf_fiber as CF

F32 = cp.float32
_TB = 256


def _blocks(n):
    return ((int(n) + _TB - 1) // _TB,)


# ======================= 3D 正交各向异性 Tsai-Pagano 6 基分解 =======================
def _strain_rot_3d(theta):
    """全局 Voigt 应变 (xx,yy,zz,xy,yz,zx) -> 局部纤维坐标系应变 (11,22,33,12,23,31)。"""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([
        [c * c, s * s, 0.0, c * s, 0.0, 0.0],
        [s * s, c * c, 0.0, -c * s, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        [-2.0 * c * s, 2.0 * c * s, 0.0, c * c - s * s, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, c, -s],
        [0.0, 0.0, 0.0, 0.0, s, c],
    ], dtype=np.float64)


def ortho_3d_basis(mat=CP.CFC_MAT):
    """计算 D_CFC(θ) = D0 + cos(2θ) Dc2 + sin(2θ) Ds2 + cos(4θ) Dc4 + sin(4θ) Ds4。"""
    D_loc = CP.ortho_D_local(mat)

    def D_exact(th):
        T = _strain_rot_3d(th)
        return T.T @ D_loc @ T

    angs = np.linspace(0.0, np.pi, 8, endpoint=False)
    B = np.column_stack([
        np.ones_like(angs),
        np.cos(2 * angs), np.sin(2 * angs),
        np.cos(4 * angs), np.sin(4 * angs),
    ])
    Ds = np.stack([D_exact(a) for a in angs], axis=0).reshape(8, 36)
    coeffs, *_ = np.linalg.lstsq(B, Ds, rcond=None)
    basis = [coeffs[i].reshape(6, 6) for i in range(5)]

    for th in (0.19, 0.785, 1.41, -0.63):
        approx = basis[0] + np.cos(2 * th) * basis[1] + np.sin(2 * th) * basis[2] + np.cos(4 * th) * basis[3] + np.sin(4 * th) * basis[4]
        err = np.linalg.norm(approx - D_exact(th)) / np.linalg.norm(D_exact(th))
        assert err < 1e-11, f"3D 基分解误差过大: {err}"
    return basis, D_loc


def pack_g6(gp, gf, theta, gmin=1e-6):
    """将 (gp, gf, theta) 打包为 (nel, 6) 数组：[gp, gf, gf*c2, gf*s2, gf*c4, gf*s4]。"""
    gp_f = np.asarray(gp, dtype=np.float64).ravel()
    gf_f = np.asarray(gf, dtype=np.float64).ravel()
    th_f = np.asarray(theta, dtype=np.float64).ravel()
    # 空体素保留极小 PETG 底噪以保证正定
    gp_f = np.where(gp_f + gf_f < gmin, gmin, gp_f)
    g6 = np.empty((gp_f.size, 6), dtype=np.float32)
    g6[:, 0] = gp_f
    g6[:, 1] = gf_f
    g6[:, 2] = gf_f * np.cos(2.0 * th_f)
    g6[:, 3] = gf_f * np.sin(2.0 * th_f)
    g6[:, 4] = gf_f * np.cos(4.0 * th_f)
    g6[:, 5] = gf_f * np.sin(4.0 * th_f)
    return g6


# ======================= CUDA 核函数（去平移 + 6 基 + 3×3 块 Jacobi） =======================
_ORTHO_SRC = r'''
#define NODE_IJK(n) const int k = n % nzn; const long r_ = n / nzn; const int j = r_ % nyn; const int i = r_ / nyn;
#define GATHER_C(u, ei, ej, ek) \
    float ue[24]; float m0 = 0.f, m1 = 0.f, m2 = 0.f; \
    for (int bb = 0; bb < 8; bb++) { \
        const long mm = 3 * (((long)(ei + (bb & 1)) * nyn + (ej + ((bb >> 1) & 1))) * nzn + (ek + (bb >> 2))); \
        const float v0 = u[mm], v1 = u[mm + 1], v2 = u[mm + 2]; \
        ue[3 * bb] = v0; ue[3 * bb + 1] = v1; ue[3 * bb + 2] = v2; \
        m0 += v0; m1 += v1; m2 += v2; \
    } \
    m0 *= 0.125f; m1 *= 0.125f; m2 *= 0.125f; \
    for (int bb = 0; bb < 8; bb++) { ue[3 * bb] -= m0; ue[3 * bb + 1] -= m1; ue[3 * bb + 2] -= m2; }

#define ELEM_CONTRIB(u, ei, ej, ek, a, o0, o1, o2) \
    { \
        const long e = ((long)(ei) * ny + (ej)) * nz + (ek); \
        const float* ge = g6 + 6 * e; \
        const float g0 = ge[0], g1 = ge[1]; \
        GATHER_C(u, ei, ej, ek) \
        if (g0 != 0.f) { \
            const float* Ka = KE + 72 * a; \
            float s0 = 0.f, s1 = 0.f, s2 = 0.f; \
            for (int c = 0; c < 24; c++) { s0 += Ka[c] * ue[c]; s1 += Ka[24 + c] * ue[c]; s2 += Ka[48 + c] * ue[c]; } \
            o0 += g0 * s0; o1 += g0 * s1; o2 += g0 * s2; \
        } \
        if (g1 != 0.f) { \
            for (int m = 1; m < 6; m++) { \
                const float gm = ge[m]; \
                const float* Ka = KE + 576 * m + 72 * a; \
                float s0 = 0.f, s1 = 0.f, s2 = 0.f; \
                for (int c = 0; c < 24; c++) { s0 += Ka[c] * ue[c]; s1 += Ka[24 + c] * ue[c]; s2 += Ka[48 + c] * ue[c]; } \
                o0 += gm * s0; o1 += gm * s1; o2 += gm * s2; \
            } \
        } \
    }

extern "C" {
__global__ void kmul_ortho(const float* __restrict__ u, float* __restrict__ out,
                           const float* __restrict__ g6, const float* __restrict__ KEg,
                           const float* __restrict__ fm, int nx, int ny, int nz) {
    __shared__ float KE[3456];
    for (int t = threadIdx.x; t < 3456; t += blockDim.x) KE[t] = KEg[t];
    __syncthreads();
    const int nyn = ny + 1, nzn = nz + 1;
    const long n = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= (long)(nx + 1) * nyn * nzn) return;
    NODE_IJK(n)
    float o0 = 0.f, o1 = 0.f, o2 = 0.f;
    for (int a = 0; a < 8; a++) {
        const int ei = i - (a & 1), ej = j - ((a >> 1) & 1), ek = k - (a >> 2);
        if (ei < 0 || ej < 0 || ek < 0 || ei >= nx || ej >= ny || ek >= nz) continue;
        ELEM_CONTRIB(u, ei, ej, ek, a, o0, o1, o2)
    }
    const long q = 3 * n;
    out[q] = o0 * fm[q]; out[q + 1] = o1 * fm[q + 1]; out[q + 2] = o2 * fm[q + 2];
}

__global__ void kmul_ortho_dot(const float* __restrict__ u, float* __restrict__ out,
                               const float* __restrict__ g6, const float* __restrict__ KEg,
                               const unsigned char* __restrict__ fm8, double* __restrict__ dot_out,
                               int nx, int ny, int nz) {
    __shared__ float KE[3456];
    for (int t = threadIdx.x; t < 3456; t += blockDim.x) KE[t] = KEg[t];
    __syncthreads();
    const int nyn = ny + 1, nzn = nz + 1;
    const long n = (long)blockIdx.x * blockDim.x + threadIdx.x;
    double loc = 0.0;
    if (n < (long)(nx + 1) * nyn * nzn) {
        const unsigned char msk = fm8[n];
        const long q = 3 * n;
        if (msk == 0) {
            out[q] = 0.f; out[q + 1] = 0.f; out[q + 2] = 0.f;
        } else {
            NODE_IJK(n)
            float o0 = 0.f, o1 = 0.f, o2 = 0.f;
            for (int a = 0; a < 8; a++) {
                const int ei = i - (a & 1), ej = j - ((a >> 1) & 1), ek = k - (a >> 2);
                if (ei < 0 || ej < 0 || ek < 0 || ei >= nx || ej >= ny || ek >= nz) continue;
                ELEM_CONTRIB(u, ei, ej, ek, a, o0, o1, o2)
            }
            o0 = (msk & 1) ? o0 : 0.f; o1 = (msk & 2) ? o1 : 0.f; o2 = (msk & 4) ? o2 : 0.f;
            out[q] = o0; out[q + 1] = o1; out[q + 2] = o2;
            loc = (double)u[q] * (double)o0 + (double)u[q + 1] * (double)o1 + (double)u[q + 2] * (double)o2;
        }
    }
    for (int off = 16; off > 0; off >>= 1) loc += __shfl_down_sync(0xffffffff, loc, off);
    __shared__ double sm[8];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = loc;
    __syncthreads();
    if (wid == 0) {
        double v = (lane < 8) ? sm[lane] : 0.0;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (lane == 0) atomicAdd(dot_out, v);
    }
}

__global__ void kmul_ortho64(const double* __restrict__ u, double* __restrict__ out,
                             const float* __restrict__ g6, const double* __restrict__ KEg,
                             const double* __restrict__ fm, int nx, int ny, int nz) {
    __shared__ double KE[3456];
    for (int t = threadIdx.x; t < 3456; t += blockDim.x) KE[t] = KEg[t];
    __syncthreads();
    const int nyn = ny + 1, nzn = nz + 1;
    const long n = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= (long)(nx + 1) * nyn * nzn) return;
    NODE_IJK(n)
    double o0 = 0.0, o1 = 0.0, o2 = 0.0;
    for (int a = 0; a < 8; a++) {
        const int ei = i - (a & 1), ej = j - ((a >> 1) & 1), ek = k - (a >> 2);
        if (ei < 0 || ej < 0 || ek < 0 || ei >= nx || ej >= ny || ek >= nz) continue;
        const long e = ((long)ei * ny + ej) * nz + ek;
        const float* ge = g6 + 6 * e;
        double ue[24]; double m0 = 0.0, m1 = 0.0, m2 = 0.0;
        #pragma unroll
        for (int bb = 0; bb < 8; bb++) {
            const long mm = 3 * (((long)(ei + (bb & 1)) * nyn + (ej + ((bb >> 1) & 1))) * nzn + (ek + (bb >> 2)));
            const double v0 = u[mm], v1 = u[mm + 1], v2 = u[mm + 2];
            ue[3 * bb] = v0; ue[3 * bb + 1] = v1; ue[3 * bb + 2] = v2;
            m0 += v0; m1 += v1; m2 += v2;
        }
        m0 *= 0.125; m1 *= 0.125; m2 *= 0.125;
        for (int bb = 0; bb < 8; bb++) { ue[3 * bb] -= m0; ue[3 * bb + 1] -= m1; ue[3 * bb + 2] -= m2; }
        const double g0 = (double)ge[0], g1 = (double)ge[1];
        if (g0 != 0.0) {
            const double* Ka = KE + 72 * a;
            double s0 = 0.0, s1 = 0.0, s2 = 0.0;
            for (int c = 0; c < 24; c++) { s0 += Ka[c] * ue[c]; s1 += Ka[24 + c] * ue[c]; s2 += Ka[48 + c] * ue[c]; }
            o0 += g0 * s0; o1 += g0 * s1; o2 += g0 * s2;
        }
        if (g1 != 0.0) {
            for (int m = 1; m < 6; m++) {
                const double gm = (double)ge[m];
                const double* Ka = KE + 576 * m + 72 * a;
                double s0 = 0.0, s1 = 0.0, s2 = 0.0;
                for (int c = 0; c < 24; c++) { s0 += Ka[c] * ue[c]; s1 += Ka[24 + c] * ue[c]; s2 += Ka[48 + c] * ue[c]; }
                o0 += gm * s0; o1 += gm * s1; o2 += gm * s2;
            }
        }
    }
    const long q = 3 * n;
    out[q] = o0 * fm[q]; out[q + 1] = o1 * fm[q + 1]; out[q + 2] = o2 * fm[q + 2];
}

__global__ void kdiag3_ortho(float* __restrict__ d3inv, const float* __restrict__ g6,
                             const float* __restrict__ KEg, const unsigned char* __restrict__ fm8,
                             int nx, int ny, int nz) {
    __shared__ float KE[3456];
    for (int t = threadIdx.x; t < 3456; t += blockDim.x) KE[t] = KEg[t];
    __syncthreads();
    const int nyn = ny + 1, nzn = nz + 1;
    const long n = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= (long)(nx + 1) * nyn * nzn) return;
    const unsigned char msk = fm8[n];
    float* out = d3inv + 6 * n;
    if (msk == 0) {
        out[0] = out[1] = out[2] = out[3] = out[4] = out[5] = 0.f;
        return;
    }
    NODE_IJK(n)
    double a00 = 0, a11 = 0, a22 = 0, a01 = 0, a02 = 0, a12 = 0;
    for (int a = 0; a < 8; a++) {
        const int ei = i - (a & 1), ej = j - ((a >> 1) & 1), ek = k - (a >> 2);
        if (ei < 0 || ej < 0 || ek < 0 || ei >= nx || ej >= ny || ek >= nz) continue;
        const float* ge = g6 + 6 * (((long)ei * ny + ej) * nz + ek);
        const int r0 = 3 * a;
        const int r1 = r0 + 1, r2 = r0 + 2;
        if (ge[0] != 0.f) {
            const float* K0 = KE;
            const double gm = (double)ge[0];
            a00 += gm * K0[24 * r0 + r0]; a11 += gm * K0[24 * r1 + r1]; a22 += gm * K0[24 * r2 + r2];
            a01 += gm * K0[24 * r0 + r1]; a02 += gm * K0[24 * r0 + r2]; a12 += gm * K0[24 * r1 + r2];
        }
        if (ge[1] != 0.f) {
            for (int m = 1; m < 6; m++) {
                const float* Km = KE + 576 * m;
                const double gm = (double)ge[m];
                a00 += gm * Km[24 * r0 + r0]; a11 += gm * Km[24 * r1 + r1]; a22 += gm * Km[24 * r2 + r2];
                a01 += gm * Km[24 * r0 + r1]; a02 += gm * Km[24 * r0 + r2]; a12 += gm * Km[24 * r1 + r2];
            }
        }
    }
    // 对被约束的自由度置成单位对角并清零耦合项，再求 3×3 逆
    if (!(msk & 1)) { a00 = 1.0; a01 = 0.0; a02 = 0.0; }
    if (!(msk & 2)) { a11 = 1.0; a01 = 0.0; a12 = 0.0; }
    if (!(msk & 4)) { a22 = 1.0; a02 = 0.0; a12 = 0.0; }
    const double c00 = a11 * a22 - a12 * a12;
    const double c01 = a02 * a12 - a01 * a22;
    const double c02 = a01 * a12 - a02 * a11;
    const double c11 = a00 * a22 - a02 * a02;
    const double c12 = a01 * a02 - a00 * a12;
    const double c22 = a00 * a11 - a01 * a01;
    const double det = a00 * c00 + a01 * c01 + a02 * c02;
    const double invd = (det > 1e-30) ? (1.0 / det) : 0.0;
    out[0] = (msk & 1) ? (float)(c00 * invd) : 0.f;
    out[1] = (msk & 2) ? (float)(c11 * invd) : 0.f;
    out[2] = (msk & 4) ? (float)(c22 * invd) : 0.f;
    out[3] = ((msk & 3) == 3) ? (float)(c01 * invd) : 0.f;
    out[4] = ((msk & 5) == 5) ? (float)(c02 * invd) : 0.f;
    out[5] = ((msk & 6) == 6) ? (float)(c12 * invd) : 0.f;
}

__global__ void kjacobi3_0(const float* __restrict__ b, float* __restrict__ out,
                           const float* __restrict__ d3inv, float w, long nn) {
    const long n = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= nn) return;
    const float* d = d3inv + 6 * n;
    const long q = 3 * n;
    const float b0 = b[q], b1 = b[q + 1], b2 = b[q + 2];
    out[q]     = w * (d[0] * b0 + d[3] * b1 + d[4] * b2);
    out[q + 1] = w * (d[3] * b0 + d[1] * b1 + d[5] * b2);
    out[q + 2] = w * (d[4] * b0 + d[5] * b1 + d[2] * b2);
}

__global__ void kjacobi3_ortho(const float* __restrict__ u, const float* __restrict__ b, float* __restrict__ out,
                               const float* __restrict__ g6, const float* __restrict__ KEg,
                               const float* __restrict__ d3inv, const unsigned char* __restrict__ fm8,
                               float w, int nx, int ny, int nz) {
    __shared__ float KE[3456];
    for (int t = threadIdx.x; t < 3456; t += blockDim.x) KE[t] = KEg[t];
    __syncthreads();
    const int nyn = ny + 1, nzn = nz + 1;
    const long n = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= (long)(nx + 1) * nyn * nzn) return;
    const unsigned char msk = fm8[n];
    const long q = 3 * n;
    if (msk == 0) { out[q] = 0.f; out[q + 1] = 0.f; out[q + 2] = 0.f; return; }
    NODE_IJK(n)
    float o0 = 0.f, o1 = 0.f, o2 = 0.f;
    for (int a = 0; a < 8; a++) {
        const int ei = i - (a & 1), ej = j - ((a >> 1) & 1), ek = k - (a >> 2);
        if (ei < 0 || ej < 0 || ek < 0 || ei >= nx || ej >= ny || ek >= nz) continue;
        ELEM_CONTRIB(u, ei, ej, ek, a, o0, o1, o2)
    }
    const float r0 = (msk & 1) ? (b[q]     - o0) : 0.f;
    const float r1 = (msk & 2) ? (b[q + 1] - o1) : 0.f;
    const float r2 = (msk & 4) ? (b[q + 2] - o2) : 0.f;
    const float* d = d3inv + 6 * n;
    out[q]     = (msk & 1) ? (u[q]     + w * (d[0] * r0 + d[3] * r1 + d[4] * r2)) : 0.f;
    out[q + 1] = (msk & 2) ? (u[q + 1] + w * (d[3] * r0 + d[1] * r1 + d[5] * r2)) : 0.f;
    out[q + 2] = (msk & 4) ? (u[q + 2] + w * (d[4] * r0 + d[5] * r1 + d[2] * r2)) : 0.f;
}

__global__ void kresid_ortho(const float* __restrict__ u, const float* __restrict__ b, float* __restrict__ out,
                             const float* __restrict__ g6, const float* __restrict__ KEg,
                             const unsigned char* __restrict__ fm8, int nx, int ny, int nz) {
    __shared__ float KE[3456];
    for (int t = threadIdx.x; t < 3456; t += blockDim.x) KE[t] = KEg[t];
    __syncthreads();
    const int nyn = ny + 1, nzn = nz + 1;
    const long n = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= (long)(nx + 1) * nyn * nzn) return;
    const unsigned char msk = fm8[n];
    const long q = 3 * n;
    if (msk == 0) { out[q] = 0.f; out[q + 1] = 0.f; out[q + 2] = 0.f; return; }
    NODE_IJK(n)
    float o0 = 0.f, o1 = 0.f, o2 = 0.f;
    for (int a = 0; a < 8; a++) {
        const int ei = i - (a & 1), ej = j - ((a >> 1) & 1), ek = k - (a >> 2);
        if (ei < 0 || ej < 0 || ek < 0 || ei >= nx || ej >= ny || ek >= nz) continue;
        ELEM_CONTRIB(u, ei, ej, ek, a, o0, o1, o2)
    }
    out[q]     = (msk & 1) ? (b[q]     - o0) : 0.f;
    out[q + 1] = (msk & 2) ? (b[q + 1] - o1) : 0.f;
    out[q + 2] = (msk & 4) ? (b[q + 2] - o2) : 0.f;
}

__global__ void kblk3_apply(const float* __restrict__ d3inv, const float* __restrict__ v, float* __restrict__ out, long nn) {
    const long n = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= nn) return;
    const float* d = d3inv + 6 * n;
    const long q = 3 * n;
    const float v0 = v[q], v1 = v[q + 1], v2 = v[q + 2];
    out[q]     = d[0] * v0 + d[3] * v1 + d[4] * v2;
    out[q + 1] = d[3] * v0 + d[1] * v1 + d[5] * v2;
    out[q + 2] = d[4] * v0 + d[5] * v1 + d[2] * v2;
}

__global__ void kstress_ortho(const float* __restrict__ u, float* __restrict__ sig,
                              const float* __restrict__ g6, const float* __restrict__ DBg,
                              int nx, int ny, int nz) {
    __shared__ float DB[864];
    for (int t = threadIdx.x; t < 864; t += blockDim.x) DB[t] = DBg[t];
    __syncthreads();
    const long e = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= (long)nx * ny * nz) return;
    const int k = e % nz; const long r_ = e / nz; const int j = r_ % ny; const int i = r_ / ny;
    const int nyn = ny + 1, nzn = nz + 1;
    GATHER_C(u, i, j, k)
    const float* ge = g6 + 6 * e;
    for (int c = 0; c < 6; c++) {
        float tot = 0.f;
        if (ge[0] != 0.f) {
            float s = 0.f;
            for (int q = 0; q < 24; q++) s += DB[24 * c + q] * ue[q];
            tot += ge[0] * s;
        }
        if (ge[1] != 0.f) {
            for (int m = 1; m < 6; m++) {
                float s = 0.f;
                for (int q = 0; q < 24; q++) s += DB[144 * m + 24 * c + q] * ue[q];
                tot += ge[m] * s;
            }
        }
        sig[6 * e + c] = tot;
    }
}

__global__ void kstrain_center(const float* __restrict__ u, float* __restrict__ eps_out,
                               const float* __restrict__ Bg, int nx, int ny, int nz) {
    __shared__ float B0[144];
    for (int t = threadIdx.x; t < 144; t += blockDim.x) B0[t] = Bg[t];
    __syncthreads();
    const long e = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= (long)nx * ny * nz) return;
    const int k = e % nz; const long r_ = e / nz; const int j = r_ % ny; const int i = r_ / ny;
    const int nyn = ny + 1, nzn = nz + 1;
    GATHER_C(u, i, j, k)
    for (int c = 0; c < 6; c++) {
        float s = 0.f;
        for (int q = 0; q < 24; q++) s += B0[24 * c + q] * ue[q];
        eps_out[6 * e + c] = s;
    }
}
}
'''

_OMOD = None


def _OK():
    global _OMOD
    if _OMOD is None:
        mod = cp.RawModule(code=_ORTHO_SRC, options=("--use_fast_math",))
        _OMOD = {nm: mod.get_function(nm) for nm in (
            "kmul_ortho", "kmul_ortho_dot", "kmul_ortho64", "kdiag3_ortho",
            "kjacobi3_0", "kjacobi3_ortho", "kresid_ortho", "kblk3_apply",
            "kstress_ortho", "kstrain_center"
        )}
    return _OMOD


_KE6_CACHE = {}


def _get_ke6_np(dx, dy, dz, D6):
    key = (round(float(dx), 6), round(float(dy), 6), round(float(dz), 6), len(D6))
    arr = _KE6_CACHE.get(key)
    if arr is None:
        arr = np.stack([T3.hex_KE(dx, dy, dz, D) for D in D6], axis=0)
        _KE6_CACHE[key] = arr
    return arr


# ======================= 正交各向异性几何多重网格 =======================
class OrthoLevel:
    def __init__(self, nx, ny, nz, dx, dy, dz, D6, fm):
        self.nx, self.ny, self.nz, self.dx, self.dy, self.dz = nx, ny, nz, dx, dy, dz
        self.shape = (nx + 1, ny + 1, nz + 1, 3)
        self.nn = (nx + 1) * (ny + 1) * (nz + 1)
        self.nel = nx * ny * nz
        self.KE6_np = _get_ke6_np(dx, dy, dz, D6)  # (6, 24, 24)
        self.KE6 = cp.asarray(self.KE6_np.reshape(6, 576), F32)
        self.fm = fm
        self.fm8 = T3._pack_fm8(fm)
        self.g6 = None
        self.d3inv = None
        self.omega = None
        self.lam = 1.5
        self._pv = None

    def A(self, u):
        out = cp.empty_like(u)
        _OK()["kmul_ortho"](_blocks(self.nn), (_TB,), (u, out, self.g6, self.KE6, self.fm,
                                                       np.int32(self.nx), np.int32(self.ny), np.int32(self.nz)))
        return out

    def set_g6(self, g6):
        self.g6 = g6
        self.d3inv = cp.empty(6 * self.nn, F32)
        _OK()["kdiag3_ortho"](_blocks(self.nn), (_TB,), (self.d3inv, g6, self.KE6, self.fm8,
                                                         np.int32(self.nx), np.int32(self.ny), np.int32(self.nz)))

    def apply_d3inv(self, v):
        out = cp.empty_like(v)
        _OK()["kblk3_apply"](_blocks(self.nn), (_TB,), (self.d3inv, v, out, np.int64(self.nn)))
        return out

    def estimate_omega(self, rel=1.6, iters=12):
        if self._pv is None:
            self._pv = cp.asarray(np.random.default_rng(0).standard_normal(3 * self.nn), F32) * self.fm
        v = self._pv
        lam = 1.5
        for _ in range(iters):
            w = self.apply_d3inv(self.A(v))
            nv = float(cp.linalg.norm(v))
            nw = float(cp.linalg.norm(w))
            if nw < 1e-30:
                break
            lam = nw / max(nv, 1e-30)
            v = w / nw
        self._pv = v
        self.lam = max(lam, 0.5)
        self.omega = np.float32(rel / (1.05 * self.lam))


class OrthoCoarseDirect:
    def __init__(self, L):
        from nvmath.sparse.advanced import DirectSolver, DirectSolverMatrixType, DirectSolverMatrixViewType
        import cupyx.scipy.sparse as csp
        edof = T3.grid_edof(L.nx, L.ny, L.nz)
        fmh = cp.asnumpy(L.fm) > 0.5
        free = np.nonzero(fmh)[0]
        nf = free.size
        fmap = np.full(3 * L.nn, -1, np.int64)
        fmap[free] = np.arange(nf)
        r = fmap[np.repeat(edof, 24, axis=1).ravel()]
        c = fmap[np.tile(edof, (1, 24)).ravel()]
        keep = (r >= 0) & (c >= 0) & (r <= c)
        ukey, pos = np.unique(r[keep] * nf + c[keep], return_inverse=True)
        rows, cols = ukey // nf, ukey % nf
        indptr = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=nf))])
        self.nnz = ukey.size
        self.L = L
        self.keep = cp.asarray(np.nonzero(keep)[0])
        self.pos = cp.asarray(pos)
        self.KE6 = cp.asarray(L.KE6_np.reshape(6, 576))
        self.K = csp.csr_matrix((cp.zeros(self.nnz), cp.asarray(cols, dtype=cp.int32),
                                 cp.asarray(indptr, dtype=cp.int32)), shape=(nf, nf))
        self.free = cp.asarray(free)
        self.b = cp.zeros(nf)
        self.out = cp.zeros(3 * L.nn, F32)
        quiet = logging.getLogger("cf_fea.cudss")
        quiet.setLevel(logging.ERROR)
        self.solver = DirectSolver(self.K, self.b, options=dict(
            sparse_system_type=DirectSolverMatrixType.SPD,
            sparse_system_view=DirectSolverMatrixViewType.UPPER,
            logger=quiet,
        ))
        self.planned = False

    def factor(self, g6):
        g_d = g6.reshape(self.L.nel, 6).astype(cp.float64)
        KE_e = g_d @ self.KE6
        vals = KE_e.ravel()[self.keep]
        self.K.data[...] = cp.bincount(self.pos, weights=vals, minlength=self.nnz)
        if not self.planned:
            self.solver.plan()
            self.planned = True
        self.solver.factorize()

    def solve(self, b):
        self.b[...] = b[self.free]
        self.out[self.free] = self.solver.solve().astype(F32)
        return self.out

    def free_solver(self):
        try:
            self.solver.free()
        except Exception:
            pass


def _sl(ax, s, nd=4):
    return tuple(s if d == ax else slice(None) for d in range(nd))


class OrthoMGCG:
    def __init__(self, nx, ny, nz, dx, dz, D6, fm, nu_s=2, omega=1.6, coarse_nodes=12000, cheb=True, cheb_alpha=0.15):
        self.levels = [OrthoLevel(nx, ny, nz, dx, dx, dz, D6, fm)]
        self.axes = []
        self.nu_s, self.omega, self.cheb, self.cheb_alpha = nu_s, omega, cheb, cheb_alpha
        while self.levels[-1].nn > coarse_nodes:
            L = self.levels[-1]
            ev = (L.nx % 2 == 0, L.ny % 2 == 0, L.nz % 2 == 0)
            if L.dz < 0.7 * L.dx and ev[2]:
                ax = (False, False, True)
            elif all(ev):
                ax = (True, True, True)
            elif ev[0] and ev[1]:
                ax = (True, True, False)
            else:
                break
            f = [2 if a else 1 for a in ax]
            a = L.fm.reshape(L.shape)
            for d in range(3):
                if ax[d]:
                    lo = cp.concatenate([cp.ones_like(a[_sl(d, slice(0, 1), 3)]), a[_sl(d, slice(0, -1), 3)]], d)
                    hi = cp.concatenate([a[_sl(d, slice(1, None), 3)], cp.ones_like(a[_sl(d, slice(0, 1), 3)])], d)
                    a = cp.minimum(cp.minimum(lo, a), hi)[_sl(d, slice(0, None, 2), 3)]
            self.levels.append(OrthoLevel(L.nx // f[0], L.ny // f[1], L.nz // f[2],
                                          L.dx * f[0], L.dy * f[1], L.dz * f[2], D6,
                                          cp.ascontiguousarray(a).ravel()))
            self.axes.append(ax)
        self.coarse = OrthoCoarseDirect(self.levels[-1])
        self.bufs = []
        for l, L in enumerate(self.levels[:-1]):
            nd = 3 * L.nn
            self.bufs.append((None if l == 0 else cp.empty(nd, F32),
                              cp.empty(nd, F32), cp.empty(nd, F32), cp.empty(nd, F32)))
        self.rc_coarse = cp.empty(3 * self.levels[-1].nn, F32)
        self.dots = cp.zeros(1, cp.float64)

    def describe(self):
        return " → ".join(f"{L.nx}×{L.ny}×{L.nz}({L.dx:g}×{L.dy:g}×{L.dz:g})" for L in self.levels)

    def update(self, g6):
        g6_d = cp.asarray(g6, F32).ravel()
        self.levels[0].set_g6(g6_d)
        self.levels[0].estimate_omega(self.omega)
        for l, ax in enumerate(self.axes):
            L = self.levels[l]
            a = L.g6.reshape(L.nx, L.ny, L.nz, 6)
            for d in range(3):
                if ax[d]:
                    a = 0.5 * (a[_sl(d, slice(0, None, 2), 4)] + a[_sl(d, slice(1, None, 2), 4)])
            self.levels[l + 1].set_g6(cp.ascontiguousarray(a).ravel())
            self.levels[l + 1].estimate_omega(self.omega)
        self.coarse.factor(self.levels[-1].g6)

    def _weights(self, l):
        L = self.levels[l]
        if self.cheb:
            return T3._cheb_weights(L.lam, self.nu_s, self.omega, self.cheb_alpha)
        return [L.omega] * self.nu_s

    def _vcycle(self, l, b):
        if l == len(self.levels) - 1:
            return self.coarse.solve(b)
        OK = _OK()
        K_t3 = T3._K()
        L, Lc, ax = self.levels[l], self.levels[l + 1], self.axes[l]
        _, u0, u1, rbuf = self.bufs[l]
        ws = self._weights(l)
        dims = (np.int32(L.nx), np.int32(L.ny), np.int32(L.nz))
        blk = _blocks(L.nn)
        tb = (_TB,)
        OK["kjacobi3_0"](blk, tb, (b, u0, L.d3inv, ws[0], np.int64(L.nn)))
        u_cur, u_tmp = u0, u1
        for s in range(1, self.nu_s):
            OK["kjacobi3_ortho"](blk, tb, (u_cur, b, u_tmp, L.g6, L.KE6, L.d3inv, L.fm8, ws[s], *dims))
            u_cur, u_tmp = u_tmp, u_cur
        OK["kresid_ortho"](blk, tb, (u_cur, b, rbuf, L.g6, L.KE6, L.fm8, *dims))
        rc = self.rc_coarse if l + 1 == len(self.levels) - 1 else self.bufs[l + 1][0]
        K_t3["krestrict"](_blocks(Lc.nn), tb, (rbuf, rc, Lc.fm8, *dims,
                                                np.int32(ax[0]), np.int32(ax[1]), np.int32(ax[2])))
        e = self._vcycle(l + 1, rc)
        K_t3["kprolong"](blk, tb, (e, u_cur, L.fm8, *dims,
                                   np.int32(ax[0]), np.int32(ax[1]), np.int32(ax[2])))
        for s in range(self.nu_s):
            OK["kjacobi3_ortho"](blk, tb, (u_cur, b, u_tmp, L.g6, L.KE6, L.d3inv, L.fm8, ws[self.nu_s - 1 - s], *dims))
            u_cur, u_tmp = u_tmp, u_cur
        return u_cur

    def solve(self, b, x0=None, tol=1e-4, maxit=400, fcg_m=6):
        """FCG(6) + 3×3 块 Jacobi MGCG 求解。"""
        L0 = self.levels[0]
        dims = (np.int32(L0.nx), np.int32(L0.ny), np.int32(L0.nz))
        blk = _blocks(L0.nn)
        tb = (_TB,)
        bn = float(cp.linalg.norm(b))
        if bn == 0.0:
            return cp.zeros_like(b), 0
        x = cp.zeros_like(b) if x0 is None else x0.copy()
        r = b.copy()
        if x0 is not None:
            _OK()["kresid_ortho"](blk, tb, (x, b, r, L0.g6, L0.KE6, L0.fm8, *dims))
        rn = float(cp.linalg.norm(r))
        if rn <= tol * bn:
            return x, 0
        ps, qs, pqs = [], [], []
        it = 0
        for it in range(1, maxit + 1):
            z = self._vcycle(0, r)
            p = z.copy()
            for pj, qj, pqj in zip(ps, qs, pqs):
                beta = float(cp.dot(z, qj)) / pqj
                p -= F32(beta) * pj
            q = cp.empty_like(p)
            self.dots[0] = 0.0
            _OK()["kmul_ortho_dot"](blk, tb, (p, q, L0.g6, L0.KE6, L0.fm8, self.dots, *dims))
            pq = float(self.dots[0])
            if pq <= 0.0:
                break
            alpha = float(cp.dot(p, r)) / pq
            x += F32(alpha) * p
            r -= F32(alpha) * q
            rn = float(cp.linalg.norm(r))
            if rn <= tol * bn:
                break
            ps.append(p)
            qs.append(q)
            pqs.append(pq)
            if len(ps) > fcg_m:
                ps.pop(0)
                qs.pop(0)
                pqs.pop(0)
        return x, it

    def free(self):
        self.coarse.free_solver()


# ======================= 混精度残差修正包装器 =======================
class OrthoGPUFE:
    """支持混合精度外修正（rel_res <= 1e-6）、正交各向异性应力/Tsai-Wu 及屈曲求解。"""

    def __init__(self, nx, ny, nz, dx, dz, fm, D_petg=None, mat_cfc=CP.CFC_MAT):
        self.nx, self.ny, self.nz = int(nx), int(ny), int(nz)
        self.dx, self.dz = float(dx), float(dz)
        self.nn = (nx + 1) * (ny + 1) * (nz + 1)
        self.nel = nx * ny * nz
        self.D_petg = CP.petg_D() if D_petg is None else D_petg
        self.basis_cfc, self.D_loc = ortho_3d_basis(mat_cfc)
        self.D6 = [self.D_petg] + list(self.basis_cfc)
        self.mat_cfc = mat_cfc
        self.fm = cp.asarray(fm, F32)
        self.fm64 = self.fm.astype(cp.float64)
        self.mg = OrthoMGCG(nx, ny, nz, dx, dz, self.D6, self.fm)
        self.KE6_64 = cp.asarray(self.mg.levels[0].KE6_np.reshape(6, 576), cp.float64)
        self.B0 = T3._hex_B(dx, dx, dz, 0, 0, 0)
        self.DB6 = cp.asarray(np.stack([D @ self.B0 for D in self.D6], axis=0).reshape(6, 144), F32)
        self.B0_32 = cp.asarray(self.B0.ravel(), F32)
        self.g6 = None

    def set_material(self, gp, gf, theta, gmin=1e-6):
        g6_np = pack_g6(gp, gf, theta, gmin=gmin)
        self.g6 = cp.asarray(g6_np, F32).ravel()
        self.mg.update(self.g6)

    def k64(self, v, fm64=None):
        out = cp.empty_like(v)
        fm_use = self.fm64 if fm64 is None else fm64
        _OK()["kmul_ortho64"](_blocks(self.nn), (_TB,), (v, out, self.g6, self.KE6_64, fm_use,
                                                         np.int32(self.nx), np.int32(self.ny), np.int32(self.nz)))
        return out

    def solve(self, f_vec, tol=1e-6, inner=3e-4):
        b = cp.asarray(f_vec, cp.float64) * self.fm64
        bn = float(cp.linalg.norm(b))
        x = cp.zeros(3 * self.nn, cp.float64)
        its = 0
        if bn > 0.0:
            for _ in range(15):
                r = b - self.k64(x)
                rn = float(cp.linalg.norm(r))
                if rn <= tol * bn:
                    break
                d, k = self.mg.solve((r / rn).astype(F32), None, tol=min(0.5, max(0.15 * tol * bn / rn, inner)))
                x += d.astype(cp.float64) * rn
                its += k
        return x.astype(F32), its

    def stress_and_failure(self, U, gp, gf, theta, solid_mask):
        """
        计算体素全局应力 sig_glob（用于屈曲）、局部纤维主向应力 σ1、横向 σ2、层间 σ3/τ13/τ23 及 Tsai-Wu 失效指数。
        """
        U_d = cp.asarray(U, F32)
        sig_g = cp.empty(6 * self.nel, F32)
        eps_g = cp.empty(6 * self.nel, F32)
        dims = (np.int32(self.nx), np.int32(self.ny), np.int32(self.nz))
        _OK()["kstress_ortho"](_blocks(self.nel), (_TB,), (U_d, sig_g, self.g6, self.DB6, *dims))
        _OK()["kstrain_center"](_blocks(self.nel), (_TB,), (U_d, eps_g, self.B0_32, *dims))

        sig_np = cp.asnumpy(sig_g).reshape(-1, 6)
        eps_np = cp.asnumpy(eps_g).reshape(-1, 6)
        solid_f = np.asarray(solid_mask, bool).ravel()
        gf_f = np.asarray(gf, float).ravel()
        gp_f = np.asarray(gp, float).ravel()
        th_f = np.asarray(theta, float).ravel()

        # 全局 von Mises 与 Z 层间应力（仅统计实体体素）
        S_s = sig_np[solid_f]
        vm = np.sqrt(0.5 * ((S_s[:, 0] - S_s[:, 1]) ** 2 + (S_s[:, 1] - S_s[:, 2]) ** 2 + (S_s[:, 2] - S_s[:, 0]) ** 2)
                     + 3.0 * (S_s[:, 3] ** 2 + S_s[:, 4] ** 2 + S_s[:, 5] ** 2))
        inter_t = np.maximum(0.0, S_s[:, 2])
        inter_s = np.hypot(S_s[:, 4], S_s[:, 5])

        # 局部纤维坐标系（只看真正铺有 CFC 纤维的体素 gf >= 0.25）
        cfc_sel = solid_f & (gf_f >= 0.25)
        sig1_max = sig1_999 = sig1_min = tw_999 = tw_max = 0.0
        if np.any(cfc_sel):
            e_c = eps_np[cfc_sel]
            th_c = th_f[cfc_sel]
            c, s = np.cos(th_c), np.sin(th_c)
            # 旋转全局应变到局部纤维坐标系
            e11 = c * c * e_c[:, 0] + s * s * e_c[:, 1] + c * s * e_c[:, 3]
            e22 = s * s * e_c[:, 0] + c * c * e_c[:, 1] - c * s * e_c[:, 3]
            e33 = e_c[:, 2]
            e12 = -2.0 * c * s * e_c[:, 0] + 2.0 * c * s * e_c[:, 1] + (c * c - s * s) * e_c[:, 3]
            e23 = c * e_c[:, 4] - s * e_c[:, 5]
            e31 = s * e_c[:, 4] + c * e_c[:, 5]
            eps_loc = np.column_stack([e11, e22, e33, e12, e23, e31])
            sig_loc = eps_loc @ self.D_loc.T

            M = self.mat_cfc
            s1, s2, s3, t12, t23, t31 = [sig_loc[:, i] for i in range(6)]
            F1 = 1.0 / M["S1_T"] - 1.0 / M["S1_C"]
            F11 = 1.0 / (M["S1_T"] * M["S1_C"])
            F2 = 1.0 / M["S2_T"] - 1.0 / M["S2_C"]
            F22 = 1.0 / (M["S2_T"] * M["S2_C"])
            F3 = 1.0 / M["S3_T"] - 1.0 / M["S3_C"]
            F33 = 1.0 / (M["S3_T"] * M["S3_C"])
            F12 = -0.5 * np.sqrt(F11 * F22)
            F13 = -0.5 * np.sqrt(F11 * F33)
            F23 = -0.5 * np.sqrt(F22 * F33)
            tw = (F1 * s1 + F2 * s2 + F3 * s3
                  + F11 * s1 ** 2 + F22 * s2 ** 2 + F33 * s3 ** 2
                  + 2 * F12 * s1 * s2 + 2 * F13 * s1 * s3 + 2 * F23 * s2 * s3
                  + (t12 / M["S12"]) ** 2 + (t23 / M["S23"]) ** 2 + (t31 / M["S13"]) ** 2)
            sig1_max = float(np.max(s1))
            sig1_min = float(np.min(s1))
            sig1_999 = float(np.percentile(np.abs(s1), 99.9))
            tw_max = float(np.max(tw))
            tw_999 = float(np.percentile(tw, 99.9))

        return sig_np, dict(
            vm_999=round(float(np.percentile(vm, 99.9)), 3),
            vm_max=round(float(np.max(vm)), 3),
            inter_t_999=round(float(np.percentile(inter_t, 99.9)), 3),
            inter_s_999=round(float(np.percentile(inter_s, 99.9)), 3),
            sig1_max=round(sig1_max, 2),
            sig1_min=round(sig1_min, 2),
            sig1_abs_999=round(sig1_999, 2),
            tsai_wu_999=round(tw_999, 4),
            tsai_wu_max=round(tw_max, 4),
        )

    def buckling(self, U, solid_mask, fm_use=None, nvec=8, iters=20, tol=1e-3, seed=0):
        """基于真实正交各向异性单元应力的 3D 线性屈曲分析（K φ = λ (-K_G) φ）。"""
        sig_g = cp.empty(6 * self.nel, F32)
        _OK()["kstress_ortho"](_blocks(self.nel), (_TB,), (cp.asarray(U, F32), sig_g, self.g6, self.DB6,
                                                          np.int32(self.nx), np.int32(self.ny), np.int32(self.nz)))
        sig_g = sig_g.reshape(-1, 6)
        sig_g[~cp.asarray(solid_mask, bool).ravel()] = 0.0
        sig_flat = sig_g.ravel()

        fm = self.fm if fm_use is None else cp.asarray(fm_use, F32)
        fm64 = fm.astype(cp.float64)
        Mg32 = N3.geo_mats(self.dx, self.dx, self.dz).astype(F32)
        Mg64 = N3.geo_mats(self.dx, self.dx, self.dz)
        sig64 = sig_flat.astype(cp.float64)
        dims = (np.int32(self.nx), np.int32(self.ny), np.int32(self.nz))
        kgeo32 = N3._kfun("kgeo")
        kgeo64 = N3._kfun("kgeo64")

        def KG(v):
            out = cp.empty_like(v)
            kgeo32(_blocks(self.nn), (_TB,), (v, out, sig_flat, Mg32, fm, *dims))
            return out

        def KG64(v):
            out = cp.empty_like(v)
            kgeo64(_blocks(self.nn), (_TB,), (v, out, sig64, Mg64, fm, *dims))
            return out

        rng = np.random.default_rng(seed)
        n = 3 * self.nn
        X = [cp.asarray(rng.standard_normal(n), F32) * fm for _ in range(nvec)]
        mu_old = None
        shift = 0.0
        mu = np.zeros(nvec)
        for it in range(iters):
            Z = [self.mg.solve(-KG(x), None, tol=1e-4)[0] + F32(shift) * x for x in X]
            G = cp.stack(Z)
            Am = np.zeros((nvec, nvec))
            Bm = np.zeros((nvec, nvec))
            for j in range(nvec):
                zj = Z[j].astype(cp.float64)
                ga, kz = -KG64(zj), self.k64(zj, fm64)
                for i in range(j, nvec):
                    zi = Z[i].astype(cp.float64) if i != j else zj
                    Am[i, j] = Am[j, i] = float(cp.dot(zi, ga))
                    Bm[i, j] = Bm[j, i] = float(cp.dot(zi, kz))
            Lb = np.linalg.cholesky(Bm)
            Li = np.linalg.inv(Lb)
            mu, V = np.linalg.eigh(Li @ Am @ Li.T)
            C = Li.T @ V
            order = np.argsort(-np.abs(mu))
            mu = mu[order]
            C = C[:, order]
            X = list(cp.asarray(C.T, F32) @ G)
            X = [x / cp.linalg.norm(x) for x in X]
            pos = mu[mu > 0]
            shift = max(shift, 1.05 * float(-mu.min())) if mu.min() < 0 else shift
            if mu_old is not None and pos.size and abs(pos.max() - mu_old) < tol * abs(pos.max()):
                break
            mu_old = pos.max() if pos.size else None
        pos = mu[mu > 0]
        lam = 1.0 / pos.max() if pos.size else float("inf")
        return float(lam), it + 1

    def free(self):
        self.mg.free()
        cp.get_default_memory_pool().free_all_blocks()


# ======================= 支撑 17 工况全复核（对比 PETG 基线） =======================
def verify_support_cf(layer_polys, layer_is_cfc, n_loops=2, core_infill=1.0,
                      hxy=0.8, dz=CP.CFC_LH, ref_verify_path=f"{P.OUT_DIR}/model_noinfill_clampfillrev_lv020_oct_spline/verify.json"):
    t0 = time.time()
    NT = int(round(CP.T_CF / dz))
    assert abs(NT * dz - CP.T_CF) < 1e-6
    NZ = -(-NT // 16) * 16
    mult = 32
    dom_outer, _ = P.geometry(False)
    NX = int(-(-int(np.ceil(dom_outer.bounds[2] / hxy)) // mult) * mult)
    NY = int(-(-int(np.ceil(dom_outer.bounds[3] / hxy)) // mult) * mult)
    xc = (np.arange(NX) + 0.5) * hxy
    yc = (np.arange(NY) + 0.5) * hxy
    zc = (np.arange(NZ) + 0.5) * dz

    vox = CF.rasterize_cfc_3d(layer_polys, layer_is_cfc, xc, yc, zc, layer_h=dz,
                              n_loops=n_loops, core_infill=core_infill, ss=4)
    solid = vox["solid"]

    # 夹头与固定贴合条在芯层仍保持 100% 实心，不打稀疏填充
    if core_infill < 0.999:
        jnt_pre = shapely.contains_xy(shapely.unary_union([CP.cf_joint_clamps(j) for j in P.JOINTS]),
                                      xc[:, None], yc[None, :]) & solid[:, :, :NT].any(axis=2)
        for k_ in range(NT):
            if not layer_is_cfc[k_]:
                vox["gp"][:, :, k_] = np.where(jnt_pre, vox["solid_frac"][:, :, k_], vox["gp"][:, :, k_])

    # 边界条件与载荷（严格对齐 topopt3d_noinfill.py 物理载荷值，适应新厚度 T_CF 与插指位置）
    IN, JN = np.meshgrid(np.arange(NX + 1), np.arange(NY + 1), indexing="ij")
    xn, yn = IN * hxy, JN * hxy

    def adj(c2):
        s = np.pad(c2, 1)
        return s[:-1, :-1] | s[1:, :-1] | s[:-1, 1:] | s[1:, 1:]

    mid = P.mid_span("joints")
    w = 3.2
    solid_xy = solid[:, :, :NT].any(axis=2)
    jnt_geom = shapely.unary_union([CP.cf_joint_clamps(j) for j in P.JOINTS])
    jnt_xy = shapely.contains_xy(jnt_geom, xc[:, None], yc[None, :]) & solid_xy
    surf_xy = shapely.contains_xy(P.sn_rect(-w, P.S_END, -w, 0.0), xc[:, None], yc[None, :]) & solid_xy
    sc_xy, _ = P.xy2sn(xc[:, None], yc[None, :])
    surf_xy &= ~((sc_xy > mid[0]) & (sc_xy < mid[1]))
    lip_xy = shapely.contains_xy(P.sn_rect(-w, 0.0, 0.0, P.LIP_H), xc[:, None], yc[None, :]) & solid_xy
    feet_xy = shapely.contains_xy(shapely.union(box(0, 0, P.FOOT_LEN, w), box(P.X_MAX - P.FOOT_LEN, 0, P.X_MAX, w)),
                                  xc[:, None], yc[None, :]) & solid_xy

    top = adj(surf_xy)
    lipback = adj(lip_xy)
    jn = adj(jnt_xy)
    nn = (NX + 1) * (NY + 1) * (NZ + 1)
    # 节点是否邻接至少一个实体体素（兼容台阶厚度支撑，避免向空域节点施加外力）
    s_pad = np.pad(solid, 1)
    node_solid = np.zeros((NX + 1, NY + 1, NZ + 1), bool)
    for di in (0, 1):
        for dj in (0, 1):
            for dk in (0, 1):
                node_solid |= s_pad[di:di + NX + 1, dj:dj + NY + 1, dk:dk + NZ + 1]
    zn = np.arange(NZ + 1) <= NT
    m3 = lambda m2: ((m2[:, :, None] & zn[None, None, :]) & node_solid).ravel() if m2.dtype == bool else ((m2[:, :, None] * zn[None, None, :]) * node_solid).ravel()
    s_n, _ = P.xy2sn(xn, yn)

    F, names = [], []
    new = lambda: np.zeros(3 * nn)

    def add(Fv, m2, f):
        idx = np.nonzero(m3(m2))[0]
        assert idx.size > 0, f"加载区无节点"
        for d in range(3):
            Fv[3 * idx + d] += f[d] / idx.size

    def press(Fv, s0, s1, Fm):
        fn = -Fm * np.cos(P.TH) * P.N
        fu = -Fm * np.sin(P.TH) * P.U
        add(Fv, top & (s_n >= s0) & (s_n <= s1), (fn[0], fn[1], 0.0))
        add(Fv, lipback, (fu[0], fu[1], 0.0))

    f = new(); press(f, 5, P.S_END, 0.7 * P.W1); press(f, 180, P.S_END, 0.3 * P.W1); F.append(f); names.append("自重")
    f = new(); press(f, 10, 40, P.F_PRESS); F.append(f); names.append("前压")
    f = new(); press(f, 175, P.S_END, P.F_PRESS); F.append(f); names.append("后压")
    f = new(); add(f, top & (s_n >= 185) & (s_n <= P.S_END), (P.F_PUSH, 0, 0)); F.append(f); names.append("后推")
    f = new(); add(f, lipback, (-P.F_PUSH, 0, 0)); F.append(f); names.append("前推")
    f = new(); fl = -P.F_LIP_IMPACT * P.U; add(f, lipback, (fl[0], fl[1], 0)); F.append(f); names.append("前挡冲击")
    f = new(); add(f, top & (s_n >= 0) & (s_n <= P.S_END), (0, 0, P.F_SIDE)); F.append(f); names.append("侧推")
    f = new(); add(f, top & (s_n >= P.S_END / 2) & (s_n <= P.S_END), (0, 0, P.F_SIDE)); F.append(f); names.append("侧推后段")

    # z向体力
    mass_e = (vox["gp"] * CP.PETG_MAT["rho"] + vox["gf"] * CP.CFC_MAT["rho"])
    tot_mass = float(mass_e.sum()) * (hxy * hxy * dz)
    e_lat = mass_e * (N3.F_LAT / tot_mass) * (hxy * hxy * dz / 8.0)
    nf = np.zeros((NX + 1, NY + 1, NZ + 1))
    for a in range(8):
        di, dj, dk = a & 1, (a >> 1) & 1, a >> 2
        nf[di:di + NX, dj:dj + NY, dk:dk + NZ] += e_lat
    f = new(); f[2::3] = nf.ravel(); F.append(f); names.append("z向体力")

    for sgn, sfx in ((1, ""), (-1, "反")):
        for j in P.JOINTS:
            fj = sgn * np.asarray(P.F_JOINT, float)
            w3 = m3(P.slot_bearing_arms(j, xn, yn, fj, 0.75 * hxy) * jn)
            assert w3.sum() > 0, f"横梁加载无节点: {j['name']}"
            f = new()
            for d in range(2):
                f[d::3] += fj[d] * w3 / w3.sum()
            ax_ = np.zeros((NX + 1, NY + 1, NZ + 1), bool)
            if sgn > 0:
                ax_[:, :, 0] = jn & P.hook_strip(j, xn, yn, 0.75 * hxy)
            else:
                ax_[:, :, NT] = jn & shapely.contains_xy(P.joint_rect(P.BEAM_W, P.BEAM_H, j), xn, yn) & ~shapely.contains_xy(P.joint_slot(j), xn, yn)
            idx = np.nonzero(ax_.ravel())[0]
            assert idx.size > 0
            f[3 * idx + 2] += sgn * P.F_JOINT_Z / idx.size
            F.append(f); names.append("横梁·" + j["cn"] + sfx)

    f = new(); press(f, 10, 40, 150.0); F.append(f); names.append("前部误用150N")
    f = new(); press(f, 175, P.S_END, 150.0); F.append(f); names.append("后部误用150N")

    # 支承边界条件（单件 fm_single 与装配态 fm_asm）
    fixed = np.zeros(3 * nn, bool)
    pad = adj(feet_xy | jnt_xy) & (JN == 0)
    for m2, how in ((pad & (xn <= P.FOOT_LEN + 1e-9), P.FRONT_FIX),
                    (pad & (xn >= P.X_MAX - P.FOOT_LEN - 1e-9) & (xn <= P.X_MAX + 1e-9), P.REAR_FIX)):
        idx = np.nonzero(m3(m2))[0]
        assert idx.size > 0
        for d, ch in enumerate("xy"):
            if ch in how:
                fixed[3 * idx + d] = True
        fixed[3 * idx + 2] = True
    fm_single = (~fixed).astype(np.float32)

    # 装配态：所有三个接口的卡钩搭接带（z=0）与台肩顶面（z=NT）z 向固定
    fixed_asm = fixed.copy()
    for j in P.JOINTS:
        h0 = np.zeros((NX + 1, NY + 1, NZ + 1), bool)
        h0[:, :, 0] = jn & P.hook_strip(j, xn, yn, 0.75 * hxy)
        h0[:, :, NT] = jn & shapely.contains_xy(P.joint_rect(P.BEAM_W, P.BEAM_H, j), xn, yn) & ~shapely.contains_xy(P.joint_slot(j), xn, yn)
        fixed_asm[3 * np.nonzero(h0.ravel())[0] + 2] = True
    fm_asm = (~fixed_asm).astype(np.float32)

    # 创建两套 FE（单片 & 装配态共用一个 mg 只需按边界切换或建两个；这里依次建并释放更省显存）
    asm_set = set(N3.ASM_CASES)
    comps = np.zeros(len(names), dtype=np.float64)
    stresses = [None] * len(names)
    cg_its = np.zeros(len(names), dtype=int)
    buckling = {}

    for group_name, fm_cur, want_idx in (
        ("单片约束", fm_single, [i for i, nm in enumerate(names) if nm not in asm_set]),
        ("装配态约束", fm_asm, [i for i, nm in enumerate(names) if nm in asm_set]),
    ):
        fe = OrthoGPUFE(NX, NY, NZ, hxy, dz, fm_cur)
        fe.set_material(vox["gp"], vox["gf"], vox["theta"])
        print(f"[support_cf FE] {group_name} ({fe.mg.describe()})", flush=True)
        U_cache = {}
        for i in want_idx:
            nm = names[i]
            # 150 N 误用按 30 N 按压同约束同分布直接缩比
            if nm == "前部误用150N" and "前压" in U_cache:
                scale = 150.0 / P.F_PRESS
                U_i = U_cache["前压"] * F32(scale)
                comps[i] = comps[names.index("前压")] * (scale ** 2)
                its = 0
            elif nm == "后部误用150N" and "后压" in U_cache:
                scale = 150.0 / P.F_PRESS
                U_i = U_cache["后压"] * F32(scale)
                comps[i] = comps[names.index("后压")] * (scale ** 2)
                its = 0
            else:
                U_i, its = fe.solve(F[i], tol=1e-6)
                comps[i] = float(np.dot(F[i], cp.asnumpy(U_i)))
                if nm in ("前压", "后压"):
                    U_cache[nm] = U_i
            cg_its[i] = its
            _, st = fe.stress_and_failure(U_i, vox["gp"], vox["gf"], vox["theta"], solid)
            U_np = cp.asnumpy(U_i).reshape(-1, 3)
            st["max_disp_mm"] = round(float(np.linalg.norm(U_np, axis=1).max()), 4)
            st["z_disp_mm"] = round(float(np.abs(U_np[:, 2]).max()), 4)
            st["工况"] = nm
            stresses[i] = st
            if nm in ("前部误用150N", "后部误用150N"):
                lam, bit = fe.buckling(U_i, solid, fm_use=fm_cur, nvec=8, iters=20)
                buckling[nm] = round(lam, 2)
                print(f"  {nm} 线性屈曲系数 λ = {lam:.2f} ({bit} iters)", flush=True)
        fe.free()

    # 对比 PETG 基线
    ref = json.load(open(ref_verify_path))
    ref_2d = np.array(ref["results"]["二维方案（墙+表皮+15%填充）"]["comp"], dtype=float)
    ref_3d = np.array(ref["results"]["无填充三维优化（屈曲 ≥ 20，最薄 1.9 mm）"]["comp"], dtype=float)
    imp = np.array([N3.IMP.get(k, 0.5) for k in names], dtype=float)
    w_eval = imp / ref_2d
    rel_2d = comps / ref_2d
    rel_3d = comps / ref_3d
    weighted_vs_2d = float((w_eval * comps).sum() / (w_eval * ref_2d).sum())
    weighted_vs_3d = float((w_eval * comps).sum() / (w_eval * ref_3d).sum())

    res = dict(
        part="support",
        grid=[NX, NY, NZ],
        hxy=hxy,
        dz=dz,
        T_CF=CP.T_CF,
        names=names,
        comp=comps.tolist(),
        rel_vs_petg2d=np.round(rel_2d, 4).tolist(),
        rel_vs_petg3d=np.round(rel_3d, 4).tolist(),
        weighted_vs_petg2d=round(weighted_vs_2d, 4),
        weighted_vs_petg3d=round(weighted_vs_3d, 4),
        buckling=buckling,
        stresses=stresses,
        cg_its=cg_its.tolist(),
        time_s=round(time.time() - t0, 1),
    )
    print(f"[support_cf] 加权柔度/PETG2D = {weighted_vs_2d:.4f} (PETG正式3D={ref['results']['无填充三维优化（屈曲 ≥ 20，最薄 1.9 mm）']['weighted']:.4f}), "
          f"相对PETG3D = {weighted_vs_3d:.4f}, 屈曲 = {buckling}, 用时 {res['time_s']}s", flush=True)
    return res


# ======================= 面板 / 后横梁 11 工况非线性单向接触复核 =======================
def verify_link_cf(part, layer_polys, layer_is_cfc, n_loops=2, core_infill=1.0,
                   hxy=1.0, dz=2.0 * CP.CFC_LH):
    t0 = time.time()
    H_full = CP.H_LINK_JOINT
    NT = int(round(H_full / dz))
    assert abs(NT * dz - H_full) < 1e-6
    NZ = -(-NT // 16) * 16
    mult = 32

    lay = L3.part_layout(part, H=max(P.BEAM_W, H_full), width=50.0 if part == "beam" else None)
    VC, VLEN, V0, joints = lay["VC"], lay["VLEN"], lay["V0"], lay["joints"]
    HALF, L = CP.HALF_CF, CP.L_CF
    UE = 22.0
    W = L + 2 * UE
    Na = int(np.ceil(W / hxy - 1e-9))
    Nv = int(np.ceil(VLEN / hxy - 1e-9))
    NX = -(-Na // mult) * mult
    NY = -(-Nv // mult) * mult
    i0, j0 = (NX - Na) // 2, (NY - Nv) // 2
    a0 = (W - Na * hxy) / 2 - i0 * hxy
    v0 = (VLEN - Nv * hxy) / 2 - j0 * hxy
    xc = a0 + (np.arange(NX) + 0.5) * hxy
    yc = v0 + (np.arange(NY) + 0.5) * hxy
    zc = (np.arange(NZ) + 0.5) * dz
    an = a0 + np.arange(NX + 1) * hxy
    vn = v0 + np.arange(NY + 1) * hxy
    zn = np.arange(NZ + 1) * dz

    # 把打印坐标（中心在 X=0, Y=0）平移到体素优化坐标（X + HALF + UE, Y + V0）
    shifted_polys = [affinity.translate(p, HALF + UE, V0) if (p is not None and not p.is_empty) else p
                     for p in layer_polys]
    vox = CF.rasterize_cfc_3d(shifted_polys, layer_is_cfc, xc, yc, zc, layer_h=CP.CFC_LH,
                              n_loops=n_loops, core_infill=core_infill, ss=4)
    solid = vox["solid"]

    # 端头插指与台肩保持 100% 实心，仅跨中纯塑芯层做稀疏填充
    if core_infill < 0.999:
        end_mask = ((xc < UE + 3.0) | (xc > UE + L - 3.0))[:, None] & np.ones((1, NY), bool)
        for k_ in range(NT):
            sub_is_cfc = any(bool(layer_is_cfc[min(len(layer_is_cfc) - 1, int((zc[k_] - 0.5 * dz + (s + 0.5) * CP.CFC_LH) / CP.CFC_LH))])
                             for s in range(max(1, int(round(dz / CP.CFC_LH)))))
            if not sub_is_cfc:
                vox["gp"][:, :, k_] = np.where(end_mask, vox["solid_frac"][:, :, k_], vox["gp"][:, :, k_])

    # 识别接口接触点（台肩、槽壁、槽顶、槽底、卡子腿）
    BH2 = P.BEAM_H / 2
    YA = P.TENON_H / 2
    tol = 1e-6
    FXp = np.pad(solid, 1)

    def side(axis, plus):
        sel = [[0, 1], [0, 1], [0, 1]]
        sel[axis] = [1] if plus else [0]
        out = np.zeros((NX + 1, NY + 1, NZ + 1), bool)
        for di in sel[0]:
            for dj in sel[1]:
                for dk in sel[2]:
                    out |= FXp[di:di + NX + 1, dj:dj + NY + 1, dk:dk + NZ + 1]
        return out

    S = {(ax, pl): side(ax, pl) for ax in range(3) for pl in (False, True)}
    A = an[:, None, None]
    V = vn[None, :, None]
    Z = zn[None, None, :]
    zin = (Z >= -tol) & (Z <= H_full + tol)
    rows = []
    for ji, (s, k) in enumerate(joints):
        sx = -1 if s == "L" else 1
        af = UE if s == "L" else UE + L
        dv = V - VC[k]
        u = sx * (A - af)
        bod, sup = S[(0, s == "L")], S[(0, s != "L")]
        sh = bod & ~sup & (np.abs(u) < 0.75 * hxy) & (np.abs(dv) >= P.SLOT_A / 2 - tol) & (np.abs(dv) <= BH2 + tol) & zin
        rows.append((sh, 0, sx, ji, "台肩"))
        insup = (u >= -tol) & (u <= CP.T_CF + tol)
        for sy in (1, -1):
            face = S[(1, sy < 0)] & ~S[(1, sy > 0)] & (np.abs(dv - sy * YA) < 0.75 * hxy) & insup & zin
            rows.append((face, 1, sy, ji, "槽壁"))
        fz = (np.abs(dv) >= P.FING_IN - tol) & (np.abs(dv) <= YA + tol) & insup
        rows.append((S[(2, False)] & ~S[(2, True)] & (np.abs(Z - H_full) < 0.5 * dz) & fz, 2, 1, ji, "槽顶"))
        rows.append((S[(2, True)] & ~S[(2, False)] & (np.abs(Z) < 0.5 * dz) & fz, 2, -1, ji, "槽底"))
        hk = S[(0, s == "R")] & ~S[(0, s == "L")] & (np.abs(u - CP.NOTCH_U1_CF) < 0.75 * hxy) & \
            (np.abs(dv) >= P.NECK_Y + P.NOTCH_R - tol) & (np.abs(dv) <= YA + tol) & zin
        rows.append((hk, 0, -sx, ji, "卡子"))

    node_l, ax_l, n_l, jj_l, kind_l = [], [], [], [], []
    for m, a_, n_, j_, k_ in rows:
        nd = np.flatnonzero(m)
        node_l.append(nd); ax_l.append(np.full(nd.size, a_)); n_l.append(np.full(nd.size, float(n_)))
        jj_l.append(np.full(nd.size, j_)); kind_l += [k_] * nd.size
    node, ax, n_dir, jj = map(np.concatenate, (node_l, ax_l, n_l, jj_l))
    kind = np.array(kind_l)
    dof = 3 * node + ax
    _, first = np.unique(dof, return_index=True)
    first = np.sort(first)
    c_dict = dict(node=node[first], ax=ax[first], n=n_dir[first], j=jj[first], kind=kind[first], dof=dof[first])
    ii, r_ = np.divmod(c_dict["node"], (NY + 1) * (NZ + 1))
    jj_n, kk_n = np.divmod(r_, NZ + 1)
    c_dict["pos"] = np.c_[an[ii], vn[jj_n], zn[kk_n]]
    c_dict["Rp"] = L3.rigid_rows(c_dict["pos"] - np.array([W / 2, VLEN / 2, H_full / 2]), c_dict["ax"]) * np.array([1, 1, 1, 0.01, 0.01, 0.01])

    class _GStub:
        pass

    G = _GStub()
    G.part, G.VC, G.joints, G.c = part, VC, joints, c_dict
    G.body_center = lambda jidx: np.array([
        np.mean([UE - CP.T_CF / 2 if joints[q][0] == "L" else UE + L + CP.T_CF / 2 for q in jidx]),
        np.mean([VC[joints[q][1]] for q in jidx]),
        H_full / 2.0,
    ])
    cases = L3.make_cases(G, "relaxed")

    # 封装成 link3d.solve_case / contact_nl 兼容的 FE 适配器
    class _LinkOrthoFE:
        def __init__(self):
            self.nn = (NX + 1) * (NY + 1) * (NZ + 1)
            self.ones = cp.ones(3 * self.nn, cp.float64)
            self.base = OrthoGPUFE(NX, NY, NZ, hxy, dz, np.ones(3 * self.nn, np.float32))
            self.base.set_material(vox["gp"], vox["gf"], vox["theta"])
            self.hier = {}
            self.its = 0

        def _get(self, key, cdofs):
            if key not in self.hier:
                fm = cp.ones(3 * self.nn, F32)
                fm[cp.asarray(cdofs)] = 0
                mg = OrthoMGCG(NX, NY, NZ, hxy, dz, self.base.D6, fm)
                mg.update(self.base.g6)
                self.hier[key] = dict(mg=mg, fm=fm, fm64=fm.astype(cp.float64), x={})
            return self.hier[key]

        def drop(self, key=None):
            for k in (list(self.hier) if key is None else [key]):
                H = self.hier.pop(k, None)
                if H is not None:
                    H["mg"].free()
            cp.get_default_memory_pool().free_all_blocks()

        def solve(self, key, cdofs, Gv):
            H = self._get(key, cdofs)
            fm64, mg = H["fm64"], H["mg"]
            cd = cp.asarray(cdofs)
            Us, Rs = [], []
            for c_i in range(Gv.shape[1]):
                g = cp.zeros(3 * self.nn, cp.float64)
                g[cd] = cp.asarray(Gv[:, c_i])
                b = -self.base.k64(g, fm64)
                bn = float(cp.linalg.norm(b))
                x = H["x"].get(c_i)
                x = cp.zeros_like(b) if x is None else x.astype(cp.float64)
                if bn > 0.0:
                    for _ in range(15):
                        r = b - self.base.k64(x, fm64)
                        rn = float(cp.linalg.norm(r))
                        if rn <= 1e-5 * bn:
                            break
                        d, k = mg.solve((r / rn).astype(F32), None, tol=min(0.5, max(0.15 * 1e-5 * bn / rn, 3e-4)))
                        x += d.astype(cp.float64) * rn
                        self.its += k
                H["x"][c_i] = x.astype(F32)
                U = x + g
                Rs.append(cp.asnumpy(self.base.k64(U, self.ones)[cd]))
                Us.append(U.astype(F32))
            return Us, np.stack(Rs, 1)

        def free_all(self):
            self.drop(None)
            self.base.free()

    fe = _LinkOrthoFE()
    ref_rep = json.load(open(f"{P.OUT_DIR}/link3d_{part}/report.json"))
    ref_C = np.array([r["柔度"] for r in ref_rep["ref"]], dtype=float)
    petg_cad_C = np.array([r["柔度"] for r in ref_rep["new"]], dtype=float)
    weights = np.array([q.w for q in cases], dtype=float)

    results = []
    for ci, q in enumerate(cases):
        sol = L3.contact_nl(fe, G, q, verbose=False)
        _, st = fe.base.stress_and_failure(sol["U"], vox["gp"], vox["gf"], vox["theta"], solid)
        fe.drop()
        results.append(dict(
            工况=q.name,
            组=q.group,
            柔度=float(sol["C"]),
            ratio_vs_ref=round(float(sol["C"] / ref_C[ci]), 4),
            ratio_vs_petg_cad=round(float(sol["C"] / petg_cad_C[ci]), 4),
            受载位移_mm=round(float(np.abs(sol["q"]).max()), 5),
            主动集迭代=int(sol["it"]),
            **st,
        ))
    fe.free_all()

    ratios = np.array([r["ratio_vs_ref"] for r in results])
    in_m = np.array([r["组"] == "面内" for r in results])
    out_m = np.array([r["组"] == "面外" for r in results])
    w_all = float(weights @ ratios / weights.sum())
    w_in = float(weights[in_m] @ ratios[in_m] / weights[in_m].sum())
    w_out = float(weights[out_m] @ ratios[out_m] / weights[out_m].sum())
    print(f"[{part}_cf] 加权柔度比={w_all:.4f} (PETG CAD={ref_rep['weighted']:.4f}) | 面内={w_in:.4f} | 面外={w_out:.4f} | 用时 {time.time()-t0:.1f}s", flush=True)
    return dict(
        part=part,
        grid=[NX, NY, NZ],
        hxy=hxy,
        dz=dz,
        weighted=round(w_all, 4),
        weighted_in=round(w_in, 4),
        weighted_out=round(w_out, 4),
        petg_cad_weighted=ref_rep["weighted"],
        cases=results,
        time_s=round(time.time() - t0, 1),
    )


# ======================= 自检 =======================
def _selftest():
    print("=== cf_fea.py 自检 ===", flush=True)
    basis, D_loc = ortho_3d_basis()
    D_petg = CP.petg_D()
    print("1. 3D Tsai-Pagano 6 基分解精度验证通过", flush=True)

    # 2. GPU kmul_ortho vs 独立 SciPy 稀疏组装（16×8×8 夹芯悬臂梁，纤维角 30°）
    nx, ny, nz = 16, 8, 8
    dx, dz = 1.0, 0.5
    nn = (nx + 1) * (ny + 1) * (nz + 1)
    nel = nx * ny * nz
    rng = np.random.default_rng(42)
    gp = np.zeros((nx, ny, nz))
    gf = np.zeros((nx, ny, nz))
    gp[:, :, :2] = 1.0; gp[:, :, -2:] = 1.0
    gf[:, :, 2:-2] = 1.0
    theta = np.full((nx, ny, nz), np.deg2rad(30.0))

    # 独立 SciPy 组装
    T30 = _strain_rot_3d(np.deg2rad(30.0))
    D_cfc30 = T30.T @ D_loc @ T30
    KE_p = T3.hex_KE(dx, dx, dz, D_petg)
    KE_f = T3.hex_KE(dx, dx, dz, D_cfc30)
    edof = T3.grid_edof(nx, ny, nz).astype(np.int64)
    iK = np.repeat(edof, 24, axis=1).ravel()
    jK = np.tile(edof, (1, 24)).ravel()
    KE_e = gp.ravel()[:, None] * KE_p.ravel()[None, :] + gf.ravel()[:, None] * KE_f.ravel()[None, :]
    K_sp = sp.csr_matrix((KE_e.ravel(), (iK, jK)), shape=(3 * nn, 3 * nn))

    IN, JN, KN = np.meshgrid(np.arange(nx + 1), np.arange(ny + 1), np.arange(nz + 1), indexing="ij")
    fixed = (IN == 0).ravel()
    fm = np.ones(3 * nn, np.float32)
    fm[3 * np.nonzero(fixed)[0] + 0] = 0
    fm[3 * np.nonzero(fixed)[0] + 1] = 0
    fm[3 * np.nonzero(fixed)[0] + 2] = 0
    free = np.nonzero(fm > 0.5)[0]

    fe = OrthoGPUFE(nx, ny, nz, dx, dz, fm, D_petg=D_petg)
    fe.set_material(gp, gf, theta)

    u_rand = rng.standard_normal(3 * nn) * fm
    ku_ref = (K_sp @ u_rand) * fm
    ku_gpu = cp.asnumpy(fe.k64(cp.asarray(u_rand, cp.float64)))
    err_k64 = np.linalg.norm(ku_gpu - ku_ref) / np.linalg.norm(ku_ref)
    print(f"2. kmul_ortho64 vs SciPy 稀疏组装误差: {err_k64:.2e}", flush=True)
    assert err_k64 < 1e-6

    ku_gpu32 = cp.asnumpy(fe.mg.levels[0].A(cp.asarray(u_rand, F32)))
    err_k32 = np.linalg.norm(ku_gpu32 - ku_ref) / np.linalg.norm(ku_ref)
    print(f"3. kmul_ortho (fp32 去平移) vs SciPy 误差: {err_k32:.2e}", flush=True)
    assert err_k32 < 1e-5

    # 3. 悬臂梁端部加载求解对比 PyPardiso 直接法
    import pypardiso
    f_vec = np.zeros(3 * nn)
    tip = (IN == nx).ravel()
    f_vec[3 * np.nonzero(tip)[0] + 2] = -10.0 / tip.sum()
    u_ref = np.zeros(3 * nn)
    slv = pypardiso.PyPardisoSolver(mtype=2)
    u_ref[free] = slv.solve(sp.triu(K_sp[free][:, free], format="csr"), f_vec[free])
    slv.free_memory()

    u_gpu, its = fe.solve(f_vec, tol=1e-6)
    u_gpu_np = cp.asnumpy(u_gpu)
    rel_u = np.linalg.norm(u_gpu_np - u_ref) / np.linalg.norm(u_ref)
    c_ref = float(f_vec @ u_ref)
    c_gpu = float(f_vec @ u_gpu_np)
    print(f"4. OrthoMGCG 求解 vs PyPardiso: 位移误差={rel_u:.2e}, 柔度误差={abs(c_gpu-c_ref)/c_ref:.2e}, CG 迭代={its}", flush=True)
    assert rel_u < 1e-4

    # 4. 应力验证
    sig_np, st = fe.stress_and_failure(u_gpu, gp, gf, theta, np.ones((nx, ny, nz), bool))
    print(f"5. 应力校验: σ1_max={st['sig1_max']} MPa, VM_999={st['vm_999']} MPa, Tsai-Wu_max={st['tsai_wu_max']}", flush=True)

    # 5. 屈曲校验：细长悬臂压杆（纤维沿轴向 x）与同一网格 SciPy 稀疏广义特征值对比
    fe.free()
    bx, by, bz = 32, 4, 4
    bdx, bdz = 1.0, 0.5   # 32 x 4 x 2 mm 悬臂压杆
    bnn = (bx + 1) * (by + 1) * (bz + 1)
    INb, _, _ = np.meshgrid(np.arange(bx + 1), np.arange(by + 1), np.arange(bz + 1), indexing="ij")
    bfm = np.ones(3 * bnn, np.float32)
    fix_b = np.nonzero((INb == 0).ravel())[0]
    for d in range(3):
        bfm[3 * fix_b + d] = 0.0
    fe_b = OrthoGPUFE(bx, by, bz, bdx, bdz, bfm, D_petg=D_petg)
    gp_b = np.zeros((bx, by, bz))
    gf_b = np.ones((bx, by, bz))
    th_b = np.zeros((bx, by, bz))
    fe_b.set_material(gp_b, gf_b, th_b)
    f_comp = np.zeros(3 * bnn)
    tip_b = np.nonzero((INb == bx).ravel())[0]
    P_app = 50.0
    f_comp[3 * tip_b + 0] = -P_app / tip_b.size
    u_b, _ = fe_b.solve(f_comp, tol=1e-6)
    lam_b, bit = fe_b.buckling(u_b, np.ones((bx, by, bz), bool), nvec=6, iters=20)
    # 独立 SciPy 稀疏广义特征值求解同网格精确屈曲系数
    import scipy.sparse.linalg as spla
    edof_b = T3.grid_edof(bx, by, bz).astype(np.int64)
    iKb = np.repeat(edof_b, 24, axis=1).ravel()
    jKb = np.tile(edof_b, (1, 24)).ravel()
    D_cfc0 = CP.ortho_D_local()
    KE_b = T3.hex_KE(bdx, bdx, bdz, D_cfc0)
    Kb = sp.csr_matrix((np.tile(KE_b.ravel(), bx * by * bz), (iKb, jKb)), shape=(3 * bnn, 3 * bnn))
    B0_b = T3._hex_B(bdx, bdx, bdz, 0, 0, 0)
    sig_b = (cp.asnumpy(u_b)[edof_b] @ (D_cfc0 @ B0_b).T)
    Mg_b = cp.asnumpy(N3.geo_mats(bdx, bdx, bdz)).reshape(6, 8, 8)
    Hab = np.einsum("ec,cij->eij", sig_b, Mg_b)
    Kg_e = np.einsum("eij,ab->eiajb", Hab, np.eye(3)).reshape(-1, 576)
    Kgb = sp.csr_matrix((Kg_e.ravel(), (iKb, jKb)), shape=(3 * bnn, 3 * bnn))
    free_b = np.nonzero(bfm > 0.5)[0]
    Kff = Kb[free_b][:, free_b]
    Kgff = Kgb[free_b][:, free_b]
    vals, _ = spla.eigsh(-Kgff, k=2, M=Kff, which="LA")
    lam_scipy = 1.0 / float(np.max(vals))
    rel_buck = abs(lam_b - lam_scipy) / lam_scipy
    print(f"6. 屈曲校验 (悬臂压杆): GPU λ={lam_b:.4f} vs SciPy={lam_scipy:.4f} (误差 {100*rel_buck:.3f}%, {bit} iters)", flush=True)
    assert rel_buck < 0.01, f"屈曲误差过大: {rel_buck}"
    fe_b.free()
    print("cf_fea.py 自检全部通过!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        _selftest()
