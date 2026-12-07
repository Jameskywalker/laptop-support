"""
连续碳纤维（FibreSeek X-CCF）二维各向异性拓扑优化（支撑 / 面板 / 后横梁）

与纯各向同性塑料优化的区别：
1. 材料模型采用上下 CFC 夹芯 + PETG 芯等效正交各向异性平面应力刚度 D(θ) = (1 - f_cf) D_PETG + f_cf Q_CFC(θ)，
   通过 Tsai-Pagano 5 基三角分解全向量化组装。
2. 同步优化单元密度 x_e 与连续纤维主导角 θ_e（多工况应变能加权最优取向 + 向列张量平滑滤波，反映连续纤维转向半径约束）。
3. 采用腐蚀-中间-膨胀鲁棒投影（rmin = 4.2 mm, η_e = 0.70），保证优化杆件宽度天然 ≥ 3.5 mm 适配 CFC 闭环走线。

用法:
  STAND_VARIANT=desk40 .venv/bin/python cf_topopt.py --all
  STAND_VARIANT=desk40 .venv/bin/python cf_topopt.py --part support|panel|beam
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
import pypardiso
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import params as P
import topopt2d as T2
import panel as PN
import cf_params as CP

OUT = f"{P.OUT_DIR}/cf/topopt"


def _strain_rot(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([
        [c * c, s * s, c * s],
        [s * s, c * c, -c * s],
        [-2.0 * c * s, 2.0 * c * s, c * c - s * s],
    ], dtype=np.float64)


def ortho_2d_basis(f_cf=0.333):
    """计算 2D 夹芯等效刚度 D(θ) = D0 + cos(2θ) Dc2 + sin(2θ) Ds2 + cos(4θ) Dc4 + sin(4θ) Ds4。"""
    E, nu = CP.PETG_MAT["E"], CP.PETG_MAT["nu"]
    D_iso = E / (1.0 - nu ** 2) * np.array([[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, 0.5 * (1.0 - nu)]])
    Q_loc = CP.ortho_D2d_local()

    def D_exact(th):
        T = _strain_rot(th)
        return (1.0 - f_cf) * D_iso + f_cf * (T.T @ Q_loc @ T)

    angs = np.linspace(0.0, np.pi, 8, endpoint=False)
    B = np.column_stack([
        np.ones_like(angs),
        np.cos(2 * angs), np.sin(2 * angs),
        np.cos(4 * angs), np.sin(4 * angs),
    ])
    Ds = np.stack([D_exact(a) for a in angs], axis=0).reshape(8, 9)
    coeffs, *_ = np.linalg.lstsq(B, Ds, rcond=None)
    basis = [coeffs[i].reshape(3, 3) for i in range(5)]

    # 检验旋转精度
    for th in (0.17, 0.73, 1.91, -0.44):
        approx = basis[0] + np.cos(2 * th) * basis[1] + np.sin(2 * th) * basis[2] + np.cos(4 * th) * basis[3] + np.sin(4 * th) * basis[4]
        err = np.linalg.norm(approx - D_exact(th)) / np.linalg.norm(D_exact(th))
        assert err < 1e-12, f"2D 基分解误差过大: {err}"
    return basis, D_iso, Q_loc


def q4_KE_from_D(D):
    """单位厚度下由给定 3×3 弹性矩阵 D 计算 Q4 单元 8×8 刚度矩阵及单元中心应变矩阵 B0。"""
    g = 1.0 / np.sqrt(3.0)
    xin = np.array([-1.0, 1.0, 1.0, -1.0])
    etn = np.array([-1.0, -1.0, 1.0, 1.0])
    KE = np.zeros((8, 8), dtype=np.float64)
    for xi in (-g, g):
        for et in (-g, g):
            dNx = 0.25 * xin * (1.0 + et * etn) * 2.0
            dNy = 0.25 * etn * (1.0 + xi * xin) * 2.0
            B = np.zeros((3, 8), dtype=np.float64)
            B[0, 0::2] = dNx
            B[1, 1::2] = dNy
            B[2, 0::2] = dNy
            B[2, 1::2] = dNx
            KE += B.T @ D @ B * 0.25
    B0 = np.zeros((3, 8), dtype=np.float64)
    B0[0, 0::2] = 0.25 * xin * 2.0
    B0[1, 1::2] = 0.25 * etn * 2.0
    B0[2, 0::2] = 0.25 * etn * 2.0
    B0[2, 1::2] = 0.25 * xin * 2.0
    return KE, B0


class Ortho2DFEM:
    """向量化 2D 正交各向异性有限元求解器（预建上三角 CSR 稀疏模式，支持 GPU cuDSS / CPU PyPardiso）。"""

    def __init__(self, m, D_basis, groups, use_gpu=True):
        """groups: [(F_sub (ndof, nl), free_dofs, case_indices)]"""
        self.m = m
        self.KEs = []
        for D in D_basis:
            ke, B0 = q4_KE_from_D(D)
            self.KEs.append(ke.ravel())
        self.B0 = B0 / m.h
        self.groups = groups
        self.nlc = sum(len(g[2]) for g in groups)
        self.use_gpu = use_gpu
        self.g_solvers = []

        if use_gpu:
            import cupy as cp
            import cupyx.scipy.sparse as csp
            from nvmath.sparse.advanced import DirectSolver, DirectSolverMatrixType, DirectSolverMatrixViewType
            quiet = logging.getLogger("cf_topopt.cudss")
            quiet.setLevel(logging.ERROR)
            self.cp = cp
            self.KEs_gpu = cp.asarray(np.stack(self.KEs, axis=0))  # (5, 64)
            for Fg, free, idx in groups:
                nf = free.size
                fmap = np.full(m.ndof, -1, np.int64)
                fmap[free] = np.arange(nf)
                r, c = fmap[m.iK], fmap[m.jK]
                keep = (r >= 0) & (c >= 0) & (r <= c)
                ukey, pos = np.unique(r[keep] * nf + c[keep], return_inverse=True)
                rows, cols = ukey // nf, ukey % nf
                indptr = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=nf))])
                K = csp.csr_matrix((cp.zeros(ukey.size), cp.asarray(cols, dtype=cp.int32),
                                    cp.asarray(indptr, dtype=cp.int32)), shape=(nf, nf))
                Ff = cp.asfortranarray(cp.asarray(Fg[free]))
                slv = DirectSolver(K, Ff, options=dict(
                    sparse_system_type=DirectSolverMatrixType.SPD,
                    sparse_system_view=DirectSolverMatrixViewType.UPPER,
                    logger=quiet,
                ))
                self.g_solvers.append(dict(
                    keep=cp.asarray(np.nonzero(keep)[0]),
                    pos=cp.asarray(pos),
                    nnz=ukey.size,
                    K=K,
                    slv=slv,
                    planned=False,
                    free=free,
                    idx=idx,
                ))
        else:
            for Fg, free, idx in groups:
                self.g_solvers.append(dict(slv=pypardiso.PyPardisoSolver(mtype=2), Fg=Fg, free=free, idx=idx))

    def solve(self, Ek, theta):
        m = self.m
        c2, s2 = np.cos(2.0 * theta), np.sin(2.0 * theta)
        c4, s4 = np.cos(4.0 * theta), np.sin(4.0 * theta)
        if self.use_gpu:
            cp = self.cp
            wt = cp.asarray(np.column_stack([Ek, Ek * c2, Ek * s2, Ek * c4, Ek * s4]))  # (nel, 5)
            sK = (wt @ self.KEs_gpu).ravel()
            U = np.zeros((m.ndof, self.nlc), dtype=np.float64)
            for g in self.g_solvers:
                g["K"].data[...] = cp.bincount(g["pos"], weights=sK[g["keep"]], minlength=g["nnz"])
                if not g["planned"]:
                    g["slv"].plan()
                    g["planned"] = True
                g["slv"].factorize()
                u_f = cp.asnumpy(g["slv"].solve()).reshape(g["free"].size, -1)
                U[g["free"][:, None], g["idx"]] = u_f
            KE_e = (
                self.KEs[0][None, :]
                + c2[:, None] * self.KEs[1][None, :]
                + s2[:, None] * self.KEs[2][None, :]
                + c4[:, None] * self.KEs[3][None, :]
                + s4[:, None] * self.KEs[4][None, :]
            )
            return U, KE_e
        KE_e = (
            self.KEs[0][None, :]
            + c2[:, None] * self.KEs[1][None, :]
            + s2[:, None] * self.KEs[2][None, :]
            + c4[:, None] * self.KEs[3][None, :]
            + s4[:, None] * self.KEs[4][None, :]
        )
        sK = (KE_e * Ek[:, None]).ravel()
        K = sp.csr_matrix((sK, (m.iK, m.jK)), shape=(m.ndof, m.ndof))
        U = np.zeros((m.ndof, self.nlc), dtype=np.float64)
        for g in self.g_solvers:
            free = g["free"]
            Kf = sp.triu(K[free][:, free], format="csr")
            U[free[:, None], g["idx"]] = g["slv"].solve(Kf, g["Fg"][free]).reshape(free.size, -1)
            g["slv"].free_memory()
        return U, KE_e

    def close(self):
        if self.use_gpu:
            for g in self.g_solvers:
                try:
                    g["slv"].free()
                except Exception:
                    pass
            self.cp.get_default_memory_pool().free_all_blocks()


def optimal_angles(U, m, B0, Q_loc, weights, H_th, Hs_th, Ek, theta_cur, damp=0.5):
    """多工况应变能加权最优纤维方向 + 向列张量平滑滤波。"""
    nlc = U.shape[1]
    angs = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 72, endpoint=False)
    Qs = np.stack([_strain_rot(a).T @ Q_loc @ _strain_rot(a) for a in angs], axis=0)  # (72, 3, 3)

    score = np.zeros((m.nel, len(angs)), dtype=np.float64)
    for k in range(nlc):
        ue = U[m.edof, k]                  # (nel, 8)
        eps = ue @ B0.T                    # (nel, 3)
        # score_k(e, a) = w_k * eps_e^T Q(a) eps_e
        q_eps = np.einsum("aij,ej->eai", Qs, eps)
        score += weights[k] * np.einsum("ej,eaj->ea", eps, q_eps)

    idx = np.argmax(score, axis=1)
    # 3 点抛物线插值精化角度
    da = angs[1] - angs[0]
    im = (idx - 1) % len(angs)
    ip = (idx + 1) % len(angs)
    ym = score[np.arange(m.nel), im]
    y0 = score[np.arange(m.nel), idx]
    yp = score[np.arange(m.nel), ip]
    den = ym - 2.0 * y0 + yp
    delta = np.where(np.abs(den) > 1e-30, 0.5 * (ym - yp) / den, 0.0)
    delta = np.clip(delta, -0.5, 0.5)
    th_opt = angs[idx] + delta * da

    # 向列张量平滑滤波（在有效实体区域按刚度加权，保证转向平滑）
    w_e = np.where(m.in_dom, Ek + 1e-4, 0.0)
    c2f = (H_th @ (w_e * np.cos(2.0 * th_opt))) / np.maximum(H_th @ w_e, 1e-12)
    s2f = (H_th @ (w_e * np.sin(2.0 * th_opt))) / np.maximum(H_th @ w_e, 1e-12)
    th_tgt = 0.5 * np.arctan2(s2f, c2f)

    c2_new = (1.0 - damp) * np.cos(2.0 * theta_cur) + damp * np.cos(2.0 * th_tgt)
    s2_new = (1.0 - damp) * np.sin(2.0 * theta_cur) + damp * np.sin(2.0 * th_tgt)
    return 0.5 * np.arctan2(s2_new, c2_new)


def run_ortho_opt(name, m, F, weights, groups, vf, rmin=4.2, r_theta=4.0, sym=False,
                  maxit=90, beta_sched=(1, 2, 4, 8, 16), f_cf=0.333, eta_e=0.70):
    """运行鲁棒各向异性拓扑优化，返回优化密度场与纤维角场。"""
    t0 = time.time()
    D_basis, _, Q_loc = ortho_2d_basis(f_cf=f_cf)
    fem = Ortho2DFEM(m, D_basis, groups, use_gpu=True)
    H, Hs = T2.build_filter(m, rmin, pad_void=True)
    H_th, Hs_th = T2.build_filter(m, r_theta, pad_void=False)

    act = m.active
    n_act = int(act.sum())
    x = np.zeros(m.nel, dtype=np.float64)
    x[m.solid] = 1.0
    x[act] = vf
    theta = np.zeros(m.nel, dtype=np.float64)

    def sym_avg(v):
        if not sym:
            return v
        g = v.reshape(m.nelx, m.nely)
        g4 = 0.25 * (g + g[::-1, :] + g[:, ::-1] + g[::-1, ::-1])
        return g4.ravel()

    # 初始实心参考柔度（用于多工况均衡归一）
    x_full = np.where(m.in_dom, 1.0, 0.0)
    U0, KE0 = fem.solve(np.maximum(1e-9, x_full), theta)
    C_ref = np.array([float(F[:, k] @ U0[:, k]) for k in range(F.shape[1])])
    C_ref = np.maximum(C_ref, 1e-12)
    w_norm = weights / C_ref

    per_stage = max(20, maxit // len(beta_sched))
    E_min = 1e-6
    E_mat = CP.PETG_MAT["E"]  # 2500 MPa 基准标尺（D_basis 已含实际 MPa）
    hist = []
    it_global = 0

    for beta in beta_sched:
        for _ in range(per_stage):
            it_global += 1
            x_sym = sym_avg(x)
            xt = (H @ x_sym) / Hs
            xm, dxm = T2.project(xt, beta, eta=0.5)
            xe, dxe = T2.project(xt, beta, eta=eta_e)
            xm = np.where(m.solid, 1.0, np.where(m.void, 0.0, xm))
            xe = np.where(m.solid, 1.0, np.where(m.void, 0.0, xe))

            Ek = E_min + (1.0 - E_min) * (xe ** 3)
            U, KE_e = fem.solve(Ek, theta)

            # 目标与灵敏度（按腐蚀场 xe 算刚度，确保杆宽 >= rmin 对应该腐蚀厚度）
            C = np.array([float(F[:, k] @ U[:, k]) for k in range(F.shape[1])])
            obj = float(np.sum(w_norm * C))

            ce = np.zeros(m.nel, dtype=np.float64)
            for k in range(F.shape[1]):
                ue = U[m.edof, k]
                ce += w_norm[k] * np.einsum("ei,eij,ej->e", ue, KE_e.reshape(-1, 8, 8), ue)

            dJ_dxe = -3.0 * (1.0 - E_min) * (xe ** 2) * ce
            dJ_dx = H.T @ ((dJ_dxe * dxe) / Hs)
            dV_dx = H.T @ ((1.0 / n_act * dxm) / Hs)

            # 更新纤维角
            theta = optimal_angles(U, m, fem.B0, Q_loc, w_norm, H_th, Hs_th, Ek, theta, damp=0.45)

            # OC 二分更新（保证中间场 xm 体积 <= vf）
            dc = np.minimum(dJ_dx[act], -1e-15)
            dv = np.maximum(dV_dx[act], 1e-15)
            x_a = x_sym[act]
            move = 0.15
            l1, l2 = 0.0, float(np.max(-dc / dv)) * 4.0 + 1e-30
            for _bi in range(40):
                if l2 - l1 <= 1e-5 * max(1e-30, l1 + l2):
                    break
                lmid = 0.5 * (l1 + l2)
                x_cand = np.clip(x_a * np.sqrt(-dc / (lmid * dv)),
                                 np.maximum(0.0, x_a - move),
                                 np.minimum(1.0, x_a + move))
                xt_c = x_sym.copy()
                xt_c[act] = x_cand
                xt_c = (H @ sym_avg(xt_c)) / Hs
                xm_c, _ = T2.project(xt_c, beta, eta=0.5)
                if float(xm_c[act].mean()) > vf:
                    l1 = lmid
                else:
                    l2 = lmid
            x_new = x_sym.copy()
            x_new[act] = x_cand
            x_new = sym_avg(x_new)
            chg = float(np.max(np.abs(x_new - x)))
            x = x_new
            hist.append((it_global, beta, obj, float(xm[act].mean()), chg))
            if it_global % 10 == 0 or it_global == 1:
                print(f"  [{name}] it {it_global:3d} β={beta:2d} obj={obj:.4f} vf={xm[act].mean():.3f} chg={chg:.4f} ({time.time()-t0:.1f}s)", flush=True)
            if chg < 0.005 and _ >= 12:
                break

    xt = (H @ sym_avg(x)) / Hs
    xm, _ = T2.project(xt, beta_sched[-1], eta=0.5)
    xm = np.where(m.solid, 1.0, np.where(m.void, 0.0, xm))
    fem.close()
    dt = time.time() - t0
    print(f"[{name}] 完成 {it_global} 轮 ({dt:.1f}s): 目标={hist[-1][2]:.4f}, 体积={xm[act].mean():.3f}", flush=True)
    return xm, theta, hist, C / C_ref


def save_fig(m, xm, theta, title, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=160)
    rho = m.grid(xm)
    th_g = m.grid(theta)
    ax.imshow(rho, origin="lower", cmap="Greys", vmin=0, vmax=1,
              extent=[0, m.nelx * m.h, 0, m.nely * m.h])
    step = max(3, int(round(4.0 / m.h)))
    ys = np.arange(0, m.nely, step)
    xs = np.arange(0, m.nelx, step)
    X, Y = np.meshgrid((xs + 0.5) * m.h, (ys + 0.5) * m.h)
    sub_r = rho[np.ix_(ys, xs)]
    sub_t = th_g[np.ix_(ys, xs)]
    mask = sub_r > 0.35
    U = np.where(mask, np.cos(sub_t), np.nan)
    V = np.where(mask, np.sin(sub_t), np.nan)
    ax.quiver(X, Y, U, V, color="#ff7f0e", headaxislength=0, headlength=0, headwidth=1,
              pivot="middle", scale=32, width=0.003, alpha=0.9)
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ======================= 1. 支撑优化 =======================
def optimize_support(h=1.0, vf=0.17):
    dom_outer, _ = P.geometry(False)
    keepout = shapely.unary_union([CP.cf_joint_keepout(j, True) for j in P.JOINTS])
    mid = P.mid_span("joints")
    gap = 1.5
    void_mid = P.sn_rect(mid[0], mid[1], -gap, 0.0)
    domain = dom_outer.difference(keepout).difference(void_mid)

    w = 3.2  # 容纳外皮 + CFC 环
    top_g = shapely.union(P.sn_rect(-w, mid[0], -w, 0.0), P.sn_rect(mid[1], P.S_END, -w, 0.0))
    solids = {
        "top": top_g.intersection(domain),
        "lip": P.sn_rect(-w, 0.0, 0.0, P.LIP_H).intersection(domain),
        "foot_f": box(0, 0, P.FOOT_LEN, w).intersection(domain),
        "foot_r": box(P.X_MAX - P.FOOT_LEN, 0, P.X_MAX, w).intersection(domain),
    }
    for j in P.JOINTS:
        solids["clamp_" + j["name"]] = CP.cf_joint_clamps(j).intersection(domain)

    m = T2.Mesh(h, True, geom=(domain, solids))
    # 构建载荷（严格对齐三维中段断开 + 头尾加载 + slot_bearing_arms + 反向横梁工况）
    s, n, top, lipback, add, _ = T2.load_tools(m)
    in_mid = (s > mid[0]) & (s < mid[1])
    top = top & ~in_mid
    assert not np.any(top & in_mid)

    def press_cf(Fv, s0, s1, Fm):
        add(top & (s >= s0) & (s <= s1), -Fm * np.cos(P.TH) * P.N, Fv)
        add(lipback, -Fm * np.sin(P.TH) * P.U, Fv)

    F, names = [], []
    new = lambda: np.zeros(m.ndof)
    f = new(); press_cf(f, 5, P.S_END, 0.7 * P.W1); press_cf(f, 180, P.S_END, 0.3 * P.W1); F.append(f); names.append("自重")
    f = new(); press_cf(f, 10, 40, P.F_PRESS); F.append(f); names.append("前压")
    f = new(); press_cf(f, 175, P.S_END, P.F_PRESS); F.append(f); names.append("后压")
    f = new(); add(top & (s >= 185) & (s <= P.S_END), (P.F_PUSH, 0), f); F.append(f); names.append("后推")
    f = new(); add(lipback, (-P.F_PUSH, 0), f); F.append(f); names.append("前推")
    f = new(); add(lipback, -P.F_LIP_IMPACT * P.U, f); F.append(f); names.append("前挡冲击")
    for j in P.JOINTS:
        for sgn, sfx in ((1, ""), (-1, "反")):
            fj = sgn * np.asarray(P.F_JOINT, float)
            wj = P.slot_bearing_arms(j, m.xn, m.yn, fj, 0.75 * m.h) * m.node_in
            assert wj.sum() > 0
            f = new(); f[0::2] += fj[0] * wj / wj.sum(); f[1::2] += fj[1] * wj / wj.sum()
            F.append(f); names.append("横梁·" + j["cn"] + sfx)

    F = np.stack(F, 1)
    weights_imp = {"自重": 2.0, "前压": 1.0, "后压": 1.0, "后推": 0.5, "前推": 0.5, "前挡冲击": 1.0}
    weights = np.array([weights_imp.get(k, 0.5) for k in names])
    free, _ = T2.build_bc(m)
    groups = [(F, free, np.arange(F.shape[1]))]

    xm, theta, hist, rel = run_ortho_opt("support_cf", m, F, weights, groups, vf=vf, rmin=4.2, r_theta=4.5, sym=False)
    save_fig(m, xm, theta, "支撑 · 连续碳纤各向异性拓扑与纤维主导方向", f"{OUT}/support_cf.png")
    area_mm2 = float(np.sum(xm > 0.5) * h * h)
    est_g = area_mm2 * CP.T_CF / 1000.0 * 1.31
    return dict(part="support", area_mm2=round(area_mm2, 1), est_mass_g=round(est_g, 1),
                cases={n: round(float(r), 3) for n, r in zip(names, rel)})


# ======================= 2. 面板与后横梁优化（插指 + U 形卡子真实单向接触） =======================
def _link_geometry_cf(part, W_beam=50.0):
    if part == "panel":
        VC, VLEN, V0 = PN.VC, PN.VLEN, PN.V0
        joints = [("L", 0), ("L", 1), ("R", 0), ("R", 1)]
    else:
        VC, VLEN, V0 = [W_beam / 2], W_beam, W_beam / 2
        joints = [("L", 0), ("R", 0)]
    HALF = CP.HALF_CF
    L = CP.L_CF
    UE = 22.0
    BH2 = P.BEAM_H / 2
    full = box(0, 0, L + 2 * UE, VLEN)
    parts, cuts = [], []
    for vc in VC:
        for sx in (1, -1):
            p_, c_ = CP.cf_clip_end(sx, HALF, vc - V0)
            parts += p_
            cuts += c_
    to_opt = lambda g: affinity.translate(g, HALF + UE, V0)
    parts = to_opt(shapely.unary_union(parts))
    cuts = to_opt(shapely.unary_union(cuts))
    body = box(UE, 0, UE + L, VLEN)
    keep = shapely.unary_union([box(0, vc - BH2, L + 2 * UE, vc + BH2) for vc in VC])
    recess = shapely.unary_union([box(UE, 0, UE + 0.5, VLEN), box(UE + L - 0.5, 0, UE + L, VLEN)]).difference(keep)
    outside = full.difference(body).difference(parts)
    domain = full.difference(shapely.unary_union([outside, cuts, recess]))
    corner = shapely.unary_union([
        box(UE, vc - BH2, UE + CP.ROOT_BAND_CF + 2.0, vc + BH2) for vc in VC
    ] + [
        box(UE + L - CP.ROOT_BAND_CF - 2.0, vc - BH2, UE + L, vc + BH2) for vc in VC
    ])
    solid = shapely.unary_union([parts, corner]).intersection(domain)
    polys = [g for g in getattr(solid, "geoms", [solid]) if g.geom_type == "Polygon" and g.area > 1e-6]
    return dict(domain=domain, solids={f"snap{i}": g for i, g in enumerate(polys)},
                VC=VC, VLEN=VLEN, V0=V0, joints=joints, UE=UE, L=L, HALF=HALF, BH2=BH2)


def _link_contacts(info, m):
    h, tol = m.h, 1e-6
    YA = P.TENON_H / 2
    UE, L, VC, BH2 = info["UE"], info["L"], info["VC"], info["BH2"]
    FX = np.zeros((m.nelx + 2, m.nely + 2), bool)
    FX[1:-1, 1:-1] = m.solid.reshape(m.nelx, m.nely)
    ni, nj = np.round(m.xn / h).astype(int), np.round(m.yn / h).astype(int)
    ll, lr, ul, ur = FX[ni, nj], FX[ni + 1, nj], FX[ni, nj + 1], FX[ni + 1, nj + 1]
    out = []
    for side, k in info["joints"]:
        sx = -1 if side == "L" else 1
        af = UE if side == "L" else UE + L
        dv = m.yn - VC[k]
        sh = (np.abs(m.xn - af) < 0.75 * h) & (np.abs(dv) <= BH2 + tol) & (np.abs(dv) >= P.SLOT_A / 2 - tol)
        sh &= ((lr | ur) & ~(ll | ul)) if side == "L" else ((ll | ul) & ~(lr | ur))
        for n_ in np.nonzero(sh)[0]:
            out.append((2 * n_, sx, (side, k), "台肩"))
        inx = (sx * (m.xn - af) >= -tol) & (sx * (m.xn - af) <= CP.T_CF + tol)
        for sy in (1, -1):
            face = inx & (np.abs(dv - sy * YA) < 0.75 * h)
            face &= ((ll | lr) & ~(ul | ur)) if sy > 0 else ((ul | ur) & ~(ll | lr))
            for n_ in np.nonzero(face)[0]:
                out.append((2 * n_ + 1, sy, (side, k), "槽壁"))
        hx = af + sx * CP.NOTCH_U1_CF
        hk = (np.abs(m.xn - hx) < 0.75 * h) & (np.abs(dv) >= P.NECK_Y - tol) & (np.abs(dv) <= YA + tol)
        hk &= ((ll | ul) & ~(lr | ur)) if side == "L" else ((lr | ur) & ~(ll | ul))
        for n_ in np.nonzero(hk)[0]:
            out.append((2 * n_, -sx, (side, k), "卡子"))
    return out


def optimize_link(part, h=1.0, vf=0.22):
    info = _link_geometry_cf(part, W_beam=50.0)
    m = T2.Mesh(h, True, geom=(info["domain"], info["solids"]))
    cons = _link_contacts(info, m)

    UE, L, VC = info["UE"], info["L"], info["VC"]
    f2 = P.F_RACK / 2
    fx = {"u": ("fix", 0), "v": ("fix", 0), "t": ("fix", 0)}
    one = lambda j, c: ([j], c)
    if part == "panel":
        scs = [
            ("侧向错动", 1.5, [one(("L", 0), fx), one(("R", 0), fx),
                             one(("L", 1), {"u": ("force", f2), "v": ("fix", 0), "t": ("fix", 0)}),
                             one(("R", 1), {"u": ("force", f2), "v": ("fix", 0), "t": ("fix", 0)})]),
            ("撑开", 1.0, [one(("L", 0), fx), one(("L", 1), fx),
                          one(("R", 0), {"u": ("force", f2), "v": ("fix", 0), "t": ("fix", 0)}),
                          one(("R", 1), {"u": ("force", f2), "v": ("fix", 0), "t": ("fix", 0)})]),
            ("前后错动", 1.0, [one(("L", 0), fx), one(("R", 0), fx),
                             one(("L", 1), {"u": ("fix", 0), "v": ("force", f2), "t": ("fix", 0)}),
                             one(("R", 1), {"u": ("fix", 0), "v": ("force", -f2), "t": ("fix", 0)})]),
            ("左支撑绕法线正转", 0.25, [([("L", 0), ("L", 1)], {"u": ("force", 0), "v": ("force", 0), "t": ("force", 2000.0)}),
                                       ([("R", 0), ("R", 1)], fx)]),
            ("左支撑绕法线反转", 0.25, [([("L", 0), ("L", 1)], {"u": ("force", 0), "v": ("force", 0), "t": ("force", -2000.0)}),
                                       ([("R", 0), ("R", 1)], fx)]),
        ]
    else:
        F_B = 10.0
        scs = [
            ("撑开", 1.5, [([("L", 0)], fx), ([("R", 0)], {"u": ("force", F_B), "v": ("fix", 0), "t": ("fix", 0)})]),
            ("压拢", 1.5, [([("L", 0)], fx), ([("R", 0)], {"u": ("force", -F_B), "v": ("fix", 0), "t": ("fix", 0)})]),
            ("前后错动", 1.0, [([("L", 0)], fx), ([("R", 0)], {"u": ("force", 0), "v": ("force", F_B), "t": ("fix", 0)})]),
            ("左支撑绕竖直轴正转", 0.25, [([("L", 0)], {"u": ("force", 0), "v": ("force", 0), "t": ("force", 2000.0)}),
                                         ([("R", 0)], fx)]),
        ]

    # 用满实心参考结构求解非线性接触，定下各工况的线性化载荷/约束组
    D_iso = CP.PETG_MAT["E"] / (1.0 - CP.PETG_MAT["nu"] ** 2) * np.array([
        [1, CP.PETG_MAT["nu"], 0], [CP.PETG_MAT["nu"], 1, 0], [0, 0, (1 - CP.PETG_MAT["nu"]) / 2]
    ])
    KE_iso, _ = q4_KE_from_D(D_iso)
    Ek_ref = np.where(m.in_dom, 1.0, 1e-9)
    K_ref = sp.csr_matrix(((KE_iso.ravel()[None, :] * Ek_ref[:, None]).ravel(), (m.iK, m.jK)), shape=(m.ndof, m.ndof))

    dof = np.array([c[0] for c in cons])
    n_dir = np.array([c[1] for c in cons], float)
    jt = [c[2] for c in cons]
    node = dof // 2
    isu = (dof % 2) == 0
    Rp = np.zeros((len(cons), 3))
    Rp[isu, 0] = 1.0
    Rp[isu, 2] = -0.01 * (m.yn[node[isu]] - info["V0"])
    Rp[~isu, 1] = 1.0
    Rp[~isu, 2] = 0.01 * (m.xn[node[~isu]] - (UE + L / 2.0))

    def _ensure_rank_2d(act, ten, nadd=4):
        act = act.copy()
        for _ in range(12):
            A = Rp[act]
            w, V = np.linalg.eigh(A.T @ A) if A.shape[0] else (np.zeros(3), np.eye(3))
            bad = w < 1e-9 * max(float(w.max()), 1e-300)
            if not bad.any():
                return act
            rel = np.flatnonzero(~act)
            if not rel.size:
                return act
            sc = np.abs(Rp[rel] @ V[:, bad]).max(1)
            cand = rel[sc > 0.3 * sc.max()]
            act[cand[np.argsort(ten[cand])[:nadd]]] = True
        return act

    groups = []
    F_cols = []
    w_list = []
    names = []
    slv = pypardiso.PyPardisoSolver(mtype=2)
    kp = 50.0 * CP.PETG_MAT["E"]

    for ci, (nm, w_c, bodies) in enumerate(scs):
        nb = len(bodies)
        N = m.ndof + 3 * nb
        bidx = np.full(len(cons), -1)
        R = np.zeros((len(cons), 3))
        fixq = []
        Fq = np.zeros(3 * nb)
        for b, (jlist, ctrl) in enumerate(bodies):
            ac = np.mean([UE - CP.T_CF / 2 if s == "L" else UE + L + CP.T_CF / 2 for s, _ in jlist])
            vc = np.mean([VC[k] for _, k in jlist])
            for i, j in enumerate(jt):
                if j in jlist:
                    bidx[i] = b
            sel = bidx == b
            R[sel & isu, 0] = 1.0
            R[sel & isu, 2] = -(m.yn[node[sel & isu]] - vc)
            R[sel & ~isu, 1] = 1.0
            R[sel & ~isu, 2] = m.xn[node[sel & ~isu]] - ac
            for ck, key in enumerate("uvt"):
                kind, val = ctrl[key]
                if kind == "fix":
                    fixq.append(m.ndof + 3 * b + ck)
                else:
                    Fq[3 * b + ck] = val
        fixq = np.array(fixq, int)
        freeq = np.setdiff1d(np.arange(N), fixq)
        act_c = np.ones(len(cons), bool)
        seen = set()
        act_conv = False
        for it_c in range(60):
            rows, cols, vals = [], [], []
            for i in np.nonzero(act_c)[0]:
                idx = [dof[i]] + [m.ndof + 3 * bidx[i] + c for c in range(3)]
                wv = np.concatenate([[1.0], -R[i]])
                rows.append(np.repeat(idx, 4))
                cols.append(np.tile(idx, 4))
                vals.append(kp * np.outer(wv, wv).ravel())
            Kc = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))
            Kt = sp.bmat([[K_ref, None], [None, sp.csr_matrix((3 * nb, 3 * nb))]], format="csr") + Kc + sp.diags(
                np.r_[np.zeros(m.ndof), np.full(3 * nb, 1e-6 * kp)]
            )
            Fv = np.zeros(N)
            Fv[m.ndof:] = Fq
            X = np.zeros(N)
            X[freeq] = slv.solve(sp.triu(Kt[freeq][:, freeq], format="csr"), Fv[freeq])
            slv.free_memory()
            U_s = X[:m.ndof]
            q_s = X[m.ndof:].reshape(nb, 3)
            us = np.einsum("ij,ij->i", R, q_s[bidx])
            pen = n_dir * (U_s[dof] - us)           # > 0: 穿进支撑
            ten = -kp * pen
            act_new = _ensure_rank_2d(pen > 0.0, ten)
            seen.add(act_c.tobytes())
            if np.array_equal(act_new, act_c) or act_new.tobytes() in seen:
                act_conv = True
                break
            act_c = act_new
        assert act_conv, f"{part} 工况 {nm} 主动集接触未收敛"

        fc = np.where(act_c, -kp * pen * n_dir, 0.0)
        # 线性化边界条件与外力（按自由度分量逐方向检查，对齐 panel_contact.py / link3d.py）
        fixdir = np.array([
            bodies[b][1]["u" if u_ else "v"][0] == "fix"
            for b, u_ in zip(bidx, isu)
        ], dtype=bool)
        fixed_dofs = np.unique(dof[act_c & fixdir])
        assert fixed_dofs.size > 0, f"{part} 工况 {nm} 无约束接触自由度"
        f_col = np.zeros(m.ndof, dtype=np.float64)
        for i in np.nonzero(act_c & ~fixdir)[0]:
            f_col[dof[i]] += fc[i]
        free_dofs = np.setdiff1d(np.arange(m.ndof), fixed_dofs)
        print(f"  [{part} 接触线性化] {nm}: {it_c + 1} iters, 活跃={int(act_c.sum())}/{len(cons)}, 约束DOF={fixed_dofs.size}", flush=True)
        groups.append((f_col[:, None], free_dofs, np.array([ci])))
        F_cols.append(f_col)
        w_list.append(w_c)
        names.append(nm)

    F_mat = np.stack(F_cols, 1)
    weights = np.array(w_list, float)
    xm, theta, hist, rel = run_ortho_opt(f"{part}_cf", m, F_mat, weights, groups, vf=vf, rmin=4.0, r_theta=4.5, sym=True)
    save_fig(m, xm, theta, f"{part} · 连续碳纤各向异性拓扑与纤维主导方向", f"{OUT}/{part}_cf.png")
    area_mm2 = float(np.sum(xm > 0.5) * h * h)
    H_mid = CP.H_PANEL_CF if part == "panel" else CP.H_BEAM_CF
    est_g = area_mm2 * H_mid / 1000.0 * 1.33
    return dict(part=part, area_mm2=round(area_mm2, 1), est_mass_g=round(est_g, 1),
                cases={n: round(float(r), 3) for n, r in zip(names, rel)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("support", "panel", "beam"), default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--h", type=float, default=1.0)
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    parts = ("support", "panel", "beam") if (args.all or args.part is None) else (args.part,)
    summary = {}
    for p in parts:
        if p == "support":
            summary["support"] = optimize_support(h=args.h, vf=0.17)
        elif p == "panel":
            summary["panel"] = optimize_link("panel", h=args.h, vf=0.22)
        elif p == "beam":
            summary["beam"] = optimize_link("beam", h=args.h, vf=0.30)

    json.dump(summary, open(f"{OUT}/summary.json", "w"), ensure_ascii=False, indent=2)
    print("\n=== 2D 各向异性优化汇总 ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
