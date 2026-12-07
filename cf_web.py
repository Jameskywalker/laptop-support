"""
生成 FibreSeek 连续碳纤维（X-CCF）笔记本支架交互式 3D 预览网页：
  web/template_cf.html → web/cf_preview.html

功能：
1. 支持切换查看：完整装配体（含 6 个纯塑 U 形卡子）/ 左支撑 / 面板 / 后横梁 / U 形卡子；
2. 3D 连续碳纤维轨迹叠加可视化（底层金黄 / 顶层青蓝闭环轨迹，支持半透明外壳、Z 向剖切与爆炸视图）；
3. 完整呈现 PETG 正式版 vs FibreSeek 连续碳纤维版的分件重量、减重率、X-CCF 用丝米数、
   各工况正交各向异性有限元柔度比、150 N 线性屈曲系数、Tsai-Wu 失效指数与 FibreSeek Aura 切片配方。

用法:
  STAND_VARIANT=desk40 .venv/bin/python cf_web.py
"""
import argparse
import base64
import json
import math
import os
import pickle
import numpy as np
import manifold3d as m3d
import trimesh

import params as P
import cf_params as CP
import cf_fiber as CF

CAD_DIR = f"{P.OUT_DIR}/cf/cad"


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def _png_data_uri(path):
    if not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode()


def pack_stl(fn, tol=0.05):
    m = trimesh.load(fn)
    man = m3d.Manifold(m3d.Mesh(vert_properties=np.asarray(m.vertices, np.float32),
                                tri_verts=np.asarray(m.faces, np.uint32)))
    if tol > 0:
        man = man.simplify(tol)
    mm = man.to_mesh()
    v = np.asarray(mm.vert_properties, float)[:, :3]
    f = np.asarray(mm.tri_verts)
    mn = v.min(0)
    sz = v.max(0) - mn
    sz[sz == 0] = 1.0
    q = np.round((v - mn) / sz * 65535).astype("<u2")
    u32 = len(v) >= 65536
    return dict(
        min=mn.round(4).tolist(),
        size=sz.round(4).tolist(),
        pos=b64(q),
        idx=b64(f.astype("<u4" if u32 else "<u2")),
        u32=u32,
        ntri=int(len(f)),
    )


def _fiber_segments_for_layers(layer_polys, layer_is_cfc, z_indices, ds=1.4):
    """提取指定宏观层的闭环 CFC 线段 [(x0,y0,z, x1,y1,z), ...] 供 Three.js LineSegments 渲染。"""
    segs = []
    for k in z_indices:
        if k < 0 or k >= len(layer_polys) or not layer_is_cfc[k]:
            continue
        z = (k + 0.5) * CP.CFC_LH
        info = CF.extract_cfc_paths(layer_polys[k], n_loops=2, ds=ds)
        for tr in info["tracks"]:
            pts = tr["pts"]
            if len(pts) < 3:
                continue
            p0 = pts[:-1]
            p1 = pts[1:]
            arr = np.column_stack([p0[:, 0], p0[:, 1], np.full(len(p0), z),
                                   p1[:, 0], p1[:, 1], np.full(len(p0), z)])
            segs.append(arr)
    if not segs:
        return dict(count=0, data="")
    all_s = np.vstack(segs).astype("<f4")
    return dict(count=int(len(all_s) * 2), data=b64(all_s))


def _asm_matrices():
    """返回装配体各零件的 4×4 行主序变换矩阵及爆炸偏移向量（与 cf_cad.py 世界坐标一致）。"""
    def mat_from_plane(origin, x_dir, z_dir):
        x = np.asarray(x_dir, float); x /= np.linalg.norm(x)
        z = np.asarray(z_dir, float); z /= np.linalg.norm(z)
        y = np.cross(z, x)
        M = np.eye(4, dtype=float)
        M[:3, 0] = x
        M[:3, 1] = y
        M[:3, 2] = z
        M[:3, 3] = origin
        return M

    M_left = mat_from_plane((-CP.SPACING_CF / 2 - CP.T_CF / 2, 0.0, 0.0), (0, 1, 0), (1, 0, 0))
    # right_w = mirror(left_w, Plane.YZ) -> X 取反
    M_right = np.diag([-1.0, 1.0, 1.0, 1.0]) @ M_left

    def at_joint_mat(j):
        c, s = math.cos(math.radians(j["phi"])), math.sin(math.radians(j["phi"]))
        return mat_from_plane(
            (0.0, j["x"] + CP.H_LINK_JOINT / 2.0 * s, j["y"] - CP.H_LINK_JOINT / 2.0 * c),
            (1, 0, 0),
            (0, -s, c),
        )

    def clip_mat(j, sx):
        c, s = math.cos(math.radians(j["phi"])), math.sin(math.radians(j["phi"]))
        cx = sx * (CP.HALF_CF + CP.T_CF)
        return mat_from_plane((cx, j["x"], j["y"]), (0, c, s), (sx, 0, 0))

    pj = P.panel_joints()[0]
    rj = [j for j in P.JOINTS if j["name"] == "rear"][0]
    items = [
        dict(mesh="support", mat=M_left.T.ravel().tolist(), explode=[-45.0, 0.0, 0.0], role="struct", label="左支撑"),
        dict(mesh="support", mat=M_right.T.ravel().tolist(), explode=[45.0, 0.0, 0.0], role="struct", label="右支撑"),
        dict(mesh="panel", mat=at_joint_mat(pj).T.ravel().tolist(), explode=[0.0, -35.0, 42.0], role="struct", label="面板"),
        dict(mesh="beam", mat=at_joint_mat(rj).T.ravel().tolist(), explode=[0.0, 45.0, 0.0], role="struct", label="后横梁"),
    ]
    for j in P.JOINTS:
        for sx in (-1, 1):
            items.append(dict(
                mesh="clip",
                mat=clip_mat(j, sx).T.ravel().tolist(),
                explode=[sx * 72.0, 0.0, 0.0],
                role="clip",
                label=f"卡子({j['cn']})",
            ))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tol", type=float, default=0.06)
    ap.add_argument("--out", default="web/cf_preview.html")
    args = ap.parse_args()

    recipe = json.load(open(f"{P.OUT_DIR}/cf/aura_recipe.json"))
    verify = json.load(open(f"{P.OUT_DIR}/cf/verify_cf.json"))
    cad = pickle.load(open(f"{CAD_DIR}/cad_layers.pkl", "rb"))

    sup_cfc_idx = np.flatnonzero(cad["sup_cfc"])
    pan_cfc_idx = np.flatnonzero(cad["pan_cfc"])
    bm_cfc_idx = np.flatnonzero(cad["bm_cfc"])

    # 各零件取底/顶代表层（及台阶零件的端头顶层）绘制连续纤维走线
    sup_mid_i = len(sup_cfc_idx) // 2
    pan_mid_i = len(pan_cfc_idx) // 2
    bm_mid_i = len(bm_cfc_idx) // 2

    meshes = {
        "support": pack_stl(f"{CAD_DIR}/support_cf_left.stl", args.tol),
        "panel": pack_stl(f"{CAD_DIR}/panel_cf.stl", args.tol),
        "beam": pack_stl(f"{CAD_DIR}/beam_cf.stl", args.tol),
        "clip": pack_stl(f"{CAD_DIR}/clip_cf.stl", 0.0),
    }

    fibers = {
        "support": {
            "bot": _fiber_segments_for_layers(cad["sup_layers"], cad["sup_cfc"], [int(sup_cfc_idx[1])], ds=1.4),
            "top": _fiber_segments_for_layers(cad["sup_layers"], cad["sup_cfc"], [int(sup_cfc_idx[-2])], ds=1.4),
        },
        "panel": {
            "bot": _fiber_segments_for_layers(cad["pan_layers"], cad["pan_cfc"], [int(pan_cfc_idx[1])], ds=1.4),
            "top": _fiber_segments_for_layers(
                cad["pan_layers"], cad["pan_cfc"],
                [int(pan_cfc_idx[max(0, pan_mid_i - 1)]), int(pan_cfc_idx[-2])], ds=1.4
            ),
        },
        "beam": {
            "bot": _fiber_segments_for_layers(cad["bm_layers"], cad["bm_cfc"], [int(bm_cfc_idx[1])], ds=1.4),
            "top": _fiber_segments_for_layers(
                cad["bm_layers"], cad["bm_cfc"],
                [int(bm_cfc_idx[max(0, bm_mid_i - 1)]), int(bm_cfc_idx[-2])], ds=1.4
            ),
        },
        "clip": {"bot": dict(count=0, data=""), "top": dict(count=0, data="")},
    }

    # 读取 PETG 基线汇总数据用于网页对照
    petg_sup = json.load(open(f"{P.OUT_DIR}/model_noinfill_clampfillrev_lv020_oct_spline/verify.json"))["results"]["无填充三维优化（屈曲 ≥ 20，最薄 1.9 mm）"]
    petg_pan = json.load(open(f"{P.OUT_DIR}/link3d_panel/report.json"))
    petg_bm = json.load(open(f"{P.OUT_DIR}/link3d_beam/report.json"))

    topopt_dir = f"{P.OUT_DIR}/cf/topopt"
    topopt_summary_path = f"{topopt_dir}/summary.json"
    topopt_summary = json.load(open(topopt_summary_path)) if os.path.exists(topopt_summary_path) else {}
    topopt = {}
    for k in ("support", "panel", "beam"):
        img = _png_data_uri(f"{topopt_dir}/{k}_cf.png")
        if img or k in topopt_summary:
            topopt[k] = dict(img=img, **(topopt_summary.get(k, {})))

    data = dict(
        meshes=meshes,
        fibers=fibers,
        assembly=_asm_matrices(),
        recipe=recipe,
        verify=verify,
        topopt=topopt,
        petg=dict(
            support=dict(
                mass_g=round(petg_sup["petg_g"], 1),
                weighted=round(petg_sup["weighted"], 4),
                buckling=petg_sup["buckling"],
                T_mm=P.T,
            ),
            panel=dict(
                mass_g=petg_pan["mass_g"],
                weighted=round(petg_pan["weighted"], 4),
                H_mm=P.PANEL_T,
            ),
            beam=dict(
                mass_g=petg_bm["mass_g"],
                weighted=round(petg_bm["weighted"], 4),
                H_mm=P.BEAM_W,
            ),
        ),
    )

    tpl = open("web/template_cf.html", encoding="utf-8").read()
    html = tpl.replace("/*__DATA__*/null", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w", encoding="utf-8").write(html)
    print(f"生成 {args.out} ({len(html) / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
