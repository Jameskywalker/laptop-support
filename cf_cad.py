"""
FibreSeek 3 连续碳纤维（X-CCF）全套参数化 CAD 构建、装配校核、DFM 审计与 Aura Mask 导出

依据 cf_topopt.py 给出的各向异性主骨架与纤维主导方向，构造满足 CFC 连续纤维 DFM 规则的
平直/等高台阶 2.5D 夹芯结构：
  1. 支撑（左右镜像同款，T_CF = 9.60 mm = 40 层 × 0.24 mm，较 PETG 15 mm 减薄 36%）：
     保留 desk40 外包络、中段 1.5 mm 让位缝、三处方槽与 3.6 mm 连续纤维夹头。
  2. 面板（等高跨中 H_PANEL_CF = 5.28 mm = 22 层 + 四角 15.84 mm 插指与台肩）：
     平顶等高跨中使上下 CFC 表层从左插指直通右插指零切断。
  3. 后横梁（等高跨中 H_BEAM_CF = 7.68 mm = 32 层 + 过渡台阶 + 两端 15.84 mm 插指与台肩）：
     双侧贯通立肋 + 4 格对称 X 桁架，连续纤维无切断直通两端。
  4. U 形卡子：100% 沿用现有 params.clip_outline()（纯 PETG 弹性锁止，共 6 个）。

用法:
  STAND_VARIANT=desk40 .venv/bin/python cf_cad.py [--verify]
"""
import argparse
import hashlib
import json
import math
import os
import time
import numpy as np
import shapely
from shapely.geometry import LineString, MultiPolygon, Polygon, box
from shapely import affinity
from shapely.geometry.polygon import orient
import manifold3d as m3d
import trimesh

import params as P
import panel as PN
import link3d as L3
import cf_params as CP
import cf_fiber as CF

try:
    from build123d import (Compound, Face, Location, Plane, Vector, Wire,
                           export_step, export_stl, extrude, mirror)
except ImportError:
    Compound = Face = Location = Plane = Vector = Wire = None
    export_step = export_stl = extrude = mirror = None

OUT_DIR = f"{P.OUT_DIR}/cf/cad"


def _polys(g):
    if g is None or g.is_empty:
        return []
    if isinstance(g, Polygon):
        return [g] if g.area > 1e-6 else []
    if isinstance(g, MultiPolygon):
        return [p for p in g.geoms if p.area > 1e-6]
    return [p for p in getattr(g, "geoms", []) if isinstance(p, Polygon) and p.area > 1e-6]


def fillet_2d(geom, r_in=2.5, r_out=0.25):
    """通过形态学闭/开在直杆交汇角处生成平滑圆角，适配连续纤维最小弯曲半径。"""
    g = geom.buffer(0)
    if r_in > 0:
        g = g.buffer(r_in, join_style=1, quad_segs=16).buffer(-r_in, join_style=1, quad_segs=16)
    if r_out > 0:
        g = g.buffer(-r_out, join_style=1, quad_segs=12).buffer(r_out, join_style=1, quad_segs=12)
    return g.simplify(0.015, preserve_topology=True).buffer(0)


def bar(p0, p1, w):
    return LineString([p0, p1]).buffer(0.5 * w, cap_style=2, join_style=2)


def quad_mirror(geom, xc=0.0, yc=0.0):
    g_lr = geom.union(affinity.scale(geom, -1.0, 1.0, origin=(xc, yc)))
    return g_lr.union(affinity.scale(g_lr, 1.0, -1.0, origin=(xc, yc))).buffer(0)


def _m3d_extrude(geom, z0, z1):
    parts = []
    for p in _polys(geom):
        p = orient(p, 1.0)
        rings = [np.asarray(p.exterior.coords)[:-1]] + [np.asarray(i.coords)[:-1] for i in p.interiors]
        parts.append(m3d.Manifold.extrude(m3d.CrossSection(rings, m3d.FillRule.EvenOdd), z1 - z0).translate((0.0, 0.0, z0)))
    return m3d.Manifold.batch_boolean(parts, m3d.OpType.Add) if parts else m3d.Manifold()


def _b123d_extrude(geom, z0, z1):
    solids = []
    for p in _polys(geom):
        p = orient(p, 1.0)
        ext = Wire.make_polygon([Vector(x, y, 0.0) for x, y in list(p.exterior.coords)[:-1]], close=True)
        holes = [Wire.make_polygon([Vector(x, y, 0.0) for x, y in list(h.coords)[:-1]], close=True) for h in p.interiors]
        s = extrude(Face(ext, holes), amount=z1 - z0)
        if abs(z0) > 1e-9:
            s = s.moved(Location((0.0, 0.0, z0)))
        solids.append(s)
    if len(solids) == 1:
        return solids[0]
    res = solids[0]
    for s in solids[1:]:
        res = res + s
    return res


def _to_trimesh(man):
    mm = man.to_mesh()
    tm = trimesh.Trimesh(np.asarray(mm.vert_properties)[:, :3], np.asarray(mm.tri_verts), process=False)
    tm.update_faces(tm.area_faces > 1e-12)
    tm.update_faces(tm.unique_faces())
    tm.remove_unreferenced_vertices()
    return tm


def _check_stl_manifold(stl_path):
    tm = trimesh.load_mesh(stl_path, force="mesh")
    edge_cnt = np.bincount(tm.edges_unique_inverse) if len(tm.edges_unique_inverse) else np.empty(0, dtype=int)
    zero_area = int(np.sum(tm.area_faces <= 1e-12))
    non_manifold = int(np.sum(edge_cnt != 2))
    assert tm.is_watertight and zero_area == 0 and non_manifold == 0, (
        f"{stl_path} STL 校验失败: watertight={tm.is_watertight}, zero_area={zero_area}, non_manifold={non_manifold}"
    )
    return tm


def _cfc_z_bands(layer_is_cfc, layer_h=CP.CFC_LH):
    bands = []
    start = None
    for k, flag in enumerate(layer_is_cfc):
        if flag and start is None:
            start = k * layer_h
        elif not flag and start is not None:
            bands.append((round(start, 4), round(k * layer_h, 4)))
            start = None
    if start is not None:
        bands.append((round(start, 4), round(len(layer_is_cfc) * layer_h, 4)))
    return bands


# ======================= 1. 支撑参数化 CAD =======================
def build_support_layers(scale=1.0):
    """
    依据修正后（中段断开+头尾加载）support_cf.png 构造等厚 T_CF = 9.60 mm（40 层 × 0.24 mm）夹芯支撑：
      - 对齐 FibreSeeker 3 实测双圈外墙 (0.84 mm) + 0.80 mm 纤维道宽：主承力外圈/顶底弦/后外斜撑 5.0–5.2 mm 容纳双圈螺旋碳纤，
        内腹杆与中段凹槽弦 ≥ 3.8 mm 容纳单圈碳纤闭环（消除中段无效竖撑，保留前斜撑、后双立柱与防屈曲横撑）；
      - 上下各 9 层 X-CCF（加 3 层纯塑封表面）+ 中段 16 层 65% 芯层。
    """
    dom_outer, _ = P.geometry(False)
    keepout = shapely.unary_union([CP.cf_joint_keepout(j, True) for j in P.JOINTS])
    mid = P.mid_span("joints")
    gap = 1.5
    void_mid = P.sn_rect(mid[0], mid[1], -gap, 0.0)
    allowed = dom_outer.difference(keepout).difference(void_mid)

    w_chord = 5.0 * scale
    w_mid = 3.8 * scale
    w_strut = 4.3 * scale
    w_rear_outer = 5.2 * scale
    w_slot_diag = 3.8 * scale

    lip = P.sn_rect(-5.0 * scale, 0.0, 0.0, P.LIP_H)
    top_head = P.sn_rect(-5.0 * scale, mid[0] + 1.5, -w_chord, 0.0)
    top_tail = P.sn_rect(mid[1] - 1.5, P.S_END, -5.0 * scale, 0.0)
    top_mid = P.sn_rect(mid[0] - 2.0, mid[1] + 2.0, -(gap + w_mid), -gap)

    foot_f = box(0.0, 0.0, P.FOOT_LEN, 4.5 * scale)
    foot_r = box(P.X_MAX - P.FOOT_LEN, 0.0, P.X_MAX, 5.0 * scale)
    bot_chord = box(0.0, 0.0, P.X_MAX, w_chord)

    clamps = shapely.unary_union([CP.cf_joint_clamps(j) for j in P.JOINTS])

    rear_j = [j for j in P.JOINTS if j["name"] == "rear"][0]
    top_j = [j for j in P.JOINTS if j["name"] == "top"][0]
    front_j = [j for j in P.JOINTS if j["name"] == "front"][0]
    E_pt = np.array(P.sn2xy(P.S_END, 0.0), float)

    p_front_foot = (14.0, 2.5)
    p_front_bot = (108.0, 2.5)
    p_front_slope = P.sn2xy(66.0, -2.5)
    p_top_lower = (top_j["x"] - 14.0, top_j["y"] - 10.0)
    p_top_mid = (top_j["x"] - 8.0, top_j["y"] - 9.0)
    p_rear_left = (rear_j["x"] - 16.0, rear_j["y"] + 9.0)
    p_rear_right = (rear_j["x"] + 16.0, rear_j["y"] + 9.0)
    p_rear_peak = (float(E_pt[0]) - 2.0, float(E_pt[1]) - 5.0)
    p_rear_foot_top = (P.X_MAX - 7.0, 2.5)

    bars = [
        bar(p_front_foot, (front_j["x"] - 14.0, front_j["y"] - 7.0), w_strut),
        bar((2.5, 2.5), (5.0, float(P.sn2xy(0.0, P.LIP_H * 0.7)[1])), 4.0 * scale),
        bar((front_j["x"] - 14.0, front_j["y"] - 8.0), (46.0, 2.5), w_strut),
        bar(p_front_slope, p_front_bot, 4.0 * scale),
        bar(p_front_bot, p_top_lower, 4.4 * scale),
        bar(p_top_mid, p_rear_left, 4.2 * scale),
        bar(p_rear_peak, p_rear_right, w_rear_outer),
        bar(p_rear_right, p_rear_foot_top, w_rear_outer),
        bar((186.0, 62.0), (214.0, 78.0), 3.8 * scale),
        bar((rear_j["x"] - 16.0, 2.5), p_rear_left, w_strut),
        bar((rear_j["x"] + 16.0, 2.5), p_rear_right, w_strut),
        bar((rear_j["x"] - 16.0, rear_j["y"] + 9.0), (rear_j["x"] + 16.0, 2.5), w_slot_diag),
    ]

    skel = shapely.unary_union([lip, top_head, top_tail, top_mid, foot_f, foot_r, bot_chord] + bars)
    skel_fillet = fillet_2d(skel, r_in=2.4, r_out=0.4)
    raw = shapely.unary_union([skel_fillet, lip, top_head, top_tail, foot_f, foot_r, clamps])
    poly = raw.intersection(allowed).buffer(0)
    polys = _polys(poly)
    main_p = max(polys, key=lambda p: p.area)
    kept_holes = [list(h.coords) for h in main_p.interiors if Polygon(h).area >= 12.0]
    clean_base = orient(Polygon(main_p.exterior.coords, kept_holes).buffer(0), 1.0).intersection(allowed).buffer(0)
    if isinstance(clean_base, MultiPolygon):
        clean_base = max(_polys(clean_base), key=lambda p: p.area)
    clean_base = orient(clean_base, 1.0)

    layer_polys = [clean_base] * CP.N_LAYERS_SUP
    is_cfc = CP.sandwich_layers(CP.N_LAYERS_SUP, CP.SUP_CFC_CAP, CP.SUP_CFC_SKIN)

    man_m3d = _m3d_extrude(clean_base, 0.0, CP.T_CF)
    b_shape = _b123d_extrude(clean_base, 0.0, CP.T_CF)
    return dict(layer_polys=layer_polys, is_cfc=is_cfc, base_poly=clean_base,
                man=man_m3d, bshape=b_shape)


# ======================= 2. 面板参数化 CAD =======================
def build_panel_layers(scale=1.0, H_mid=CP.H_PANEL_CF, n_loops=2):
    """
    构造面板 CAD（打印坐标，0.24 mm 层高）：
      - 端头插指 + 台肩区（|X| >= HALF_CF - 3.0）：高 15.84 mm（66 层）
      - 跨中桁架主体（|X| <= HALF_CF）：等高平顶 H_mid = 5.28 mm（22 层）
      - 主纵梁与 X 斜撑宽 5.0 mm（容纳双圈 0.80 mm 螺旋碳纤），端竖向连接肋 ≥ 4.0 mm。
    """
    HALF = CP.HALF_CF
    yc = 0.5 * (PN.VC[0] + PN.VC[1]) - PN.V0  # 66.97 mm
    dy_outer = yc + P.BEAM_H / 2 - 2.5       # 84.47 mm：5.0 mm 外梁边缘贴齐台肩外缘
    dy_fing_in = yc - P.FING_IN              # 55.87 mm

    w_rail = 5.0 * scale
    w_x = 5.0 * scale

    q_mid = (
        bar((0.0, dy_outer), (HALF, dy_outer), w_rail)
        .union(bar((0.0, 0.0), (HALF - 2.4, dy_fing_in - 2.0), w_x))
        .union(bar((HALF - 2.5, 0.0), (HALF - 2.5, dy_outer), 4.9 * scale))
        .union(box(HALF - 4.5, dy_fing_in - 6.0, HALF, yc + P.BEAM_H / 2))
    )
    mid_2d = fillet_2d(quad_mirror(affinity.translate(q_mid, 0.0, yc), 0.0, yc), r_in=4.5, r_out=0.5)

    # 精确端头插指 + 3 mm 台肩（高 15.84 mm）
    parts, cuts = [], []
    for vc in PN.VC:
        for sx in (1, -1):
            p_, c_ = CP.cf_clip_end(sx, HALF, vc - PN.V0)
            parts += p_
            cuts += c_
    shoulders = []
    for vc in PN.VC:
        y_c = vc - PN.V0
        for sx in (-1, 1):
            x0, x1 = (sx * HALF - 3.0, sx * HALF) if sx > 0 else (-HALF, -HALF + 3.0)
            b_sh = box(x0, y_c - P.BEAM_H / 2, x1, y_c + P.BEAM_H / 2)
            shoulders.append(b_sh.difference(box(x0 - 0.1, y_c - P.FING_IN, x1 + 0.1, y_c + P.FING_IN)))
    end_2d = shapely.unary_union(parts + shoulders).difference(shapely.unary_union(cuts)).buffer(0)

    rec_cut = shapely.unary_union([
        box(-HALF, y_c - P.FING_IN, -HALF + 0.5, y_c + P.FING_IN) for y_c in [vc - PN.V0 for vc in PN.VC]
    ] + [
        box(HALF - 0.5, y_c - P.FING_IN, HALF, y_c + P.FING_IN) for y_c in [vc - PN.V0 for vc in PN.VC]
    ] + [
        box(-HALF, -30, -HALF + 0.5, 200).difference(
            shapely.unary_union([box(-HALF - 1, vc - PN.V0 - P.BEAM_H / 2, -HALF + 1, vc - PN.V0 + P.BEAM_H / 2) for vc in PN.VC])
        ),
        box(HALF - 0.5, -30, HALF, 200).difference(
            shapely.unary_union([box(HALF - 1, vc - PN.V0 - P.BEAM_H / 2, HALF + 1, vc - PN.V0 + P.BEAM_H / 2) for vc in PN.VC])
        ),
    ])
    mid_clean = mid_2d.intersection(box(-HALF, -30, HALF, 200)).difference(rec_cut).difference(shapely.unary_union(cuts)).buffer(0)
    full_low = mid_clean.union(end_2d).buffer(0)
    full_high = end_2d

    nl_tot = int(round(CP.H_LINK_JOINT / CP.CFC_LH))   # 66
    nl_mid = int(round(H_mid / CP.CFC_LH))             # 22
    H_mid = round(nl_mid * CP.CFC_LH, 4)
    layer_polys = [full_low if k < nl_mid else full_high for k in range(nl_tot)]

    # 夹芯层分配：底 2 层 cap + 6 层 CFC + 中间芯层 + 跨中顶 6 层 CFC + 端头顶 6 层 CFC（并剔除不可达孤立插指层）
    is_cfc = np.zeros(nl_tot, dtype=bool)
    is_cfc[CP.PANEL_CFC_CAP : CP.PANEL_CFC_CAP + CP.PANEL_CFC_SKIN] = True
    is_cfc[nl_mid - CP.PANEL_CFC_CAP - CP.PANEL_CFC_SKIN : nl_mid - CP.PANEL_CFC_CAP] = True
    is_cfc[nl_tot - CP.PANEL_CFC_CAP - CP.PANEL_CFC_SKIN : nl_tot - CP.PANEL_CFC_CAP] = True
    _tr_cache = {}
    for k in range(nl_tot):
        if is_cfc[k]:
            pk = CF._poly_key(layer_polys[k])
            if pk not in _tr_cache:
                _tr_cache[pk] = len(CF.spiralize_cfc_tracks(layer_polys[k], n_loops=n_loops)["tracks"]) > 0
            if not _tr_cache[pk]:
                is_cfc[k] = False

    man_m3d = _m3d_extrude(mid_clean, 0.0, H_mid) + _m3d_extrude(end_2d, 0.0, CP.H_LINK_JOINT)
    b_shape = _b123d_extrude(mid_clean, 0.0, H_mid) + _b123d_extrude(end_2d, 0.0, CP.H_LINK_JOINT)
    return dict(layer_polys=layer_polys, is_cfc=is_cfc, mid_poly=mid_clean, end_poly=end_2d,
                man=man_m3d, bshape=b_shape, H_mid=H_mid)


# ======================= 3. 后横梁参数化 CAD =======================
def build_beam_layers(scale=1.0, H_mid=CP.H_BEAM_CF, n_loops=2):
    """
    依据对称接触优化 beam_cf.png 构造后横梁 CAD（打印坐标，0.24 mm 层高）：
      - 两侧直通纵肋宽 5.0 mm（容纳双圈 0.80 mm 螺旋碳纤贯穿两端）+ 2 组对称 3.8 mm X 形腹板桁架；
      - 跨中主体高 H_mid = 7.68 mm（32 层），端头内侧 |X| ∈ [94, HALF_CF] 加设 11.52 mm（48 层）过渡台阶降低扭转应力集中，
        插指 + 台肩区高 15.84 mm（66 层）。
    """
    HALF = CP.HALF_CF
    w_rib = 5.0 * scale
    w_diag = 4.4 * scale

    y_rib = 17.5
    q_mid = (
        bar((0.0, y_rib), (HALF, y_rib), w_rib)
        .union(bar((HALF - 2.5, 0.0), (HALF - 2.5, y_rib), 4.9 * scale))
        .union(bar((16.0, 0.0), (76.0, y_rib), w_diag))
        .union(bar((16.0, y_rib), (76.0, 0.0), w_diag))
        .union(box(HALF - 4.5, P.FING_IN, HALF, P.BEAM_H / 2))
    )
    mid_2d = fillet_2d(quad_mirror(q_mid, 0.0, 0.0), r_in=2.8, r_out=0.5)

    parts, cuts = [], []
    for sx in (1, -1):
        p_, c_ = CP.cf_clip_end(sx, HALF, 0.0)
        parts += p_
        cuts += c_
    shoulders = []
    for sx in (-1, 1):
        x0, x1 = (sx * HALF - 3.0, sx * HALF) if sx > 0 else (-HALF, -HALF + 3.0)
        b_sh = box(x0, -P.BEAM_H / 2, x1, P.BEAM_H / 2)
        shoulders.append(b_sh.difference(box(x0 - 0.1, -P.FING_IN, x1 + 0.1, P.FING_IN)))
    end_2d = shapely.unary_union(parts + shoulders).difference(shapely.unary_union(cuts)).buffer(0)

    rec_cut = shapely.unary_union([
        box(-HALF, -P.FING_IN, -HALF + 0.5, P.FING_IN),
        box(HALF - 0.5, -P.FING_IN, HALF, P.FING_IN),
    ])
    mid_clean = mid_2d.intersection(box(-HALF, -30, HALF, 30)).difference(rec_cut).difference(shapely.unary_union(cuts)).buffer(0)
    H_step = 11.52   # 48 × 0.24 mm 过渡台阶
    step_zone = box(-HALF, -30, -94.0, 30).union(box(94.0, -30, HALF, 30))
    step_2d = mid_clean.intersection(step_zone).union(end_2d).buffer(0)

    full_low = mid_clean.union(end_2d).buffer(0)
    full_step = step_2d
    full_high = end_2d

    nl_tot = int(round(CP.H_LINK_JOINT / CP.CFC_LH))   # 66
    nl_mid = int(round(H_mid / CP.CFC_LH))             # 32
    H_mid = round(nl_mid * CP.CFC_LH, 4)
    nl_step = int(round(H_step / CP.CFC_LH))           # 48
    layer_polys = [full_low if k < nl_mid else (full_step if k < nl_step else full_high) for k in range(nl_tot)]

    is_cfc = np.zeros(nl_tot, dtype=bool)
    is_cfc[CP.BEAM_CFC_CAP : CP.BEAM_CFC_CAP + CP.BEAM_CFC_SKIN] = True
    is_cfc[nl_mid - CP.BEAM_CFC_CAP - CP.BEAM_CFC_SKIN : nl_mid - CP.BEAM_CFC_CAP] = True
    is_cfc[nl_step - 5 : nl_step - 1] = True
    is_cfc[nl_tot - CP.BEAM_CFC_CAP - CP.BEAM_CFC_SKIN : nl_tot - CP.BEAM_CFC_CAP] = True
    _tr_cache = {}
    for k in range(nl_tot):
        if is_cfc[k]:
            pk = CF._poly_key(layer_polys[k])
            if pk not in _tr_cache:
                _tr_cache[pk] = len(CF.spiralize_cfc_tracks(layer_polys[k], n_loops=n_loops)["tracks"]) > 0
            if not _tr_cache[pk]:
                is_cfc[k] = False

    man_m3d = (_m3d_extrude(mid_clean, 0.0, H_mid)
               + _m3d_extrude(mid_clean.intersection(step_zone), H_mid, H_step)
               + _m3d_extrude(end_2d, 0.0, CP.H_LINK_JOINT))
    b_shape = (_b123d_extrude(mid_clean, 0.0, H_mid)
               + _b123d_extrude(mid_clean.intersection(step_zone), H_mid, H_step)
               + _b123d_extrude(end_2d, 0.0, CP.H_LINK_JOINT))
    return dict(layer_polys=layer_polys, is_cfc=is_cfc, mid_poly=mid_clean, end_poly=end_2d,
                man=man_m3d, bshape=b_shape, H_mid=H_mid)


# ======================= 4. 全套构建、Mask 导出、装配与几何检查 =======================
def build_all(sup_scale=1.0, panel_scale=1.0, beam_scale=1.0,
              H_panel=CP.H_PANEL_CF, H_beam=CP.H_BEAM_CF, n_loops=2):
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()

    # 1) 支撑（左右对称台阶夹芯打印件，100% 实心）
    sup = build_support_layers(scale=sup_scale)
    sup_layers = sup["layer_polys"]
    sup_cfc = sup["is_cfc"]
    sup_man = sup["man"]
    sup_left_b = sup["bshape"]
    sup_right_b = mirror(sup_left_b, about=Plane.XZ)
    sup_right_man = sup_man.mirror((0.0, 1.0, 0.0))

    # 接口区域用于区分“结构主体最小转弯半径”
    sup_iface = shapely.unary_union([P.joint_rect(P.BEAM_W + 8, P.BEAM_H + 6, j) for j in P.JOINTS] + [
        P.sn_rect(-5.0, 2.0, -5.0, P.LIP_H + 1.0),
        box(0, 0, 8.0, 8.0),
        box(P.X_MAX - 8.0, 0, P.X_MAX, 8.0),
    ])
    sup_solid_mask = shapely.unary_union([
        P.joint_rect(P.BEAM_W + 2 * CP.CLAMP_WALL_CF + 2.0, P.BEAM_H + 2 * CP.CLAMP_WALL_CF + 2.0, j)
        for j in P.JOINTS
    ]).buffer(0)
    sup_fiber = CF.summarize_part_fibers(sup_layers, sup_cfc, layer_h=CP.CFC_LH, n_loops=n_loops,
                                         core_infill=CP.SUP_CORE_INFILL, interface_mask=sup_iface)

    # 2) 面板
    pan = build_panel_layers(scale=panel_scale, H_mid=H_panel, n_loops=n_loops)
    H_panel = pan["H_mid"]
    pan_iface = shapely.unary_union([
        box(-CP.HALF_CF - 25.0, vc - PN.V0 - 22.0, -CP.HALF_CF + 4.0, vc - PN.V0 + 22.0) for vc in PN.VC
    ] + [
        box(CP.HALF_CF - 4.0, vc - PN.V0 - 22.0, CP.HALF_CF + 25.0, vc - PN.V0 + 22.0) for vc in PN.VC
    ])
    pan_solid_mask = pan["end_poly"].buffer(2.0).buffer(0)
    pan_fiber = CF.summarize_part_fibers(pan["layer_polys"], pan["is_cfc"], layer_h=CP.CFC_LH,
                                         n_loops=n_loops, core_infill=CP.PANEL_CORE_INFILL, interface_mask=pan_iface)

    # 3) 后横梁
    bm = build_beam_layers(scale=beam_scale, H_mid=H_beam, n_loops=n_loops)
    H_beam = bm["H_mid"]
    bm_iface = shapely.unary_union([
        box(-CP.HALF_CF - 25.0, -22.0, -CP.HALF_CF + 4.0, 22.0),
        box(CP.HALF_CF - 4.0, -22.0, CP.HALF_CF + 25.0, 22.0),
    ])
    bm_solid_mask = bm["end_poly"].buffer(2.0).buffer(0)
    bm_fiber = CF.summarize_part_fibers(bm["layer_polys"], bm["is_cfc"], layer_h=CP.CFC_LH,
                                        n_loops=n_loops, core_infill=CP.BEAM_CORE_INFILL, interface_mask=bm_iface)

    # 4) U 形卡子（纯 PETG，100% 沿用 P.clip_outline）
    clip_2d = P.clip_outline()
    clip_man = _m3d_extrude(clip_2d, 0.0, P.CLIP_T)
    clip_b = _b123d_extrude(clip_2d, 0.0, P.CLIP_T)
    clip_mass_each = round(clip_man.volume() / 1000.0 * CP.PETG_MAT["rho"], 2)

    # 5) 导出单个零件 STL / STEP 与 Aura CFC Mask STL
    parts_b = {
        "support_cf_left": sup_left_b,
        "support_cf_right": sup_right_b,
        "panel_cf": pan["bshape"],
        "beam_cf": bm["bshape"],
        "clip_cf": clip_b,
    }
    parts_m = {
        "support_cf_left": sup_man,
        "support_cf_right": sup_right_man,
        "panel_cf": pan["man"],
        "beam_cf": bm["man"],
        "clip_cf": clip_man,
    }
    stl_meta = {}
    for nm in parts_b:
        stl_path = f"{OUT_DIR}/{nm}.stl"
        tm = _to_trimesh(parts_m[nm])
        tm.export(stl_path)
        tm_disk = _check_stl_manifold(stl_path)
        export_step(parts_b[nm], f"{OUT_DIR}/{nm}.step")
        oh = L3.overhang_check(parts_m[nm], float(tm_disk.bounds[1][2]))
        stl_meta[nm] = dict(
            watertight=bool(tm_disk.is_watertight),
            faces=int(len(tm_disk.faces)),
            volume_cm3=round(float(parts_m[nm].volume() / 1000.0), 2),
            bbox_mm=[round(float(x), 1) for x in (tm_disk.bounds[1] - tm_disk.bounds[0])],
            overhang_mm2=round(float(oh["悬空总面积_mm2"]), 3),
        )

    # 导出 FibreSeek Aura CFC 强化区 Mask STL
    def _export_mask(name, man_part, bands, xy_box):
        slabs = [m3d.Manifold.cube((xy_box[2] - xy_box[0], xy_box[3] - xy_box[1], z1 - z0)).translate((xy_box[0], xy_box[1], z0))
                 for z0, z1 in bands]
        mask_m = man_part ^ m3d.Manifold.batch_boolean(slabs, m3d.OpType.Add)
        mask_path = f"{OUT_DIR}/{name}_cfc_mask.stl"
        _to_trimesh(mask_m).export(mask_path)
        _check_stl_manifold(mask_path)
        return bands

    sup_bands = _export_mask("support_cf_left", sup_man, _cfc_z_bands(sup_cfc), (-5, -5, P.X_MAX + 5, 150))
    pan_bands = _export_mask("panel_cf", pan["man"], _cfc_z_bands(pan["is_cfc"]), (-140, -40, 140, 175))
    bm_bands = _export_mask("beam_cf", bm["man"], _cfc_z_bands(bm["is_cfc"]), (-140, -35, 140, 35))

    # 6) 完整世界坐标装配体（左/右支撑 + 面板 + 后横梁 + 6 个 U 形卡子）
    # 世界坐标：X 左右，Y 前→后，Z 向上
    left_w_m = sup_man.rotate([0.0, 0.0, 90.0]).rotate([0.0, 90.0, 0.0]).translate((-CP.SPACING_CF / 2 - CP.T_CF / 2, 0.0, 0.0))
    # 用 build123d exact Plane 对齐检验零干涉（与 build3d.py 完全一致）
    left_w_b = sup_left_b.moved(Location(Plane(origin=(-CP.SPACING_CF / 2 - CP.T_CF / 2, 0, 0), x_dir=(0, 1, 0), z_dir=(1, 0, 0))))
    right_w_b = mirror(left_w_b, about=Plane.YZ)

    def at_joint_b(part_b, j):
        c, s = math.cos(math.radians(j["phi"])), math.sin(math.radians(j["phi"]))
        return part_b.moved(Location(Plane(
            origin=(0, j["x"] + CP.H_LINK_JOINT / 2.0 * s, j["y"] - CP.H_LINK_JOINT / 2.0 * c),
            x_dir=(1, 0, 0), z_dir=(0, -s, c),
        )))

    def at_joint_clip_b(clip_part, j, sx):
        # 将卡子放到对应支承外侧方槽缺口位置：外侧面在 X = sx*(HALF_CF + T_CF)
        c, s = math.cos(math.radians(j["phi"])), math.sin(math.radians(j["phi"]))
        # clip_outline 在局部 x 沿横梁截面长边 (a)、y 沿短边 (b)、z ∈ [0, CLIP_T] 沿横梁轴向
        # 当 sx > 0（右侧）：卡子底面 Z=0 在 X = HALF_CF + T_CF，+Z 朝 +X
        # 当 sx < 0（左侧）：卡子底面 Z=0 在 X = -(HALF_CF + T_CF)，+Z 朝 -X
        cx = sx * (CP.HALF_CF + CP.T_CF)
        x_axis = (0, c, s)
        z_axis = (sx, 0, 0)
        return clip_part.moved(Location(Plane(origin=(cx, j["x"], j["y"]), x_dir=x_axis, z_dir=z_axis)))

    panel_w_b = at_joint_b(pan["bshape"], P.panel_joints()[0])
    rear_j = [j for j in P.JOINTS if j["name"] == "rear"][0]
    beam_w_b = at_joint_b(bm["bshape"], rear_j)
    clips_w_b = [at_joint_clip_b(clip_b, j, sx) for j in P.JOINTS for sx in (-1, 1)]

    asm = Compound(label="laptop_stand_cf", children=[left_w_b, right_w_b, panel_w_b, beam_w_b] + clips_w_b)
    export_step(asm, f"{OUT_DIR}/assembly_cf.step")
    export_stl(asm, f"{OUT_DIR}/assembly_cf.stl", tolerance=0.02, angular_tolerance=0.1)

    # 干涉校核（结构件之间 + 卡子与结构件之间）
    links_b = [panel_w_b, beam_w_b]
    interf = dict(
        links_left_mm3=round(sum((lk & left_w_b).volume for lk in links_b), 4),
        links_right_mm3=round(sum((lk & right_w_b).volume for lk in links_b), 4),
        panel_beam_mm3=round((panel_w_b & beam_w_b).volume, 4),
        clips_vs_links_mm3=round(sum((cl & lk).volume for cl in clips_w_b for lk in links_b), 4),
        clips_vs_supports_mm3=round(sum((cl & sp_).volume for cl in clips_w_b for sp_ in (left_w_b, right_w_b)), 4),
    )

    # 7) FibreSeeker 3 (300×300 mm) 打印热床排布校验
    bed_fit = dict(
        printer=CP.PRINTER,
        bed_mm=[CP.BED_W, CP.BED_D, CP.BED_H],
        plate1_2x_support_fits=bool(P.X_MAX < CP.BED_W and 2 * 140.5 + 15 < CP.BED_D),
        plate2_panel_diag_fits=bool(max(pan_bb := stl_meta["panel_cf"]["bbox_mm"]) < CP.BED_W),
        plate2_beam_fits=bool(bm_bb := stl_meta["beam_cf"]["bbox_mm"]) and bm_bb[0] < CP.BED_W,
    )

    # 8) 汇总重量与 X-CCF 用量
    struct_mass = round(2 * sup_fiber["total_mass_g"] + pan_fiber["total_mass_g"] + bm_fiber["total_mass_g"], 2)
    total_xccf_m = round(2 * sup_fiber["xccf_length_m"] + pan_fiber["xccf_length_m"] + bm_fiber["xccf_length_m"], 2)
    clips_mass = round(6 * clip_mass_each, 2)
    total_mass = round(struct_mass + clips_mass, 2)

    aura_recipe = dict(
        printer=CP.PRINTER,
        fff_nozzle_mm=CP.FFF_NOZZLE,
        cfc_nozzle_mm=CP.CFC_NOZZLE,
        fff_layer_height_mm=CP.FFF_LH,
        cfc_macro_layer_height_mm=CP.CFC_LH,
        cfc_line_width_mm=CP.CFC_LINE_W,
        fff_line_width_mm=CP.FFF_LINE_W,
        n_cfc_perimeters=n_loops,
        parts=dict(
            support=dict(qty=2, T_mm=CP.T_CF, cfc_z_bands=sup_bands, fiber=sup_fiber),
            panel=dict(qty=1, H_mid_mm=H_panel, H_joint_mm=CP.H_LINK_JOINT, cfc_z_bands=pan_bands, fiber=pan_fiber),
            beam=dict(qty=1, H_mid_mm=H_beam, H_joint_mm=CP.H_LINK_JOINT, cfc_z_bands=bm_bands, fiber=bm_fiber),
            clip=dict(qty=6, material="Pure PETG (0% fiber)", mass_each_g=clip_mass_each, total_g=clips_mass),
        ),
        totals=dict(
            structural_4parts_g=struct_mass,
            clips_6parts_g=clips_mass,
            complete_stand_g=total_mass,
            petg_baseline_4parts_g=237.9,
            petg_baseline_with_clips_g=249.4,
            mass_reduction_pct=round(100.0 * (1.0 - struct_mass / 237.9), 1),
            total_xccf_m=total_xccf_m,
        ),
        stl=stl_meta,
        interference=interf,
        bed_fit=bed_fit,
    )
    json.dump(aura_recipe, open(f"{P.OUT_DIR}/cf/aura_recipe.json", "w"), ensure_ascii=False, indent=2)

    # 额外保存分层几何与参数供 cf_fea.py 使用
    import pickle
    pickle.dump(dict(
        sup_layers=sup_layers, sup_cfc=sup_cfc, sup_solid_mask=sup_solid_mask,
        pan_layers=pan["layer_polys"], pan_cfc=pan["is_cfc"], pan_solid_mask=pan_solid_mask,
        bm_layers=bm["layer_polys"], bm_cfc=bm["is_cfc"], bm_solid_mask=bm_solid_mask,
        n_loops=n_loops,
        params=dict(sup_scale=sup_scale, panel_scale=panel_scale, beam_scale=beam_scale,
                    H_panel=H_panel, H_beam=H_beam),
    ), open(f"{OUT_DIR}/cad_layers.pkl", "wb"))

    print(f"\n=== cf_cad.py 构建完成 ({time.time()-t0:.1f}s) ===", flush=True)
    print(f"  支撑 (×2): {sup_fiber['total_mass_g']} g/片, X-CCF={sup_fiber['xccf_length_m']} m, "
          f"内孔转弯R={sup_fiber['min_hole_bend_r_mm']} mm (含边界={sup_fiber['min_body_bend_r_mm']} mm), 悬空={stl_meta['support_cf_left']['overhang_mm2']} mm²", flush=True)
    print(f"  面板 (×1): {pan_fiber['total_mass_g']} g (H_mid={H_panel} mm), X-CCF={pan_fiber['xccf_length_m']} m, "
          f"内孔转弯R={pan_fiber['min_hole_bend_r_mm']} mm (含边界={pan_fiber['min_body_bend_r_mm']} mm), 悬空={stl_meta['panel_cf']['overhang_mm2']} mm²", flush=True)
    print(f"  后横梁(×1): {bm_fiber['total_mass_g']} g (H_mid={H_beam} mm), X-CCF={bm_fiber['xccf_length_m']} m, "
          f"内孔转弯R={bm_fiber['min_hole_bend_r_mm']} mm (含边界={bm_fiber['min_body_bend_r_mm']} mm), 悬空={stl_meta['beam_cf']['overhang_mm2']} mm²", flush=True)
    print(f"  卡子 (×6): {clip_mass_each} g/个 (合计 {clips_mass} g)", flush=True)
    print(f"  结构四件总重={struct_mass} g (较 PETG 237.9 g 减重 {aura_recipe['totals']['mass_reduction_pct']}%), "
          f"含卡子整套={total_mass} g, X-CCF 总用丝={total_xccf_m} m", flush=True)
    print(f"  干涉校验: {interf}", flush=True)
    return aura_recipe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sup-scale", type=float, default=1.0)
    ap.add_argument("--panel-scale", type=float, default=1.0)
    ap.add_argument("--beam-scale", type=float, default=1.0)
    ap.add_argument("--H-panel", type=float, default=CP.H_PANEL_CF)
    ap.add_argument("--H-beam", type=float, default=CP.H_BEAM_CF)
    ap.add_argument("--n-loops", type=int, default=2)
    ap.add_argument("--verify", action="store_true", help="构建后自动运行全套 3D 正交各向异性 FEA + 屈曲 + 接触复核")
    ap.add_argument("--verify-only", action="store_true", help="直接读取 cad_layers.pkl 运行 3D FEA 复核（无需 build123d）")
    args = ap.parse_args()

    if not args.verify_only:
        build_all(sup_scale=args.sup_scale, panel_scale=args.panel_scale, beam_scale=args.beam_scale,
                  H_panel=args.H_panel, H_beam=args.H_beam, n_loops=args.n_loops)

    if args.verify or args.verify_only:
        import pickle
        import cf_fea as FEA
        cad_path = f"{OUT_DIR}/cad_layers.pkl"
        cad = pickle.load(open(cad_path, "rb"))
        res_sup = FEA.verify_support_cf(cad["sup_layers"], cad["sup_cfc"], n_loops=cad["n_loops"],
                                        core_infill=CP.SUP_CORE_INFILL, n_cap=CP.SUP_CFC_CAP,
                                        solid_mask=cad.get("sup_solid_mask"))
        res_pan = FEA.verify_link_cf("panel", cad["pan_layers"], cad["pan_cfc"], n_loops=cad["n_loops"],
                                     core_infill=CP.PANEL_CORE_INFILL, n_cap=CP.PANEL_CFC_CAP,
                                     solid_mask=cad.get("pan_solid_mask"))
        res_bm = FEA.verify_link_cf("beam", cad["bm_layers"], cad["bm_cfc"], n_loops=cad["n_loops"],
                                    core_infill=CP.BEAM_CORE_INFILL, n_cap=CP.BEAM_CFC_CAP,
                                    solid_mask=cad.get("bm_solid_mask"))
        src_dir = os.path.dirname(os.path.abspath(__file__))
        _sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
        meta = dict(
            cad_layers_sha256=_sha(cad_path),
            cf_fiber_sha256=_sha(os.path.join(src_dir, "cf_fiber.py")),
            cf_fea_sha256=_sha(os.path.join(src_dir, "cf_fea.py")),
            cf_params_sha256=_sha(os.path.join(src_dir, "cf_params.py")),
        )
        verify_all = dict(support=res_sup, panel=res_pan, beam=res_bm, meta=meta)
        json.dump(verify_all, open(f"{P.OUT_DIR}/cf/verify_cf.json", "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
