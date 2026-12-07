"""
连续碳纤维（CFC）路径仿真、DFM 审计与 3D 逐体素纤维方向场光栅化

模拟 FibreSeek Aura 切片器的等距闭环连续纤维路径生成：
- 对每个需要增强的宏观层 2D 截面多边形，扣除 FFF 外壁（0.42 mm）后按 CFC 线宽（0.68 mm）
  向内等距偏置生成第 0..n_loops-1 圈闭合连续纤维回路（含外环与内孔环）；
- 过滤短于最小切纤长度（30 mm）的碎片回路；
- 统计连续纤维总长度、X-CCF 碳丝用量与 PETG 基体用量、插指颈部可达性、非接口区域最小弯曲半径；
- 通过 2D 4×4 超采样精确光栅化为 3D 体素场 (is_solid, gp, gf, theta)，用于真实正交各向异性有限元。

自检:
  .venv/bin/python cf_fiber.py --selftest
"""
import argparse
import numpy as np
import shapely
from shapely.geometry import LineString, MultiPolygon, Polygon
from scipy.spatial import cKDTree

import cf_params as CP


def _polys(geom):
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom] if geom.area > 1e-6 else []
    if isinstance(geom, MultiPolygon):
        return [p for p in geom.geoms if p.area > 1e-6]
    return [g for g in getattr(geom, "geoms", []) if isinstance(g, Polygon) and g.area > 1e-6]


def _resample_closed_ring(coords, ds=0.5):
    """将闭合环均匀重采样为点列 (N, 2) 与各点单位切向角 theta (N,)。"""
    pts0 = np.asarray(coords, dtype=np.float64)
    if len(pts0) < 4:
        return None
    if np.linalg.norm(pts0[0] - pts0[-1]) > 1e-6:
        pts0 = np.vstack([pts0, pts0[0:1]])
    ls = LineString(pts0)
    L = float(ls.length)
    if L < 1e-6:
        return None
    n = max(12, int(np.ceil(L / ds)))
    us = np.linspace(0.0, L, n, endpoint=False)
    pts = np.array([[ls.interpolate(u).x, ls.interpolate(u).y] for u in us], dtype=np.float64)
    # 中心差分切向（连续纤维正反等价，角度归一化到 (-pi/2, pi/2] 或 (-pi, pi] 均可，这里取 (-pi, pi]）
    dp = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
    ang = np.arctan2(dp[:, 1], dp[:, 0])
    return dict(pts=pts, theta=ang, length=L, ds=L / n)


def _ring_min_radius(pts, win_mm=1.6, ds=0.5):
    """估算闭合路径在滑动弦窗上的局部最小曲率半径（mm）。"""
    n = len(pts)
    w = max(1, int(round(win_mm / max(ds, 1e-3))))
    if n < 2 * w + 3:
        return float("inf")
    p_prev = np.roll(pts, w, axis=0)
    p_next = np.roll(pts, -w, axis=0)
    v1 = pts - p_prev
    v2 = p_next - pts
    l1 = np.hypot(v1[:, 0], v1[:, 1])
    l2 = np.hypot(v2[:, 0], v2[:, 1])
    chord = np.hypot(p_next[:, 0] - p_prev[:, 0], p_next[:, 1] - p_prev[:, 1])
    cross = np.abs(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0])
    # 三点外接圆半径 R = (l1 * l2 * chord) / (2 * area) = (l1 * l2 * chord) / (2 * cross)
    sin_a = cross / np.maximum(l1 * l2, 1e-9)
    # 过滤近似直线与微小采样抖动
    valid = (sin_a > 0.05) & (l1 > 0.3) & (l2 > 0.3)
    if not np.any(valid):
        return float("inf")
    R = (l1[valid] * l2[valid] * chord[valid]) / np.maximum(2.0 * cross[valid], 1e-9)
    return float(np.min(R))


def extract_cfc_paths(poly, n_loops=2, fff_wall=CP.FFF_LINE_W, cfc_w=CP.CFC_LINE_W,
                      min_len=CP.L_MIN_CFC, ds=0.5, interface_mask=None):
    """
    对 2D 截面生成连续碳纤维闭环走线。
    返回 dict(tracks=[{pts, theta, length, loop_idx, is_hole, min_r, min_r_body}],
              dropped_short_count, dropped_short_len, total_len_mm, cfc_area_mm2, min_r_body)
    """
    tracks = []
    dropped_cnt = 0
    dropped_len = 0.0
    min_r_body = float("inf")
    min_r_hole = float("inf")

    for k in range(n_loops):
        off = fff_wall + (k + 0.5) * cfc_w
        eroded = poly.buffer(-off, join_style=1, quad_segs=12)
        for p in _polys(eroded):
            rings = [(p.exterior.coords, False)] + [(hole.coords, True) for hole in p.interiors]
            for coords, is_hole in rings:
                res = _resample_closed_ring(coords, ds=ds)
                if res is None:
                    continue
                if res["length"] < min_len:
                    dropped_cnt += 1
                    dropped_len += res["length"]
                    continue
                r_all = _ring_min_radius(res["pts"], win_mm=1.6, ds=res["ds"])
                if interface_mask is not None:
                    # 排除方槽/插指尖角接触面上的几何转角，单独审计结构主体区域
                    in_iface = shapely.contains_xy(interface_mask, res["pts"][:, 0], res["pts"][:, 1])
                    body_pts = res["pts"][~in_iface]
                    r_body = _ring_min_radius(body_pts, win_mm=1.6, ds=res["ds"]) if len(body_pts) > 10 else r_all
                else:
                    r_body = r_all
                min_r_body = min(min_r_body, r_body)
                if is_hole:
                    min_r_hole = min(min_r_hole, r_body)
                tracks.append(dict(
                    pts=res["pts"],
                    theta=res["theta"],
                    length=res["length"],
                    ds=res["ds"],
                    loop_idx=k,
                    is_hole=is_hole,
                    min_r=r_all,
                    min_r_body=r_body,
                ))

    total_len = float(sum(t["length"] for t in tracks))
    return dict(
        tracks=tracks,
        dropped_short_count=int(dropped_cnt),
        dropped_short_len=round(float(dropped_len), 2),
        total_len_mm=round(total_len, 2),
        cfc_area_mm2=round(total_len * cfc_w, 2),
        min_r_body=round(float(min_r_body), 2) if np.isfinite(min_r_body) else None,
        min_r_hole=round(float(min_r_hole), 2) if np.isfinite(min_r_hole) else None,
    )


def _poly_key(p):
    ps = _polys(p)
    return (round(p.area, 4), tuple(round(x, 3) for x in p.bounds), len(ps), sum(len(g.interiors) for g in ps))


def summarize_part_fibers(layer_polys, layer_is_cfc, layer_h=CP.CFC_LH, n_loops=2,
                          fff_wall=CP.FFF_LINE_W, cfc_w=CP.CFC_LINE_W, core_infill=1.0,
                          interface_mask=None):
    """汇总整件的连续纤维长度、X-CCF 质量、PETG 质量与 DFM 检查指标。"""
    cache = {}
    tot_vol_mm3 = 0.0
    tot_cfc_len_mm = 0.0
    tot_cfc_vol_mm3 = 0.0
    tot_petg_vol_mm3 = 0.0
    dropped_cnt = 0
    min_r_body = float("inf")
    min_r_hole = float("inf")
    cfc_layer_count = 0

    for poly, is_cfc in zip(layer_polys, layer_is_cfc):
        if poly is None or poly.is_empty:
            continue
        area = float(poly.area)
        layer_vol = area * layer_h
        tot_vol_mm3 += layer_vol
        if is_cfc:
            cfc_layer_count += 1
            key = _poly_key(poly)
            if key not in cache:
                cache[key] = extract_cfc_paths(poly, n_loops=n_loops, fff_wall=fff_wall,
                                               cfc_w=cfc_w, interface_mask=interface_mask)
            info = cache[key]
            tot_cfc_len_mm += info["total_len_mm"]
            cfc_vol = min(layer_vol, info["cfc_area_mm2"] * layer_h)
            tot_cfc_vol_mm3 += cfc_vol
            tot_petg_vol_mm3 += max(0.0, layer_vol - cfc_vol)
            dropped_cnt += info["dropped_short_count"]
            if info["min_r_body"] is not None:
                min_r_body = min(min_r_body, info["min_r_body"])
            if info.get("min_r_hole") is not None:
                min_r_hole = min(min_r_hole, info["min_r_hole"])
        else:
            if core_infill >= 0.999:
                tot_petg_vol_mm3 += layer_vol
            else:
                # 若使用稀疏芯层：外 2 圈 FFF 墙为实心，内部芯按 core_infill 折算
                core = poly.buffer(-2.0 * fff_wall)
                core_area = float(core.area) if not core.is_empty else 0.0
                wall_area = max(0.0, area - core_area)
                tot_petg_vol_mm3 += (wall_area + core_infill * core_area) * layer_h

    len_m = tot_cfc_len_mm / 1000.0
    cfc_strand_g = (tot_cfc_vol_mm3 / 1000.0) * CP.CFC_MAT["rho"]
    xccf_pure_g = len_m * CP.CFC_MAT["xccf_g_per_m"]
    petg_only_g = (tot_petg_vol_mm3 / 1000.0) * CP.PETG_MAT["rho"]
    total_g = cfc_strand_g + petg_only_g
    cfc_vol_frac = tot_cfc_vol_mm3 / max(tot_vol_mm3, 1e-9)

    return dict(
        n_layers=len(layer_polys),
        cfc_layers=cfc_layer_count,
        layer_h_mm=layer_h,
        n_loops=n_loops,
        volume_cm3=round(tot_vol_mm3 / 1000.0, 2),
        cfc_volume_cm3=round(tot_cfc_vol_mm3 / 1000.0, 2),
        cfc_volume_pct=round(100.0 * cfc_vol_frac, 1),
        xccf_length_m=round(len_m, 2),
        xccf_fiber_g=round(xccf_pure_g, 2),
        cfc_strand_g=round(cfc_strand_g, 2),
        petg_g=round(petg_only_g, 2),
        total_mass_g=round(total_g, 2),
        dropped_short_loops=int(dropped_cnt),
        min_body_bend_r_mm=round(float(min_r_body), 2) if np.isfinite(min_r_body) else None,
        min_hole_bend_r_mm=round(float(min_r_hole), 2) if np.isfinite(min_r_hole) else None,
    )


def _rasterize_layer_2d(poly, is_cfc, xc, yc, n_loops=2, fff_wall=CP.FFF_LINE_W,
                        cfc_w=CP.CFC_LINE_W, core_infill=1.0, ss=4):
    """
    2D 截面 + 连续纤维路径在 (xc, yc) 网格上的精确 4×4 超采样光栅化。
    返回 (in_solid_frac, gp, gf, theta)，形状均为 (nx, ny)。
    """
    nx, ny = len(xc), len(yc)
    hx = float(xc[1] - xc[0]) if nx > 1 else 1.0
    hy = float(yc[1] - yc[0]) if ny > 1 else 1.0

    # 超采样坐标
    sub_ox = (np.arange(ss) + 0.5) / ss - 0.5
    sub_oy = (np.arange(ss) + 0.5) / ss - 0.5
    sx = (xc[:, None] + hx * sub_ox[None, :]).ravel()
    sy = (yc[:, None] + hy * sub_oy[None, :]).ravel()
    SX, SY = np.meshgrid(sx, sy, indexing="ij")
    pts_sub = np.column_stack([SX.ravel(), SY.ravel()])

    in_sub = shapely.contains_xy(poly, pts_sub[:, 0], pts_sub[:, 1]).reshape(nx, ss, ny, ss)
    solid_frac = in_sub.mean(axis=(1, 3))

    gf = np.zeros((nx, ny), dtype=np.float64)
    gp = np.zeros((nx, ny), dtype=np.float64)
    theta = np.zeros((nx, ny), dtype=np.float64)

    if not is_cfc:
        if core_infill >= 0.999:
            gp = solid_frac
        else:
            core = poly.buffer(-2.0 * fff_wall)
            if core.is_empty:
                gp = solid_frac
            else:
                in_core = shapely.contains_xy(core, pts_sub[:, 0], pts_sub[:, 1]).reshape(nx, ss, ny, ss).mean(axis=(1, 3))
                wall_f = np.maximum(0.0, solid_frac - in_core)
                gp = wall_f + (core_infill ** 2) * in_core
        return solid_frac, gp, gf, theta

    info = extract_cfc_paths(poly, n_loops=n_loops, fff_wall=fff_wall, cfc_w=cfc_w, ds=0.25)
    tracks = info["tracks"]
    if not tracks:
        return solid_frac, solid_frac.copy(), gf, theta

    all_pts = np.vstack([t["pts"] for t in tracks])
    all_ang = np.concatenate([t["theta"] for t in tracks])
    tree = cKDTree(all_pts)

    # 仅查询实心超采样点，加速计算
    in_flat = in_sub.ravel()
    idx_in = np.flatnonzero(in_flat)
    gf_sub = np.zeros(in_flat.size, dtype=np.float64)
    c2_sub = np.zeros(in_flat.size, dtype=np.float64)
    s2_sub = np.zeros(in_flat.size, dtype=np.float64)

    if idx_in.size > 0:
        dist, nn = tree.query(pts_sub[idx_in], workers=-1)
        hit = dist <= (0.5 * cfc_w)
        idx_hit = idx_in[hit]
        ang_hit = all_ang[nn[hit]]
        gf_sub[idx_hit] = 1.0
        c2_sub[idx_hit] = np.cos(2.0 * ang_hit)
        s2_sub[idx_hit] = np.sin(2.0 * ang_hit)

    gf = gf_sub.reshape(nx, ss, ny, ss).mean(axis=(1, 3))
    gf = np.minimum(gf, solid_frac)
    gp = np.maximum(0.0, solid_frac - gf)

    # 体素纤维主导角由向列张量平均值还原：atan2(<sin 2θ>, <cos 2θ>) / 2
    c2m = c2_sub.reshape(nx, ss, ny, ss).mean(axis=(1, 3))
    s2m = s2_sub.reshape(nx, ss, ny, ss).mean(axis=(1, 3))
    theta = 0.5 * np.arctan2(s2m, c2m)
    return solid_frac, gp, gf, theta


def rasterize_cfc_3d(layer_polys, layer_is_cfc, xc, yc, zc, layer_h=CP.CFC_LH,
                     n_loops=2, fff_wall=CP.FFF_LINE_W, cfc_w=CP.CFC_LINE_W, core_infill=1.0, ss=4):
    """
    将逐宏观层多边形与 CFC 走线精确光栅化为 3D 体素数组：
      solid_mask (NX, NY, NZ) bool
      gp         (NX, NY, NZ) float64 — 纯 PETG 体积刚度系数
      gf         (NX, NY, NZ) float64 — CFC 复合纤维体积刚度系数
      theta      (NX, NY, NZ) float64 — 纤维切向角（rad，在 XY 打印平面内）
    支持体素高度 dz 与宏观层高 layer_h 为整数倍（如 dz = 0.64 mm = 2 × 0.32 mm），通过 Z 向子层平均严格守恒纤维与基体体积。
    """
    NX, NY, NZ = len(xc), len(yc), len(zc)
    dz = float(zc[1] - zc[0]) if NZ > 1 else layer_h
    sub_z = max(1, int(round(dz / layer_h)))
    solid_frac3 = np.zeros((NX, NY, NZ), dtype=np.float64)
    gp3 = np.zeros((NX, NY, NZ), dtype=np.float64)
    gf3 = np.zeros((NX, NY, NZ), dtype=np.float64)
    theta3 = np.zeros((NX, NY, NZ), dtype=np.float64)

    cache = {}
    nl = len(layer_polys)
    for k, z in enumerate(zc):
        z0_vox = z - 0.5 * dz
        sub_zs = z0_vox + (np.arange(sub_z) + 0.5) * (dz / sub_z)
        sf_acc = np.zeros((NX, NY), dtype=np.float64)
        gp_acc = np.zeros((NX, NY), dtype=np.float64)
        gf_acc = np.zeros((NX, NY), dtype=np.float64)
        c2_acc = np.zeros((NX, NY), dtype=np.float64)
        s2_acc = np.zeros((NX, NY), dtype=np.float64)
        for zs in sub_zs:
            li = int(np.floor(zs / layer_h))
            if li < 0 or li >= nl:
                continue
            poly = layer_polys[li]
            if poly is None or poly.is_empty:
                continue
            is_cfc = bool(layer_is_cfc[li])
            key = (_poly_key(poly), is_cfc)
            if key not in cache:
                cache[key] = _rasterize_layer_2d(
                    poly, is_cfc, xc, yc, n_loops=n_loops, fff_wall=fff_wall,
                    cfc_w=cfc_w, core_infill=core_infill, ss=ss
                )
            sf, gp, gf, th = cache[key]
            sf_acc += sf / sub_z
            gp_acc += gp / sub_z
            gf_acc += gf / sub_z
            c2_acc += (gf * np.cos(2.0 * th)) / sub_z
            s2_acc += (gf * np.sin(2.0 * th)) / sub_z
        solid_frac3[:, :, k] = sf_acc
        gp3[:, :, k] = gp_acc
        gf3[:, :, k] = gf_acc
        theta3[:, :, k] = 0.5 * np.arctan2(s2_acc, c2_acc)

    return dict(
        solid=solid_frac3 >= 0.5,
        solid_frac=solid_frac3,
        gp=gp3,
        gf=gf3,
        theta=theta3,
    )


def _selftest():
    print("=== cf_fiber.py 自检 ===", flush=True)
    # 构造一条 60 × 6 mm 倾斜 30° 的直杆 + 圆形倒圆，测试闭环抽取、面积守恒与角度精度
    ang_deg = 30.0
    ang = np.deg2rad(ang_deg)
    p1 = np.array([10.0, 10.0])
    p2 = p1 + 60.0 * np.array([np.cos(ang), np.sin(ang)])
    bar = LineString([p1, p2]).buffer(3.0, cap_style=1, join_style=1)
    slot = LineString([p1 + 20 * np.array([np.cos(ang), np.sin(ang)]),
                       p1 + 40 * np.array([np.cos(ang), np.sin(ang)])]).buffer(0.8)
    poly = bar.difference(slot)

    info = extract_cfc_paths(poly, n_loops=2)
    print(f"抽取轨迹: {len(info['tracks'])} 条闭环, 总长={info['total_len_mm']} mm, "
          f"CFC面积={info['cfc_area_mm2']} mm², 丢弃短环={info['dropped_short_count']}, "
          f"最小主体曲率半径={info['min_r_body']} mm", flush=True)
    assert len(info["tracks"]) >= 2, "应生成外环与内圈闭环"
    assert info["dropped_short_count"] == 0, "不应产生短环碎片"

    # 测试插指颈部（2.4 mm 宽）连续纤维可达性
    fing_test = Polygon([(0, 11.1), (20, 11.1), (20, 13.5), (0, 13.5)]).union(
        Polygon([(0, 11.1), (3, 11.1), (3, 20.0), (0, 20.0)])
    )
    f_info = extract_cfc_paths(fing_test, n_loops=2)
    neck_pts = [t for t in f_info["tracks"] if np.any(t["pts"][:, 0] > 10.0)]
    print(f"2.4 mm 插指颈部测试: 总轨={len(f_info['tracks'])}, 贯穿颈部的轨={len(neck_pts)} "
          f"(第 0 圈应可通入)", flush=True)
    assert len(neck_pts) >= 1, "第 0 圈连续纤维未通入 2.4 mm 插指颈部"

    # 测试 3D 光栅化体积守恒与纤维角度误差
    xc = np.arange(0.4, 80.0, 0.8)
    yc = np.arange(0.4, 60.0, 0.8)
    zc = (np.arange(10) + 0.5) * CP.CFC_LH
    is_cfc = CP.sandwich_layers(10, n_cap=1, n_skin=3)
    vox = rasterize_cfc_3d([poly] * 10, is_cfc, xc, yc, zc, ss=4)
    dx, dy, dz = 0.8, 0.8, CP.CFC_LH
    grid_cfc_vol = float(vox["gf"].sum()) * dx * dy * dz
    exact_cfc_vol = info["cfc_area_mm2"] * (int(is_cfc.sum()) * dz)
    rel_err = abs(grid_cfc_vol - exact_cfc_vol) / exact_cfc_vol
    # 检验杆件中段直线处体素纤维角（取模 pi 的锐角误差）
    mid = p1 + 30.0 * np.array([np.cos(ang), np.sin(ang)])
    X, Y = np.meshgrid(xc, yc, indexing="ij")
    mask_mid = (np.hypot(X - mid[0], Y - mid[1]) < 4.0) & (vox["gf"][:, :, 2] > 0.7)
    th_mid = vox["theta"][:, :, 2][mask_mid]
    ang_err_deg = np.degrees(np.abs(np.arctan2(np.sin(2 * (th_mid - ang)), np.cos(2 * (th_mid - ang)))) / 2.0)
    print(f"3D 光栅化校验: CFC 体积={grid_cfc_vol:.1f} vs 理论={exact_cfc_vol:.1f} mm³ (误差 {100*rel_err:.2f}%), "
          f"中段直线纤维角误差均值={ang_err_deg.mean():.2f}°", flush=True)
    assert rel_err < 0.03, f"CFC 体积误差过大: {rel_err}"
    assert ang_err_deg.mean() < 1.5, f"角度误差过大: {ang_err_deg.mean()}"
    print("cf_fiber.py 自检通过!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        _selftest()
