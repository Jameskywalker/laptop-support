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
import hashlib
import math
import numpy as np
import shapely
import shapely.prepared
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.geometry.polygon import orient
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


def _open_chain_tangents(pts):
    """计算开链点列各点单位切向角（端点用单侧差分，中间用中心差分）。"""
    n = len(pts)
    dp = np.zeros_like(pts, dtype=np.float64)
    if n >= 3:
        dp[1:-1] = pts[2:] - pts[:-2]
    dp[0] = pts[1] - pts[0]
    dp[-1] = pts[-1] - pts[-2]
    return np.arctan2(dp[:, 1], dp[:, 0])


def _densify_open_polyline(pts, max_ds=0.35):
    """在不改变拐角的前提下将过长的直线段线性插值加密至 <= max_ds，供 cKDTree 光栅化与曲率审计使用。"""
    p = np.asarray(pts, dtype=np.float64)
    if len(p) < 2:
        return p
    out = [p[0]]
    for i in range(len(p) - 1):
        d = float(np.hypot(p[i + 1, 0] - p[i, 0], p[i + 1, 1] - p[i, 1]))
        if d > max_ds * 1.25:
            n_sub = max(2, int(math.ceil(d / max_ds)))
            ts = np.linspace(0.0, 1.0, n_sub + 1)[1:]
            for t in ts:
                out.append(p[i] + t * (p[i + 1] - p[i]))
        else:
            out.append(p[i + 1])
    return np.asarray(out, dtype=np.float64)


def extract_cfc_paths(poly, n_loops=2, fff_wall=None, cfc_w=None,
                      min_len=None, ds=0.5, interface_mask=None, use_spiral=True):
    """
    对 2D 截面生成连续碳纤维走线。
    默认 use_spiral=True 时严格调用与 cf_gcode.py 一致的螺旋连圈规划（double outer wall 0.84 mm, cfc_w=0.80 mm,
    并过滤 < 68.0 mm 的不可切短轨），确保 3D FEA 与实际打印 G-code 的纤维布置 1:1 吻合。
    """
    if fff_wall is None:
        fff_wall = CP.ROCKET_SPEC["outer_walls"] * CP.FFF_LINE_W
    if cfc_w is None:
        cfc_w = CP.CFC_LINE_W
    if min_len is None:
        min_len = CP.L_MIN_CFC

    tracks = []
    dropped_cnt = 0
    dropped_len = 0.0
    min_r_body = float("inf")
    min_r_hole = float("inf")

    if use_spiral:
        sp = spiralize_cfc_tracks(poly, n_loops=n_loops, outer_plastic_w=fff_wall,
                                  cfc_w=cfc_w, min_track_len=min_len, ds_curve=0.35)
        dropped_cnt = len(sp["dropped"])
        dropped_len = float(sum(sp["dropped"]))
        for tr in sp["tracks"]:
            pts = _densify_open_polyline(tr["pts"], max_ds=max(0.25, min(0.45, ds)))
            if len(pts) < 4:
                continue
            ang = _open_chain_tangents(pts)
            ds_avg = tr["length"] / max(len(pts) - 1, 1)
            r_all = _ring_min_radius(pts, win_mm=1.6, ds=ds_avg)
            if interface_mask is not None:
                in_iface = shapely.contains_xy(interface_mask, pts[:, 0], pts[:, 1])
                body_pts = pts[~in_iface]
                r_body = _ring_min_radius(body_pts, win_mm=1.6, ds=ds_avg) if len(body_pts) > 10 else r_all
            else:
                r_body = r_all
            min_r_body = min(min_r_body, r_body)
            if tr["is_hole"]:
                min_r_hole = min(min_r_hole, r_body)
            tracks.append(dict(
                pts=pts,
                theta=ang,
                length=tr["length"],
                ds=ds_avg,
                loop_idx=0,
                n_loops_used=tr["n_loops_used"],
                is_hole=tr["is_hole"],
                min_r=r_all,
                min_r_body=r_body,
            ))
        total_len = float(sp["total_len_mm"])
        cfc_area = float(sp["channel_poly"].area) if (sp["channel_poly"] and not sp["channel_poly"].is_empty) else total_len * cfc_w
        return dict(
            tracks=tracks,
            dropped_short_count=int(dropped_cnt),
            dropped_short_len=round(dropped_len, 2),
            total_len_mm=round(total_len, 2),
            cfc_area_mm2=round(cfc_area, 2),
            min_r_body=round(float(min_r_body), 2) if np.isfinite(min_r_body) else None,
            min_r_hole=round(float(min_r_hole), 2) if np.isfinite(min_r_hole) else None,
            channel_poly=sp["channel_poly"],
        )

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


def _dense_ring_pts(coords, ds=0.35):
    """将闭合多边形环重采样为等间距开点列 (N, 2)（不含重复末点）。"""
    pts0 = np.asarray(coords, dtype=np.float64)
    if len(pts0) < 4:
        return None
    if np.linalg.norm(pts0[0] - pts0[-1]) > 1e-6:
        pts0 = np.vstack([pts0, pts0[0:1]])
    ls = LineString(pts0)
    L = float(ls.length)
    if L < 1e-4:
        return None
    n = max(16, int(np.ceil(L / ds)))
    us = np.linspace(0.0, L, n, endpoint=False)
    pts = np.array([[ls.interpolate(u).x, ls.interpolate(u).y] for u in us], dtype=np.float64)
    return pts


def _fillet_polyline_corners(pts, r_fillet=1.5, angle_deg_thresh=20.0, ds_arc=0.35, closed=False):
    """将多段线/闭合环上的急转折角替换为切向圆角弧（r_fillet），保留长直边以便全速走线。"""
    raw = np.asarray(pts, dtype=np.float64)
    if len(raw) < (4 if closed else 3):
        return raw
    if closed:
        ring = raw[:-1] if np.hypot(raw[0, 0] - raw[-1, 0], raw[0, 1] - raw[-1, 1]) < 1e-6 else raw
        ls = LineString(np.vstack([ring, ring[0:1]])).simplify(0.015, preserve_topology=False)
        arr = np.asarray(ls.coords, dtype=np.float64)
        if len(arr) >= 4 and np.hypot(arr[0, 0] - arr[-1, 0], arr[0, 1] - arr[-1, 1]) < 1e-6:
            arr = arr[:-1]
        if len(arr) < 3:
            return ring
    else:
        ls = LineString(raw).simplify(0.015, preserve_topology=False)
        arr = np.asarray(ls.coords, dtype=np.float64)
        if len(arr) < 3:
            return raw

    m = len(arr)
    out = []
    th_rad = math.radians(angle_deg_thresh)
    indices = range(m) if closed else range(1, m - 1)
    if not closed:
        out.append(arr[0])

    for i in indices:
        p_prev = arr[(i - 1) % m]
        p_cur = arr[i]
        p_next = arr[(i + 1) % m]
        v_in = p_cur - p_prev
        v_out = p_next - p_cur
        l_prev = float(np.hypot(v_in[0], v_in[1]))
        l_next = float(np.hypot(v_out[0], v_out[1]))
        if l_prev < 1e-5 or l_next < 1e-5:
            continue
        t_in = v_in / l_prev
        t_out = v_out / l_next
        dot = max(-1.0, min(1.0, float(np.dot(t_in, t_out))))
        theta = math.acos(dot)
        if th_rad < theta < math.pi - 1e-3:
            tan_half = math.tan(0.5 * theta)
            d_trim = min(r_fillet * tan_half, 0.42 * l_prev, 0.42 * l_next)
            if d_trim > 0.08:
                r_act = d_trim / tan_half
                p_a = p_cur - d_trim * t_in
                p_b = p_cur + d_trim * t_out
                cz = float(t_in[0] * t_out[1] - t_in[1] * t_out[0])
                n_in = np.array([-t_in[1], t_in[0]]) if cz > 0 else np.array([t_in[1], -t_in[0]])
                c = p_a + r_act * n_in
                a0 = math.atan2(p_a[1] - c[1], p_a[0] - c[0])
                a1 = math.atan2(p_b[1] - c[1], p_b[0] - c[0])
                da = a1 - a0
                if cz > 0 and da <= 0:
                    da += 2.0 * math.pi
                elif cz < 0 and da >= 0:
                    da -= 2.0 * math.pi
                n_arc = max(3, int(math.ceil(r_act * abs(da) / ds_arc)) + 1)
                for k in range(n_arc):
                    a = a0 + da * (k / (n_arc - 1))
                    out.append(np.array([c[0] + r_act * math.cos(a), c[1] + r_act * math.sin(a)], dtype=np.float64))
                continue
        out.append(p_cur)

    if not closed:
        out.append(arr[-1])
    res = np.asarray(out, dtype=np.float64)
    return res


def _pull_nozzle_inside(pts, safe_poly, r_noz=0.60, max_iter=20):
    """若段末端/转角前伸点 p + r_noz*t 逼近外墙（超出 safe_poly），向邻点弦中点收缩尖峰顶点直至喷嘴轨全在安全区内。"""
    p = np.asarray(pts, dtype=np.float64).copy()
    if len(p) < 3 or safe_poly is None or safe_poly.is_empty:
        return p
    prep_safe = shapely.prepared.prep(safe_poly)
    for _ in range(max_iter):
        moved = False
        out = [p[0]]
        n = len(p)
        for i in range(1, n - 1):
            v_in = p[i] - out[-1]
            l_in = float(np.hypot(v_in[0], v_in[1]))
            if l_in < 1e-4:
                continue
            t_in = v_in / l_in
            v_out = p[i + 1] - p[i]
            l_out = float(np.hypot(v_out[0], v_out[1]))
            t_out = (v_out / l_out) if l_out > 1e-4 else t_in
            tip_in = p[i] + r_noz * t_in
            tip_out = p[i] + r_noz * t_out
            if not (prep_safe.contains(Point(tip_in[0], tip_in[1])) and prep_safe.contains(Point(tip_out[0], tip_out[1]))):
                mid = 0.5 * (out[-1] + p[i + 1])
                out.append(p[i] + 0.65 * (mid - p[i]))
                moved = True
                continue
            out.append(p[i])
        out.append(p[-1])
        p = np.asarray(LineString(out).simplify(0.015, preserve_topology=False).coords, dtype=np.float64)
        if not moved or len(p) < 3:
            break
    return p


def _trim_polyline_tail(seq, gap):
    """从开链尾端回退截断 gap (mm) 弧长，避免螺旋收尾与起点/过渡桥重迭。"""
    p = np.asarray(seq, dtype=np.float64)
    if len(p) < 2:
        return p
    ls = LineString(p)
    if ls.length <= gap + 1.0:
        return p
    target = float(ls.length) - float(gap)
    out = [p[0]]
    acc = 0.0
    for i in range(len(p) - 1):
        d = float(np.hypot(p[i + 1, 0] - p[i, 0], p[i + 1, 1] - p[i, 1]))
        if acc + d >= target:
            t = (target - acc) / max(d, 1e-9)
            out.append(p[i] + t * (p[i + 1] - p[i]))
            break
        out.append(p[i + 1])
        acc += d
    return np.asarray(out, dtype=np.float64)


def _extract_forward_iron(ring_pts, start_pt, tail_tan, iron_len=7.4, safe_outer=None, r_noz=0.60):
    """沿着环切向顺向提取长度 >= iron_len 的前向熨平折线（匹配 Rocket Slicer 顺向熨平并避开外墙）。"""
    ring = np.asarray(ring_pts, dtype=np.float64)
    if len(ring) < 3:
        return None
    n = len(ring)
    j0 = int(np.argmin(np.hypot(ring[:, 0] - start_pt[0], ring[:, 1] - start_pt[1])))
    # 沿环正方向找首个落在 start_pt 前方的点（0.25 < d <= 3.5 且 (p - start_pt)·tail_tan > 0.5*d）
    cand = None
    for off_i in range(1, n + 1):
        idx = (j0 + off_i) % n
        dv = ring[idx] - start_pt
        d = float(np.hypot(dv[0], dv[1]))
        if 0.25 < d <= 3.5 and float(np.dot(dv / d, tail_tan)) > 0.5:
            cand = idx
            break
    if cand is None:
        return None

    ring_len = float(np.hypot(np.diff(ring[:, 0], append=ring[0, 0]),
                              np.diff(ring[:, 1], append=ring[0, 1])).sum())
    out = [start_pt.copy()]
    acc = 0.0
    need = min(float(iron_len) + 1.2, max(0.75 * ring_len, 0.5))
    prev = start_pt
    for step_i in range(n - 1):
        pt = ring[(cand + step_i) % n]
        d = float(np.hypot(pt[0] - prev[0], pt[1] - prev[1]))
        if d < 1e-4:
            continue
        if acc + d >= need:
            t = (need - acc) / d
            out.append(prev + t * (pt - prev))
            break
        out.append(pt.copy())
        acc += d
        prev = pt
    if len(out) < 2:
        return None
    pts_ir = _fillet_polyline_corners(np.asarray(out, dtype=np.float64), r_fillet=1.5, angle_deg_thresh=20.0, ds_arc=0.35, closed=False)
    if safe_outer is not None and not safe_outer.is_empty:
        pts_ir = _pull_nozzle_inside(pts_ir, safe_outer, r_noz=r_noz, max_iter=20)
    return pts_ir if len(pts_ir) >= 2 else None


def _pick_seam_index(pts):
    """选择最长直线段起点后约 2 mm 处作为起/落纤接缝索引（保证首段 6.6 mm 锚定与张紧落在直边内）。"""
    n = len(pts)
    p_prev = np.roll(pts, 2, axis=0)
    p_next = np.roll(pts, -2, axis=0)
    v1 = pts - p_prev
    v2 = p_next - pts
    l1 = np.hypot(v1[:, 0], v1[:, 1])
    l2 = np.hypot(v2[:, 0], v2[:, 1])
    cross = np.abs(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0])
    curv = cross / np.maximum(l1 * l2 * (l1 + l2), 1e-9)

    flat = curv < 2e-3
    if np.any(flat) and not np.all(flat):
        dbl = np.concatenate([flat, flat])
        step_ds = float(np.median(np.hypot(np.diff(pts[:, 0], append=pts[0, 0]),
                                           np.diff(pts[:, 1], append=pts[0, 1]))))
        best_start, best_len = 0, 0
        cur_start = None
        for i, fl in enumerate(dbl):
            if fl and cur_start is None:
                cur_start = i
            elif not fl and cur_start is not None:
                if cur_start < n:
                    run_len = min(i - cur_start, n)
                    if run_len > best_len:
                        best_len = run_len
                        best_start = cur_start
                cur_start = None
        if cur_start is not None and cur_start < n:
            run_len = min(len(dbl) - cur_start, n)
            if run_len > best_len:
                best_len = run_len
                best_start = cur_start
        if best_len > 0:
            inset = min(max(1, int(round(2.0 / max(step_ds, 0.1)))), max(1, best_len // 5))
            return int((best_start + inset) % n)

    idx_flat = int(np.argmin(curv))
    return idx_flat


def spiralize_cfc_tracks(poly, n_loops=2, outer_plastic_w=None, cfc_w=None, min_track_len=None, ds_curve=0.35):
    """
    将多圈同心连续碳纤闭环螺旋连通为单一连续开链轨迹（避免短环低于切刀距 58 mm，对齐 Rocket Slicer）：
      - outer_plastic_w 默认采用 ROCKET_SPEC 双圈 FFF 外壁厚 2 × 0.42 = 0.84 mm；
      - 对外轮廓（CCW）与每个内孔（CW）分别抽取 k = 0..n_loops-1 圈，按邻近关系配对后，
        在平直段或最缓位置经 45° 斜渡段接成单条连续轨，丢弃总长 < min_track_len (68 mm) 的孤立轨。
    返回 dict(tracks=[{pts, is_hole, n_loops_used, length}], channel_poly, dropped, total_len_mm)
    """
    spec = CP.ROCKET_SPEC
    if outer_plastic_w is None:
        outer_plastic_w = spec["outer_walls"] * spec["fff_wall_w"]
    if cfc_w is None:
        cfc_w = spec["cfc_w"]
    if min_track_len is None:
        min_track_len = spec["min_track_len"]

    # 收集每一圈的 (coords, is_hole, parent_center) 环，采用形态学开运算 r_open=0.41 mm 消除狭缝并保证双侧纤维中心距 >= 0.77 mm
    r_open = 0.5 * cfc_w + 0.01
    rings_by_loop = []
    for k in range(n_loops):
        off = outer_plastic_w + (k + 0.5) * cfc_w
        core = poly.buffer(-(off + r_open), join_style=1, quad_segs=24)
        eroded = core.buffer(r_open, join_style=1, quad_segs=24) if not core.is_empty else Polygon()
        k_rings = []
        for p in _polys(eroded):
            p = orient(p, 1.0)
            ext_f = _fillet_polyline_corners(p.exterior.coords, r_fillet=1.5, angle_deg_thresh=20.0, ds_arc=ds_curve, closed=True)
            pts_ext = _dense_ring_pts(ext_f, ds=ds_curve)
            if pts_ext is not None:
                k_rings.append(dict(pts=pts_ext, is_hole=False, ls=LineString(np.vstack([pts_ext, pts_ext[0:1]]))))
            for hole in p.interiors:
                # 内孔保持顺时针（从内孔边缘向外扩张的同心环）
                h_coords = list(hole.coords)[::-1] if Polygon(hole).exterior.is_ccw else list(hole.coords)
                h_f = _fillet_polyline_corners(h_coords, r_fillet=1.5, angle_deg_thresh=20.0, ds_arc=ds_curve, closed=True)
                pts_h = _dense_ring_pts(h_f, ds=ds_curve)
                if pts_h is not None:
                    k_rings.append(dict(pts=pts_h, is_hole=True, ls=LineString(np.vstack([pts_h, pts_h[0:1]]))))
        rings_by_loop.append(k_rings)

    if not rings_by_loop or not rings_by_loop[0]:
        return dict(tracks=[], channel_poly=Polygon(), nozzle_poly=Polygon(), dropped=[], total_len_mm=0.0)

    r_noz = float(spec["nozzle_contact_r"])
    safe_outer = poly.buffer(-(1.5 * spec["fff_wall_w"] + 0.28), join_style=1, quad_segs=24)

    # 将 k >= 1 的环按同性质（外/孔）且中心线间距 ≈ cfc_w 配对到 k = 0 家族
    families = [[r] for r in rings_by_loop[0]]
    for k in range(1, len(rings_by_loop)):
        used = set()
        for fam in families:
            if len(fam) != k:
                continue
            prev = fam[-1]
            best_j, best_d = None, 1e9
            for j, cand in enumerate(rings_by_loop[k]):
                if j in used or cand["is_hole"] != prev["is_hole"]:
                    continue
                d = float(prev["ls"].hausdorff_distance(cand["ls"]))
                if d < best_d and d < max(3.5 * cfc_w, 4.0):
                    best_d = d
                    best_j = j
            if best_j is not None:
                fam.append(rings_by_loop[k][best_j])
                used.add(best_j)
        # 若 k >= 1 圈因相邻细杆掐断而产生新的长独立环（例如 5 mm 主肋独立保留内圈），保留为独立单圈家族
        for j, cand in enumerate(rings_by_loop[k]):
            if j not in used and float(cand["ls"].length) >= min_track_len:
                families.append([cand])

    tracks = []
    dropped = []
    chan_polys = []
    noz_segs = []

    for fam in families:
        # 从最外环 r0 开始拼接，并在圈尾回退留出间隙避免同轨自叠，顺向延续至前段闭合环做 7.4 mm 熨平
        seam0 = _pick_seam_index(fam[0]["pts"])
        pts_list = []
        r0 = np.roll(fam[0]["pts"], -seam0, axis=0)
        if len(fam) == 1:
            seq = _trim_polyline_tail(np.vstack([r0, r0[0:1]]), gap=0.90)
            iron_ring = r0
        else:
            step_gap = max(1.2, 1.5 * cfc_w)
            r0_trim = _trim_polyline_tail(np.vstack([r0, r0[0:1]]), gap=step_gap + 1.00)
            cur_end = r0_trim[-1]
            pts_list.append(r0_trim)
            iron_ring = r0
            for m_idx in range(1, len(fam)):
                rm = fam[m_idx]["pts"]
                # 在 rm 上找距离 cur_end 最近点的下一段（向前移动 step_gap 形成 45° 斜渡）
                dists = np.hypot(rm[:, 0] - cur_end[0], rm[:, 1] - cur_end[1])
                j0 = int(np.argmin(dists))
                rm_rot = np.roll(rm, -j0, axis=0)
                seg_l = np.hypot(np.diff(rm_rot[:, 0], append=rm_rot[0, 0]),
                                 np.diff(rm_rot[:, 1], append=rm_rot[0, 1]))
                cum_s = np.cumsum(seg_l)
                adv = int(np.searchsorted(cum_s, step_gap))
                adv = min(max(adv, 1), len(rm_rot) - 2)
                rm_shifted = np.roll(rm_rot, -adv, axis=0)
                # 确保方向一致（同向点积 > 0）；若反向则翻转
                t_prev = cur_end - fam[m_idx - 1]["pts"][seam0 - 1 if m_idx == 1 else 0]
                if len(pts_list[-1]) >= 2:
                    t_prev = pts_list[-1][-1] - pts_list[-1][-2]
                t_next = rm_shifted[1] - rm_shifted[0]
                if float(np.dot(t_prev, t_next)) < 0.0:
                    rm_shifted = np.vstack([rm_shifted[0:1], rm_shifted[1:][::-1]])
                if m_idx == len(fam) - 1:
                    rm_seq = _trim_polyline_tail(np.vstack([rm_shifted, rm_shifted[0:1]]), gap=step_gap + 1.00)
                    iron_ring = rm_shifted
                else:
                    rm_seq = rm_shifted
                pts_list.append(rm_seq)
                cur_end = rm_seq[-1]
            seq = np.vstack(pts_list)

        # 平滑螺旋斜渡尖角并内缩逼近外墙的喷嘴前伸顶点，然后去重零长度相邻点
        seq = _fillet_polyline_corners(seq, r_fillet=1.5, angle_deg_thresh=20.0, ds_arc=ds_curve, closed=False)
        if safe_outer is not None and not safe_outer.is_empty:
            seq = _pull_nozzle_inside(seq, safe_outer, r_noz=r_noz, max_iter=20)
        keep = [0]
        for idx_p in range(1, len(seq)):
            if np.hypot(seq[idx_p, 0] - seq[keep[-1], 0], seq[idx_p, 1] - seq[keep[-1], 1]) > 1e-4:
                keep.append(idx_p)
        seq = seq[keep]
        ls_seq = LineString(seq)
        tot_len = float(ls_seq.length)
        if tot_len < min_track_len:
            dropped.append(round(tot_len, 2))
            continue

        t_end_vec = seq[-1] - seq[-2]
        t_end_vec = t_end_vec / max(float(np.hypot(t_end_vec[0], t_end_vec[1])), 1e-9)
        iron_pts = _extract_forward_iron(iron_ring, seq[-1], t_end_vec,
                                         iron_len=float(spec["iron_len"]), safe_outer=safe_outer, r_noz=r_noz)

        chan_polys.append(ls_seq.buffer(0.5 * cfc_w, cap_style=1, join_style=1))
        for p_chain in (seq, iron_pts):
            if p_chain is None or len(p_chain) < 2:
                continue
            diffs_s = np.diff(p_chain, axis=0)
            lens_s = np.hypot(diffs_s[:, 0], diffs_s[:, 1])
            prev_n_end = None
            for idx_s in range(len(lens_s)):
                if lens_s[idx_s] <= 1e-5:
                    continue
                t_s = diffs_s[idx_s] / lens_s[idx_s]
                np0 = p_chain[idx_s] + r_noz * t_s
                np1 = p_chain[idx_s + 1] + r_noz * t_s
                if prev_n_end is not None and np.hypot(np0[0] - prev_n_end[0], np0[1] - prev_n_end[1]) > 0.02:
                    noz_segs.append(LineString([prev_n_end, np0]))
                noz_segs.append(LineString([np0, np1]))
                prev_n_end = np1
        tracks.append(dict(
            pts=seq,
            iron_pts=iron_pts,
            is_hole=bool(fam[0]["is_hole"]),
            n_loops_used=len(fam),
            length=round(tot_len, 3),
        ))

    channel_poly = shapely.unary_union(chan_polys).buffer(0) if chan_polys else Polygon()
    nozzle_poly = (
        shapely.unary_union(noz_segs).buffer(0.26 + 0.5 * spec["fff_wall_w"], cap_style=1, join_style=1).buffer(0)
        if noz_segs else Polygon()
    )
    total_len_mm = round(float(sum(t["length"] for t in tracks)), 2)
    return dict(
        tracks=tracks,
        channel_poly=channel_poly,
        nozzle_poly=nozzle_poly,
        dropped=dropped,
        total_len_mm=total_len_mm,
    )


def _poly_key(p):
    if p is None or p.is_empty:
        return ("empty",)
    return hashlib.blake2b(shapely.to_wkt(shapely.normalize(p), rounding_precision=4).encode("ascii"), digest_size=12).digest()


def summarize_part_fibers(layer_polys, layer_is_cfc, layer_h=None, n_loops=2,
                          fff_wall=None, cfc_w=None, core_infill=1.0,
                          interface_mask=None):
    """汇总整件的连续纤维长度、X-CCF 质量、PETG 质量与 DFM 检查指标。"""
    if layer_h is None:
        layer_h = CP.CFC_LH
    if fff_wall is None:
        fff_wall = CP.ROCKET_SPEC["outer_walls"] * CP.FFF_LINE_W
    if cfc_w is None:
        cfc_w = CP.CFC_LINE_W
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
            key = _poly_key(poly)
            if key not in cache:
                cache[key] = extract_cfc_paths(poly, n_loops=n_loops, fff_wall=fff_wall,
                                               cfc_w=cfc_w, interface_mask=interface_mask)
            info = cache[key]
            if info["tracks"]:
                cfc_layer_count += 1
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
                # 若使用稀疏芯层：外 FFF 墙 (fff_wall=0.84 mm) 为实心，内部芯按 core_infill 折算
                core = poly.buffer(-fff_wall)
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


def compute_solid_layers(layer_polys, n_cap):
    """与 cf_gcode.py 1:1 一致的实心封皮层判定：底 n_cap 层、顶 n_cap 层及所有台阶露出顶面下 n_cap 层。"""
    n = len(layer_polys)
    areas = [float(p.area) if (p is not None and not p.is_empty) else 0.0 for p in layer_polys]
    out = np.zeros(n, dtype=bool)
    for k in range(n):
        exposed_top = any(k + m < n and areas[k + m] < areas[k] - 1.0 for m in range(1, n_cap + 1))
        out[k] = (k < n_cap) or (k >= n - n_cap) or exposed_top
    return out


def _rasterize_layer_2d(poly, is_cfc, xc, yc, n_loops=2, fff_wall=None,
                        cfc_w=None, core_infill=1.0, ss=4,
                        is_solid=False, solid_mask=None, offset_xy=(0.0, 0.0)):
    """
    2D 截面 + 连续纤维路径在 (xc, yc) 网格上的精确 4×4 超采样光栅化。
    支持传入 is_solid（底/顶/台阶封皮全实心）、solid_mask（接口实心掩膜）及 offset_xy（体素网格相对标准 CAD 坐标的平移）。
    返回 (in_solid_frac, gp, gf, theta)，形状均为 (nx, ny)。
    """
    if fff_wall is None:
        fff_wall = CP.ROCKET_SPEC["outer_walls"] * CP.FFF_LINE_W
    if cfc_w is None:
        cfc_w = CP.CFC_LINE_W
    nx, ny = len(xc), len(yc)
    hx = float(xc[1] - xc[0]) if nx > 1 else 1.0
    hy = float(yc[1] - yc[0]) if ny > 1 else 1.0

    # 超采样坐标并反算至标准 CAD 坐标系 (pts_q)
    sub_ox = (np.arange(ss) + 0.5) / ss - 0.5
    sub_oy = (np.arange(ss) + 0.5) / ss - 0.5
    sx = (xc[:, None] + hx * sub_ox[None, :]).ravel()
    sy = (yc[:, None] + hy * sub_oy[None, :]).ravel()
    SX, SY = np.meshgrid(sx, sy, indexing="ij")
    pts_sub = np.column_stack([SX.ravel(), SY.ravel()])
    off = np.asarray(offset_xy, dtype=np.float64)
    pts_q = pts_sub - off if (abs(off[0]) > 1e-12 or abs(off[1]) > 1e-12) else pts_sub

    in_sub = shapely.contains_xy(poly, pts_q[:, 0], pts_q[:, 1]).reshape(nx, ss, ny, ss)
    solid_frac = in_sub.mean(axis=(1, 3))

    gf = np.zeros((nx, ny), dtype=np.float64)
    gp = np.zeros((nx, ny), dtype=np.float64)
    theta = np.zeros((nx, ny), dtype=np.float64)

    def _petg_with_infill(sparse_geom, gf_arr):
        if is_solid or core_infill >= 0.999:
            return np.maximum(0.0, solid_frac - gf_arr)
        g_sp = sparse_geom
        if solid_mask is not None and not solid_mask.is_empty and g_sp is not None and not g_sp.is_empty:
            g_sp = g_sp.difference(solid_mask)
        if g_sp is None or g_sp.is_empty:
            return np.maximum(0.0, solid_frac - gf_arr)
        in_sparse = shapely.contains_xy(g_sp, pts_q[:, 0], pts_q[:, 1]).reshape(nx, ss, ny, ss).mean(axis=(1, 3))
        in_sparse = np.minimum(in_sparse, np.maximum(0.0, solid_frac - gf_arr))
        dense_petg = np.maximum(0.0, solid_frac - gf_arr - in_sparse)
        return dense_petg + (core_infill ** 2) * in_sparse

    if not is_cfc:
        return solid_frac, _petg_with_infill(poly.buffer(-fff_wall), gf), gf, theta

    info = extract_cfc_paths(poly, n_loops=n_loops, fff_wall=fff_wall, cfc_w=cfc_w, ds=0.25)
    tracks = info["tracks"]
    if not tracks:
        return solid_frac, _petg_with_infill(poly.buffer(-fff_wall), gf), gf, theta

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
        dist, nn = tree.query(pts_q[idx_in], workers=-1)
        hit = dist <= (0.5 * cfc_w)
        idx_hit = idx_in[hit]
        ang_hit = all_ang[nn[hit]]
        gf_sub[idx_hit] = 1.0
        c2_sub[idx_hit] = np.cos(2.0 * ang_hit)
        s2_sub[idx_hit] = np.sin(2.0 * ang_hit)

    gf = gf_sub.reshape(nx, ss, ny, ss).mean(axis=(1, 3))
    gf = np.minimum(gf, solid_frac)
    if is_solid or core_infill >= 0.999:
        gp = np.maximum(0.0, solid_frac - gf)
    else:
        # 保留外墙 + 碳纤内挡墙 + solid_mask 全密实，内部非纤维芯区按 core_infill^2 折算
        chan_poly = info.get("channel_poly", Polygon())
        core_zone = poly.buffer(-fff_wall)
        if chan_poly is not None and not chan_poly.is_empty:
            core_zone = core_zone.difference(chan_poly.buffer(CP.FFF_LINE_W + 0.15, join_style=1))
        gp = _petg_with_infill(core_zone, gf)

    # 体素纤维主导角由向列张量平均值还原：atan2(<sin 2θ>, <cos 2θ>) / 2
    c2m = c2_sub.reshape(nx, ss, ny, ss).mean(axis=(1, 3))
    s2m = s2_sub.reshape(nx, ss, ny, ss).mean(axis=(1, 3))
    theta = 0.5 * np.arctan2(s2m, c2m)
    return solid_frac, gp, gf, theta


def rasterize_cfc_3d(layer_polys, layer_is_cfc, xc, yc, zc, layer_h=None,
                     n_loops=2, fff_wall=None, cfc_w=None, core_infill=1.0, ss=4,
                     layer_is_solid=None, solid_mask=None, offset_xy=(0.0, 0.0)):
    """
    将逐宏观层多边形与 CFC 走线精确光栅化为 3D 体素数组：
      solid_mask (NX, NY, NZ) bool
      gp         (NX, NY, NZ) float64 — 纯 PETG 体积刚度系数
      gf         (NX, NY, NZ) float64 — CFC 复合纤维体积刚度系数
      theta      (NX, NY, NZ) float64 — 纤维切向角（rad，在 XY 打印平面内）
    支持体素高度 dz 与宏观层高 layer_h 为整数倍（如 dz = 0.48 mm = 2 × 0.24 mm），通过 Z 向子层平均严格守恒纤维与基体体积。
    """
    if layer_h is None:
        layer_h = CP.CFC_LH
    if fff_wall is None:
        fff_wall = CP.ROCKET_SPEC["outer_walls"] * CP.FFF_LINE_W
    if cfc_w is None:
        cfc_w = CP.CFC_LINE_W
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
            is_solid = bool(layer_is_solid[li]) if layer_is_solid is not None else False
            key = (_poly_key(poly), is_cfc, is_solid)
            if key not in cache:
                cache[key] = _rasterize_layer_2d(
                    poly, is_cfc, xc, yc, n_loops=n_loops, fff_wall=fff_wall,
                    cfc_w=cfc_w, core_infill=core_infill, ss=ss,
                    is_solid=is_solid, solid_mask=solid_mask, offset_xy=offset_xy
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
    # 构造一条 80 × 10 mm 倾斜 30° 的直杆 + 内部长孔，测试螺旋连圈抽取、面积守恒与角度精度（适配 0.80 mm 实测线宽）
    ang_deg = 30.0
    ang = np.deg2rad(ang_deg)
    p1 = np.array([15.0, 15.0])
    p2 = p1 + 80.0 * np.array([np.cos(ang), np.sin(ang)])
    bar = LineString([p1, p2]).buffer(5.0, cap_style=1, join_style=1)
    slot = LineString([p1 + 25 * np.array([np.cos(ang), np.sin(ang)]),
                       p1 + 55 * np.array([np.cos(ang), np.sin(ang)])]).buffer(0.6)
    poly = bar.difference(slot)

    info = extract_cfc_paths(poly, n_loops=2)
    print(f"抽取轨迹: {len(info['tracks'])} 条螺旋轨, 总长={info['total_len_mm']} mm, "
          f"CFC面积={info['cfc_area_mm2']} mm², 丢弃短环={info['dropped_short_count']}, "
          f"最小主体曲率半径={info['min_r_body']} mm", flush=True)
    assert len(info["tracks"]) >= 1 and info["tracks"][0]["length"] >= CP.L_MIN_CFC, "应生成有效螺旋轨道"
    assert info["dropped_short_count"] == 0, "不应产生短环碎片"

    # 测试带双圈外墙的单圈闭环可达性（≥ W_MIN_CFC = 3.28 mm 杆宽）
    fing_test = Polygon([(0, 11.1), (40, 11.1), (40, 14.9), (0, 14.9)]).union(
        Polygon([(0, 11.1), (6, 11.1), (6, 24.0), (0, 24.0)])
    )
    f_info = extract_cfc_paths(fing_test, n_loops=2)
    neck_pts = [t for t in f_info["tracks"] if np.any(t["pts"][:, 0] > 20.0)]
    print(f"3.8 mm 细杆连续纤维可达性测试: 总轨={len(f_info['tracks'])}, 贯穿细杆轨={len(neck_pts)}", flush=True)
    assert len(neck_pts) >= 1, "单圈连续纤维未通入 3.8 mm 细杆"

    # 测试 3D 光栅化体积守恒与纤维角度误差（对齐 0.24 mm 实机层高）
    xc = np.arange(0.4, 110.0, 0.8)
    yc = np.arange(0.4, 80.0, 0.8)
    zc = (np.arange(12) + 0.5) * CP.CFC_LH
    is_cfc = CP.sandwich_layers(12, n_cap=1, n_skin=4)
    vox = rasterize_cfc_3d([poly] * 12, is_cfc, xc, yc, zc, ss=4)
    dx, dy, dz = 0.8, 0.8, CP.CFC_LH
    grid_cfc_vol = float(vox["gf"].sum()) * dx * dy * dz
    exact_cfc_vol = info["cfc_area_mm2"] * (int(is_cfc.sum()) * dz)
    rel_err = abs(grid_cfc_vol - exact_cfc_vol) / exact_cfc_vol
    # 检验杆件端头直线段（避开中槽）体素纤维角（取模 pi 的锐角误差）
    mid = p1 + 12.0 * np.array([np.cos(ang), np.sin(ang)])
    X, Y = np.meshgrid(xc, yc, indexing="ij")
    mask_mid = (np.hypot(X - mid[0], Y - mid[1]) < 4.5) & (vox["gf"][:, :, 2] > 0.7)
    th_mid = vox["theta"][:, :, 2][mask_mid]
    ang_err_deg = np.degrees(np.abs(np.arctan2(np.sin(2 * (th_mid - ang)), np.cos(2 * (th_mid - ang)))) / 2.0)
    print(f"3D 光栅化校验: CFC 体积={grid_cfc_vol:.1f} vs 理论={exact_cfc_vol:.1f} mm³ (误差 {100*rel_err:.2f}%), "
          f"直线纤维角误差均值={ang_err_deg.mean():.2f}°", flush=True)
    assert rel_err < 0.05, f"CFC 体积误差过大: {rel_err}"
    assert ang_err_deg.mean() < 2.0, f"角度误差过大: {ang_err_deg.mean()}"

    # 测试 80×24×3.2 带 Ø10 孔标定件的螺旋连圈 CFC 抽取（对齐 Rocket Slicer）
    outer = shapely.geometry.box(-40, -12, 40, 12).buffer(-4.0, join_style=1, quad_segs=24).buffer(4.0, join_style=1, quad_segs=24)
    calib = outer.difference(Point(20.0, 0.0).buffer(5.0, quad_segs=48))
    sp = spiralize_cfc_tracks(calib, n_loops=2)
    print(f"标定板螺旋连圈自检: 轨数={len(sp['tracks'])}, 各长={[t['length'] for t in sp['tracks']]}, "
          f"丢弃={sp['dropped']}, 总长={sp['total_len_mm']} mm", flush=True)
    assert len(sp["tracks"]) == 2, f"标定板应有外圈+Ø10孔共2条螺旋连续轨，实际={len(sp['tracks'])}"
    assert all(t["n_loops_used"] == 2 and t["length"] >= CP.ROCKET_SPEC["min_track_len"] for t in sp["tracks"])
    print("cf_fiber.py 自检通过!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        _selftest()
