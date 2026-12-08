"""
FibreSeeker 3（Klipper 双喷头共挤：T1=0.4 mm FFF, T0=0.7 mm CFC）原生 G-code 生成与闭环自检器

依据 sample_rocket.gcode 实测拆解的 FibreSeeker 3 硬件与 G-code 方言生成可直接上机的 .gcode：
1. 坐标系与运动：OffsetX=OffsetY=OffsetZ=0，G90 绝对坐标 + M83 相对挤出（T1 用 E，T0 用 U=纤维进丝 & V=共挤基体）；
2. 塑料层 (T1)：在纯塑层完整打印外壁与填充；在 CFC 层打印外墙 + 避让纤维槽道的内侧挡墙与芯填充（零重叠）；
3. 连续碳纤层 (T0)：螺旋连圈轨道 + 喷嘴接触半径 (0.60 mm) 转角补偿 + U55 预送丝 + 起步锚定/张紧/泄力 +
   M2800 提前 57.2 mm（含 0.20 mm G0 微进与 57.0 mm V-only 后段铺纤）+ V-1 回抽 + 7.4 mm 熨平；
4. 内置 audit_gcode() 与 --calib 对比绘图：校验切刀距离、U/V 流量、坐标边界与塑纤零干涉。

用法:
  .venv/bin/python cf_gcode.py --selftest --calib
"""
import argparse
import math
import os
import re
import numpy as np
import shapely
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Point, Polygon, box
from shapely import affinity
import shapely.prepared
from shapely.geometry.polygon import orient
import trimesh

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import cf_params as CP
import cf_fiber as CF


def _polys(geom):
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom] if geom.area > 1e-6 else []
    if isinstance(geom, MultiPolygon):
        return [p for p in geom.geoms if p.area > 1e-6]
    return [g for g in getattr(geom, "geoms", []) if isinstance(g, Polygon) and g.area > 1e-6]


def _lines_from_geom(geom):
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, LineString):
        return [geom] if geom.length > 1e-4 else []
    if isinstance(geom, MultiLineString):
        return [g for g in geom.geoms if g.length > 1e-4]
    out = []
    for g in getattr(geom, "geoms", []):
        out.extend(_lines_from_geom(g))
    return out


def _clip_ray_to_bed(p0, p1, lo=6.0, hi=299.0):
    """沿射线 p0 -> p1 精确裁剪至 [lo, hi]^2 打印床内（绝不独立 clamp X/Y 引发 180° 折返）。"""
    x0, y0 = float(p0[0]), float(p0[1])
    dx, dy = float(p1[0] - x0), float(p1[1] - y0)
    if not (lo <= x0 <= hi and lo <= y0 <= hi):
        return None, 0.0
    t_max = 1.0
    for v0, dv in ((x0, dx), (y0, dy)):
        if abs(dv) < 1e-12:
            continue
        if dv > 0.0:
            t_max = min(t_max, (hi - v0) / dv)
        else:
            t_max = min(t_max, (lo - v0) / dv)
    if t_max <= 1e-4:
        return None, 0.0
    return np.array([x0 + t_max * dx, y0 + t_max * dy], dtype=np.float64), float(t_max)


def rectilinear_infill(region, spacing, angle_deg=45.0):
    """在任意多边形 region 内生成倾斜 angle_deg 方向的最近邻往复连线填充轨迹 [np.ndarray(M,2), ...]。"""
    if region is None or region.is_empty or spacing <= 0:
        return []
    rot = affinity.rotate(region, -angle_deg, origin=(0.0, 0.0))
    minx, miny, maxx, maxy = rot.bounds
    if maxy - miny < 1e-4 or maxx - minx < 1e-4:
        return []
    ys = np.arange(miny + 0.5 * spacing, maxy, spacing)
    raw_segs = []
    for y in ys:
        scan = LineString([(minx - 1.0, y), (maxx + 1.0, y)])
        clipped = rot.intersection(scan)
        for ls in _lines_from_geom(clipped):
            if ls.length >= 0.25:
                c = ls.coords
                raw_segs.append((np.array(c[0], dtype=np.float64), np.array(c[-1], dtype=np.float64)))

    if not raw_segs:
        return []

    n = len(raw_segs)
    starts = np.array([s[0] for s in raw_segs], dtype=np.float64)
    ends = np.array([s[1] for s in raw_segs], dtype=np.float64)
    used = np.zeros(n, dtype=bool)
    rot_buf_prep = shapely.prepared.prep(rot.buffer(0.08))
    max_bridge_sq = max(3.5 * spacing, 3.0) ** 2

    chains = []
    cur = [raw_segs[0][0], raw_segs[0][1]]
    used[0] = True
    remaining = n - 1
    while remaining > 0:
        cur_end = cur[-1]
        d2_s = np.sum((starts - cur_end) ** 2, axis=1)
        d2_e = np.sum((ends - cur_end) ** 2, axis=1)
        d2_min = np.minimum(d2_s, d2_e)
        d2_min[used] = np.inf

        # 先尝试在 region 内部短距离直接搭桥到最近未访问线段
        near_idx = np.flatnonzero(d2_min <= max_bridge_sq)
        bridged = False
        if len(near_idx) > 0:
            near_sorted = near_idx[np.argsort(d2_min[near_idx])[:8]]
            for ci in near_sorted:
                flip = d2_e[ci] < d2_s[ci]
                c_start, c_end = (ends[ci], starts[ci]) if flip else (starts[ci], ends[ci])
                if float(d2_min[ci]) <= 1e-6 or rot_buf_prep.contains(LineString([cur_end, c_start])):
                    cur.append(c_start)
                    cur.append(c_end)
                    used[ci] = True
                    remaining -= 1
                    bridged = True
                    break
        if not bridged:
            chains.append(np.asarray(cur, dtype=np.float64))
            ni = int(np.argmin(d2_min))
            flip = d2_e[ni] < d2_s[ni]
            c_start, c_end = (ends[ni], starts[ni]) if flip else (starts[ni], ends[ni])
            cur = [c_start, c_end]
            used[ni] = True
            remaining -= 1
    chains.append(np.asarray(cur, dtype=np.float64))

    # 旋转回世界坐标并压缩共线重复点
    ca, sa = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    R = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)
    return [c @ R.T for c in chains]


def poly_loops_from_offset(geom, simplify_tol=0.015):
    """提取简化后多边形（含孔洞）的所有闭合轮廓点列 [(N,2), ...]。"""
    loops = []
    for p in _polys(geom):
        if simplify_tol > 0:
            p = p.simplify(simplify_tol, preserve_topology=True)
            if p.is_empty or p.area <= 1e-6:
                continue
        p = orient(p, 1.0)
        ext = np.asarray(p.exterior.coords, dtype=np.float64)
        if len(ext) >= 4:
            loops.append(ext)
        for h in p.interiors:
            hc = np.asarray(h.coords, dtype=np.float64)
            if len(hc) >= 4:
                loops.append(hc)
    return loops


def _order_loops_nn(loops, cur_xy):
    """按贪心最近邻排序闭合轮廓，并将每条轮廓滚动到离上一终点最近的顶点出发。"""
    if len(loops) <= 1:
        if not loops:
            return []
        pts = loops[0]
        ring = pts[:-1] if np.hypot(pts[0, 0] - pts[-1, 0], pts[0, 1] - pts[-1, 1]) < 1e-5 else pts
        i0 = int(np.argmin((ring[:, 0] - cur_xy[0]) ** 2 + (ring[:, 1] - cur_xy[1]) ** 2))
        r = np.roll(ring, -i0, axis=0)
        return [np.vstack([r, r[0:1]])]
    rem = list(loops)
    out = []
    cx, cy = float(cur_xy[0]), float(cur_xy[1])
    while rem:
        best_i, best_d2, best_roll = 0, float("inf"), 0
        for i, pts in enumerate(rem):
            ring = pts[:-1] if np.hypot(pts[0, 0] - pts[-1, 0], pts[0, 1] - pts[-1, 1]) < 1e-5 else pts
            d2 = (ring[:, 0] - cx) ** 2 + (ring[:, 1] - cy) ** 2
            j = int(np.argmin(d2))
            if float(d2[j]) < best_d2:
                best_d2 = float(d2[j])
                best_i = i
                best_roll = j
        pts = rem.pop(best_i)
        ring = pts[:-1] if np.hypot(pts[0, 0] - pts[-1, 0], pts[0, 1] - pts[-1, 1]) < 1e-5 else pts
        r = np.roll(ring, -best_roll, axis=0)
        out.append(np.vstack([r, r[0:1]]))
        cx, cy = float(r[0, 0]), float(r[0, 1])
    return out


def _order_chains_nn(chains, cur_xy):
    """按贪心最近邻排序开链（可翻转方向以衔接最近端点）。"""
    if len(chains) <= 1:
        return list(chains)
    rem = list(chains)
    out = []
    cx, cy = float(cur_xy[0]), float(cur_xy[1])
    while rem:
        best_i, best_d2, best_flip = 0, float("inf"), False
        for i, ch in enumerate(rem):
            d_s = (ch[0, 0] - cx) ** 2 + (ch[0, 1] - cy) ** 2
            d_e = (ch[-1, 0] - cx) ** 2 + (ch[-1, 1] - cy) ** 2
            if d_s < best_d2:
                best_d2, best_i, best_flip = d_s, i, False
            if d_e < best_d2:
                best_d2, best_i, best_flip = d_e, i, True
        ch = rem.pop(best_i)
        if best_flip:
            ch = ch[::-1]
        out.append(ch)
        cx, cy = float(ch[-1, 0]), float(ch[-1, 1])
    return out


def _subdivide_polyline_segments(pts, simplify_tol=0.015):
    """
    简化共线微段后提取连续纤维弧长分段列表，仅在真实小半径转弯/折角处标记曲线降速，长直线段全速跑 F1800。
    返回 [(p0, p1, seg_len, tangent, is_curve), ...] 与总弧长 L_tot。
    """
    raw = np.asarray(pts, dtype=np.float64)
    if len(raw) >= 2 and simplify_tol > 0:
        ls = LineString(raw).simplify(simplify_tol, preserve_topology=False)
        p = np.asarray(ls.coords, dtype=np.float64)
        if len(p) < 2:
            p = raw
    else:
        p = raw
    diffs = np.diff(p, axis=0)
    lens = np.hypot(diffs[:, 0], diffs[:, 1])
    keep = lens > 1e-5
    if not np.any(keep):
        return [], 0.0
    p0s = p[:-1][keep]
    p1s = p[1:][keep]
    lens = lens[keep]
    tang = (p1s - p0s) / lens[:, None]

    n = len(lens)
    is_curve = np.zeros(n, dtype=bool)
    for i in range(n):
        if lens[i] >= 2.5:
            is_curve[i] = False
        else:
            d_prev = 0.0 if i == 0 else math.acos(max(-1.0, min(1.0, float(np.dot(tang[i - 1], tang[i])))))
            d_next = 0.0 if i == n - 1 else math.acos(max(-1.0, min(1.0, float(np.dot(tang[i], tang[i + 1])))))
            theta = max(d_prev, d_next)
            r_est = lens[i] / max(theta, 1e-4)
            is_curve[i] = (r_est < 12.0) or (theta > math.radians(6.0))

    segs = [(p0s[i], p1s[i], float(lens[i]), tang[i], bool(is_curve[i])) for i in range(n)]
    return segs, float(lens.sum())


def _split_segments_at_arcs(segs, breakpoints):
    """在指定累计弧长 breakpoints 处精确切分线段，返回 [(p0, p1, s0, s1, tang, is_curve), ...]。"""
    bps = sorted(set(float(b) for b in breakpoints))
    out = []
    s_cur = 0.0
    for p0, p1, L, t, is_c in segs:
        s_end = s_cur + L
        cuts = [s_cur] + [b for b in bps if s_cur + 1e-6 < b < s_end - 1e-6] + [s_end]
        for a, b in zip(cuts[:-1], cuts[1:]):
            ds = b - a
            if ds <= 1e-6:
                continue
            q0 = p0 + ((a - s_cur) / L) * (p1 - p0)
            q1 = p0 + ((b - s_cur) / L) * (p1 - p0)
            out.append((q0, q1, a, b, t, is_c))
        s_cur = s_end
    return out


class FibreSeekerGCodeWriter:
    """FibreSeeker 3 原生 Klipper G-code 生成器。"""

    def __init__(self, spec=None):
        self.spec = dict(CP.ROCKET_SPEC if spec is None else spec)
        self.lines = []
        self.tool = None          # "T0" or "T1"
        self.has_fiber = True
        self.t0_needs_v4 = True   # 切到 T0 后首条纤维须 V4 回补工具切换回抽
        self.t1_toolchange_retracted = False
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0
        self.f_cur = None
        self.e_retracted = False
        self._geom_cache = {}

    def emit(self, line):
        self.lines.append(line)

    def _travel(self, x=None, y=None, z=None, f=None, cmd="G0"):
        sp = self.spec
        parts = [cmd]
        if x is not None:
            parts.append(f"X{x:.3f}")
            self.x = float(x)
        if y is not None:
            parts.append(f"Y{y:.3f}")
            self.y = float(y)
        if z is not None:
            parts.append(f"Z{z:.3f}")
            self.z = float(z)
        if f is not None and f != self.f_cur:
            parts.append(f"F{int(round(f))}")
            self.f_cur = int(round(f))
        elif len(parts) == 1:
            return
        self.emit(" ".join(parts))

    def _plastic_retract(self):
        if not self.e_retracted:
            self.emit(f"G1 F{self.spec['f_e_retract']} E-1.00000 ; Retract")
            self.f_cur = int(round(self.spec["f_e_retract"]))
            self.e_retracted = True

    def _plastic_unretract(self):
        if self.e_retracted:
            self.emit(f"G1 F{self.spec['f_e_retract']} E1.00000 ; Extrude restart")
            self.f_cur = int(round(self.spec["f_e_retract"]))
            self.e_retracted = False

    def switch_to_t0(self, z_cur, initial=False):
        sp = self.spec
        if self.tool == "T0":
            return
        self.emit("; Start change extruder ")
        if self.tool == "T1":
            self._plastic_retract()
            self.emit(f"G1 F{sp['f_e_retract']} E-4.00000 ; Toolchange retract")
            self.f_cur = int(round(sp["f_e_retract"]))
            self.t1_toolchange_retracted = True
            self.e_retracted = False
        self.emit("M400")
        self.emit(f"M104 S{sp['t_fiber']} T0")
        self.emit(f"M104 S{sp['t_plastic_wait']} T1")
        self.emit("M106 P1 S204")
        if initial:
            self.emit(f"M109 S{sp['t_fiber']} T0")
            self.emit("M106 P1 S0")
            self.emit("T0 R ; switch extruder type to:FIBER")
            self.emit("MOVE_TO_BRUSH_STATION")
            self.emit("CLEAN_NOZZLE")
            self.emit("MOVE_OUT_BRUSH_STATION")
        else:
            z_safe = max(self.z, z_cur) + sp["z_lift_toolchange"]
            self._travel(z=z_safe, f=sp["f_z"])
            self.emit("MOVE_TO_BRUSH_STATION")
            self.emit("CLEAN_NOZZLE")
            self.emit("MOVE_OUT_BRUSH_STATION")
            self.emit("T0 ; switch extruder type to:FIBER")
            self.emit(f"M109 S{sp['t_fiber']} T0")
            self.emit("M106 P1 S0")
            self.emit("M106 P2 S255")
        self.emit("; End change extruder ")
        self.tool = "T0"
        self.t0_needs_v4 = True
        self.f_cur = None

    def switch_to_t1(self, z_cur, first_layer=False):
        sp = self.spec
        if self.tool == "T1":
            return
        self.emit("; Start change extruder ")
        if self.tool == "T0":
            self.emit(f"G1 F{sp['f_v_retract']} V-4 ; Retract")
        self.emit("M400")
        self.emit(f"M104 S{sp['t_plastic']} T1")
        if self.has_fiber:
            self.emit(f"M104 S{sp['t_fiber_wait']} T0")
            self.emit("M106 P2 S255")
        z_safe = max(self.z, z_cur) + sp["z_lift_toolchange"]
        self._travel(z=z_safe, f=sp["f_z"])
        self.emit("T1 ; switch extruder type to:PLASTIC")
        self.emit("MOVE_TO_BRUSH_STATION")
        self.emit(f"M109 S{sp['t_plastic']} T1")
        self.emit("CLEAN_NOZZLE")
        self.emit("MOVE_OUT_BRUSH_STATION")
        if self.has_fiber:
            self.emit("M106 P2 S0")
        self.emit("M106 P1 S255")
        self.emit("; End change extruder ")
        if first_layer:
            self.emit("M106 P1 S0")
        else:
            self.emit("M106 P1 S51")
        self.tool = "T1"
        self.e_retracted = False
        self.f_cur = None

    def write_header(self, total_layers, prime_bbox_min_y, with_fiber_prime=True):
        sp = self.spec
        self.has_fiber = bool(with_fiber_prime)
        self.emit("; Generated with cf_gcode.py (FibreSeeker 3 Native CFC Synthesizer)")
        self.emit("; Printer Processor Type: SK3")
        self.emit(f"; LAYER_COUNT: {total_layers}")
        self.emit("; PRINTING_MODE: " + ("Plastic and Composite" if with_fiber_prime else "Plastic Only"))
        self.emit(f"SET_PRINT_STATS_INFO TOTAL_LAYER={total_layers}")
        self.emit("; Start profile start gcode")
        self.emit("SET_PRESSURE_ADVANCE EXTRUDER=extruder1 SMOOTH_TIME=0.02")
        self.emit("SET_PRESSURE_ADVANCE EXTRUDER=extruder1 ADVANCE=0.07")
        self.emit("SET_VELOCITY_LIMIT MINIMUM_CRUISE_RATIO=0.3")
        self.emit("SET_TOOL_CORNER_VELOCITY T=0 SCV=1")
        self.emit("SET_TOOL_CORNER_VELOCITY T=1 SCV=5")
        self.emit("; End profile start gcode")
        if with_fiber_prime:
            self.emit(f"M104 S{sp['t_fiber']} T0")
        self.emit(f"M140 S{sp['t_bed']} ")
        self.emit("M141 S0 ")
        self.emit("G21 ")
        self.emit("G90 ")
        self.emit("M83 ")
        self.emit("G92 E0")
        self._travel(z=10.0, f=900)
        self.emit(f"M190 S{sp['t_bed']} ")
        self.emit("M191 S0 ")
        if not with_fiber_prime:
            self.emit("M106 P3 S0")
            self.emit("M106 P5 S255")
            self.emit("; Pure plastic plate")
            return
        self.switch_to_t0(0.20, initial=True)
        self.emit("M106 P3 S0")
        self.emit("M106 P5 S255")

        # 预挤引导线（与 sample_rocket.gcode 一致：~80.6 mm，提前 57.2 mm 处 M2800 + 7.4 mm 熨平）
        y_p = max(15.0, float(prime_bbox_min_y) - 6.0)
        x0 = 107.5
        prime_pts = np.array([[x0, y_p], [x0 + 80.6, y_p]], dtype=np.float64)
        self.emit("; Priming line start ")
        self.emit("M106 P2 S204")
        self.emit("; Start priming ")
        self.write_fiber_track(prime_pts, z=sp["first_lh"], lh=sp["first_lh"], kv=sp["v_per_mm_prime"],
                               is_prime=True)
        self.emit("; End priming ")

    def write_fiber_track(self, pts, z, lh=None, kv=None, is_prime=False, iron_pts=None):
        """
        将单条连续纤维轨道转为 FibreSeeker 3 G-code：
        - 含喷嘴接触半径 r=0.60 mm 补偿、U55 预送丝、锚定、张紧、泄力、M2800 切纤 + 0.2 mm 微进 + 57.0 mm V-only、熨平。
        """
        sp = self.spec
        r_nozzle = sp["nozzle_contact_r"] if not is_prime else 0.0
        if kv is None:
            kv = sp["v_per_mm"] * ((sp["lh"] if lh is None else lh) / sp["lh"])

        segs, L_tot = _subdivide_polyline_segments(pts)
        assert L_tot >= sp["min_track_len"], f"纤维轨道过短 ({L_tot:.2f} < {sp['min_track_len']} mm)，无法安全执行 58 mm 切刀流程"

        s_cut = L_tot - (sp["post_cut_len"] + sp["post_cut_micro_advance"])  # L - 57.20 mm
        s_rel = s_cut - sp["tension_len"]
        s_ten_start = sp["anchor_len_0"] + sp["anchor_len_1"]
        s_ten_end = s_ten_start + sp["tension_len"]
        s_slow_end = s_cut + sp["post_cut_micro_advance"] + 5.0
        bps = [0.0, sp["anchor_len_0"], s_ten_start, s_ten_end, s_rel, s_cut,
               s_cut + sp["post_cut_micro_advance"], s_slow_end, L_tot]
        sub = _split_segments_at_arcs(segs, bps)

        t0 = sub[0][4]
        p_start = sub[0][0] + r_nozzle * t0
        p_pre = p_start - 1.0 * t0

        self.emit("; Debug: MovePolygon starts ")
        self.emit("G90")
        z_safe_hop = max(self.z, z + sp["z_hop_fiber"])
        self._travel(z=z_safe_hop, f=sp["f_z"])
        self._travel(x=p_pre[0], y=p_pre[1], f=sp["f_travel"])
        if abs(self.z - (z + sp["z_hop_fiber"])) > 1e-4:
            self._travel(z=z + sp["z_hop_fiber"], f=sp["f_z"])
        self.emit(f"G1 F{sp['f_u_restart']} U{int(round(sp['fiber_restart_len']))} ; Extrude restart")
        self.f_cur = int(round(sp["f_u_restart"]))
        self._travel(x=p_start[0], y=p_start[1], z=z, f=sp["f_travel"])
        if self.t0_needs_v4:
            self.emit(f"G1 F{sp['f_v_retract']} V4 ; Extrude restart")
            self.t0_needs_v4 = False
        else:
            self.emit(f"G1 F{sp['f_v_retract']} ; Extrude restart")
        self.f_cur = int(round(sp["f_v_retract"]))
        self.emit("G4 P0")
        self.emit(f"; SEAM Fiber at X{p_start[0]:.3f} Y{p_start[1]:.3f} Z{z:.3f}")
        self.emit(f"; LINE_WIDTH: {sp['cfc_w']:g}")
        self.emit(f"; ENTITY_LINE_HEIGHT: {(sp['lh'] if lh is None else lh):g}")

        cut_done = False
        s_jump_target = s_cut + sp["post_cut_micro_advance"]
        prev_nozzle_end = p_start
        nozzle_pts = [p_start.copy()]

        for q0, q1, s0, s1, tang, is_c in sub:
            ds = s1 - s0
            sm = 0.5 * (s0 + s1)

            # 到达切刀点：发送 M2800 并沿当前切向 G0 微进 0.20 mm（跳过 (s_cut, s_cut + 0.2] 子段）
            if not cut_done and abs(s0 - s_cut) < 1e-5:
                self.emit("; Start to cut")
                self.emit("")
                self.emit("M2800")
                self.emit("M400")
                self.emit("")
                self.emit(";CUT DISTANCE 54.8")
                self.emit("")
                self.emit("")
                self.emit("")
                p_jump = q0 + r_nozzle * tang + sp["post_cut_micro_advance"] * tang
                self._travel(x=p_jump[0], y=p_jump[1], f=sp["f_fiber_curve"])
                prev_nozzle_end = p_jump
                nozzle_pts.append(p_jump.copy())
                cut_done = True
            if cut_done and s1 <= s_jump_target + 1e-5:
                continue

            np0 = q0 + r_nozzle * tang
            np1 = q1 + r_nozzle * tang
            if np.hypot(np0[0] - prev_nozzle_end[0], np0[1] - prev_nozzle_end[1]) > 0.02:
                self._travel(x=np0[0], y=np0[1], f=sp["f_fiber_curve"])
                nozzle_pts.append(np0.copy())

            if not cut_done:
                if sm <= s_ten_start:
                    f_use = sp["f_fiber_anchor"]
                    u_mult = 1.0
                elif sm <= s_ten_end:
                    f_use = sp["f_fiber_straight"]
                    u_mult = sp["tension_u_mult"]
                elif sm <= s_rel:
                    f_use = sp["f_fiber_curve"] if is_c else sp["f_fiber_straight"]
                    u_mult = 1.0
                else:
                    f_use = sp["f_fiber_curve"] if is_c else sp["f_fiber_straight"]
                    u_mult = sp["release_u_mult"]
                u_val = ds * u_mult
                v_val = ds * kv
                p_ratio = v_val / max(u_val, 1e-9)
                f_str = f" F{f_use}" if f_use != self.f_cur else ""
                if f_str:
                    self.f_cur = f_use
                self.emit(f"G1 X{np1[0]:.3f} Y{np1[1]:.3f} V{v_val:.5f} U{u_val:.5f} P{p_ratio:.3f}{f_str}")
            else:
                v_val = ds * kv * sp["v_after_cut_mult"]
                if sm <= s_slow_end:
                    f_use = sp["f_fiber_post_curve"]
                else:
                    f_use = sp["f_fiber_post_curve"] if is_c else sp["f_fiber_post_straight"]
                f_str = f" F{f_use}" if f_use != self.f_cur else ""
                if f_str:
                    self.f_cur = f_use
                self.emit(f"G1 X{np1[0]:.3f} Y{np1[1]:.3f} V{v_val:.5f}{f_str}")
            prev_nozzle_end = np1
            nozzle_pts.append(np1.copy())

        assert cut_done, "纤维轨道未触发 M2800 切刀！"
        self.emit("; Cutting completed.")
        self.emit(f"G1 F{sp['f_v_retract']} V-1 ; Retract")
        self.f_cur = int(round(sp["f_v_retract"]))
        # 终点顺向沿前段轮廓继续无挤出滑行熨平 iron_len (7.4 mm)，仅首层引导线允许直线回退，正件无安全候选则直接跳过
        if is_prime:
            t_end = sub[-1][4]
            p_iron, _ = _clip_ray_to_bed(prev_nozzle_end, prev_nozzle_end + sp["iron_len"] * t_end)
            if p_iron is not None and math.hypot(float(p_iron[0] - prev_nozzle_end[0]),
                                                 float(p_iron[1] - prev_nozzle_end[1])) > 1e-3:
                self._travel(x=p_iron[0], y=p_iron[1], f=sp["f_fiber_iron"])
        elif iron_pts is not None and len(iron_pts) >= 2:
            rem = float(sp["iron_len"])
            cur_ir = prev_nozzle_end.copy()
            ir_diffs = np.diff(np.asarray(iron_pts, dtype=np.float64), axis=0)
            for k_ir in range(len(ir_diffs)):
                dx, dy = float(ir_diffs[k_ir, 0]), float(ir_diffs[k_ir, 1])
                dl = math.hypot(dx, dy)
                if dl <= 1e-5:
                    continue
                t_ir = np.array([dx / dl, dy / dl], dtype=np.float64)
                np_end = np.asarray(iron_pts[k_ir + 1], dtype=np.float64) + r_nozzle * t_ir
                seg_d = float(np.hypot(np_end[0] - cur_ir[0], np_end[1] - cur_ir[1]))
                if seg_d <= 1e-5:
                    continue
                is_last = seg_d >= rem - 1e-5
                p_target = cur_ir + (rem / seg_d) * (np_end - cur_ir) if is_last else np_end
                p_clip, t_clip = _clip_ray_to_bed(cur_ir, p_target)
                if p_clip is None:
                    break
                step_d = float(np.hypot(p_clip[0] - cur_ir[0], p_clip[1] - cur_ir[1]))
                if step_d > 1e-4:
                    self._travel(x=p_clip[0], y=p_clip[1], f=sp["f_fiber_iron"])
                    cur_ir = p_clip
                    rem -= step_d
                if t_clip < 1.0 - 1e-6 or is_last or rem <= 1e-5:
                    break

    def _emit_plastic_chain(self, pts, z, e_per_mm, f_print, closed=False):
        sp = self.spec
        p = np.asarray(pts, dtype=np.float64)
        if len(p) < 2:
            return
        dist_jump = float(np.hypot(p[0, 0] - self.x, p[0, 1] - self.y))
        z_diff = abs(self.z - z) > 1e-5
        if dist_jump > 1e-3 or z_diff:
            if dist_jump > 2.0 and self.tool == "T1" and not self.t1_toolchange_retracted:
                self._plastic_retract()
            if (dist_jump > 2.5 or z_diff) and (dist_jump > 2.0 or abs(self.z - z) > 0.05):
                self._travel(z=z + sp["z_hop_plastic"], f=sp["f_z"], cmd="G0")
                self._travel(x=p[0, 0], y=p[0, 1], f=sp["f_travel"], cmd="G0")
                self._travel(z=z, f=sp["f_z"], cmd="G0")
            elif dist_jump > 1e-3:
                self._travel(x=p[0, 0], y=p[0, 1], f=sp["f_travel"], cmd="G0")
                if z_diff:
                    self._travel(z=z, f=sp["f_z"], cmd="G0")
            elif z_diff:
                self._travel(z=z, f=sp["f_z"], cmd="G0")
        if self.t1_toolchange_retracted and self.tool == "T1":
            self.emit(f"G1 F{sp['f_e_retract']} E5.00000 ; Extrude restart")
            self.f_cur = int(round(sp["f_e_retract"]))
            self.t1_toolchange_retracted = False
            self.e_retracted = False
        else:
            self._plastic_unretract()

        seq = np.vstack([p, p[0:1]]) if (closed and np.hypot(p[0, 0] - p[-1, 0], p[0, 1] - p[-1, 1]) > 1e-5) else p
        last_pt = seq[0]
        n_seq = len(seq)
        for k in range(1, n_seq):
            ds = float(np.hypot(seq[k, 0] - last_pt[0], seq[k, 1] - last_pt[1]))
            if ds < 0.015 and k < n_seq - 1:
                continue
            if ds <= 1e-5:
                continue
            de = ds * e_per_mm
            f_str = f" F{f_print}" if f_print != self.f_cur else ""
            if f_str:
                self.f_cur = f_print
            self.emit(f"G1 X{seq[k, 0]:.3f} Y{seq[k, 1]:.3f} E{de:.5f}{f_str}")
            last_pt = seq[k]
        self.x, self.y, self.z = float(last_pt[0]), float(last_pt[1]), float(z)

    def write_layer(self, layer_idx, z_top, lh, poly, is_cfc=False, is_solid_skin=False,
                    core_infill=0.20, infill_angle=45.0, n_loops=2, is_first_fiber=False,
                    solid_mask=None, prev_is_sparse=False, poly_cad=None, bed_xform=None):
        sp = self.spec
        scale_h = lh / sp["lh"]
        self.emit(f"; MACROLAYER:{layer_idx} [{z_top:.2f}]")
        self.emit(f"; LAYER:{layer_idx} [{z_top:.2f}]")
        self.emit(f"SET_PRINT_STATS_INFO CURRENT_LAYER={layer_idx}")

        # 切换到塑料头 T1 打印外壁与芯层
        self.switch_to_t1(z_top, first_layer=(layer_idx == 1))
        if layer_idx == 1:
            # 绕全部独立轮廓生成外围 Skirt（离件 4.0 mm，直接使用 0.20 mm 首层标定系数 e_skirt_per_mm）
            skirt_g = poly.buffer(4.0, join_style=1, quad_segs=16)
            self.emit("; Skirt start ")
            self.emit(f"; LINE_WIDTH: {sp['fff_skirt_w']:g}")
            self.emit(f"; ENTITY_LINE_HEIGHT: {lh:g}")
            for p_sk in _polys(skirt_g):
                ext = np.asarray(orient(p_sk, 1.0).exterior.coords, dtype=np.float64)
                if len(ext) >= 4:
                    self._emit_plastic_chain(ext, z_top, sp["e_skirt_per_mm"], 6000, closed=True)
        elif layer_idx == 3:
            self.emit("M106 P3 S255")
            self.emit("M106 P5 S255")

        e_wall = sp["e_wall_per_mm"] * scale_h
        e_solid = sp["e_solid_per_mm"] * scale_h
        e_inf = sp["e_infill_per_mm"] * scale_h

        # 几何路径与填充缓存（支撑/面板/横梁大量连续同层几何共用，大幅加速切片）
        ckey = (CF._poly_key(poly), CF._poly_key(poly_cad), bed_xform, CF._poly_key(solid_mask),
                bool(is_cfc), bool(is_solid_skin), round(float(core_infill), 3),
                round(float(infill_angle) % 180.0, 1), int(n_loops))
        if ckey not in self._geom_cache:
            w_off0 = 0.5 * sp["fff_wall_w"]
            w_off1 = 1.5 * sp["fff_wall_w"]
            inner_wall_loops = poly_loops_from_offset(poly.buffer(-w_off1, join_style=1, quad_segs=24))
            outer_wall_loops = poly_loops_from_offset(poly.buffer(-w_off0, join_style=1, quad_segs=24))
            ret_wall_loops = []
            fiber_res = None
            if is_cfc:
                if poly_cad is not None and bed_xform is not None:
                    mir_y, x_dx, x_dy = bed_xform
                    raw_res = CF.spiralize_cfc_tracks(poly_cad, n_loops=n_loops,
                                                      outer_plastic_w=sp["outer_walls"] * sp["fff_wall_w"],
                                                      cfc_w=sp["cfc_w"],
                                                      min_track_len=sp["min_track_len"])
                    tracks_xf = []
                    for tr in raw_res["tracks"]:
                        tr2 = dict(tr)
                        tr2["pts"] = _apply_xform_pts(tr["pts"], mir_y, x_dx, x_dy)
                        if tr.get("iron_pts") is not None:
                            tr2["iron_pts"] = _apply_xform_pts(tr["iron_pts"], mir_y, x_dx, x_dy)
                        tracks_xf.append(tr2)
                    ch_p = _apply_xform_geom(raw_res["channel_poly"], mir_y, x_dx, x_dy)
                    nz_p = _apply_xform_geom(raw_res.get("nozzle_poly"), mir_y, x_dx, x_dy)
                    fiber_res = dict(
                        tracks=tracks_xf,
                        channel_poly=ch_p.buffer(0) if (ch_p is not None and not ch_p.is_empty) else ch_p,
                        nozzle_poly=nz_p.buffer(0) if (nz_p is not None and not nz_p.is_empty) else nz_p,
                        dropped=raw_res["dropped"],
                        total_len_mm=raw_res["total_len_mm"],
                    )
                else:
                    fiber_res = CF.spiralize_cfc_tracks(poly, n_loops=n_loops,
                                                        outer_plastic_w=sp["outer_walls"] * sp["fff_wall_w"],
                                                        cfc_w=sp["cfc_w"],
                                                        min_track_len=sp["min_track_len"])
                core_zone = poly.buffer(-sp["outer_walls"] * sp["fff_wall_w"], join_style=1, quad_segs=24)
                if not fiber_res["channel_poly"].is_empty:
                    excl = fiber_res["channel_poly"].buffer(0.15, join_style=1)
                    if fiber_res.get("nozzle_poly") is not None and not fiber_res["nozzle_poly"].is_empty:
                        excl = excl.union(fiber_res["nozzle_poly"])
                    core_zone = core_zone.difference(excl)
                ret_wall_loops = poly_loops_from_offset(core_zone.buffer(-0.5 * sp["fff_wall_w"], join_style=1, quad_segs=16))
                infill_region = core_zone.buffer(-sp["fff_wall_w"], join_style=1, quad_segs=16)
            else:
                infill_region = poly.buffer(-sp["outer_walls"] * sp["fff_wall_w"], join_style=1, quad_segs=24)

            solid_chains = []
            sparse_chains = []
            if is_solid_skin:
                solid_chains = rectilinear_infill(infill_region, sp["fff_solid_w"], angle_deg=infill_angle)
            else:
                step = sp["fff_infill_w"] / max(core_infill, 0.05)
                if solid_mask is not None and not solid_mask.is_empty and core_infill < 0.999:
                    solid_part = infill_region.intersection(solid_mask)
                    sparse_part = infill_region.difference(solid_mask)
                    solid_chains = rectilinear_infill(solid_part, sp["fff_solid_w"], angle_deg=infill_angle)
                    sparse_chains = rectilinear_infill(sparse_part, step, angle_deg=infill_angle)
                elif core_infill >= 0.999:
                    solid_chains = rectilinear_infill(infill_region, sp["fff_solid_w"], angle_deg=infill_angle)
                else:
                    sparse_chains = rectilinear_infill(infill_region, step, angle_deg=infill_angle)
            self._geom_cache[ckey] = (inner_wall_loops, outer_wall_loops, ret_wall_loops,
                                      solid_chains, sparse_chains, fiber_res)

        inner_wall_loops, outer_wall_loops, ret_wall_loops, solid_chains, sparse_chains, fiber_res = self._geom_cache[ckey]

        self.emit("; Inset XP start ")
        self.emit("M204 S3000")
        self.emit(f"; LINE_WIDTH: {sp['fff_wall_w']:g}")
        self.emit(f"; ENTITY_LINE_HEIGHT: {lh:g}")
        for lp in _order_loops_nn(inner_wall_loops, (self.x, self.y)):
            self._emit_plastic_chain(lp, z_top, e_wall, sp["f_wall_inner"], closed=True)
        for lp in _order_loops_nn(ret_wall_loops, (self.x, self.y)):
            self._emit_plastic_chain(lp, z_top, e_wall, sp["f_wall_inner"], closed=True)

        # 最外表面墙 Inset 0
        self.emit("; Inset 0 start ")
        self.emit("M204 S2000")
        for lp in _order_loops_nn(outer_wall_loops, (self.x, self.y)):
            self._emit_plastic_chain(lp, z_top, e_wall, sp["f_wall_outer"], closed=True)

        # 内部塑料填充（顶/底/接口实心区 100%，稀疏芯上方封口启用桥接风扇与 50 mm/s 降速）
        if solid_chains:
            use_bridge = bool(is_solid_skin and prev_is_sparse)
            f_sol = 3000 if use_bridge else sp["f_solid"]
            if use_bridge:
                self.emit("; Bridge / Top over sparse start ")
                self.emit("M106 P1 S255")
            else:
                self.emit("; Solid infill start ")
            self.emit("M204 S5000")
            self.emit(f"; LINE_WIDTH: {sp['fff_solid_w']:g}")
            for ch in _order_chains_nn(solid_chains, (self.x, self.y)):
                self._emit_plastic_chain(ch, z_top, e_solid, f_sol, closed=False)
            if use_bridge and layer_idx > 1:
                self.emit("M106 P1 S51")
        if sparse_chains:
            self.emit("; Cellular infill start ")
            self.emit("M204 S5000")
            self.emit(f"; LINE_WIDTH: {sp['fff_infill_w']:g}")
            for ch in _order_chains_nn(sparse_chains, (self.x, self.y)):
                self._emit_plastic_chain(ch, z_top, e_inf, sp["f_infill"], closed=False)

        # 切换至 T0 打印当前层的连续纤维轨
        if is_cfc and fiber_res and fiber_res["tracks"]:
            self.switch_to_t0(z_top, initial=False)
            self.emit("; Inset XF start ")
            self.emit("M204 S3000")
            # 先内孔后外圈，避免外环挡压头（或短环优先锚定）
            kv_use = sp["v_per_mm_first_fiber"] if is_first_fiber else None
            tracks_sorted = sorted(fiber_res["tracks"], key=lambda t: (0 if t["is_hole"] else 1, t["length"]))
            for tr in tracks_sorted:
                self.write_fiber_track(tr["pts"], z=z_top, lh=lh, kv=kv_use, iron_pts=tr.get("iron_pts"))
        return len(fiber_res["tracks"]) if (is_cfc and fiber_res) else 0

    def write_footer(self):
        sp = self.spec
        if self.tool == "T1":
            self.emit(f"G1 F{sp['f_e_retract']} E-5 ; Retract")
        elif self.tool == "T0":
            self.emit(f"G1 F{sp['f_v_retract']} V-4 ; Retract")
        self.emit("M400")
        self._travel(z=self.z + 5.0, f=sp["f_z"])
        self.emit("M104 S0 T1")
        self.emit("M104 S0 T0")
        self.emit("M106 P1 S0")
        self.emit("M106 P2 S0")
        self.emit("M106 P3 S0")
        self.emit("M106 P5 S0")
        self.emit("M140 S0 ")
        self.emit("M141 S0 ")
        self.emit("; Start printer end gcode")
        self.emit("M400")
        self.emit("G90")
        self.emit("; End printer end gcode")


def build_calib_layers():
    """构建 80×24×3.2 mm 带 Ø10 通孔标定件的层表（与 sample_rocket.gcode 一致：底3层 + CFC6层 + 顶5层 = 14层）。"""
    sp = CP.ROCKET_SPEC
    cx, cy = sp["bed_center"]
    outer = box(cx - 40.0, cy - 12.0, cx + 40.0, cy + 12.0).buffer(-4.0, join_style=1, quad_segs=24).buffer(4.0, join_style=1, quad_segs=24)
    poly = orient(outer.difference(Point(cx + 20.0, cy).buffer(5.0, quad_segs=48)), 1.0)
    z_tops = [0.20, 0.44, 0.68, 0.88, 1.12, 1.36, 1.60, 1.84, 2.08, 2.32, 2.56, 2.80, 3.04, 3.28]
    layers = []
    z_prev = 0.0
    for idx, zt in enumerate(z_tops, start=1):
        lh = round(zt - z_prev, 3)
        z_prev = zt
        is_cfc = 4 <= idx <= 9
        is_solid = (idx <= 3) or (idx >= 10)
        layers.append(dict(idx=idx, z=zt, lh=lh, poly=poly, is_cfc=is_cfc,
                           is_solid=is_solid, core_infill=0.20,
                           angle=45.0 if (idx % 2 == 0) else 135.0,
                           is_first_fiber=(idx == 4),
                           prev_is_sparse=(idx == 10)))
    return layers


def generate_gcode(layers, out_path, n_loops=2):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    min_y = min(l["poly"].bounds[1] for l in layers)
    has_cfc = any(l["is_cfc"] for l in layers)
    w = FibreSeekerGCodeWriter()
    w.write_header(len(layers), prime_bbox_min_y=min_y, with_fiber_prime=has_cfc)
    tot_tracks = 0
    for l in layers:
        tot_tracks += w.write_layer(
            l["idx"], l["z"], l["lh"], l["poly"],
            is_cfc=l["is_cfc"], is_solid_skin=l["is_solid"],
            core_infill=l["core_infill"], infill_angle=l["angle"], n_loops=n_loops,
            is_first_fiber=l.get("is_first_fiber", False),
            solid_mask=l.get("solid_mask"),
            prev_is_sparse=l.get("prev_is_sparse", False),
            poly_cad=l.get("poly_cad"),
            bed_xform=l.get("bed_xform"),
        )
    w.write_footer()
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(w.lines) + "\n")
    return tot_tracks, len(w.lines)


def _apply_xform_pts(pts, mirror_y=False, dx=0.0, dy=0.0):
    arr = np.asarray(pts, dtype=np.float64)
    if arr.size == 0:
        return arr
    out = arr.copy()
    if mirror_y:
        out[:, 1] = -out[:, 1]
    out[:, 0] += float(dx)
    out[:, 1] += float(dy)
    return out


def _apply_xform_geom(geom, mirror_y=False, dx=0.0, dy=0.0):
    if geom is None or geom.is_empty:
        return geom
    g = affinity.scale(geom, 1.0, -1.0, origin=(0.0, 0.0)) if mirror_y else geom
    return affinity.translate(g, float(dx), float(dy))


def _center_on_bed(polys, solid_mask=None, mirror_y=False):
    """将标准 CAD 多边形组（按需 Y 镜像后）刚体平移到 FibreSeeker 3 热床中心 (152.5, 152.5)，返回刚体变换。"""
    sp = CP.ROCKET_SPEC
    cx_b, cy_b = sp["bed_center"]
    mir = bool(mirror_y)
    polys_m = [affinity.scale(p, 1.0, -1.0, origin=(0.0, 0.0)) if (mir and p is not None and not p.is_empty) else p
               for p in polys]
    mask_m = _apply_xform_geom(solid_mask, mir, 0.0, 0.0)
    bxs = np.array([p.bounds for p in polys_m if p is not None and not p.is_empty])
    mnx, mny = float(bxs[:, 0].min()), float(bxs[:, 1].min())
    mxx, mxy = float(bxs[:, 2].max()), float(bxs[:, 3].max())
    dx, dy = float(cx_b - 0.5 * (mnx + mxx)), float(cy_b - 0.5 * (mny + mxy))
    polys_bed = [orient(affinity.translate(p, dx, dy), 1.0) if (p is not None and not p.is_empty) else p
                 for p in polys_m]
    mask_bed = affinity.translate(mask_m, dx, dy) if (mask_m is not None and not mask_m.is_empty) else None
    return polys_bed, mask_bed, (mir, dx, dy)


def _layers_from_cad(polys, is_cfc_arr, core_infill, n_cap, solid_mask=None, mirror_y=False):
    sp = CP.ROCKET_SPEC
    polys_bed, mask_bed, bed_xform = _center_on_bed(polys, solid_mask=solid_mask, mirror_y=mirror_y)
    n = len(polys_bed)
    solid_arr = CF.compute_solid_layers(polys, n_cap)
    first_cfc_k = next((i for i, flg in enumerate(is_cfc_arr) if flg), None)
    out = []
    z_cur = 0.0
    for k in range(n):
        if k == 0:
            lh = sp["first_lh"]
        elif k == first_cfc_k:
            lh = sp["first_fiber_lh"]
        else:
            lh = sp["lh"]
        z_cur = round(z_cur + lh, 3)
        is_solid = bool(solid_arr[k])
        prev_is_sparse = (
            (k > 0)
            and (not out[-1]["is_solid"])
            and (core_infill < 0.999)
            and not (mask_bed is not None and mask_bed.buffer(0.1).contains(polys_bed[k]))
        )
        out.append(dict(
            idx=k + 1,
            z=z_cur,
            lh=lh,
            poly=polys_bed[k],
            poly_cad=polys[k],
            bed_xform=bed_xform,
            is_cfc=bool(is_cfc_arr[k]),
            is_solid=is_solid,
            core_infill=float(core_infill),
            angle=45.0 if ((k + 1) % 2 == 0) else 135.0,
            is_first_fiber=(k == first_cfc_k),
            solid_mask=mask_bed,
            prev_is_sparse=prev_is_sparse,
        ))
    return out


def build_stand_gcodes(cad_pkl="out/desk40/cf/cad/cad_layers.pkl", out_dir="out/desk40/cf/gcode"):
    """生成并严格审计 desk40 连续碳纤整套可打印 G-code（左/右支撑 + 面板 + 后横梁 + 6卡子合盘）。"""
    import pickle
    import params as P
    os.makedirs(out_dir, exist_ok=True)
    cad = pickle.load(open(cad_pkl, "rb"))
    n_loops = cad["n_loops"]

    sup_left_polys = cad["sup_layers"]
    sup_mask_l = cad.get("sup_solid_mask")
    pan_mask = cad.get("pan_solid_mask")
    bm_mask = cad.get("bm_solid_mask")

    # 6 个 U 形卡子 (3×2 合盘，行距 34 mm 保证两排 4 mm Skirt 不叠线，纯 PETG 5.0 mm = 21 层)
    clip_base = P.clip_outline()
    clips = [affinity.translate(clip_base, (ix - 1) * 46.0, (iy - 0.5) * 34.0)
             for ix in range(3) for iy in range(2)]
    clip_union = shapely.unary_union(clips)
    clip_layers = _layers_from_cad([clip_union] * 21, np.zeros(21, dtype=bool), core_infill=1.0, n_cap=21)

    jobs = [
        ("support_cf_left", _layers_from_cad(sup_left_polys, cad["sup_cfc"], CP.SUP_CORE_INFILL, CP.SUP_CFC_CAP, sup_mask_l, mirror_y=False), True),
        ("support_cf_right", _layers_from_cad(sup_left_polys, cad["sup_cfc"], CP.SUP_CORE_INFILL, CP.SUP_CFC_CAP, sup_mask_l, mirror_y=True), True),
        ("panel_cf", _layers_from_cad(cad["pan_layers"], cad["pan_cfc"], CP.PANEL_CORE_INFILL, CP.PANEL_CFC_CAP, pan_mask, mirror_y=False), True),
        ("beam_cf", _layers_from_cad(cad["bm_layers"], cad["bm_cfc"], CP.BEAM_CORE_INFILL, CP.BEAM_CFC_CAP, bm_mask, mirror_y=False), True),
        ("clip_cf_x6", clip_layers, False),
    ]

    reports = {}
    for name, layers, is_comp in jobs:
        path = f"{out_dir}/{name}.gcode"
        n_tr, n_lines = generate_gcode(layers, path, n_loops=n_loops)
        rep = audit_gcode(path) if is_comp else audit_plastic_gcode(path)
        rep["lines"] = n_lines
        rep["file_mb"] = round(os.path.getsize(path) / 1e6, 2)
        reports[name] = rep
        print(f"  [G-code] {name}.gcode: {n_lines} 行 ({rep['file_mb']} MB), 审计={rep}", flush=True)
    return reports


def audit_plastic_gcode(path):
    """检验纯塑合盘（如 6 颗卡子）：零 T0、零超界、每段正挤出前 E 回抽余额严格归零。"""
    lines = [l.rstrip("\r\n") for l in open(path, encoding="utf-8")]
    cur = [0.0, 0.0, 0.0]
    e_bal = 0.0
    tool = None
    retracts = 0
    for l in lines:
        if l.startswith("T0"):
            raise AssertionError(f"纯塑盘出现 T0: {l}")
        if l.startswith("T1"):
            tool = "T1"
        elif l.startswith("G0 ") or l.startswith("G1 "):
            vals = {m.group(1): float(m.group(2)) for m in re.finditer(r"([XYZE])([-+]?\d*\.?\d+)", l)}
            nx = vals.get("X", cur[0]); ny = vals.get("Y", cur[1]); nz = vals.get("Z", cur[2])
            assert 0.0 <= nx <= 305.0 and 0.0 <= ny <= 305.0, f"坐标越界: {l}"
            ds = math.hypot(nx - cur[0], ny - cur[1])
            e = vals.get("E")
            if l.startswith("G1 ") and tool == "T1" and e is not None:
                if ds <= 1e-5:
                    e_bal += e
                    if e < 0:
                        retracts += 1
                elif e > 0:
                    assert abs(e_bal) <= 0.05, f"纯塑盘正挤出前 E 余额未归零 ({e_bal:.3f}): {l}"
            cur = [nx, ny, nz]
    return dict(tracks=0, plastic_only=True, retracts=retracts, end_e_bal=round(e_bal, 3))


def audit_gcode(path, min_sep_mm=0.50, min_nozzle_sep_mm=0.20):
    """
    从写出的 .gcode 重新解析每条 T0 纤维轨与 T1 塑料线段，严格检验：
      1. 每条 T0 轨迹均含 U55 与 M2800，pre_U/pre_L ≈ 1.0，post_L ≈ 57.0 mm，V 后/前流量比 ≈ 0.7225；
      2. 所有 XY 在成型台 [5, 300]×[5, 300] 内，无 NaN；
      3. 实际铺放碳纤维中心线（喷嘴坐标反扣 NozzleContactRadius·t）与 T1 塑料中心线间距 >= min_sep_mm (0.50 mm)，
         且喷嘴中心路径与 T1 塑料中心线间距 >= min_nozzle_sep_mm (0.20 mm)。
    """
    lines = [l.rstrip("\r\n") for l in open(path, encoding="utf-8")]
    cur = [0.0, 0.0, 0.0]
    tool = None
    tracks = []
    tracks_by_z = {}
    tr = None
    plastic_segs_by_z = {}
    nozzle_segs_by_z = {}
    deposit_segs_by_z = {}
    iron_segs_by_z = {}
    in_prime = True
    z_key = None
    r_noz = CP.ROCKET_SPEC["nozzle_contact_r"]
    cur_f = 1200.0
    retracts = 0
    unlifted_t0_travels = 0
    t1_e5_restarts = 0
    saw_t1_before = False
    pending_t1_restart = None
    t1_retract_bal = 0.0
    in_iron = False
    last_tr = None
    t_t0_s = 0.0
    t_t1_s = 0.0
    t_travel_s = 0.0
    t0_pre_dist = 0.0
    t0_fast_dist = 0.0

    def upd_pos(line):
        nx, ny, nz = cur
        for m in re.finditer(r"([XYZ])([-+]?\d*\.?\d+)", line):
            k, v = m.group(1), float(m.group(2))
            assert math.isfinite(v), f"非有限坐标: {line}"
            if k == "X": nx = v
            elif k == "Y": ny = v
            elif k == "Z": nz = v
        return [nx, ny, nz]

    def gval(line, ax):
        m = re.search(rf"\b{ax}([-+]?\d*\.?\d+)", line)
        return float(m.group(1)) if m else None

    for l in lines:
        if l.startswith("; End priming"):
            in_prime = False
            in_iron = False
        elif l.startswith("; LAYER:"):
            z_key = round(float(l.split("[")[1].split("]")[0]), 2)
            in_iron = False
        elif l.startswith("T0"):
            tool = "T0"
            in_iron = False
        elif l.startswith("T1"):
            if tool == "T0" and saw_t1_before:
                pending_t1_restart = 0.0
            tool = "T1"
            in_iron = False
        elif l.startswith("; Debug: MovePolygon starts") and tool == "T0":
            in_iron = False
            tr = dict(z=z_key, u_re=0.0, pre_L=0.0, pre_U=0.0, pre_V=0.0, post_L=0.0, post_V=0.0, cut=False,
                      n_segs=[], d_segs=[], d_arc_segs=[], prime=in_prime, arc_acc=0.0, last_vec=None, iron_vec=None)
        elif tr is not None:
            if "U55" in l:
                tr["u_re"] = 55.0
            elif l.startswith("M2800"):
                tr["cut"] = True
            elif l.startswith("; Cutting completed."):
                tracks.append(tr)
                if not tr["prime"] and z_key is not None and tr["n_segs"]:
                    nozzle_segs_by_z.setdefault(z_key, []).extend(tr["n_segs"])
                    deposit_segs_by_z.setdefault(z_key, []).extend(tr["d_segs"])
                    tracks_by_z.setdefault(z_key, []).append(tr)
                last_tr = tr
                in_iron = (not tr["prime"]) and (z_key is not None)
                tr = None
            elif l.startswith("G0 ") or l.startswith("G1 "):
                fv = gval(l, "F")
                if fv is not None:
                    cur_f = fv
                nx, ny, nz = upd_pos(l)
                if "X" in l or "Y" in l:
                    assert 5.0 <= nx <= 300.0 and 5.0 <= ny <= 300.0, f"坐标越界: {l}"
                ds = math.hypot(nx - cur[0], ny - cur[1])
                d3 = math.hypot(ds, nz - cur[2])
                dt = d3 / max(cur_f / 60.0, 0.1) if d3 > 0 else 0.0
                u, v = gval(l, "U"), gval(l, "V")
                if not in_prime:
                    if l.startswith("G1 ") and ds > 1e-5 and (u is not None or v is not None):
                        t_t0_s += dt
                    elif d3 > 1e-5:
                        t_travel_s += dt
                    if l.startswith("G0 ") and tr["u_re"] == 0.0 and ds > 1.5 and min(cur[2], nz) <= (z_key or 0.0) + 0.05:
                        unlifted_t0_travels += 1
                    elif l.startswith("G0 ") and tr["u_re"] > 0.0 and ds > 1e-5 and z_key is not None:
                        tr["n_segs"].append(LineString([(cur[0], cur[1]), (nx, ny)]))
                if l.startswith("G1 ") and ds > 1e-5 and (u is not None or v is not None):
                    tr["n_segs"].append(LineString([(cur[0], cur[1]), (nx, ny)]))
                    tr["last_vec"] = ((nx - cur[0]) / ds, (ny - cur[1]) / ds)
                    if ds >= 0.03:
                        tx, ty = tr["last_vec"]
                        r_use = 0.0 if tr["prime"] else r_noz
                        d_ls = LineString([(cur[0] - r_use * tx, cur[1] - r_use * ty),
                                           (nx - r_use * tx, ny - r_use * ty)])
                        tr["d_segs"].append(d_ls)
                        s0_a = tr["arc_acc"]
                        s1_a = s0_a + ds
                        tr["d_arc_segs"].append((s0_a, s1_a, d_ls, min(cur[0]-r_use*tx, nx-r_use*tx), max(cur[0]-r_use*tx, nx-r_use*tx),
                                                 min(cur[1]-r_use*ty, ny-r_use*ty), max(cur[1]-r_use*ty, ny-r_use*ty)))
                        tr["arc_acc"] = s1_a
                    if not tr["cut"]:
                        tr["pre_L"] += ds
                        tr["pre_U"] += (u or 0.0)
                        tr["pre_V"] += (v or 0.0)
                        if not tr["prime"]:
                            t0_pre_dist += ds
                            if cur_f >= 1799.0:
                                t0_fast_dist += ds
                    else:
                        tr["post_L"] += ds
                        tr["post_V"] += (v or 0.0)
                cur = [nx, ny, nz]
                continue
        elif l.startswith("M400"):
            in_iron = False
        if l.startswith("G0 ") or l.startswith("G1 "):
            fv = gval(l, "F")
            if fv is not None:
                cur_f = fv
            nx, ny, nz = upd_pos(l)
            assert 0.0 <= nx <= 305.0 and 0.0 <= ny <= 305.0, f"坐标越界: {l}"
            ds = math.hypot(nx - cur[0], ny - cur[1])
            d3 = math.hypot(ds, nz - cur[2])
            dt = d3 / max(cur_f / 60.0, 0.1) if d3 > 0 else 0.0
            if in_iron and tool == "T0" and l.startswith("G0 ") and ds > 1e-5 and abs(nz - cur[2]) < 1e-4 and z_key is not None:
                seg = LineString([(cur[0], cur[1]), (nx, ny)])
                iron_segs_by_z.setdefault(z_key, []).append(seg)
                nozzle_segs_by_z.setdefault(z_key, []).append(seg)
                if last_tr is not None:
                    last_tr["n_segs"].append(seg)
                    if last_tr["iron_vec"] is None and ds > 0.05:
                        last_tr["iron_vec"] = ((nx - cur[0]) / ds, (ny - cur[1]) / ds)
            if l.startswith("G1 ") and tool == "T1" and z_key is not None and not in_prime:
                e = gval(l, "E")
                if e is not None and ds <= 1e-5:
                    t1_retract_bal += e
                if pending_t1_restart is not None and e is not None:
                    if ds <= 1e-5:
                        pending_t1_restart += e
                    elif e > 0:
                        assert abs(pending_t1_restart - 5.0) <= 0.05, f"Z={z_key} 切回 T1 漏补 E5 ({pending_t1_restart:.3f})"
                        t1_e5_restarts += 1
                        pending_t1_restart = None
                if e is not None and e < 0:
                    retracts += 1
                if e is not None and e > 0 and ds > 1e-5:
                    assert abs(t1_retract_bal) <= 0.05, f"Z={z_key} T1 挤出前静止 E 余额异常 ({t1_retract_bal:.3f}): {l}"
                    saw_t1_before = True
                    plastic_segs_by_z.setdefault(z_key, []).append(LineString([(cur[0], cur[1]), (nx, ny)]))
                    t_t1_s += dt
                elif d3 > 1e-5:
                    t_travel_s += dt
            elif not in_prime and d3 > 1e-5:
                t_travel_s += dt
            cur = [nx, ny, nz]

    assert len(tracks) >= 1, "未发现 T0 连续纤维轨迹"
    for i, t in enumerate(tracks):
        assert t["u_re"] == 55.0, f"轨 #{i} 缺少 U55"
        assert t["cut"], f"轨 #{i} 缺少 M2800 切刀"
        assert abs(t["post_L"] - 57.0) <= 0.15, f"轨 #{i} 切后长度异常: {t['post_L']:.3f}"
        u_rat = t["pre_U"] / max(t["pre_L"], 1e-9)
        assert abs(u_rat - 1.0) <= 0.02, f"轨 #{i} U/L 比异常: {u_rat:.4f}"
        vp_pre = t["pre_V"] / max(t["pre_L"], 1e-9)
        vp_post = t["post_V"] / max(t["post_L"], 1e-9)
        assert abs(vp_post / vp_pre - CP.ROCKET_SPEC["v_after_cut_mult"]) <= 0.01, f"轨 #{i} 切后 V 倍数异常"

    assert unlifted_t0_travels == 0, f"发现 {unlifted_t0_travels} 次未抬 Z 的 T0 轨间横移"
    assert pending_t1_restart is None, "末次切回 T1 未执行 E5 回补"

    min_dep_sep = float("inf")
    min_noz_sep = float("inf")
    iron_wall_hits = 0
    for zk in deposit_segs_by_z:
        if zk not in plastic_segs_by_z:
            continue
        p_union = shapely.unary_union(plastic_segs_by_z[zk])
        d_dep = float(p_union.distance(shapely.unary_union(deposit_segs_by_z[zk])))
        d_noz = float(p_union.distance(shapely.unary_union(nozzle_segs_by_z[zk])))
        min_dep_sep = min(min_dep_sep, d_dep)
        min_noz_sep = min(min_noz_sep, d_noz)
        assert d_dep >= min_sep_mm, f"Z={zk} 实铺纤维与塑料间距过近 ({d_dep:.3f} < {min_sep_mm} mm)"
        assert d_noz >= min_nozzle_sep_mm, f"Z={zk} T0 喷嘴路径与塑料间距过近 ({d_noz:.3f} < {min_nozzle_sep_mm} mm)"
        if zk in iron_segs_by_z:
            iu = shapely.unary_union(iron_segs_by_z[zk])
            if float(p_union.distance(iu)) < min_nozzle_sep_mm:
                iron_wall_hits += 1
    assert iron_wall_hits == 0, f"发现 {iron_wall_hits} 个层存在 T0 熨平撞墙/越线"

    min_t0_inter_dep = float("inf")
    min_t0_noz_prior = float("inf")
    min_t0_self = float("inf")
    max_iron_angle = 0.0
    for zk, z_tracks in tracks_by_z.items():
        dep_us = [shapely.unary_union(t["d_segs"]) for t in z_tracks]
        noz_us = [shapely.unary_union(t["n_segs"]) for t in z_tracks]
        for i in range(len(z_tracks)):
            if z_tracks[i]["last_vec"] is not None and z_tracks[i]["iron_vec"] is not None:
                ang_deg = math.degrees(math.acos(max(-1.0, min(1.0,
                    z_tracks[i]["last_vec"][0] * z_tracks[i]["iron_vec"][0]
                    + z_tracks[i]["last_vec"][1] * z_tracks[i]["iron_vec"][1]))))
                max_iron_angle = max(max_iron_angle, ang_deg)
                assert ang_deg <= 45.0, f"Z={zk} 轨 #{i} 熨平起行偏角过大 ({ang_deg:.1f}° > 45°)"
            arc_s = z_tracks[i]["d_arc_segs"]
            if len(arc_s) >= 4:
                s0s = np.array([a[0] for a in arc_s])
                s1s = np.array([a[1] for a in arc_s])
                x0s = np.array([a[3] for a in arc_s]); x1s = np.array([a[4] for a in arc_s])
                y0s = np.array([a[5] for a in arc_s]); y1s = np.array([a[6] for a in arc_s])
                for a_idx in range(len(arc_s) - 2):
                    cand = np.flatnonzero(
                        (s0s - s1s[a_idx] >= 5.0)
                        & (x1s >= x0s[a_idx] - 0.95) & (x0s <= x1s[a_idx] + 0.95)
                        & (y1s >= y0s[a_idx] - 0.95) & (y0s <= y1s[a_idx] + 0.95)
                    )
                    la = arc_s[a_idx][2]
                    for b_idx in cand:
                        d_s = float(la.distance(arc_s[b_idx][2]))
                        min_t0_self = min(min_t0_self, d_s)
                        assert d_s >= 0.70, f"Z={zk} 轨 #{i} 同轨非邻段自重叠过近 ({d_s:.4f} < 0.70 mm)"
            for j in range(i + 1, len(z_tracks)):
                d_inter = float(dep_us[i].distance(dep_us[j]))
                d_np = float(dep_us[i].distance(noz_us[j]))
                min_t0_inter_dep = min(min_t0_inter_dep, d_inter)
                min_t0_noz_prior = min(min_t0_noz_prior, d_np)
                assert d_inter >= 0.70, f"Z={zk} 轨 #{i}/#{j} 实铺纤维中心距过近 ({d_inter:.4f} < 0.70 mm)"
                assert d_np >= min_nozzle_sep_mm, f"Z={zk} 后轨 #{j} 喷嘴距先轨 #{i} 纤维过近 ({d_np:.4f} < {min_nozzle_sep_mm} mm)"

    t0_f1800_pct = round(100.0 * t0_fast_dist / max(t0_pre_dist, 1e-9), 1)
    if t0_pre_dist > 500.0:
        assert t0_f1800_pct >= 30.0, f"T0 预切直线全速占比过低 ({t0_f1800_pct}% < 30%)"

    return dict(
        tracks=len(tracks),
        post_cut_len_min=round(min(t["post_L"] for t in tracks), 3),
        post_cut_len_max=round(max(t["post_L"] for t in tracks), 3),
        min_deposited_sep_mm=round(min_dep_sep, 3) if math.isfinite(min_dep_sep) else None,
        min_nozzle_sep_mm=round(min_noz_sep, 3) if math.isfinite(min_noz_sep) else None,
        min_t0_inter_dep_mm=round(min_t0_inter_dep, 3) if math.isfinite(min_t0_inter_dep) else None,
        min_t0_noz_prior_mm=round(min_t0_noz_prior, 3) if math.isfinite(min_t0_noz_prior) else None,
        min_t0_self_mm=round(min_t0_self, 3) if math.isfinite(min_t0_self) else None,
        max_iron_angle_deg=round(max_iron_angle, 1),
        unlifted_t0_travels=unlifted_t0_travels,
        t1_e5_restarts=t1_e5_restarts,
        iron_wall_hits=iron_wall_hits,
        total_u_m=round(sum(t["pre_U"] for t in tracks) / 1000.0, 3),
        retracts=retracts,
        t0_f1800_pct=t0_f1800_pct,
        est_motion_min=round((t_t0_s + t_t1_s + t_travel_s) / 60.0, 1),
        est_t0_min=round(t_t0_s / 60.0, 1),
        est_t1_min=round(t_t1_s / 60.0, 1),
        est_travel_min=round(t_travel_s / 60.0, 1),
    )


def plot_layer_compare(custom_path, rocket_path, z_target=0.88, out_png="out/desk40/cf/calib_layer4_compare.png"):
    """绘制自定义 G-code 与 Rocket Slicer 第 4 层 (Z=0.88 mm) 塑料+纤维+M2800切点对比图。"""
    def extract_layer(path, zt):
        lines = [l.rstrip("\r\n") for l in open(path, encoding="utf-8", errors="replace")]
        cur = [0.0, 0.0, 0.0]
        tool = None
        in_l = False
        p_segs = []
        f_segs = []
        cuts = []
        for l in lines:
            if l.startswith("; LAYER:"):
                zv = float(l.split("[")[1].split("]")[0])
                in_l = abs(zv - zt) < 0.02
            elif l.startswith("T0"): tool = "T0"
            elif l.startswith("T1"): tool = "T1"
            elif l.startswith("M2800") and in_l and tool == "T0":
                cuts.append((cur[0], cur[1]))
            elif l.startswith("G0 ") or l.startswith("G1 "):
                nx, ny, nz = cur
                for m in re.finditer(r"([XYZ])([-+]?\d*\.?\d+)", l):
                    k, v = m.group(1), float(m.group(2))
                    if k == "X": nx = v
                    elif k == "Y": ny = v
                    elif k == "Z": nz = v
                if in_l and l.startswith("G1 ") and math.hypot(nx - cur[0], ny - cur[1]) > 1e-4:
                    if tool == "T1" and re.search(r"\bE([-+]?\d*\.?\d+)", l) and float(re.search(r"\bE([-+]?\d*\.?\d+)", l).group(1)) > 0:
                        p_segs.append(((cur[0], cur[1]), (nx, ny)))
                    elif tool == "T0" and re.search(r"\bV([-+]?\d*\.?\d+)", l) and float(re.search(r"\bV([-+]?\d*\.?\d+)", l).group(1)) > 0:
                        f_segs.append(((cur[0], cur[1]), (nx, ny)))
                elif in_l and (l.startswith("G2 ") or l.startswith("G3 ")) and tool == "T1":
                    mi = re.search(r"\bI([-+]?\d*\.?\d+)", l)
                    mj = re.search(r"\bJ([-+]?\d*\.?\d+)", l)
                    me = re.search(r"\bE([-+]?\d*\.?\d+)", l)
                    if mi and mj and me and float(me.group(1)) > 0:
                        cx_a, cy_a = cur[0] + float(mi.group(1)), cur[1] + float(mj.group(1))
                        r_a = math.hypot(cur[0] - cx_a, cur[1] - cy_a)
                        a0 = math.atan2(cur[1] - cy_a, cur[0] - cx_a)
                        a1 = math.atan2(ny - cy_a, nx - cx_a)
                        ccw = l.startswith("G3 ")
                        da = a1 - a0
                        if ccw and da <= 1e-6: da += 2 * math.pi
                        if not ccw and da >= -1e-6: da -= 2 * math.pi
                        ts = np.linspace(a0, a0 + da, max(8, int(abs(da) * r_a / 0.4) + 1))
                        apts = list(zip(cx_a + r_a * np.cos(ts), cy_a + r_a * np.sin(ts)))
                        for q0, q1 in zip(apts[:-1], apts[1:]):
                            p_segs.append((q0, q1))
                cur = [nx, ny, nz]
        return p_segs, f_segs, cuts

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=160, sharex=True, sharey=True)
    panels = [
        (rocket_path, f"Rocket Slicer v1.4.1 (Z={z_target} mm)", axes[0]),
        (custom_path, f"cf_gcode.py Custom CFC Synthesizer (Z={z_target} mm)", axes[1]),
    ]
    for path, title, ax in panels:
        if not path or not os.path.exists(path):
            ax.set_title(title + " (缺失)")
            continue
        p_segs, f_segs, cuts = extract_layer(path, z_target)
        for (x0, y0), (x1, y1) in p_segs:
            ax.plot([x0, x1], [y0, y1], color="#64748b", lw=0.75, alpha=0.85)
        for (x0, y0), (x1, y1) in f_segs:
            ax.plot([x0, x1], [y0, y1], color="#f59e0b", lw=1.6, alpha=0.95)
        if cuts:
            cx, cy = zip(*cuts)
            ax.scatter(cx, cy, color="#ef4444", s=42, zorder=5, label="M2800 Cut")
        ax.set_aspect("equal")
        ax.set_xlim(110, 195)
        ax.set_ylim(138, 167)
        ax.set_title(title)
        ax.set_xlabel("X (mm)")
        ax.set_ylabel("Y (mm)")
        if cuts:
            ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def _selftest():
    print("=== cf_gcode.py 自检 ===", flush=True)
    layers = build_calib_layers()
    tmp = "out/desk40/cf/_selftest.gcode"
    n_tr, n_lines = generate_gcode(layers[:5], tmp, n_loops=2)
    rep = audit_gcode(tmp)
    os.remove(tmp)
    print(f"自检通过: {n_lines} 行, {n_tr} 层轨道, {rep}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--calib", action="store_true")
    ap.add_argument("--stand", action="store_true", help="生成并审计 desk40 整套可打印 FibreSeeker 3 G-code")
    ap.add_argument("--rocket", default="/mnt/c/Users/17591/Desktop/sample_rocket.gcode")
    ap.add_argument("--out", default="out/desk40/cf/calib_custom.gcode")
    args = ap.parse_args()

    if args.selftest:
        _selftest()
    if args.stand:
        print("=== 生成 desk40 连续碳纤整套 G-code ===", flush=True)
        build_stand_gcodes()
    if args.calib or (not args.selftest and not args.stand):
        layers = build_calib_layers()
        n_tr, n_lines = generate_gcode(layers, args.out, n_loops=2)
        rep = audit_gcode(args.out)
        print(f"生成 {args.out}: {n_lines} 行, 共 {n_tr} 条分层纤维轨 + 1 条预挤线", flush=True)
        print("自检审计:", rep, flush=True)
        if os.path.exists(args.rocket):
            plot_layer_compare(args.out, args.rocket, z_target=0.88,
                               out_png="out/desk40/cf/calib_layer4_compare.png")
            print("已生成对比图: out/desk40/cf/calib_layer4_compare.png", flush=True)


if __name__ == "__main__":
    main()
