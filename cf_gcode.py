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


def rectilinear_infill(region, spacing, angle_deg=45.0):
    """在任意多边形 region 内生成倾斜 angle_deg 方向的往复连线填充轨迹列表 [np.ndarray(M,2), ...]。"""
    if region is None or region.is_empty or spacing <= 0:
        return []
    rot = affinity.rotate(region, -angle_deg, origin=(0.0, 0.0))
    minx, miny, maxx, maxy = rot.bounds
    if maxy - miny < 1e-4 or maxx - minx < 1e-4:
        return []
    ys = np.arange(miny + 0.5 * spacing, maxy, spacing)
    segs = []
    for idx_y, y in enumerate(ys):
        scan = LineString([(minx - 1.0, y), (maxx + 1.0, y)])
        clipped = rot.intersection(scan)
        lines = _lines_from_geom(clipped)
        lines.sort(key=lambda ls: min(ls.coords[0][0], ls.coords[-1][0]))
        if idx_y % 2 == 1:
            lines = [LineString(list(ls.coords)[::-1]) for ls in reversed(lines)]
        for ls in lines:
            pts = np.asarray(ls.coords, dtype=np.float64)
            segs.append(pts)

    if not segs:
        return []

    # 合并可在 region 内部短距离直接过渡的相邻扫描线，减少无谓回抽
    chains = [segs[0]]
    max_bridge = max(2.5 * spacing, 2.0)
    for nxt in segs[1:]:
        cur = chains[-1]
        p_end, p_sta = cur[-1], nxt[0]
        dist = float(np.hypot(p_sta[0] - p_end[0], p_sta[1] - p_end[1]))
        if dist <= max_bridge and rot.buffer(0.05).contains(LineString([p_end, p_sta])):
            chains[-1] = np.vstack([cur, nxt])
        else:
            chains.append(nxt)

    # 旋转回世界坐标
    ca, sa = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    R = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)
    return [c @ R.T for c in chains]


def poly_loops_from_offset(geom):
    """提取多边形（含孔洞）的所有闭合轮廓点列 [(N,2), ...]。"""
    loops = []
    for p in _polys(geom):
        p = orient(p, 1.0)
        ext = np.asarray(p.exterior.coords, dtype=np.float64)
        if len(ext) >= 4:
            loops.append(ext)
        for h in p.interiors:
            hc = np.asarray(h.coords, dtype=np.float64)
            if len(hc) >= 4:
                loops.append(hc)
    return loops


def _subdivide_polyline_segments(pts, ds_max_curve=1.2):
    """
    将连续纤维多段线转换为精细弧长分段列表，标出直线段与曲线段。
    返回 [(p0, p1, seg_len, tangent, is_curve), ...] 与总弧长 L_tot。
    """
    p = np.asarray(pts, dtype=np.float64)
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
        d_prev = 0.0 if i == 0 else math.acos(max(-1.0, min(1.0, float(np.dot(tang[i - 1], tang[i])))))
        d_next = 0.0 if i == n - 1 else math.acos(max(-1.0, min(1.0, float(np.dot(tang[i], tang[i + 1])))))
        if lens[i] < max(ds_max_curve, 1.8) or max(d_prev, d_next) > math.radians(1.5):
            is_curve[i] = True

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
        self.t0_needs_v4 = True   # 切到 T0 后首条纤维须 V4 回补工具切换回抽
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
            self.e_retracted = True

    def _plastic_unretract(self):
        if self.e_retracted:
            self.emit(f"G1 F{self.spec['f_e_retract']} E1.00000 ; Extrude restart")
            self.e_retracted = False

    def switch_to_t0(self, z_cur, initial=False):
        sp = self.spec
        if self.tool == "T0":
            return
        self.emit("; Start change extruder ")
        if self.tool == "T1":
            self._plastic_retract()
            self.emit(f"G1 F{sp['f_e_retract']} E-4.00000 ; Toolchange retract")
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
        self.emit(f"M104 S{sp['t_fiber_wait']} T0")
        self.emit("M106 P2 S255")
        z_safe = max(self.z, z_cur) + sp["z_lift_toolchange"]
        self._travel(z=z_safe, f=sp["f_z"])
        self.emit("T1 ; switch extruder type to:PLASTIC")
        self.emit("MOVE_TO_BRUSH_STATION")
        self.emit(f"M109 S{sp['t_plastic']} T1")
        self.emit("CLEAN_NOZZLE")
        self.emit("MOVE_OUT_BRUSH_STATION")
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

    def write_fiber_track(self, pts, z, lh=None, kv=None, is_prime=False):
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
        if is_prime:
            self._travel(z=z + sp["z_hop_fiber"], f=sp["f_z"])
        self._travel(x=p_pre[0], y=p_pre[1], f=sp["f_travel"])
        if not is_prime:
            self._travel(z=z + sp["z_hop_fiber"], f=sp["f_z"])
        self.emit(f"G1 F{sp['f_u_restart']} U{int(round(sp['fiber_restart_len']))} ; Extrude restart")
        self._travel(x=p_start[0], y=p_start[1], z=z, f=sp["f_travel"])
        if self.t0_needs_v4:
            self.emit(f"G1 F{sp['f_v_retract']} V4 ; Extrude restart")
            self.t0_needs_v4 = False
        else:
            self.emit(f"G1 F{sp['f_v_retract']} ; Extrude restart")
        self.emit("G4 P0")
        self.emit(f"; SEAM Fiber at X{p_start[0]:.3f} Y{p_start[1]:.3f} Z{z:.3f}")
        self.emit(f"; LINE_WIDTH: {sp['cfc_w']:g}")
        self.emit(f"; ENTITY_LINE_HEIGHT: {(sp['lh'] if lh is None else lh):g}")

        cut_done = False
        s_jump_target = s_cut + sp["post_cut_micro_advance"]
        prev_nozzle_end = p_start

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
                cut_done = True
            if cut_done and s1 <= s_jump_target + 1e-5:
                continue

            np0 = q0 + r_nozzle * tang
            np1 = q1 + r_nozzle * tang
            if np.hypot(np0[0] - prev_nozzle_end[0], np0[1] - prev_nozzle_end[1]) > 0.005:
                self._travel(x=np0[0], y=np0[1], f=sp["f_fiber_curve"])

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

        assert cut_done, "纤维轨道未触发 M2800 切刀！"
        self.emit("; Cutting completed.")
        self.emit(f"G1 F{sp['f_v_retract']} V-1 ; Retract")
        # 终点沿闭环或切向无挤出熨平 iron_len (7.4 mm)，并夹限在热床安全区内
        t_end = sub[-1][4]
        p_iron = prev_nozzle_end + sp["iron_len"] * t_end
        p_iron[0] = min(max(p_iron[0], 6.0), 299.0)
        p_iron[1] = min(max(p_iron[1], 6.0), 299.0)
        self._travel(x=p_iron[0], y=p_iron[1], f=sp["f_fiber_iron"])
        self.f_cur = sp["f_fiber_iron"]

    def _emit_plastic_chain(self, pts, z, e_per_mm, f_print, closed=False):
        sp = self.spec
        p = np.asarray(pts, dtype=np.float64)
        if len(p) < 2:
            return
        dist_jump = float(np.hypot(p[0, 0] - self.x, p[0, 1] - self.y))
        if dist_jump > 1.5 or abs(self.z - z) > 1e-5:
            if dist_jump > 1.5 and self.tool == "T1":
                self._plastic_retract()
                self._travel(z=z + sp["z_hop_plastic"], f=sp["f_z"], cmd="G0")
            self._travel(x=p[0, 0], y=p[0, 1], f=sp["f_travel"], cmd="G0")
            self._travel(z=z, f=sp["f_z"], cmd="G0")
        self._plastic_unretract()

        seq = np.vstack([p, p[0:1]]) if (closed and np.hypot(p[0, 0] - p[-1, 0], p[0, 1] - p[-1, 1]) > 1e-5) else p
        for k in range(1, len(seq)):
            ds = float(np.hypot(seq[k, 0] - seq[k - 1, 0], seq[k, 1] - seq[k - 1, 1]))
            if ds <= 1e-5:
                continue
            de = ds * e_per_mm
            f_str = f" F{f_print}" if f_print != self.f_cur else ""
            if f_str:
                self.f_cur = f_print
            self.emit(f"G1 X{seq[k, 0]:.3f} Y{seq[k, 1]:.3f} E{de:.5f}{f_str}")
        self.x, self.y, self.z = float(seq[-1, 0]), float(seq[-1, 1]), float(z)

    def write_layer(self, layer_idx, z_top, lh, poly, is_cfc=False, is_solid_skin=False,
                    core_infill=0.20, infill_angle=45.0, n_loops=2):
        sp = self.spec
        scale_h = lh / sp["lh"]
        self.emit(f"; MACROLAYER:{layer_idx} [{z_top:.2f}]")
        self.emit(f"; LAYER:{layer_idx} [{z_top:.2f}]")
        self.emit(f"SET_PRINT_STATS_INFO CURRENT_LAYER={layer_idx}")

        # 切换到塑料头 T1 打印外壁与芯层
        self.switch_to_t1(z_top, first_layer=(layer_idx == 1))
        if layer_idx == 1:
            # 绕件一圈 Skirt（离件 4.0 mm）
            skirt_g = poly.buffer(4.0, join_style=1, quad_segs=16)
            self.emit("; Skirt start ")
            self.emit(f"; LINE_WIDTH: {sp['fff_skirt_w']:g}")
            self.emit(f"; ENTITY_LINE_HEIGHT: {lh:g}")
            for lp in poly_loops_from_offset(skirt_g)[:1]:
                self._emit_plastic_chain(lp, z_top, sp["e_skirt_per_mm"] * scale_h, 6000, closed=True)
        elif layer_idx == 3:
            self.emit("M106 P3 S255")
            self.emit("M106 P5 S255")

        e_wall = sp["e_wall_per_mm"] * scale_h
        e_solid = sp["e_solid_per_mm"] * scale_h
        e_inf = sp["e_infill_per_mm"] * scale_h

        # 几何路径与填充缓存（支撑/面板/横梁大量连续同层几何共用，大幅加速切片）
        ckey = (CF._poly_key(poly), bool(is_cfc), bool(is_solid_skin), round(float(core_infill), 3),
                round(float(infill_angle) % 180.0, 1), int(n_loops))
        if ckey not in self._geom_cache:
            w_off0 = 0.5 * sp["fff_wall_w"]
            w_off1 = 1.5 * sp["fff_wall_w"]
            inner_wall_loops = poly_loops_from_offset(poly.buffer(-w_off1, join_style=1, quad_segs=24))
            outer_wall_loops = poly_loops_from_offset(poly.buffer(-w_off0, join_style=1, quad_segs=24))
            ret_wall_loops = []
            fiber_res = None
            if is_cfc:
                fiber_res = CF.spiralize_cfc_tracks(poly, n_loops=n_loops,
                                                    outer_plastic_w=sp["outer_walls"] * sp["fff_wall_w"],
                                                    cfc_w=sp["cfc_w"],
                                                    min_track_len=sp["min_track_len"])
                core_zone = poly.buffer(-sp["outer_walls"] * sp["fff_wall_w"], join_style=1, quad_segs=24)
                if not fiber_res["channel_poly"].is_empty:
                    core_zone = core_zone.difference(fiber_res["channel_poly"].buffer(0.05, join_style=1))
                ret_wall_loops = poly_loops_from_offset(core_zone.buffer(-0.5 * sp["fff_wall_w"], join_style=1, quad_segs=16))
                infill_region = core_zone.buffer(-sp["fff_wall_w"], join_style=1, quad_segs=16)
            else:
                infill_region = poly.buffer(-sp["outer_walls"] * sp["fff_wall_w"], join_style=1, quad_segs=24)
            if is_solid_skin:
                inf_chains = rectilinear_infill(infill_region, sp["fff_solid_w"], angle_deg=infill_angle)
            else:
                step = sp["fff_infill_w"] / max(core_infill, 0.05)
                inf_chains = []
                for ang in (infill_angle, infill_angle + 90.0):
                    inf_chains.extend(rectilinear_infill(infill_region, step, angle_deg=ang))
            self._geom_cache[ckey] = (inner_wall_loops, outer_wall_loops, ret_wall_loops, inf_chains, fiber_res)

        inner_wall_loops, outer_wall_loops, ret_wall_loops, inf_chains, fiber_res = self._geom_cache[ckey]

        self.emit("; Inset XP start ")
        self.emit("M204 S3000")
        self.emit(f"; LINE_WIDTH: {sp['fff_wall_w']:g}")
        self.emit(f"; ENTITY_LINE_HEIGHT: {lh:g}")
        for lp in inner_wall_loops:
            self._emit_plastic_chain(lp, z_top, e_wall, sp["f_wall_inner"], closed=True)
        for lp in ret_wall_loops:
            self._emit_plastic_chain(lp, z_top, e_wall, sp["f_wall_inner"], closed=True)

        # 最外表面墙 Inset 0
        self.emit("; Inset 0 start ")
        self.emit("M204 S2000")
        for lp in outer_wall_loops:
            self._emit_plastic_chain(lp, z_top, e_wall, sp["f_wall_outer"], closed=True)

        # 内部塑料填充（顶/底实心表皮 100%，芯层按 core_infill）
        if is_solid_skin:
            self.emit("; Solid infill start ")
            self.emit("M204 S5000")
            self.emit(f"; LINE_WIDTH: {sp['fff_solid_w']:g}")
            for ch in inf_chains:
                self._emit_plastic_chain(ch, z_top, e_solid, sp["f_solid"], closed=False)
        else:
            self.emit("; Cellular infill start ")
            self.emit("M204 S5000")
            self.emit(f"; LINE_WIDTH: {sp['fff_infill_w']:g}")
            for ch in inf_chains:
                self._emit_plastic_chain(ch, z_top, e_inf, sp["f_infill"], closed=False)

        # 切换至 T0 打印当前层的连续纤维轨
        if is_cfc and fiber_res and fiber_res["tracks"]:
            self.switch_to_t0(z_top, initial=False)
            self.emit("; Inset XF start ")
            self.emit("M204 S3000")
            # 先内孔后外圈，避免外环挡压头（或短环优先锚定）
            tracks_sorted = sorted(fiber_res["tracks"], key=lambda t: (0 if t["is_hole"] else 1, t["length"]))
            for tr in tracks_sorted:
                self.write_fiber_track(tr["pts"], z=z_top, lh=lh)
        return len(fiber_res["tracks"]) if (is_cfc and fiber_res) else 0

    def write_footer(self):
        sp = self.spec
        if self.tool == "T1":
            self.emit(f"G1 F{sp['f_e_retract']} E-5 ; Retract")
        elif self.tool == "T0":
            self.emit(f"G1 F{sp['f_v_retract']} V-4 ; Retract")
        self.emit("M400")
        self.emit("M104 S0 T1")
        self.emit("M104 S0 T0")
        self.emit("M106 P1 S0")
        self.emit("M106 P2 S0")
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
                           angle=45.0 if (idx % 2 == 0) else 135.0))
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
        )
    w.write_footer()
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(w.lines) + "\n")
    return tot_tracks, len(w.lines)


def _center_on_bed(polys):
    """将零件多边形组外包框中心平移到 FibreSeeker 3 热床中心 (152.5, 152.5)。"""
    sp = CP.ROCKET_SPEC
    cx_b, cy_b = sp["bed_center"]
    bxs = np.array([p.bounds for p in polys if p is not None and not p.is_empty])
    mnx, mny = float(bxs[:, 0].min()), float(bxs[:, 1].min())
    mxx, mxy = float(bxs[:, 2].max()), float(bxs[:, 3].max())
    dx, dy = cx_b - 0.5 * (mnx + mxx), cy_b - 0.5 * (mny + mxy)
    return [orient(affinity.translate(p, dx, dy), 1.0) for p in polys]


def _layers_from_cad(polys, is_cfc_arr, core_infill, n_cap):
    sp = CP.ROCKET_SPEC
    polys_bed = _center_on_bed(polys)
    n = len(polys_bed)
    areas = [float(p.area) for p in polys_bed]
    out = []
    z_cur = 0.0
    for k in range(n):
        lh = sp["first_lh"] if k == 0 else sp["lh"]
        z_cur = round(z_cur + lh, 3)
        # 底层、顶层以及所有台阶露出表面保持实心封口
        exposed_top = any(k + m < n and areas[k + m] < areas[k] - 1.0 for m in range(1, n_cap + 1))
        is_solid = (k < n_cap) or (k >= n - n_cap) or exposed_top
        out.append(dict(
            idx=k + 1,
            z=z_cur,
            lh=lh,
            poly=polys_bed[k],
            is_cfc=bool(is_cfc_arr[k]),
            is_solid=bool(is_solid),
            core_infill=float(core_infill),
            angle=45.0 if ((k + 1) % 2 == 0) else 135.0,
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
    sup_right_polys = [orient(affinity.scale(p, 1.0, -1.0, origin=(0.0, 0.0)), 1.0) for p in sup_left_polys]

    # 6 个 U 形卡子 (3×2 合盘，纯 PETG 5.0 mm = 21 层)
    clip_base = P.clip_outline()
    clips = [affinity.translate(clip_base, (ix - 1) * 46.0, (iy - 0.5) * 30.0)
             for ix in range(3) for iy in range(2)]
    clip_union = shapely.unary_union(clips)
    clip_layers = _layers_from_cad([clip_union] * 21, np.zeros(21, dtype=bool), core_infill=1.0, n_cap=21)

    jobs = [
        ("support_cf_left", _layers_from_cad(sup_left_polys, cad["sup_cfc"], CP.SUP_CORE_INFILL, CP.SUP_CFC_CAP), True),
        ("support_cf_right", _layers_from_cad(sup_right_polys, cad["sup_cfc"], CP.SUP_CORE_INFILL, CP.SUP_CFC_CAP), True),
        ("panel_cf", _layers_from_cad(cad["pan_layers"], cad["pan_cfc"], CP.PANEL_CORE_INFILL, CP.PANEL_CFC_CAP), True),
        ("beam_cf", _layers_from_cad(cad["bm_layers"], cad["bm_cfc"], CP.BEAM_CORE_INFILL, CP.BEAM_CFC_CAP), True),
        ("clip_cf_x6", clip_layers, False),
    ]

    reports = {}
    for name, layers, is_comp in jobs:
        path = f"{out_dir}/{name}.gcode"
        n_tr, n_lines = generate_gcode(layers, path, n_loops=n_loops)
        rep = audit_gcode(path) if is_comp else dict(tracks=0, lines=n_lines, plastic_only=True)
        rep["lines"] = n_lines
        rep["file_mb"] = round(os.path.getsize(path) / 1e6, 2)
        reports[name] = rep
        print(f"  [G-code] {name}.gcode: {n_lines} 行 ({rep['file_mb']} MB), 审计={rep}", flush=True)
    return reports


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
    tr = None
    plastic_segs_by_z = {}
    nozzle_segs_by_z = {}
    deposit_segs_by_z = {}
    in_prime = True
    z_key = None
    r_noz = CP.ROCKET_SPEC["nozzle_contact_r"]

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
        elif l.startswith("; LAYER:"):
            z_key = round(float(l.split("[")[1].split("]")[0]), 2)
        elif l.startswith("T0"):
            tool = "T0"
        elif l.startswith("T1"):
            tool = "T1"
        elif l.startswith("; Debug: MovePolygon starts") and tool == "T0":
            tr = dict(z=z_key, u_re=0.0, pre_L=0.0, pre_U=0.0, pre_V=0.0, post_L=0.0, post_V=0.0, cut=False,
                      n_segs=[], d_segs=[], prime=in_prime)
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
                tr = None
            elif l.startswith("G0 ") or l.startswith("G1 "):
                nx, ny, nz = upd_pos(l)
                if "X" in l or "Y" in l:
                    assert 5.0 <= nx <= 300.0 and 5.0 <= ny <= 300.0, f"坐标越界: {l}"
                ds = math.hypot(nx - cur[0], ny - cur[1])
                u, v = gval(l, "U"), gval(l, "V")
                if l.startswith("G1 ") and ds > 1e-5 and (u is not None or v is not None):
                    tr["n_segs"].append(LineString([(cur[0], cur[1]), (nx, ny)]))
                    if ds >= 0.03:
                        tx, ty = (nx - cur[0]) / ds, (ny - cur[1]) / ds
                        r_use = 0.0 if tr["prime"] else r_noz
                        tr["d_segs"].append(LineString([(cur[0] - r_use * tx, cur[1] - r_use * ty),
                                                        (nx - r_use * tx, ny - r_use * ty)]))
                    if not tr["cut"]:
                        tr["pre_L"] += ds
                        tr["pre_U"] += (u or 0.0)
                        tr["pre_V"] += (v or 0.0)
                    else:
                        tr["post_L"] += ds
                        tr["post_V"] += (v or 0.0)
                cur = [nx, ny, nz]
                continue
        if l.startswith("G0 ") or l.startswith("G1 "):
            nx, ny, nz = upd_pos(l)
            assert 0.0 <= nx <= 305.0 and 0.0 <= ny <= 305.0, f"坐标越界: {l}"
            if l.startswith("G1 ") and tool == "T1" and z_key is not None and not in_prime:
                e = gval(l, "E")
                if e is not None and e > 0 and math.hypot(nx - cur[0], ny - cur[1]) > 1e-5:
                    plastic_segs_by_z.setdefault(z_key, []).append(LineString([(cur[0], cur[1]), (nx, ny)]))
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

    min_dep_sep = float("inf")
    min_noz_sep = float("inf")
    for zk in deposit_segs_by_z:
        if zk not in plastic_segs_by_z:
            continue
        p_union = shapely.unary_union(plastic_segs_by_z[zk])
        d_dep = float(p_union.distance(shapely.unary_union(deposit_segs_by_z[zk])))
        d_noz = float(p_union.distance(shapely.unary_union(nozzle_segs_by_z[zk])))
        min_dep_sep = min(min_dep_sep, d_dep)
        min_noz_sep = min(min_noz_sep, d_noz)
        assert d_dep >= min_sep_mm, f"Z={zk} 实铺纤维与塑料间距过近 ({d_dep:.3f} < {min_sep_mm} mm)"

    return dict(
        tracks=len(tracks),
        post_cut_len_min=round(min(t["post_L"] for t in tracks), 3),
        post_cut_len_max=round(max(t["post_L"] for t in tracks), 3),
        min_deposited_sep_mm=round(min_dep_sep, 3) if math.isfinite(min_dep_sep) else None,
        min_nozzle_sep_mm=round(min_noz_sep, 3) if math.isfinite(min_noz_sep) else None,
        total_u_m=round(sum(t["pre_U"] for t in tracks) / 1000.0, 3),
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
