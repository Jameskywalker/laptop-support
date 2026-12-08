"""
生成 FibreSeeker 3 连续碳纤维 G-code 交互式逐层逐段浏览器播放器：
  web/template_cf_gcode.html → web/cf_gcode_viewer.html

特性：
1. 原生解析 FibreSeeker 3 双喷头 G-code（T1 E 塑料墙/填充 + T0 U/V 连续碳纤 + M2800 切点 + G0 熨平/空移）；
2. 对同分件内几何完全一致的重复层自动去重存储（uint16 0.01 mm 量化，Base64 封装），完整保留全部层同时体积 < 2 MB；
3. 支持在网页内拖拽任意本地 .gcode 文件即时解析回放（不限于预置文件）。

用法:
  .venv/bin/python cf_gcode_web.py
"""
import argparse
import base64
import json
import math
import os
import re
import numpy as np


def _expand_arc(x0, y0, x1, y1, i_off, j_off, ccw):
    cx, cy = x0 + i_off, y0 + j_off
    r = math.hypot(x0 - cx, y0 - cy)
    if r < 1e-6:
        return [(x0, y0, x1, y1)]
    a0 = math.atan2(y0 - cy, x0 - cx)
    a1 = math.atan2(y1 - cy, x1 - cx)
    da = a1 - a0
    if ccw and da <= 1e-6:
        da += 2.0 * math.pi
    if (not ccw) and da >= -1e-6:
        da -= 2.0 * math.pi
    n = max(6, int(math.ceil(abs(da) * r / 0.45)))
    ts = np.linspace(a0, a0 + da, n + 1)
    pts = list(zip(cx + r * np.cos(ts), cy + r * np.sin(ts)))
    return [(pts[k][0], pts[k][1], pts[k + 1][0], pts[k + 1][1]) for k in range(n)]


def parse_gcode_for_viewer(path, max_layers=None):
    """
    解析 FibreSeeker 3 G-code 为分层结构：
      kinds: 0=T1墙(Inlet/Skirt), 1=T1填充(Infill/Solid), 2=T0预切碳纤(U>0), 3=T0切后自由段(57mm, V>0无U), 4=T0熨平, 5=空移
    """
    lines = [l.rstrip("\r\n") for l in open(path, encoding="utf-8", errors="replace")]
    thumb_i = next((i for i, l in enumerate(lines) if "thumbnail begin" in l), len(lines))
    lines = lines[:thumb_i]

    cur = [0.0, 0.0, 0.0]
    tool = "T0"
    p_role = 0       # 0=wall, 1=infill
    in_prime = False
    cut_active = False
    iron_pending = False

    layers = []
    cur_layer = None
    geoms = []
    geom_map = {}

    def start_layer(zv):
        nonlocal cur_layer
        if cur_layer is not None:
            finalize_layer(cur_layer)
        cur_layer = dict(idx=len(layers) + 1, z=round(zv, 3), raw_segs=[], cuts=[], u_mm=0.0, v_mm=0.0, e_mm=0.0, f_tracks=0)

    def finalize_layer(ly):
        arr = np.asarray(ly.pop("raw_segs"), dtype=np.uint16) if ly["raw_segs"] else np.zeros((0, 5), dtype=np.uint16)
        b = np.ascontiguousarray(arr).tobytes()
        key = hash(b)
        if key not in geom_map:
            gid = len(geoms)
            geom_map[key] = gid
            geoms.append(dict(n=int(len(arr)), data=base64.b64encode(b).decode()))
        else:
            gid = geom_map[key]
        ly["gid"] = gid
        ly["u_mm"] = round(ly["u_mm"], 1)
        ly["v_mm"] = round(ly["v_mm"], 1)
        ly["e_mm"] = round(ly["e_mm"], 1)
        layers.append(ly)

    def q(v):
        return int(min(65535, max(0, round(v * 100.0))))

    for l in lines:
        if l.startswith("; Start priming"):
            in_prime = True
        elif l.startswith("; End priming"):
            in_prime = False
            iron_pending = False
        elif l.startswith("; LAYER:"):
            zv = float(l.split("[")[1].split("]")[0])
            iron_pending = False
            if max_layers and cur_layer is not None and len(layers) + 1 >= max_layers:
                break
            start_layer(zv)
        elif l.startswith("; MACROLAYER:") or l.startswith("M400"):
            iron_pending = False
        elif l.startswith("T0"):
            tool = "T0"
            cut_active = False
            iron_pending = False
        elif l.startswith("T1"):
            tool = "T1"
            cut_active = False
            iron_pending = False
        elif l.startswith("; Inset") or l.startswith("; Skirt"):
            p_role = 0
        elif l.startswith("; Solid infill") or l.startswith("; Cellular infill") or l.startswith("; Bridge") or l.startswith("; Bottom") or l.startswith("; Top"):
            p_role = 1
        elif l.startswith("; Debug: MovePolygon starts") and tool == "T0":
            cut_active = False
            iron_pending = False
            if cur_layer is not None and not in_prime:
                cur_layer["f_tracks"] += 1
        elif l.startswith("M2800") and tool == "T0":
            cut_active = True
            if cur_layer is not None and not in_prime:
                cur_layer["cuts"].append([round(cur[0], 2), round(cur[1], 2)])
        elif l.startswith("; Cutting completed.") and tool == "T0":
            cut_active = False
            iron_pending = True
        elif l.startswith("G0 ") or l.startswith("G1 ") or l.startswith("G2 ") or l.startswith("G3 "):
            nx, ny, nz = cur
            vals = {}
            for m in re.finditer(r"([XYZUVEIJP])([-+]?\d*\.?\d+)", l):
                vals[m.group(1)] = float(m.group(2))
            nx = vals.get("X", nx)
            ny = vals.get("Y", ny)
            nz = vals.get("Z", nz)
            if cur_layer is not None and not in_prime:
                ds = math.hypot(nx - cur[0], ny - cur[1])
                i_off = vals.get("I", 0.0)
                j_off = vals.get("J", 0.0)
                is_arc_circle = (l.startswith("G2 ") or l.startswith("G3 ")) and (abs(i_off) > 1e-4 or abs(j_off) > 1e-4)
                e_v = vals.get("E", 0.0)
                u_v = vals.get("U", 0.0)
                v_v = vals.get("V", 0.0)
                if ds > 1e-4 or is_arc_circle:
                    if l.startswith("G1 ") or l.startswith("G2 ") or l.startswith("G3 "):
                        if e_v > 0: cur_layer["e_mm"] += e_v
                    if l.startswith("G1 "):
                        if u_v > 0 and "Extrude restart" not in l: cur_layer["u_mm"] += u_v
                        if v_v > 0 and "Extrude restart" not in l: cur_layer["v_mm"] += v_v
                    if l.startswith("G0 "):
                        k = 4 if iron_pending else 5
                        if abs(nz - cur[2]) < 1e-4 and ds > (0.005 if iron_pending else 0.35):
                            cur_layer["raw_segs"].append([k, q(cur[0]), q(cur[1]), q(nx), q(ny)])
                    elif l.startswith("G1 "):
                        if tool == "T1" and e_v > 0:
                            cur_layer["raw_segs"].append([p_role, q(cur[0]), q(cur[1]), q(nx), q(ny)])
                        elif tool == "T0" and (v_v > 0 or u_v > 0) and "Extrude restart" not in l:
                            k = 3 if (cut_active or u_v == 0.0) else 2
                            cur_layer["raw_segs"].append([k, q(cur[0]), q(cur[1]), q(nx), q(ny)])
                    elif is_arc_circle and tool == "T1" and e_v > 0:
                        for ax0, ay0, ax1, ay1 in _expand_arc(cur[0], cur[1], nx, ny, i_off, j_off, l.startswith("G3 ")):
                            cur_layer["raw_segs"].append([p_role, q(ax0), q(ay0), q(ax1), q(ay1)])
            cur = [nx, ny, nz]

    if cur_layer is not None and cur_layer["raw_segs"]:
        finalize_layer(cur_layer)

    return dict(
        name=os.path.basename(path),
        geoms=geoms,
        layers=layers,
        total_u_m=round(sum(l["u_mm"] for l in layers) / 1000.0, 2),
        total_v_m=round(sum(l["v_mm"] for l in layers) / 1000.0, 2),
        total_e_m=round(sum(l["e_mm"] for l in layers) / 1000.0, 2),
        total_cuts=sum(len(l["cuts"]) for l in layers),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="web/cf_gcode_viewer.html")
    args = ap.parse_args()

    candidates = [
        ("support_left", "左支撑 (40层 · 9.52 mm)", "out/desk40/cf/gcode/support_cf_left.gcode"),
        ("support_right", "右支撑 (40层 · 9.52 mm)", "out/desk40/cf/gcode/support_cf_right.gcode"),
        ("panel", "面板 (66层 · 5.20/15.76 mm)", "out/desk40/cf/gcode/panel_cf.gcode"),
        ("beam", "后横梁 (66层 · 7.60/15.76 mm)", "out/desk40/cf/gcode/beam_cf.gcode"),
        ("clip_x6", "卡子 ×6 (21层 · 纯PETG)", "out/desk40/cf/gcode/clip_cf_x6.gcode"),
        ("calib_custom", "标定板 · cf_gcode.py", "out/desk40/cf/calib_custom.gcode"),
        ("sample_rocket", "标定板 · Rocket Slicer", "/mnt/c/Users/17591/Desktop/sample_rocket.gcode"),
    ]
    presets = []
    for key, label, path in candidates:
        if os.path.exists(path):
            parsed = parse_gcode_for_viewer(path)
            parsed["key"] = key
            parsed["label"] = label
            presets.append(parsed)
            print(f"  打包 {key}: {len(parsed['layers'])} 层 ({len(parsed['geoms'])} 组唯一几何), U={parsed['total_u_m']} m, cuts={parsed['total_cuts']}", flush=True)

    tpl = open("web/template_cf_gcode.html", encoding="utf-8").read()
    html = tpl.replace("/*__GCODE_DATA__*/null", json.dumps(presets, ensure_ascii=False, separators=(",", ":")))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w", encoding="utf-8").write(html)
    print(f"生成 {args.out} ({len(html) / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
