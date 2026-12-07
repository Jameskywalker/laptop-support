"""
FibreSeeker 3 连续碳纤维（X-CCF）共挤工艺与产品几何参数（单位：mm, N, MPa, g）

与短切碳纤（PACF/PETG-CF）的本质区别：
- 连续碳纤维仅在 XY 打印平面内沿纤维走线切向具有极高模量与强度（PETG+X-CCF 实测 E1 = 82 GPa, σ1t = 859 MPa），
  横向与 Z 向层间仍由热塑性基体控制（E2 ≈ 3.0 GPa, E3 ≈ 1.5 GPa, G13 = G23 ≈ 0.7 GPa）。
- 因此产品采用 2.5D 平直/台阶棱柱 + 上下连续碳纤维夹芯（Sandwich）铺层，确保纤维在主要承力平面内
  无切断闭环走线，并配合现有「刚性插指 + 纯塑 U 形卡子」接口保持弹性锁止。
"""
import numpy as np
import shapely
from shapely.geometry import Polygon, box
import params as P

# ---------------- FibreSeeker 3 设备与工艺参数 ----------------
PRINTER = "FibreSeeker 3"
BED_W, BED_D, BED_H = 300.0, 300.0, 245.0

FFF_NOZZLE = 0.4          # FFF 塑料喷嘴直径
CFC_NOZZLE = 0.7          # CFC 连续纤维共挤喷嘴直径
FFF_LINE_W = 0.42         # FFF 外壁挤出线宽（Rocket Slicer Inset0/XP 实测）
CFC_LINE_W = 0.80         # CFC 连续纤维单道共挤宽度（Rocket Slicer InsetXF 实测 0.80 mm）
FFF_LH = 0.24             # FFF 标准层高（与 CFC 宏层高对齐）
CFC_LH = 0.24             # CFC 标准宏观层高（sample_rocket.gcode 实测）

# 连续纤维 DFM 规则（对齐 FibreSeeker 3 双圈塑料外壁 2×0.42=0.84 mm + 58 mm 切刀）
W_MIN_CFC = 3.28          # 单圈闭环最小可切杆宽：2*(2*0.42) + 2*0.80 = 3.28 mm
W_REC_2LOOP = 4.88        # 双圈螺旋闭环主承力杆宽：2*(2*0.42) + 4*0.80 = 4.88 mm
R_MIN_CFC = 2.0           # 连续纤维平滑转弯最小内倒圆半径
L_MIN_CFC = 68.0          # 最小可切连续纤维轨道长度（锚定6.6 + 张紧2.0 + 泄力2.0 + 切后57.2 ≈ 68 mm）

# ---------------- 材料参数 ----------------
# 纯塑基体（PETG，层间模量按 KZ=0.5 折减）
PETG_MAT = dict(
    name="PETG",
    E=2500.0,
    nu=0.35,
    kz=0.50,
    rho=1.27,             # g/cm³（Rocket Slicer 实测）
)

# 连续碳纤维共挤复合道（X-CCF 1K + PETG，体积分数 ~60%）
# 实测 coupon 均值 E1 = 82 GPa, σ1t = 859 MPa；设计取保守折减（考虑孔隙率与铺层波动）
CFC_MAT = dict(
    name="X-CCF+PETG",
    E1=65000.0,           # 纤维轴向（设计保守值；datasheet 82000 MPa）
    E2=3000.0,            # 面内横向
    E3=1500.0,            # Z 向层间（由热塑性基体和层间结合决定）
    G12=1300.0,           # 面内剪切
    G13=700.0,            # 层间剪切 1-3
    G23=700.0,            # 层间剪切 2-3
    nu12=0.30,            # 主泊松比 ν12（ε2 = -ν12 ε1）
    nu13=0.30,
    nu23=0.35,
    rho=1.45,             # 复合道等效密度 g/cm³（含共挤基体）
    xccf_g_per_m=0.102,   # 1K X-CCF 预浸碳丝线密度 g/m（Rocket Slicer LinearDensity=102.0）
    # 强度极限（MPa，保守设计值，用于 Tsai-Wu 与安全裕度校核）
    S1_T=700.0,           # 纤维轴向拉伸（datasheet 859 MPa）
    S1_C=400.0,           # 纤维轴向压缩
    S2_T=35.0,            # 面内横向拉伸
    S2_C=55.0,            # 面内横向压缩
    S3_T=18.0,            # Z 向层间拉伸
    S3_C=45.0,            # Z 向层间压缩
    S12=25.0,             # 面内剪切
    S13=18.0,             # 层间剪切
    S23=18.0,
)

# ---------------- 纤薄化产品尺寸（保持现有插指+U形卡子接口截面不变，整数倍对齐 0.24 mm 实机层高） ----------------
T_CF = 9.60               # 支撑新厚度 = 40 × 0.24 mm（较 PETG 15.0 mm 减薄 36%）
N_LAYERS_SUP = int(round(T_CF / CFC_LH))    # 40 层
SPACING_CF = P.SPACING                      # 两支撑中心距仍为 220.0 mm
HALF_CF = (SPACING_CF - T_CF) / 2.0         # 支撑内侧面 X = ±105.2 mm
L_CF = 2.0 * HALF_CF                        # 两支撑内侧面间距 = 210.4 mm

# 面板与后横梁端头取 15.84 mm (= 66 × 0.24 mm，配合 16.4 mm 方槽单边留 0.28 mm 裕量)，跨中减薄为连续纤维桁架
H_LINK_JOINT = 15.84      # 66 × 0.24 mm
H_PANEL_CF = 5.28         # 面板跨中主体高度 = 22 × 0.24 mm（2 cap + 6 CFC + 6 芯层 + 6 CFC + 2 cap）
H_BEAM_CF = 7.68          # 后横梁跨中主体高度 = 32 × 0.24 mm（2 cap + 6 CFC + 16 芯层 + 6 CFC + 2 cap）

# 插指轴向位置随支撑厚度 T_CF 同步缩放（保持截面径向尺寸与 U 形卡子 100% 不变）
NOTCH_U0_CF = round(T_CF - 0.2, 4)                          # 9.4 mm
NOTCH_U1_CF = round(T_CF + P.CLIP_T + P.CLIP_PLAY, 4)       # 14.8 mm
FING_LEN_CF = round(NOTCH_U1_CF + 3.8, 4)                   # 18.6 mm
ROOT_BAND_CF = 3.0                                          # 台肩固定带厚度

# 支撑接口夹头加宽至 3.6 mm（≥ 3.28 mm，容纳双圈外墙 + 至少 1 圈 0.80 mm 连续碳纤闭环）
CLAMP_WALL_CF = 3.6
CLAMP_U0_CF = P.CLAMP_U0                                    # 12.0 mm
KEEP_U0_CF = P.KEEP_U0                                      # 10.8 mm

# 默认夹芯铺层方案（0.24 mm 层高）
SUP_CFC_CAP = 3           # 底/顶纯塑封表面层数（3 层 = 0.72 mm）
SUP_CFC_SKIN = 9          # 底/顶各 9 层 CFC（2.16 mm + 2.16 mm = 18 层 CFC / 40 层）
SUP_CORE_INFILL = 0.65    # 支撑中段 16 层纯 PETG 芯层：2 圈实心外壁 + 65% 芯（接口夹头 100% 实心）
PANEL_CFC_CAP = 2
PANEL_CFC_SKIN = 6        # 面板跨中 22 层内底/顶各 6 层 CFC（共 12 层 CFC + 端头顶 6 层）
PANEL_CORE_INFILL = 0.35  # 面板中段纯 PETG 芯层填充率（2 圈实心壁 + 35% 芯，端头插指/台肩 100% 实心）
BEAM_CFC_CAP = 2
BEAM_CFC_SKIN = 6         # 后横梁跨中 32 层内底/顶各 6 层 CFC（共 12 层 CFC + 台阶/端头增强）
BEAM_CORE_INFILL = 0.40   # 后横梁中段纯 PETG 芯层填充率（2 圈实心壁 + 40% 芯，端头插指/台肩 100% 实心）


def sandwich_layers(n_layers, n_cap=1, n_skin=5):
    """返回长度为 n_layers 的布尔数组：True 表示该宏观层启用 CFC 连续纤维环，False 为纯 PETG 层。"""
    arr = np.zeros(int(n_layers), dtype=bool)
    if n_layers <= 2 * n_cap:
        return arr
    lo0, lo1 = n_cap, min(n_layers // 2, n_cap + n_skin)
    hi0, hi1 = max(n_layers // 2, n_layers - n_cap - n_skin), n_layers - n_cap
    arr[lo0:lo1] = True
    arr[hi0:hi1] = True
    return arr


def cf_clip_end(sx, half=HALF_CF, yc=0.0):
    """与 params.clip_end 截面完全一致，仅按 T_CF 同步插指长度与卡子缺口轴向位置。"""
    def T_(u, y):
        return (sx * (half + u), yc + y)

    def B(u0, u1, y0, y1):
        return Polygon([T_(u0, y0), T_(u1, y0), T_(u1, y1), T_(u0, y1)])

    parts, cuts = [], []
    for sy in (1, -1):
        y0, y1 = sorted([sy * P.FING_IN, sy * (P.TENON_H / 2)])
        parts.append(B(-1.0, FING_LEN_CF, y0, y1))
        n0, n1 = sorted([sy * P.NECK_Y, sy * (P.TENON_H / 2 + 1.0)])
        c = B(NOTCH_U0_CF, NOTCH_U1_CF, n0, n1)
        cuts.append(c.buffer(-P.NOTCH_R, quad_segs=8).buffer(P.NOTCH_R, quad_segs=8) if P.NOTCH_R > 0 else c)
    cuts.append(B(-0.5, FING_LEN_CF + 1.0, -P.FING_IN, P.FING_IN))
    return parts, cuts


def cf_joint_clamps(j):
    """支撑方槽两端夹头（宽度 CLAMP_WALL_CF = 3.2 mm 以容纳连续碳纤维环），去掉方槽。"""
    b = P.SLOT_B / 2 + CLAMP_WALL_CF
    g = shapely.union(P._uv_box(j, CLAMP_U0_CF, P.BEAM_H / 2, -b, b),
                      P._uv_box(j, -P.BEAM_H / 2, -CLAMP_U0_CF, -b, b))
    return g.difference(P.joint_slot(j))


def cf_joint_keepout(j, fill_mid=True):
    """必须留空的部分：fill_mid=True 时保留两插指口袋，两臂之间中段交给优化。"""
    return P.joint_keepout(j, fill_mid=fill_mid)


def petg_D(mat=PETG_MAT):
    """纯塑基体横观各向同性 6×6 弹性矩阵（Voigt 顺序：xx, yy, zz, xy, yz, zx）。"""
    E, nu, kz = mat["E"], mat["nu"], mat["kz"]
    G = E / (2.0 * (1.0 + nu))
    S = np.zeros((6, 6), dtype=np.float64)
    S[0, 0] = S[1, 1] = 1.0 / E
    S[0, 1] = S[1, 0] = -nu / E
    S[0, 2] = S[2, 0] = S[1, 2] = S[2, 1] = -nu / E
    S[2, 2] = 1.0 / (kz * E)
    S[3, 3] = 1.0 / G
    S[4, 4] = S[5, 5] = 1.0 / (kz * G)
    D = np.linalg.inv(S)
    assert np.all(np.linalg.eigvalsh(D) > 0)
    return D


def ortho_D_local(mat=CFC_MAT):
    """连续纤维共挤材料在局部坐标系 (1=纤维轴向, 2=面内横向, 3=Z层叠方向) 的 6×6 弹性矩阵（Voigt: 11,22,33,12,23,31）。"""
    E1, E2, E3 = mat["E1"], mat["E2"], mat["E3"]
    G12, G13, G23 = mat["G12"], mat["G13"], mat["G23"]
    nu12, nu13, nu23 = mat["nu12"], mat["nu13"], mat["nu23"]
    S = np.zeros((6, 6), dtype=np.float64)
    S[0, 0] = 1.0 / E1
    S[1, 1] = 1.0 / E2
    S[2, 2] = 1.0 / E3
    S[0, 1] = S[1, 0] = -nu12 / E1
    S[0, 2] = S[2, 0] = -nu13 / E1
    S[1, 2] = S[2, 1] = -nu23 / E2
    S[3, 3] = 1.0 / G12
    S[4, 4] = 1.0 / G23
    S[5, 5] = 1.0 / G13
    D = np.linalg.inv(S)
    assert np.all(np.linalg.eigvalsh(D) > 0), "正交各向异性柔度矩阵非正定"
    return D


def ortho_D2d_local(mat=CFC_MAT):
    """连续纤维局部 2D 平面应力弹性矩阵 Q_local (3×3: 11, 22, 12)。"""
    E1, E2, G12, nu12 = mat["E1"], mat["E2"], mat["G12"], mat["nu12"]
    nu21 = nu12 * (E2 / E1)
    den = 1.0 - nu12 * nu21
    return np.array([
        [E1 / den, nu12 * E2 / den, 0.0],
        [nu12 * E2 / den, E2 / den, 0.0],
        [0.0, 0.0, G12],
    ], dtype=np.float64)


# ---------------- FibreSeeker 3 / Rocket Slicer v1.4.1 实机 G-code 标定规范 ----------------
# 由实切标定样本 (sample_rocket.gcode ; SESSION JSON 与逐行轨迹) 精确解出：
ROCKET_SPEC = dict(
    printer="FibreSeeker 3",
    bed_size=(305.0, 305.0, 245.0),
    bed_center=(152.5, 152.5),
    # 实机层高与线宽（mm）
    first_lh=0.20,
    lh=0.24,
    first_fiber_lh=0.20,
    fff_wall_w=0.42,
    fff_solid_w=0.40,
    fff_infill_w=0.45,
    fff_skirt_w=0.54,
    cfc_w=0.80,                     # InsetXFEWMM = 0.80 mm (连续碳纤真实共挤道宽)
    outer_walls=2,                  # 标定件外墙（Inset0 + InsetXP）实效塑料墙厚 ~0.84–1.0 mm
    inner_retaining_walls=1,        # 碳纤内侧挡墙 1 圈 (0.42 mm)
    w_min_1loop=3.28,               # 2*(2*0.42) + 2*0.80 = 3.28 mm
    w_min_2loop=4.88,               # 2*(2*0.42) + 4*0.80 = 4.88 mm
    # 相对挤出率（M83，1.75 mm 丝，对应 0.24 mm 标准层高；首层 0.20 mm 按比例缩放）
    e_wall_per_mm=0.03309177,
    e_solid_per_mm=0.03477303,
    e_infill_per_mm=0.03976205,
    e_skirt_per_mm=0.04959881,
    v_per_mm=0.04753293,
    v_per_mm_first_fiber=0.052,
    v_per_mm_prime=0.070,
    v_after_cut_mult=0.7225,        # FiberAfterCutExtrusionMultP = 0.7225（M2800 切纤后只挤 V 且降为 0.7225 倍）
    u_per_mm=1.0,                   # X-CCF 进丝与路径弧长 1:1
    xccf_g_per_m=0.102,             # LinearDensity = 102.0 (X-CCF 1K 0.102 g/m)
    petg_rho=1.27,
    # 切刀与纤维起止段控制（mm）
    cut_distance=58.0,
    post_cut_len=57.0,              # M2800 + 0.2 mm G0 微进后精确铺完剩余 57.0 mm 自由碳纤
    post_cut_micro_advance=0.20,
    fiber_restart_len=55.0,         # FiberRestartLength = 55.0 mm (U55 预送丝)
    min_track_len=68.0,             # 最小可切双圈螺旋连续轨道总长 (anchor 6.6 + tension 2.0 + release 2.0 + post_cut 57.0)
    anchor_len_0=0.60,
    anchor_len_1=6.00,
    tension_len=2.00,
    tension_u_mult=0.50,
    release_u_mult=1.50,
    nozzle_contact_r=0.60,          # NozzleContactRadius = 0.60 mm（喷嘴内孔圆角转向切向补偿）
    iron_len=7.40,                  # 终点 V-1 后沿切向无挤出熨平 7.40 mm
    z_hop_fiber=1.0,
    z_hop_plastic=0.4,
    z_lift_toolchange=5.0,
    # 温度与冷却（°C, PWM 0..255）
    t_plastic=250,
    t_plastic_wait=120,
    t_fiber=270,
    t_fiber_wait=150,
    t_bed=75,
    # 进给速度（mm/min）
    f_travel=30000,
    f_z=600,
    f_wall_outer=9000,
    f_wall_inner=12000,
    f_solid=9000,
    f_infill=12000,
    f_fiber_anchor=240,
    f_fiber_straight=1800,
    f_fiber_curve=120,
    f_fiber_post_straight=480,
    f_fiber_post_curve=120,
    f_fiber_iron=300,
    f_u_restart=1500,
    f_v_retract=600,
    f_e_retract=1200,
)
