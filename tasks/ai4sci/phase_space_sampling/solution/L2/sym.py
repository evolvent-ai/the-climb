"""Exact symmetries of gg -> t tb + 4g in Chili (t-channel) random-number space (Pepper src/t_channel_kernel.h).
Verified against Pepper weights to 1e-13 in the pilot (relative differences), see solution/reference.md.

原始中文注释保留如下：

随机数布局（nout_skip=1：粒子 2=t 为平衡粒子；pass 0 生成 4 个胶子，pass 1 生成 tb）：
    dims 0-2, 3-5, 6-8, 9-11 : 胶子 k=1..4 的 (r_pT, r_y, r_φ)
    dims 12,13,14            : tb 的 (r_xr, r_y, r_φ)
    dim 15                   : yv（t 的快度变量）
运动学：pt2 = 1/(1/pt2min + r(1/pt2max - 1/pt2min))（α=2 的 PeakedDist）；y = -yb + 2 yb r，yb = acosh(sqrt(S/4/pt2))；
        φ_k = 2π r_φ + ref_k，ref_k = phi(p_1+...+p_{k-1})（第一个胶子 ref = -π/2，Vec4::phi 对零矢量的约定）。
对称性：
    rotate: dim 2 平移 δ（整体旋转）
    zflip : dims {1,4,7,10,13,15} r -> 1-r，helicity 取补 h -> 255-h
    permute: 胶子动量置换 π + helicity 位 4..7 置换；需重算相对 φ。
"""
import itertools, math, torch

S_CMS = 13000.0 ** 2
PT_MIN = 20.0
PT2MIN, PT2MAX = PT_MIN ** 2, S_CMS / 4
GLUON_DIMS = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]]
Y_DIMS = [1, 4, 7, 10, 13, 15]

def _phi(px, py):
    z = (px == 0) & (py == 0)
    return torch.where(z, torch.full_like(px, -math.pi / 2), torch.atan2(py, px))

def gluon_kin(y):
    """返回 4 个胶子的 (pt, rap, phi_abs) 各 (B,4)，以及 psum 的 φ 序列。"""
    B = y.shape[0]
    pt = torch.empty(B, 4, dtype=y.dtype, device=y.device); rap = torch.empty_like(pt); phi = torch.empty_like(pt)
    psx = torch.zeros(B, dtype=y.dtype, device=y.device); psy = torch.zeros_like(psx)
    for k in range(4):
        r_pt, r_y, r_phi = y[:, GLUON_DIMS[k][0]], y[:, GLUON_DIMS[k][1]], y[:, GLUON_DIMS[k][2]]
        pt2 = 1.0 / (1.0 / PT2MIN + r_pt * (1.0 / PT2MAX - 1.0 / PT2MIN))
        yb = torch.acosh(torch.sqrt(S_CMS / 4 / pt2).clamp_min(1.0))
        rap[:, k] = -yb + 2 * yb * r_y
        ref = _phi(psx, psy)
        phi[:, k] = 2 * math.pi * r_phi + ref
        pt[:, k] = torch.sqrt(pt2)
        psx = psx + pt[:, k] * torch.cos(phi[:, k]); psy = psy + pt[:, k] * torch.sin(phi[:, k])
    return pt, rap, phi

def gluon_rns(pt, rap, phi):
    """gluon_kin 的逆：从 (pt, rap, phi_abs) 回到随机数块（B,4,3）。"""
    B = pt.shape[0]
    out = torch.empty(B, 4, 3, dtype=pt.dtype, device=pt.device)
    psx = torch.zeros(B, dtype=pt.dtype, device=pt.device); psy = torch.zeros_like(psx)
    for k in range(4):
        pt2 = pt[:, k] ** 2
        out[:, k, 0] = (1.0 / pt2 - 1.0 / PT2MIN) / (1.0 / PT2MAX - 1.0 / PT2MIN)
        yb = torch.acosh(torch.sqrt(S_CMS / 4 / pt2).clamp_min(1.0))
        out[:, k, 1] = (rap[:, k] + yb) / (2 * yb)
        ref = _phi(psx, psy)
        out[:, k, 2] = torch.remainder((phi[:, k] - ref) / (2 * math.pi), 1.0)
        psx = psx + pt[:, k] * torch.cos(phi[:, k]); psy = psy + pt[:, k] * torch.sin(phi[:, k])
    return out

def rotate(y, delta):
    y2 = y.clone(); y2[:, 2] = torch.remainder(y[:, 2] + delta, 1.0); return y2

def zflip(y, h):
    y2 = y.clone(); y2[:, Y_DIMS] = 1.0 - y[:, Y_DIMS]; return y2, 255 - h

def permute_gluons(y, h, perm):
    """perm: (B,4) long，新位置 k 放原来的胶子 perm[k]。helicity 位 4+k <- 位 4+perm[k]。"""
    pt, rap, phi = gluon_kin(y)
    pt2 = torch.gather(pt, 1, perm); rap2 = torch.gather(rap, 1, perm); phi2 = torch.gather(phi, 1, perm)
    blocks = gluon_rns(pt2, rap2, phi2)
    y2 = y.clone(); y2[:, :12] = blocks.reshape(-1, 12)
    bits = torch.stack([(h >> (4 + k)) & 1 for k in range(4)], 1)          # (B,4)
    bits2 = torch.gather(bits, 1, perm)
    h2 = (h & 0b00001111) | (bits2[:, 0] << 4) | (bits2[:, 1] << 5) | (bits2[:, 2] << 6) | (bits2[:, 3] << 7)
    return y2, h2

def random_perm(B, device, generator=None):
    return torch.argsort(torch.rand(B, 4, device=device, generator=generator), dim=1)

def random_symmetry(y, h, generator=None):
    """随机群元：旋转 δ~U、z 反射 1/2、随机胶子置换。y float64 (B,16)，h long (B,)。"""
    B, dev = y.shape[0], y.device
    y = rotate(y, torch.rand(B, dtype=y.dtype, device=dev, generator=generator))
    flip = torch.rand(B, device=dev, generator=generator) < 0.5
    yf, hf = zflip(y, h)
    y = torch.where(flip.unsqueeze(1), yf, y); h = torch.where(flip, hf, h)
    return permute_gluons(y, h, random_perm(B, dev, generator))


# ---------------------------------------------------------------- 训练增广 + p(h) 对称化
def swapbits01(h):
    b0 = h & 1; b1 = (h >> 1) & 1
    return (h & ~3) | (b1) | (b0 << 1)

def augment(y, h, mode: str):
    """在 y 空间对训练 batch 做精确对称变换（sym.py 已用 Pepper 验证）。y (B,16) float64, h (B,) long。
    mode 由 '+' 连接：rot（整体旋转）, flip（z 反射 + 交换位 0,1）, comp（helicity 取补）, perm（胶子置换 + 位 4..7）。"""
    if mode == 'none':
        return y, h
    parts = set(mode.split('+')); B, dev = y.shape[0], y.device
    if 'rot' in parts:
        y = rotate(y, torch.rand(B, dtype=y.dtype, device=dev))
    if 'flip' in parts:
        m = torch.rand(B, device=dev) < 0.5
        yf, _ = zflip(y, h); hf = swapbits01(h)
        y = torch.where(m.unsqueeze(1), yf, y); h = torch.where(m, hf, h)
    if 'comp' in parts:
        m = torch.rand(B, device=dev) < 0.5
        h = torch.where(m, 255 - h, h)
    if 'perm' in parts:
        y, h = permute_gluons(y, h, random_perm(B, dev))
    return y, h

# 群轨道上的 p(h) 对称化（估计噪声 ↓）
def symmetrize_p(p: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == 'none':
        return p
    parts = set(mode.split('+'))
    hs = torch.arange(256, device=p.device)
    imgs = [hs]
    if 'perm' in parts:
        new = []
        for img in imgs:
            bits = [(img >> (4 + k)) & 1 for k in range(4)]
            for pm in itertools.permutations(range(4)):
                h2 = (img & 0b1111) | (bits[pm[0]] << 4) | (bits[pm[1]] << 5) | (bits[pm[2]] << 6) | (bits[pm[3]] << 7)
                new.append(h2)
        imgs = new
    if 'flip' in parts:
        imgs = imgs + [swapbits01(i) for i in imgs]
    if 'comp' in parts:
        imgs = imgs + [255 - i for i in imgs]
    q = torch.zeros_like(p)
    for img in imgs:
        q = q + p[img]
    return q / len(imgs)
