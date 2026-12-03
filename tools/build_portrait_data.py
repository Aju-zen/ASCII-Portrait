import os
import json
import math
from collections import deque
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_PATH = os.path.join(REPO_ROOT, 'Portrait.png')
OUT_JS = os.path.join(REPO_ROOT, 'portrait-data.js')
SCRATCH_DIR = os.environ.get('PORTRAIT_SCRATCH_DIR', os.path.join(REPO_ROOT, 'tools', '_preview'))

COLS = 220
ROWS = 92
W, H = 1024, 576
CW = W / COLS
CH = H / ROWS
PORTRAIT_OX = 150

# Region IDs
R_HAIR = 1
R_FACE = 2
R_EYE_L = 3
R_EYE_R = 4
R_BINDI = 5
R_HAND = 6
R_BODY = 7


def point_in_poly(x, y, poly):
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-9) + xi):
            inside = not inside
        j = i
    return inside


def dist_to_poly_edges(x, y, poly):
    min_d = 1e9
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy
        if l2 < 1e-9:
            d = math.hypot(x - x1, y - y1)
        else:
            t = max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / l2))
            d = math.hypot(x - (x1 + t * dx), y - (y1 + t * dy))
        if d < min_d:
            min_d = d
    return min_d


# Polygons traced from Portrait.png centered at PORTRAIT_OX=150 on 1024x576
FACE_POLY = [
    (372, 165), (386, 138), (420, 122), (465, 118), (504, 108),
    (528, 122), (546, 150), (566, 180), (582, 192), (598, 178),
    (618, 182), (618, 228), (602, 260), (582, 268), (574, 290),
    (565, 332), (582, 395), (545, 470), (495, 518), (448, 465),
    (424, 405), (416, 362), (402, 320), (390, 315), (368, 292),
    (350, 260), (352, 245), (370, 246), (366, 205),
]

HAND_POLY = [
    (582, 274), (612, 276), (638, 304), (656, 345), (664, 392),
    (680, 412), (702, 430), (718, 465), (735, 525), (752, 576),
    (622, 576), (610, 515), (596, 458), (594, 415), (572, 370),
    (564, 332), (576, 295),
]

# Eye definitions (almond apertures) on 1024x576
EYE_L = {'cx': 422.0, 'cy': 225.0, 'rx': 25.0, 'ry': 10.5, 'tilt': -0.17}
EYE_R = {'cx': 522.0, 'cy': 204.5, 'rx': 26.0, 'ry': 11.5, 'tilt': -0.19}


def eye_local_coords(x, y, eye):
    dx = x - eye['cx']
    dy = y - eye['cy']
    ct, st = math.cos(eye['tilt']), math.sin(eye['tilt'])
    rx_p = dx * ct + dy * st
    ry_p = -dx * st + dy * ct
    u = rx_p / eye['rx']
    v = ry_p / eye['ry']
    if abs(u) >= 1.0:
        return None
    max_v = (1.0 - u * u) ** 0.70
    if abs(v) <= max_v:
        return (u, v / (max_v + 1e-6), max_v)
    return None


def remove_studio_background(rgb_canvas):
    """Flood-fill neutral studio grey background from image borders and feather edge fringe."""
    arr = np.array(rgb_canvas, dtype=np.float32)
    bg_ref = np.median(np.vstack([arr[0, :, :], arr[:, 0, :], arr[:, -1, :]]), axis=0)
    dist = np.linalg.norm(arr - bg_ref, axis=2)

    bg_mask = np.zeros((H, W), dtype=bool)
    q = deque()
    for x in range(W):
        if dist[0, x] < 14.5:
            bg_mask[0, x] = True
            q.append((0, x))
    for y in range(H):
        if dist[y, 0] < 14.5 and not bg_mask[y, 0]:
            bg_mask[y, 0] = True
            q.append((y, 0))
        if dist[y, W - 1] < 14.5 and not bg_mask[y, W - 1]:
            bg_mask[y, W - 1] = True
            q.append((y, W - 1))

    while q:
        y, x = q.popleft()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < H and 0 <= nx < W and not bg_mask[ny, nx]:
                if dist[ny, nx] < 14.5:
                    bg_mask[ny, nx] = True
                    q.append((ny, nx))

    # Softly attenuate anti-aliased grey halo right along the foreground/background boundary
    bg_dilated = np.array(
        Image.fromarray(bg_mask.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(5))
    ) > 127
    edge_band = (~bg_mask) & bg_dilated

    fg_alpha = (~bg_mask).astype(np.float32)
    fg_alpha[edge_band] = np.clip((dist[edge_band] - 12.0) / 18.0, 0.0, 1.0)
    fg_alpha = np.array(
        Image.fromarray((fg_alpha * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=0.7)),
        dtype=np.float32,
    ) / 255.0
    fg_alpha[bg_mask] = 0.0

    cutout_rgb = np.clip(arr * fg_alpha[:, :, None], 0, 255).astype(np.uint8)
    return cutout_rgb, fg_alpha


def main():
    os.makedirs(SCRATCH_DIR, exist_ok=True)

    src = Image.open(IMG_PATH).convert('RGB')
    scale = H / src.height
    nw = int(round(src.width * scale))
    src_scaled = src.resize((nw, H), Image.Resampling.LANCZOS)

    bg_sample = tuple(int(v) for v in np.array(src_scaled)[5, 5])
    canvas = Image.new('RGB', (W, H), bg_sample)
    canvas.paste(src_scaled, (PORTRAIT_OX, 0))

    cutout_rgb, fg_alpha = remove_studio_background(canvas)
    cut_img = Image.fromarray(cutout_rgb)

    # Precompute region-tailored grayscale channels
    arr_f = cutout_rgb.astype(np.float32)
    lum_std = 0.299 * arr_f[:, :, 0] + 0.587 * arr_f[:, :, 1] + 0.114 * arr_f[:, :, 2]
    lum_hair = 0.25 * arr_f[:, :, 0] + 0.45 * arr_f[:, :, 1] + 0.30 * arr_f[:, :, 2]
    lum_body = 0.42 * arr_f[:, :, 0] + 0.42 * arr_f[:, :, 1] + 0.16 * arr_f[:, :, 2]

    def blur_arr(a, rad=1.35):
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        return np.array(im.filter(ImageFilter.GaussianBlur(radius=rad)), dtype=np.float32)

    sm_std = blur_arr(lum_std, 1.35)
    sm_hair = blur_arr(lum_hair, 1.15)
    sm_body = blur_arr(lum_body, 1.45)

    RAMP = " .,:;-~=+*!?#%@08&$"
    cells = []
    mask_img = cut_img.copy()
    mdraw = ImageDraw.Draw(mask_img)

    prev = Image.new('RGB', (1280, 720), (0, 0, 0))
    pdraw = ImageDraw.Draw(prev)
    font = None
    for font_path in (
        'C:/Windows/Fonts/consola.ttf',
        '/System/Library/Fonts/Menlo.ttc',
        '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',
    ):
        if os.path.exists(font_path):
            try:
                font = ImageFont.truetype(font_path, int(720 / ROWS * 1.08))
                break
            except Exception:
                pass
    if font is None:
        font = ImageFont.load_default()
    sx_p, sy_p = 1280 / COLS, 720 / ROWS

    region_counts = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0}

    for r in range(ROWS):
        y0, y1 = int(r * CH), max(int(r * CH) + 1, int((r + 1) * CH))
        cy = (r + 0.5) * CH
        for c in range(COLS):
            x0, x1 = int(c * CW), max(int(c * CW) + 1, int((c + 1) * CW))
            cx = (c + 0.5) * CW

            alpha_mean = fg_alpha[y0:y1, x0:x1].mean()

            el = eye_local_coords(cx, cy, EYE_L)
            er = eye_local_coords(cx, cy, EYE_R)

            if alpha_mean < 0.08 and el is None and er is None:
                continue

            extra = {}
            if el is not None:
                region = R_EYE_L
                extra = {'u': round(el[0], 3), 'v': round(el[1], 3), 'mv': round(el[2], 3)}
            elif er is not None:
                region = R_EYE_R
                extra = {'u': round(er[0], 3), 'v': round(er[1], 3), 'mv': round(er[2], 3)}
            elif point_in_poly(cx, cy, HAND_POLY):
                region = R_HAND
            elif point_in_poly(cx, cy, FACE_POLY):
                region = R_FACE
            elif cy < 285.0:
                region = R_HAIR
            else:
                region = R_BODY

            if region == R_HAIR:
                val_sm = sm_hair[y0:y1, x0:x1].mean()
                val_raw = lum_hair[y0:y1, x0:x1].mean()
                val_p90 = np.percentile(lum_hair[y0:y1, x0:x1], 90)
                raw_v = 0.42 * val_sm + 0.38 * val_raw + 0.20 * val_p90
                # Lift dark hair shadows subtly while keeping combed silver highlights crisp
                norm = min(1.0, max(0.0, raw_v / 215.0))
                v = (0.16 + 0.84 * (norm ** 0.70)) * 245.0 * min(1.0, alpha_mean * 1.35)
                threshold = 18.0
            elif region in (R_EYE_L, R_EYE_R):
                val_sm = sm_std[y0:y1, x0:x1].mean()
                val_raw = lum_std[y0:y1, x0:x1].mean()
                val_p90 = np.percentile(lum_std[y0:y1, x0:x1], 90)
                raw_v = 0.30 * val_sm + 0.45 * val_raw + 0.25 * val_p90
                # Preserve dark iris vs bright sclera contrast for blinking & gaze tracking
                v = min(255.0, max(0.0, (raw_v - 14.0) * 1.48))
                threshold = -1.0
            elif region in (R_FACE, R_HAND):
                val_sm = sm_std[y0:y1, x0:x1].mean()
                val_raw = lum_std[y0:y1, x0:x1].mean()
                val_p90 = np.percentile(lum_std[y0:y1, x0:x1], 90)
                raw_v = 0.45 * val_sm + 0.40 * val_raw + 0.15 * val_p90
                # Lift shadowed left-cheek midtones while softening peak highlights so facial contours stay crisp
                norm = min(1.0, max(0.0, (raw_v - 12.0) / 222.0))
                v = (norm ** 0.78) * 238.0 * min(1.0, alpha_mean * 1.25)
                threshold = 12.0
            else:
                val_sm = sm_body[y0:y1, x0:x1].mean()
                val_raw = lum_body[y0:y1, x0:x1].mean()
                val_p90 = np.percentile(lum_body[y0:y1, x0:x1], 90)
                raw_v = 0.48 * val_sm + 0.37 * val_raw + 0.15 * val_p90
                norm = min(1.0, max(0.0, raw_v / 225.0))
                v = (0.08 + 0.92 * (norm ** 0.80)) * 245.0 * min(1.0, alpha_mean * 1.3)
                threshold = 16.0

            if v < threshold:
                continue

            # Hair animation metadata: gentle breeze on short styled hair tips, anchored at scalp
            hw = 0.0
            hs = 0
            hz = 0
            if region == R_HAIR:
                d_face = dist_to_poly_edges(cx, cy, FACE_POLY)
                w_dist = min(1.0, d_face / 95.0)
                hw = max(0.05, min(0.42, 0.06 + 0.36 * (w_dist ** 0.75)))
                if cy < 115:
                    hz = 0
                    hs = int((cx - 320) / 36) % 8
                elif cx <= 475:
                    hz = 1
                    hs = int((cy - 40) / 28) % 8
                else:
                    hz = 2
                    hs = int((cy - 40) / 28) % 8

                outer_c = max(0, c - 2) if cx < 475 else min(COLS - 1, c + 2)
                ox0, ox1 = int(outer_c * CW), int((outer_c + 1) * CW)
                is_edge = 1 if fg_alpha[y0:y1, ox0:ox1].mean() < 0.25 else 0
                extra['edge'] = is_edge

            idx = 0 if v < 12 else min(len(RAMP) - 1, max(1, int((v / 255.0) ** 0.90 * (len(RAMP) - 1))))
            lum = int(min(255, 0 if v < 12 else (42 + v * 0.84)))

            if region in (R_EYE_L, R_EYE_R):
                u_int = int(round(extra['u'] * 100))
                v_int = int(round(extra['v'] * 100))
            else:
                u_int = extra.get('edge', 0)
                v_int = 0

            cells.append([c, r, idx, lum, region, int(round(hw * 100)), hs, hz, u_int, v_int])
            region_counts[region] += 1

            if idx > 0:
                pdraw.text((c * sx_p, r * sy_p), RAMP[idx], fill=(lum, lum, lum), font=font)

            colors = {
                R_HAIR: (40, 140, 255),
                R_FACE: (255, 200, 80),
                R_EYE_L: (80, 255, 110),
                R_EYE_R: (80, 255, 110),
                R_BINDI: (255, 40, 80),
                R_HAND: (230, 110, 255),
                R_BODY: (170, 170, 170),
            }
            if idx > 0 or region in (R_EYE_L, R_EYE_R):
                mdraw.rectangle([x0, y0, x0 + 3, y0 + 4], fill=colors[region])

    prev.save(os.path.join(SCRATCH_DIR, 'ascii_preview_tuned.png'))
    mask_img.save(os.path.join(SCRATCH_DIR, 'mask_preview.png'))

    payload = {
        'cols': COLS,
        'rows': ROWS,
        'srcW': W,
        'srcH': H,
        'ramp': RAMP,
        'activeWidth': 730,
        'faceCenter': [478 / W, 238 / H],
        'eyes': {
            'left': {'cx': EYE_L['cx'] / W, 'cy': EYE_L['cy'] / H, 'rx': EYE_L['rx'] / W, 'ry': EYE_L['ry'] / H},
            'right': {'cx': EYE_R['cx'] / W, 'cy': EYE_R['cy'] / H, 'rx': EYE_R['rx'] / W, 'ry': EYE_R['ry'] / H},
        },
        'cells': cells,
    }

    with open(OUT_JS, 'w', encoding='utf-8') as f:
        f.write('// Auto-generated from Portrait.png (220x92 grid)\n')
        f.write('window.PORTRAIT_DATA = ')
        json.dump(payload, f, separators=(',', ':'))
        f.write(';\n')

    print('Total cells exported:', len(cells))
    print('Region breakdown:', region_counts)
    print('JS size (KB):', round(os.path.getsize(OUT_JS) / 1024, 1))


if __name__ == '__main__':
    main()
