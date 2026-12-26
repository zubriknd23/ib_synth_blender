import os
import random
import bpy
import numpy as np

SUPPORTED_BG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
SUSPICIOUS_KEYWORDS = ("pistol", "gun", "weapon", "knife", "usb", "flash", "camera", "recorder", "dict")

def list_backgrounds(bg_dir):
    if not bg_dir or not os.path.isdir(bg_dir):
        return []
    return sorted(
        os.path.join(bg_dir, f)
        for f in os.listdir(bg_dir)
        if f.lower().endswith(SUPPORTED_BG_EXTS)
    )

def find_suspicious_backgrounds(bg_files):
    flagged = []
    for p in bg_files:
        name = os.path.basename(p).lower()
        if any(kw in name for kw in SUSPICIOUS_KEYWORDS):
            flagged.append(os.path.basename(p))
    return flagged

def _bilinear_resize(img_hwc, out_h, out_w):
    in_h, in_w, _ = img_hwc.shape
    if in_h == out_h and in_w == out_w:
        return img_hwc.copy()

    y = np.linspace(0, in_h - 1, out_h, dtype=np.float32)
    x = np.linspace(0, in_w - 1, out_w, dtype=np.float32)

    y0 = np.floor(y).astype(np.int32)
    x0 = np.floor(x).astype(np.int32)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)

    wy = (y - y0)[:, None, None]
    wx = (x - x0)[None, :, None]

    top = img_hwc[y0][:, x0] * (1.0 - wx) + img_hwc[y0][:, x1] * wx
    bot = img_hwc[y1][:, x0] * (1.0 - wx) + img_hwc[y1][:, x1] * wx
    return top * (1.0 - wy) + bot * wy

def _random_aspect_crop(img_hwc, target_h, target_w):
    h, w, _ = img_hwc.shape
    target_ratio = target_w / float(target_h)
    src_ratio = w / float(h)

    if src_ratio > target_ratio:
        max_crop_h = h
        max_crop_w = int(round(h * target_ratio))
    else:
        max_crop_w = w
        max_crop_h = int(round(w / target_ratio))

    zoom = random.uniform(0.70, 1.0)
    crop_h = max(32, min(h, int(round(max_crop_h * zoom))))
    crop_w = max(32, min(w, int(round(max_crop_w * zoom))))

    y0 = random.randint(0, max(0, h - crop_h))
    x0 = random.randint(0, max(0, w - crop_w))
    cropped = img_hwc[y0 : y0 + crop_h, x0 : x0 + crop_w, :]

    if random.random() < 0.5:
        cropped = cropped[:, ::-1, :]

    return _bilinear_resize(cropped, target_h, target_w)

def _box_blur_2d(arr, radius, passes=2):
    if radius <= 0:
        return arr
    out = arr.astype(np.float32)
    k = 2 * radius + 1
    for _ in range(passes):
        pad_x = np.pad(out, ((0, 0), (radius, radius)), mode="edge")
        cs_x = np.cumsum(pad_x, axis=1, dtype=np.float32)
        cs_x = np.pad(cs_x, ((0, 0), (1, 0)), mode="constant")
        out = (cs_x[:, k:] - cs_x[:, :-k]) / float(k)

        pad_y = np.pad(out, ((radius, radius), (0, 0)), mode="edge")
        cs_y = np.cumsum(pad_y, axis=0, dtype=np.float32)
        cs_y = np.pad(cs_y, ((1, 0), (0, 0)), mode="constant")
        out = (cs_y[k:, :] - cs_y[:-k, :]) / float(k)
    return out

def composite_arrays(fg_rgba, bg_rgb_raw):
    h, w, _ = fg_rgba.shape
    bg = _random_aspect_crop(bg_rgb_raw, h, w).astype(np.float32)

    alpha = np.clip(fg_rgba[:, :, 3], 0.0, 1.0)
    fg_rgb = np.clip(fg_rgba[:, :, :3], 0.0, 1.0)

    if np.any(alpha > 0.2):
        bg_luma = float(np.mean(bg))
        fg_luma = float(np.mean(fg_rgb[alpha > 0.2]))
        if fg_luma > 0.03:
            target_gain = np.clip((bg_luma + 0.14) / (fg_luma + 0.14), 0.78, 1.25)
            gain = 0.60 + 0.40 * target_gain
            fg_rgb = np.clip(fg_rgb * gain, 0.0, 1.0)

    if np.any(alpha > 0.05):
        dx = random.randint(-7, 7)
        dy = random.randint(-7, 7)
        shifted = np.roll(alpha, shift=(dy, dx), axis=(0, 1))
        if dy > 0:
            shifted[:dy, :] = 0.0
        elif dy < 0:
            shifted[dy:, :] = 0.0
        if dx > 0:
            shifted[:, :dx] = 0.0
        elif dx < 0:
            shifted[:, dx:] = 0.0

        blur_r = random.randint(3, 7)
        shadow_mask = _box_blur_2d(shifted, blur_r, passes=2)
        shadow_strength = random.uniform(0.18, 0.36)
        bg = bg * (1.0 - shadow_strength * shadow_mask[:, :, None])

        soft_edge = _box_blur_2d(alpha, radius=1, passes=1)
        alpha = np.minimum(alpha, 0.65 * alpha + 0.35 * soft_edge)

    a3 = alpha[:, :, None]
    comp = fg_rgb * a3 + bg * (1.0 - a3)

    noise_sigma = random.uniform(0.003, 0.009)
    comp = comp + np.random.normal(0.0, noise_sigma, size=comp.shape).astype(np.float32)
    return np.clip(comp, 0.0, 1.0)

def composite_on_real_background(fg_png_path, bg_path, out_img_path, file_format="JPEG"):
    fg_img = bpy.data.images.load(fg_png_path, check_existing=False)
    bg_img = bpy.data.images.load(bg_path, check_existing=False)
    out_img = None

    try:
        fw, fh = fg_img.size[0], fg_img.size[1]
        bw, bh = bg_img.size[0], bg_img.size[1]

        fg_buf = np.empty(fw * fh * 4, dtype=np.float32)
        fg_img.pixels.foreach_get(fg_buf)
        fg_rgba = fg_buf.reshape((fh, fw, 4))

        bg_buf = np.empty(bw * bh * 4, dtype=np.float32)
        bg_img.pixels.foreach_get(bg_buf)
        bg_rgb = bg_buf.reshape((bh, bw, 4))[:, :, :3]

        comp_rgb = composite_arrays(fg_rgba, bg_rgb)

        out_rgba = np.ones((fh, fw, 4), dtype=np.float32)
        out_rgba[:, :, :3] = comp_rgb

        out_img = bpy.data.images.new("CompositedOutput", width=fw, height=fh, alpha=False)
        out_img.pixels.foreach_set(out_rgba.ravel())
        out_img.filepath_raw = out_img_path
        out_img.file_format = file_format
        out_img.save()
    finally:
        if out_img is not None:
            bpy.data.images.remove(out_img)
        bpy.data.images.remove(fg_img)
        bpy.data.images.remove(bg_img)