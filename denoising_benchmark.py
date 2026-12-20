import argparse
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


def build_synthetic_scene(w: int = 512, h: int = 384) -> np.ndarray:
    """Create a deterministic BGR test target with gradients, sharp edges, circles, text, and fine textures."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    b = 45.0 + 130.0 * (yy / max(h - 1, 1))
    g = 60.0 + 95.0 * (xx / max(w - 1, 1)) + 30.0 * (1.0 - yy / max(h - 1, 1))
    r = 165.0 - 110.0 * (xx / max(w - 1, 1)) + 35.0 * (yy / max(h - 1, 1))
    img = np.clip(np.dstack([b, g, r]), 0, 255).astype(np.uint8)

    cv2.rectangle(img, (18, 18), (188, 152), (38, 42, 54), -1)
    cv2.rectangle(img, (18, 18), (188, 152), (235, 235, 240), 2)
    cv2.putText(img, "CSE381", (32, 74), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (245, 245, 245), 3, cv2.LINE_AA)
    cv2.putText(img, "FILTER LAB", (34, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 220, 255), 2, cv2.LINE_AA)
    cv2.line(img, (32, 126), (174, 126), (90, 240, 140), 2, cv2.LINE_AA)
    cv2.line(img, (32, 136), (174, 136), (255, 160, 80), 1, cv2.LINE_AA)

    poly = np.array([[215, 28], [326, 22], [308, 152], [198, 134]], dtype=np.int32)
    cv2.fillConvexPoly(img, poly, (30, 115, 235), lineType=cv2.LINE_AA)
    cv2.polylines(img, [poly], True, (250, 250, 250), 2, cv2.LINE_AA)
    inner = np.array([[240, 56], [298, 52], [286, 124], [228, 112]], dtype=np.int32)
    cv2.fillConvexPoly(img, inner, (245, 245, 245), lineType=cv2.LINE_AA)

    sx0, sy0, sx1, sy1 = 352, 24, 492, 148
    cv2.rectangle(img, (sx0, sy0), (sx1, sy1), (32, 32, 36), -1)
    stripe_roi = img[sy0:sy1, sx0:sx1]
    sy_i, sx_i = np.indices((sy1 - sy0, sx1 - sx0))
    stripe_roi[((sx_i + sy_i) // 7) % 2 == 0] = (230, 232, 238)
    cv2.rectangle(img, (sx0, sy0), (sx1, sy1), (220, 220, 228), 2)

    cx, cy = 112, 272
    colors = [(235, 235, 240), (35, 45, 75), (85, 200, 110), (245, 210, 70), (235, 90, 80)]
    for rad, col in zip((82, 66, 50, 34, 18), colors):
        cv2.circle(img, (cx, cy), rad, col, -1, lineType=cv2.LINE_AA)
    cv2.circle(img, (cx, cy), 82, (25, 25, 30), 2, cv2.LINE_AA)

    swatches = [(40, 40, 220), (45, 190, 65), (220, 130, 35), (210, 210, 215)]
    for i, col in enumerate(swatches):
        x0 = 216 + (i % 2) * 66
        y0 = 190 + (i // 2) * 84
        cv2.rectangle(img, (x0, y0), (x0 + 56, y0 + 74), col, -1)
        cv2.rectangle(img, (x0, y0), (x0 + 56, y0 + 74), (25, 25, 28), 2)

    bx0, by0, bx1, by1 = 360, 196, 488, 324
    cb_y, cb_x = np.indices((by1 - by0, bx1 - bx0))
    cb = (((cb_y // 8) + (cb_x // 8)) % 2 == 0).astype(np.uint8)
    img[by0:by1, bx0:bx1] = np.where(cb[:, :, None] == 1, 240, 28).astype(np.uint8)
    cv2.rectangle(img, (bx0, by0), (bx1, by1), (245, 245, 245), 2)

    cv2.rectangle(img, (18, 344), (w - 18, h - 14), (28, 30, 36), -1)
    cv2.putText(
        img,
        "Gradient | Edges | Stripes | Circles | Checkerboard",
        (36, 362),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (220, 222, 228),
        1,
        cv2.LINE_AA,
    )
    return img


def resize_max_dim(image: np.ndarray, max_dim: int) -> np.ndarray:
    """Downscale image so its longest side <= max_dim."""
    h, w = image.shape[:2]
    largest = max(h, w)
    if largest <= max_dim:
        return image.copy()
    scale = max_dim / float(largest)
    return cv2.resize(
        image,
        (max(16, int(round(w * scale))), max(16, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    )


def add_gaussian_noise(img: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    noise = rng.normal(0.0, sigma, size=img.shape)
    return np.clip(np.round(img.astype(np.float64) + noise), 0, 255).astype(np.uint8)


def add_salt_pepper_noise(img: np.ndarray, amount: float, rng: np.random.Generator) -> np.ndarray:
    out = img.copy()
    r = rng.random(img.shape[:2])
    out[r < (amount / 2.0)] = 0
    out[(r >= (amount / 2.0)) & (r < amount)] = 255
    return out


def compute_psnr(ref: np.ndarray, test: np.ndarray) -> float:
    diff = ref.astype(np.float64) - test.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse < 1e-12:
        return 60.0
    return float(10.0 * np.log10((255.0 ** 2) / mse))


def compute_ssim(ref_bgr: np.ndarray, test_bgr: np.ndarray) -> float:
    """Wang et al. (2004) luminance SSIM using an 11x11 Gaussian window (sigma=1.5)."""
    x = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    y = cv2.cvtColor(test_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    mu_x = cv2.GaussianBlur(x, (11, 11), 1.5)
    mu_y = cv2.GaussianBlur(y, (11, 11), 1.5)
    mu_x_sq, mu_y_sq, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y

    sig_x_sq = np.maximum(0.0, cv2.GaussianBlur(x * x, (11, 11), 1.5) - mu_x_sq)
    sig_y_sq = np.maximum(0.0, cv2.GaussianBlur(y * y, (11, 11), 1.5) - mu_y_sq)
    sig_xy = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mu_xy

    ssim_map = ((2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)) / (
        (mu_x_sq + mu_y_sq + c1) * (sig_x_sq + sig_y_sq + c2)
    )
    return float(np.mean(ssim_map[5:-5, 5:-5]))


def compute_grad_corr(ref_bgr: np.ndarray, test_bgr: np.ndarray) -> float:
    """Pearson correlation of Sobel gradient magnitudes (edge structure fidelity)."""
    g1 = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    g2 = cv2.cvtColor(test_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    m1 = np.hypot(cv2.Sobel(g1, cv2.CV_64F, 1, 0, ksize=3), cv2.Sobel(g1, cv2.CV_64F, 0, 1, ksize=3)).ravel()
    m2 = np.hypot(cv2.Sobel(g2, cv2.CV_64F, 1, 0, ksize=3), cv2.Sobel(g2, cv2.CV_64F, 0, 1, ksize=3)).ravel()
    if float(np.std(m1)) < 1e-12 or float(np.std(m2)) < 1e-12:
        return 0.0
    return float(np.corrcoef(m1, m2)[0, 1])


def evaluate(ref: np.ndarray, cand: np.ndarray, ms: float) -> Dict[str, float]:
    return {
        "psnr": compute_psnr(ref, cand),
        "ssim": compute_ssim(ref, cand),
        "grad_corr": compute_grad_corr(ref, cand),
        "ms": ms,
    }


def run_filters(
    noisy: np.ndarray,
    box_k: int,
    gauss_k: int,
    median_k: int,
    bilat_d: int,
    bilat_sigma_color: float,
    bilat_sigma_space: float,
    nlm_h: float,
    nlm_h_color: float,
    nlm_template: int,
    nlm_search: int,
) -> Dict[str, Tuple[np.ndarray, float]]:
    specs = [
        ("Box", lambda im: cv2.blur(im, (box_k, box_k))),
        ("Gaussian", lambda im: cv2.GaussianBlur(im, (gauss_k, gauss_k), 0)),
        ("Median", lambda im: cv2.medianBlur(im, median_k)),
        ("Bilateral", lambda im: cv2.bilateralFilter(im, bilat_d, bilat_sigma_color, bilat_sigma_space)),
        ("NLM", lambda im: cv2.fastNlMeansDenoisingColored(im, None, nlm_h, nlm_h_color, nlm_template, nlm_search)),
    ]
    out: Dict[str, Tuple[np.ndarray, float]] = {}
    for name, fn in specs:
        t0 = time.perf_counter()
        res = fn(noisy)
        out[name] = (res, (time.perf_counter() - t0) * 1000.0)
    return out


def make_tile(img: np.ndarray, title: str, tile_w: int = 380, tile_h: int = 260) -> np.ndarray:
    bar_h = 30
    canvas = np.full((tile_h + bar_h, tile_w, 3), 24, dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (tile_w, bar_h), (42, 42, 42), -1)
    cv2.putText(canvas, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

    ih, iw = img.shape[:2]
    scale = min(tile_w / float(iw), tile_h / float(ih))
    nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    x0, y0 = (tile_w - nw) // 2, bar_h + (tile_h - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def render_psnr_bar_tile(
    title: str, items: List[Tuple[str, float]], tile_w: int = 380, tile_h: int = 260
) -> np.ndarray:
    bar_h = 30
    canvas = np.full((tile_h + bar_h, tile_w, 3), 20, dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (tile_w, bar_h), (42, 42, 42), -1)
    cv2.putText(canvas, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

    x0, x1 = 80, tile_w - 60
    y0, y1 = bar_h + 20, bar_h + tile_h - 18
    pw, ph = x1 - x0, y1 - y0
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (28, 28, 34), -1)

    max_val = max(max(v for _, v in items), 1.0) * 1.08
    best_name = max(items[1:], key=lambda kv: kv[1])[0]
    row_h = ph / float(len(items))

    for i, (name, val) in enumerate(items):
        cy_top = int(round(y0 + i * row_h + row_h * 0.20))
        cy_bot = int(round(y0 + (i + 1) * row_h - row_h * 0.20))
        bw = int(round((val / max_val) * (pw - 4)))
        if name == "Noisy":
            col = (120, 120, 130)
        elif name == best_name:
            col = (90, 235, 115)
        else:
            col = (225, 165, 65)

        cv2.rectangle(canvas, (x0, cy_top), (x0 + max(bw, 2), cy_bot), col, -1)
        cv2.putText(
            canvas, name, (8, (cy_top + cy_bot) // 2 + 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 220, 228), 1, cv2.LINE_AA
        )
        cv2.putText(
            canvas, f"{val:.1f} dB", (x0 + max(bw, 2) + 6, (cy_top + cy_bot) // 2 + 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.37, (240, 240, 245), 1, cv2.LINE_AA
        )

    cv2.rectangle(canvas, (x0, y0), (x1, y1), (110, 110, 120), 1)
    return canvas


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark Box, Gaussian, Median, Bilateral, and Non-Local Means denoising."
    )
    parser.add_argument("--image", help="Optional input image path (defaults to synthetic 512x384 target).")
    parser.add_argument("--max-dim", type=int, default=640, help="Max side when loading --image (px).")
    parser.add_argument("--out-dir", default="outputs", help="Folder for saved output panel.")
    parser.add_argument("--seed", type=int, default=42, help="NumPy RNG seed for reproducible noise.")
    parser.add_argument("--gauss-sigma", type=float, default=22.0, help="Additive Gaussian noise std dev.")
    parser.add_argument("--sp-amount", type=float, default=0.06, help="Salt-and-pepper fraction in (0, 1).")
    parser.add_argument("--box-k", type=int, default=5, help="Box kernel size (>= 1).")
    parser.add_argument("--gauss-k", type=int, default=5, help="Odd Gaussian kernel size (>= 1).")
    parser.add_argument("--median-k", type=int, default=5, help="Odd Median kernel size (>= 3).")
    parser.add_argument("--bilat-d", type=int, default=9, help="Bilateral neighborhood diameter (>= 1).")
    parser.add_argument("--bilat-sigma-color", type=float, default=75.0, help="Bilateral sigmaColor (> 0).")
    parser.add_argument("--bilat-sigma-space", type=float, default=75.0, help="Bilateral sigmaSpace (> 0).")
    parser.add_argument("--nlm-h", type=float, default=10.0, help="NLM luminance strength h (> 0).")
    parser.add_argument("--nlm-h-color", type=float, default=10.0, help="NLM chroma strength hColor (> 0).")
    parser.add_argument("--nlm-template", type=int, default=7, help="Odd NLM templateWindowSize (>= 1).")
    parser.add_argument("--nlm-search", type=int, default=21, help="Odd NLM searchWindowSize (>= 1).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_dim < 32:
        raise ValueError("--max-dim must be >= 32.")
    if args.gauss_sigma <= 0 or not (0.0 < args.sp_amount < 1.0):
        raise ValueError("Require --gauss-sigma > 0 and 0 < --sp-amount < 1.")
    if args.box_k < 1 or args.gauss_k < 1 or args.gauss_k % 2 == 0:
        raise ValueError("Require --box-k >= 1 and odd --gauss-k >= 1.")
    if args.median_k < 3 or args.median_k % 2 == 0:
        raise ValueError("--median-k must be odd and >= 3.")
    if args.bilat_d < 1 or args.bilat_sigma_color <= 0 or args.bilat_sigma_space <= 0:
        raise ValueError("Require --bilat-d >= 1 and positive bilateral sigma values.")
    if args.nlm_h <= 0 or args.nlm_h_color <= 0:
        raise ValueError("Require --nlm-h > 0 and --nlm-h-color > 0.")
    if args.nlm_template < 1 or args.nlm_template % 2 == 0 or args.nlm_search < 1 or args.nlm_search % 2 == 0:
        raise ValueError("--nlm-template and --nlm-search must be odd and >= 1.")

    if args.image:
        raw = cv2.imread(args.image)
        if raw is None:
            raise FileNotFoundError(f"Could not read image: {args.image}")
        clean = resize_max_dim(raw, args.max_dim)
        label_src = Path(args.image).name
    else:
        clean = build_synthetic_scene(512, 384)
        label_src = "Synthetic 512x384"

    h, w = clean.shape[:2]
    rng = np.random.default_rng(args.seed)
    noisy_g = add_gaussian_noise(clean, args.gauss_sigma, rng)
    noisy_sp = add_salt_pepper_noise(clean, args.sp_amount, rng)

    filter_kwargs = dict(
        box_k=args.box_k,
        gauss_k=args.gauss_k,
        median_k=args.median_k,
        bilat_d=args.bilat_d,
        bilat_sigma_color=args.bilat_sigma_color,
        bilat_sigma_space=args.bilat_sigma_space,
        nlm_h=args.nlm_h,
        nlm_h_color=args.nlm_h_color,
        nlm_template=args.nlm_template,
        nlm_search=args.nlm_search,
    )
    res_g = run_filters(noisy_g, **filter_kwargs)
    res_sp = run_filters(noisy_sp, **filter_kwargs)

    metrics_g: Dict[str, Dict[str, float]] = {"Noisy": evaluate(clean, noisy_g, 0.0)}
    metrics_sp: Dict[str, Dict[str, float]] = {"Noisy": evaluate(clean, noisy_sp, 0.0)}
    for k, (im, ms) in res_g.items():
        metrics_g[k] = evaluate(clean, im, ms)
    for k, (im, ms) in res_sp.items():
        metrics_sp[k] = evaluate(clean, im, ms)

    order = ["Noisy", "Box", "Gaussian", "Median", "Bilateral", "NLM"]
    row1 = np.hstack([
        make_tile(clean, f"1. Clean Reference ({w}x{h})"),
        make_tile(noisy_g, f"2. Gauss (s={args.gauss_sigma:.0f}) | {metrics_g['Noisy']['psnr']:.1f}dB"),
        make_tile(res_g["Box"][0], f"3. Box ({args.box_k}x{args.box_k}) | {metrics_g['Box']['psnr']:.1f}dB | S {metrics_g['Box']['ssim']:.2f}"),
        make_tile(res_g["Gaussian"][0], f"4. Gauss ({args.gauss_k}x{args.gauss_k}) | {metrics_g['Gaussian']['psnr']:.1f}dB | S {metrics_g['Gaussian']['ssim']:.2f}"),
    ])
    row2 = np.hstack([
        make_tile(res_g["Median"][0], f"5. Median ({args.median_k}x{args.median_k}) | {metrics_g['Median']['psnr']:.1f}dB | S {metrics_g['Median']['ssim']:.2f}"),
        make_tile(res_g["Bilateral"][0], f"6. Bilat ({args.bilat_d},{args.bilat_sigma_color:.0f}) | {metrics_g['Bilateral']['psnr']:.1f}dB | S {metrics_g['Bilateral']['ssim']:.2f}"),
        make_tile(res_g["NLM"][0], f"7. NLM (h={args.nlm_h:.0f}) | {metrics_g['NLM']['psnr']:.1f}dB | S {metrics_g['NLM']['ssim']:.2f}"),
        render_psnr_bar_tile("8. Gaussian Noise PSNR (dB)", [(k, metrics_g[k]["psnr"]) for k in order]),
    ])
    row3 = np.hstack([
        make_tile(noisy_sp, f"9. S&P ({args.sp_amount*100:.0f}%) | {metrics_sp['Noisy']['psnr']:.1f}dB"),
        make_tile(res_sp["Gaussian"][0], f"10. Gauss ({args.gauss_k}x{args.gauss_k}) | {metrics_sp['Gaussian']['psnr']:.1f}dB | S {metrics_sp['Gaussian']['ssim']:.2f}"),
        make_tile(res_sp["Median"][0], f"11. Median ({args.median_k}x{args.median_k}) | {metrics_sp['Median']['psnr']:.1f}dB | S {metrics_sp['Median']['ssim']:.2f}"),
        render_psnr_bar_tile("12. Salt & Pepper PSNR (dB)", [(k, metrics_sp[k]["psnr"]) for k in order]),
    ])
    panel = np.vstack([row1, row2, row3])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    panel_path = out_dir / "denoise_panel.jpg"
    cv2.imwrite(str(panel_path), panel)

    print(f"=== Denoising Benchmark ({label_src}, {w}x{h}, seed={args.seed}) ===")
    for label, tbl in (
        (f"Gaussian Noise (sigma={args.gauss_sigma:.0f})", metrics_g),
        (f"Salt & Pepper ({args.sp_amount*100:.0f}%)", metrics_sp),
    ):
        print(f"\n-- {label} --")
        print(f"{'Filter':<12} {'PSNR(dB)':>9} {'SSIM':>8} {'GradCorr':>10} {'Time(ms)':>10}")
        for k in order:
            m = tbl[k]
            print(f"{k:<12} {m['psnr']:>9.2f} {m['ssim']:>8.4f} {m['grad_corr']:>10.4f} {m['ms']:>10.2f}")
    print(f"\nSaved: {panel_path}")


if __name__ == "__main__":
    main()
