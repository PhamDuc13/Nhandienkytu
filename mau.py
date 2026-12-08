from pathlib import Path
import cv2
import numpy as np


def _draw_base_digit(digit: int, canvas_size: int = 128, thickness: int = 8) -> np.ndarray:
    """Vẽ chữ số 0-9 nét rõ, cân đối trên nền sáng."""
    img = np.full((canvas_size, canvas_size), 245, dtype=np.uint8)
    color = 20
    pad = 24
    x0, y0 = pad, pad
    x1, y1 = canvas_size - pad, canvas_size - pad
    xm = (x0 + x1) // 2
    ym = (y0 + y1) // 2

    if digit == 0:
        cv2.ellipse(img, (xm, ym), ((x1 - x0) // 2, (y1 - y0) // 2), 0, 0, 360, color, thickness)
    elif digit == 1:
        top_hook = (xm - (x1 - x0) // 4, y0 + (y1 - y0) // 5)
        top_pt = (xm + (x1 - x0) // 10, y0)
        bot_pt = (xm + (x1 - x0) // 10, y1)
        cv2.line(img, top_hook, top_pt, color, thickness)
        cv2.line(img, top_pt, bot_pt, color, thickness)
    elif digit == 2:
        cv2.ellipse(img, (xm, y0 + (y1 - y0) // 3), ((x1 - x0) // 2, (y1 - y0) // 3), 0, 180, 380, color, thickness)
        cv2.line(img, (x1, y0 + (y1 - y0) // 3), (x0, y1), color, thickness)
        cv2.line(img, (x0, y1), (x1, y1), color, thickness)
    elif digit == 3:
        r_top = (y1 - y0) // 4
        cv2.ellipse(img, (xm, y0 + r_top), ((x1 - x0) // 2, r_top), 0, 210, 90, color, thickness)
        cv2.ellipse(img, (xm, y1 - r_top), ((x1 - x0) // 2, r_top), 0, 270, 150, color, thickness)
    elif digit == 4:
        cv2.line(img, (x1 - (x1 - x0) // 5, y0), (x0, ym + (y1 - y0) // 10), color, thickness)
        cv2.line(img, (x0, ym + (y1 - y0) // 10), (x1, ym + (y1 - y0) // 10), color, thickness)
        cv2.line(img, (x1 - (x1 - x0) // 5, y0), (x1 - (x1 - x0) // 5, y1), color, thickness)
    elif digit == 5:
        cv2.line(img, (x1, y0), (x0 + (x1 - x0) // 8, y0), color, thickness)
        cv2.line(img, (x0 + (x1 - x0) // 8, y0), (x0 + (x1 - x0) // 8, ym), color, thickness)
        cv2.line(img, (x0 + (x1 - x0) // 8, ym), (xm + (x1 - x0) // 6, ym), color, thickness)
        cv2.ellipse(
            img,
            (xm - (x1 - x0) // 10, ym + (y1 - y0) // 4),
            ((x1 - x0) // 2, (y1 - y0) // 4),
            0,
            -60,
            175,
            color,
            thickness,
        )
    elif digit == 6:
        cv2.ellipse(img, (xm, ym + (y1 - y0) // 6), ((x1 - x0) // 2, (y1 - y0) // 3), 0, 0, 360, color, thickness)
        pts = np.array(
            [
                [x1 - (x1 - x0) // 8, y0],
                [x0 + (x1 - x0) // 8, ym - (y1 - y0) // 8],
                [x0, ym + (y1 - y0) // 6],
            ],
            dtype=np.int32,
        )
        cv2.polylines(img, [pts], isClosed=False, color=color, thickness=thickness)
    elif digit == 7:
        cv2.line(img, (x0, y0), (x1, y0), color, thickness)
        cv2.line(img, (x1, y0), (xm - (x1 - x0) // 10, y1), color, thickness)
    elif digit == 8:
        r_top = (y1 - y0) // 4
        r_bot = y1 - y0 - r_top
        cv2.ellipse(img, (xm, y0 + r_top), ((x1 - x0) // 2 - 2, r_top), 0, 0, 360, color, thickness)
        cv2.ellipse(img, (xm, y0 + r_top * 2 + r_bot // 2), ((x1 - x0) // 2, r_bot // 2), 0, 0, 360, color, thickness)
    elif digit == 9:
        cv2.ellipse(img, (xm, y0 + (y1 - y0) // 3), ((x1 - x0) // 2, (y1 - y0) // 3), 0, 0, 360, color, thickness)
        cv2.line(img, (x1, y0 + (y1 - y0) // 3), (x0 + (x1 - x0) // 5, y1), color, thickness)

    return img


def _distort_sample(base_img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Tạo biến thể nhẹ (nghiêng, scale, lệch tâm, độ sáng nền nhẹ) cho từng mẫu."""
    h, w = base_img.shape
    angle = float(rng.uniform(-9.0, 9.0))
    scale = float(rng.uniform(0.88, 1.06))
    tx = float(rng.uniform(-6.0, 6.0))
    ty = float(rng.uniform(-6.0, 6.0))

    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    m[0, 2] += tx
    m[1, 2] += ty

    bg_val = int(rng.integers(225, 250))
    out = cv2.warpAffine(
        base_img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=bg_val
    )
    noise = rng.normal(0, 3.0, size=out.shape).astype(np.float32)
    out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return out


def tao_bo_mau_dep(out_dir: str = "mau_ngoai", samples_per_digit: int = 25, seed: int = 42):
    rng = np.random.default_rng(seed)
    root = Path(out_dir)
    total = 0

    for d in range(10):
        d_dir = root / str(d)
        d_dir.mkdir(parents=True, exist_ok=True)
        for i in range(samples_per_digit):
            thick = int(rng.choice([7, 8, 9, 10]))
            base = _draw_base_digit(d, canvas_size=128, thickness=thick)
            sample = _distort_sample(base, rng)
            cv2.imwrite(str(d_dir / f"dep_{d}_{i:02d}.png"), sample)
            total += 1

    print(f"Đã tạo xong {total} mẫu đẹp ({samples_per_digit} mẫu/số) tại '{out_dir}/0..9'.")


if __name__ == "__main__":
    tao_bo_mau_dep(out_dir="mau_ngoai", samples_per_digit=25, seed=42)