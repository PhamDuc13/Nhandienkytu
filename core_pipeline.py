from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def read_gray_image(image_path: str | Path) -> np.ndarray | None:
    """Đọc ảnh (.jpg, .png, .bmp, .webp, ...) sang ảnh xám, hỗ trợ đường dẫn tiếng Việt và EXIF."""
    try:
        with Image.open(Path(image_path)) as img:
            img = ImageOps.exif_transpose(img)
            return np.array(img.convert("L"), dtype=np.uint8)
    except Exception:
        return None


def rotate_gray_image(gray_img: np.ndarray, angle_deg: int) -> np.ndarray:
    """Xoay ảnh xám theo góc 0, 90, 180 hoặc 270 độ."""
    angle = angle_deg % 360
    if angle == 0:
        return gray_img.copy()
    if angle == 90:
        return cv2.rotate(gray_img, cv2.ROTATE_90_CLOCKWISE)
    if angle == 180:
        return cv2.rotate(gray_img, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(gray_img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    raise ValueError("Góc xoay chỉ hỗ trợ 0, 90, 180, 270")


def binarize_image(gray_img: np.ndarray, method: str = "adaptive") -> np.ndarray:
    """Nhị phân hóa ảnh giấy A4: nét chữ màu trắng (255), nền màu đen (0)."""
    blur = cv2.GaussianBlur(gray_img, (5, 5), 0)
    if method == "otsu":
        _, binary = cv2.threshold(
            blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
    elif method == "adaptive":
        h, w = blur.shape
        block = max(15, (min(h, w) // 45) | 1)
        if block % 2 == 0:
            block += 1
        binary = cv2.adaptiveThreshold(
            blur,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            blockSize=block,
            C=7,
        )
    else:
        raise ValueError("Method phải là 'otsu' hoặc 'adaptive'")

    kernel = np.ones((2, 2), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    return binary


def _auto_min_area(shape: tuple[int, int]) -> int:
    h, w = shape
    total_px = h * w
    return max(35, int(total_px * 0.00018))


def _pad_and_resize_centered(binary_patch: np.ndarray, target_size: int = 28) -> np.ndarray:
    """Đệm vuông vùng nét chữ và đưa tâm khối về giữa ảnh chuẩn target_size x target_size."""
    if binary_patch.size == 0 or np.count_nonzero(binary_patch) == 0:
        return np.zeros((target_size, target_size), dtype=np.uint8)

    h, w = binary_patch.shape
    side = max(w, h) + 8
    padded = np.zeros((side, side), dtype=np.uint8)
    y_off = (side - h) // 2
    x_off = (side - w) // 2
    padded[y_off : y_off + h, x_off : x_off + w] = binary_patch

    resized = cv2.resize(padded, (target_size, target_size), interpolation=cv2.INTER_AREA)
    mask = (resized > 0).astype(np.uint8)

    ys, xs = np.nonzero(mask)
    if len(xs) > 0:
        cx, cy = float(np.mean(xs)), float(np.mean(ys))
        shift_x = int(round((target_size / 2.0) - cx))
        shift_y = int(round((target_size / 2.0) - cy))
        m_trans = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        resized = cv2.warpAffine(
            resized, m_trans, (target_size, target_size), flags=cv2.INTER_NEAREST, borderValue=0
        )
    return resized


def _order_reading_boxes(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    """Sắp xếp khung chữ số theo thứ tự đọc: nhóm theo dòng (y), rồi trái -> phải (x)."""
    if not boxes:
        return []
    avg_h = float(np.mean([b[3] for b in boxes]))
    line_tol = max(12.0, avg_h * 0.6)

    sorted_by_y = sorted(boxes, key=lambda b: b[1] + b[3] * 0.5)
    lines: list[list[tuple[int, int, int, int]]] = []
    for box in sorted_by_y:
        cy = box[1] + box[3] * 0.5
        placed = False
        for line in lines:
            line_cy = float(np.mean([item[1] + item[3] * 0.5 for item in line]))
            if abs(cy - line_cy) <= line_tol:
                line.append(box)
                placed = True
                break
        if not placed:
            lines.append([box])

    ordered: list[tuple[int, int, int, int]] = []
    for line in lines:
        line.sort(key=lambda b: b[0])
        ordered.extend(line)
    return ordered


def segment_characters(
    binary_img: np.ndarray, min_area: int | None = None, target_size: int = 28
):
    """Tách nhiều chữ số trên giấy A4 bằng CCL, lọc nhiễu/mép và sắp xếp theo thứ tự đọc."""
    if min_area is None:
        min_area = _auto_min_area(binary_img.shape)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary_img, connectivity=8)
    h_img, w_img = binary_img.shape
    margin = max(2, int(min(h_img, w_img) * 0.005))
    raw_items = []

    for label in range(1, num_labels):
        x, y, w, h, area = stats[label]
        if area < min_area or w <= 4 or h <= 4:
            continue
        if x <= margin or y <= margin or (x + w) >= (w_img - margin) or (y + h) >= (h_img - margin):
            continue
        if w > w_img * 0.85 and h < h_img * 0.05:
            continue
        if h > h_img * 0.85 and w < w_img * 0.05:
            continue
        raw_items.append((x, y, w, h, area))

    if not raw_items:
        return []

    median_h = float(np.median([item[3] for item in raw_items]))
    median_area = float(np.median([item[4] for item in raw_items]))
    filtered = [
        (x, y, w, h)
        for (x, y, w, h, area) in raw_items
        if h >= median_h * 0.35 and area >= median_area * 0.20
    ]
    if not filtered:
        filtered = [(x, y, w, h) for (x, y, w, h, _) in raw_items]

    ordered_boxes = _order_reading_boxes(filtered)
    chars = []
    for x, y, w, h in ordered_boxes:
        crop = binary_img[y : y + h, x : x + w]
        norm_char = _pad_and_resize_centered(crop, target_size=target_size)
        chars.append(((x, y, w, h), norm_char))
    return chars


def extract_single_digit_region(
    binary_img: np.ndarray, min_area: int | None = None, target_size: int = 28
):
    """Gộp các thành phần chính của 1 chữ số đơn lẻ thành 1 vùng chuẩn."""
    if min_area is None:
        min_area = _auto_min_area(binary_img.shape)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary_img, connectivity=8)
    valid = []
    for label in range(1, num_labels):
        x, y, w, h, area = stats[label]
        if area >= min_area and w > 3 and h > 3:
            valid.append((x, y, w, h, area))

    if not valid:
        return None, _pad_and_resize_centered(binary_img, target_size=target_size)

    max_area = max(item[4] for item in valid)
    kept = [item for item in valid if item[4] >= max_area * 0.10]
    if not kept:
        kept = valid

    x1 = min(item[0] for item in kept)
    y1 = min(item[1] for item in kept)
    x2 = max(item[0] + item[2] for item in kept)
    y2 = max(item[1] + item[3] for item in kept)

    crop = binary_img[y1:y2, x1:x2]
    norm_char = _pad_and_resize_centered(crop, target_size=target_size)
    return (x1, y1, x2 - x1, y2 - y1), norm_char


def _grid_densities(norm: np.ndarray, grid_n: int) -> list[float]:
    h, w = norm.shape
    feats = []
    for r in range(grid_n):
        y1 = (r * h) // grid_n
        y2 = ((r + 1) * h) // grid_n
        for c in range(grid_n):
            x1 = (c * w) // grid_n
            x2 = ((c + 1) * w) // grid_n
            cell = norm[y1:y2, x1:x2]
            feats.append(float(np.mean(cell)) if cell.size > 0 else 0.0)
    return feats


def _transition_counts(norm: np.ndarray) -> np.ndarray:
    """Đếm số lần chuyển đổi 0<->1 theo từng hàng và từng cột (đã chuẩn hóa)."""
    b = (norm > 0).astype(np.uint8)
    h_trans = np.sum(np.abs(np.diff(b, axis=1)), axis=1).astype(np.float32) / float(b.shape[1])
    v_trans = np.sum(np.abs(np.diff(b, axis=0)), axis=0).astype(np.float32) / float(b.shape[0])
    return np.concatenate([h_trans, v_trans])


def _tier_width_and_density(norm: np.ndarray) -> np.ndarray:
    """Tính độ rộng ngang và mật độ nét ở 3 tầng (trên, giữa, dưới) để phân biệt 1, 4, 7."""
    h, w = norm.shape
    t1, t2 = h // 3, (2 * h) // 3
    tiers = [norm[:t1, :], norm[t1:t2, :], norm[t2:, :]]
    feats: list[float] = []

    for part in tiers:
        if part.size == 0 or np.count_nonzero(part) == 0:
            feats.extend([0.0, 0.0])
            continue
        density = float(np.mean(part))
        col_has_ink = np.any(part > 0, axis=0)
        xs = np.nonzero(col_has_ink)[0]
        span_w = (float(xs[-1] - xs[0] + 1) / float(w)) if len(xs) > 0 else 0.0
        feats.extend([density, span_w])

    top_to_bot = (feats[0] + 1e-4) / (feats[4] + 1e-4)
    top_to_mid = (feats[1] + 1e-4) / (feats[3] + 1e-4)
    feats.extend([float(np.clip(top_to_bot, 0.0, 5.0)), float(np.clip(top_to_mid, 0.0, 5.0))])
    return np.array(feats, dtype=np.float32)


def extract_handcrafted_features(char_bin: np.ndarray) -> np.ndarray:
    """Trích xuất vector đặc trưng thủ công: chiếu ngang/dọc + transitions + lưới 3x3 & 4x4 + tầng."""
    norm = (char_bin > 0).astype(np.float32)
    h, w = norm.shape

    h_proj = np.sum(norm, axis=1) / float(w)
    v_proj = np.sum(norm, axis=0) / float(h)
    trans = _transition_counts(norm)

    aspect_ratio = w / float(h)
    fill_ratio = float(np.mean(norm))

    ys, xs = np.nonzero(norm)
    if len(xs) > 0:
        cx = float(np.mean(xs)) / float(w)
        cy = float(np.mean(ys)) / float(h)
    else:
        cx, cy = 0.5, 0.5

    grid3 = _grid_densities(norm, 3)
    grid4 = _grid_densities(norm, 4)
    tier_feats = _tier_width_and_density(norm)

    regional = np.array(
        [aspect_ratio * 1.5, fill_ratio, cx, cy] + grid3 + grid4, dtype=np.float32
    )
    return np.concatenate([h_proj, v_proj, trans, regional, tier_feats, tier_feats])


def load_a4_dataset(
    dataset_dir: str = "mau_a4",
    method: str = "adaptive",
    target_size: int = 28,
):
    """Nạp bộ mẫu từ thư mục <dataset_dir>/<0..9>/*."""
    X, y = [], []
    root = Path(dataset_dir)
    if not root.exists():
        return np.empty((0, 161), dtype=np.float32), np.empty((0,), dtype=str)

    for label_dir in sorted(root.iterdir()):
        if not label_dir.is_dir():
            continue
        label = label_dir.name

        for img_path in sorted(label_dir.glob("*")):
            if img_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
                continue
            gray = read_gray_image(img_path)
            if gray is None:
                continue

            binary = binarize_image(gray, method=method)
            _, char_img = extract_single_digit_region(
                binary, min_area=None, target_size=target_size
            )
            X.append(extract_handcrafted_features(char_img))
            y.append(label)

    if not X:
        return np.empty((0, 161), dtype=np.float32), np.empty((0,), dtype=str)
    return np.array(X, dtype=np.float32), np.array(y)


def load_combined_dataset(
    dir_a4: str = "mau_a4",
    dir_external: str = "mau_ngoai",
    method: str = "adaptive",
    target_size: int = 28,
):
    """Nạp gộp dữ liệu mẫu giấy A4 và mẫu đẹp ngoài (nếu có)."""
    X1, y1 = load_a4_dataset(dataset_dir=dir_a4, method=method, target_size=target_size)
    X2, y2 = load_a4_dataset(dataset_dir=dir_external, method=method, target_size=target_size)

    xs, ys = [], []
    if len(y1) > 0:
        xs.append(X1)
        ys.append(y1)
    if len(y2) > 0:
        xs.append(X2)
        ys.append(y2)

    if not xs:
        return np.empty((0, 161), dtype=np.float32), np.empty((0,), dtype=str)
    return np.vstack(xs), np.concatenate(ys)


def build_models(k: int = 3):
    nb = make_pipeline(StandardScaler(), GaussianNB())
    knn = make_pipeline(
        StandardScaler(), KNeighborsClassifier(n_neighbors=k, metric="euclidean")
    )
    return nb, knn


def predict_digit_auto_angle(
    gray_img: np.ndarray,
    nb_model,
    knn_model,
    method: str = "adaptive",
    target_size: int = 28,
):
    """Thử các góc xoay 0/90/180/270 độ, chọn góc có xác suất/độ gần mẫu cao nhất."""
    best = None
    for angle in (0, 90, 180, 270):
        rot_gray = rotate_gray_image(gray_img, angle)
        binary = binarize_image(rot_gray, method=method)
        box, char_img = extract_single_digit_region(
            binary, min_area=None, target_size=target_size
        )
        feat = extract_handcrafted_features(char_img).reshape(1, -1)

        pred_knn = str(knn_model.predict(feat)[0])
        pred_nb = str(nb_model.predict(feat)[0])

        nb_probs = nb_model.predict_proba(feat)[0]
        nb_max_prob = float(np.max(nb_probs))

        dists, _ = knn_model.named_steps["kneighborsclassifier"].kneighbors(
            knn_model.named_steps["standardscaler"].transform(feat)
        )
        mean_dist = float(np.mean(dists))
        score = nb_max_prob - 0.05 * mean_dist

        if best is None or score > best["score"]:
            best = {
                "angle": angle,
                "gray": rot_gray,
                "box": box,
                "pred_knn": pred_knn,
                "pred_nb": pred_nb,
                "score": score,
            }
    return best


def evaluate_combined_dataset(
    dir_a4: str = "mau_a4",
    dir_external: str = "mau_ngoai",
    method: str = "adaptive",
):
    X, y = load_combined_dataset(
        dir_a4=dir_a4, dir_external=dir_external, method=method, target_size=28
    )
    print(f"[{method.upper()}] Tổng số mẫu nạp được (A4 + ngoài): {len(y)} | Số chiều: {X.shape[1]}")
    if len(y) < 10:
        print("Mẫu còn ít, hãy chạy tao_mau_dep.py hoặc thêm ảnh mẫu trước khi đánh giá.")
        return

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    nb, _ = build_models(k=3)
    nb.fit(X_train, y_train)
    nb_pred = nb.predict(X_test)
    print(f"[{method.upper()}] Gaussian Naive Bayes Accuracy: {accuracy_score(y_test, nb_pred):.4f}")

    for k in [1, 3, 5]:
        if k > len(y_train):
            continue
        _, knn = build_models(k=k)
        knn.fit(X_train, y_train)
        knn_pred = knn.predict(X_test)
        print(f"[{method.upper()}] k-NN (k={k}) Accuracy: {accuracy_score(y_test, knn_pred):.4f}")
        if k == 3:
            print("\n--- Classification Report (k-NN, k=3) ---")
            print(classification_report(y_test, knn_pred, zero_division=0))
            print("--- Confusion Matrix (k-NN, k=3) ---")
            print(confusion_matrix(y_test, knn_pred))


if __name__ == "__main__":
    evaluate_combined_dataset("mau_a4", "mau_ngoai", method="otsu")
    print("=" * 50)
    evaluate_combined_dataset("mau_a4", "mau_ngoai", method="adaptive")