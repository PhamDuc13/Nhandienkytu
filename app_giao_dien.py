from pathlib import Path
from tkinter import filedialog, messagebox
import tkinter as tk
import cv2
import numpy as np
from PIL import Image, ImageTk

from core_pipeline import (
    binarize_image,
    build_models,
    extract_handcrafted_features,
    extract_single_digit_region,
    load_combined_dataset,
    predict_digit_auto_angle,
    read_gray_image,
    rotate_gray_image,
    segment_characters,
)


class AppNhanDangA4:
    def __init__(self, root: tk.Tk, dataset_dir: str = "mau_a4", external_dir: str = "mau_ngoai"):
        self.root = root
        self.root.title("Nhận dạng chữ số (Mẫu A4 + Mẫu ngoài | Otsu / Adaptive + Bayes / k-NN)")
        self.dataset_dir = dataset_dir
        self.external_dir = external_dir

        self.canvas_size = 240
        self.brush_radius = 11
        self.draw_img = np.full((self.canvas_size, self.canvas_size), 240, dtype=np.uint8)
        self.last_x = None
        self.last_y = None
        self.current_gray = None
        self.tk_preview = None
        self.tk_result = None

        top = tk.Frame(root, padx=8, pady=6)
        top.pack(fill=tk.X)

        tk.Button(top, text="Chọn ảnh từ máy", command=self.pick_image).pack(side=tk.LEFT, padx=3)
        tk.Button(top, text="Xoay 90°", command=self.rotate_current).pack(side=tk.LEFT, padx=3)

        tk.Label(top, text="Hướng:").pack(side=tk.LEFT, padx=(6, 2))
        self.orient_var = tk.StringVar(value="Giữ nguyên")
        tk.OptionMenu(top, self.orient_var, "Giữ nguyên", "Tự động").pack(side=tk.LEFT, padx=2)

        tk.Label(top, text="Chế độ:").pack(side=tk.LEFT, padx=(6, 2))
        self.mode_var = tk.StringVar(value="1 số")
        tk.OptionMenu(top, self.mode_var, "1 số", "Nhiều số").pack(side=tk.LEFT, padx=2)

        tk.Label(top, text="Ngưỡng:").pack(side=tk.LEFT, padx=(6, 2))
        self.method_var = tk.StringVar(value="adaptive")
        tk.OptionMenu(top, self.method_var, "adaptive", "otsu").pack(side=tk.LEFT, padx=2)

        tk.Label(top, text="k:").pack(side=tk.LEFT, padx=(6, 2))
        self.k_var = tk.StringVar(value="3")
        tk.Spinbox(top, from_=1, to=9, increment=2, width=3, textvariable=self.k_var).pack(
            side=tk.LEFT, padx=2
        )

        tk.Button(
            top, text="Nhận dạng", bg="#2563EB", fg="white", command=self.recognize
        ).pack(side=tk.LEFT, padx=6)

        tk.Button(top, text="Xóa bảng", command=self.clear_draw).pack(side=tk.LEFT, padx=3)

        banner = tk.Frame(root, bg="#EFF6FF", bd=1, relief=tk.SOLID, padx=10, pady=8)
        banner.pack(fill=tk.X, padx=8, pady=(0, 4))

        self.final_var = tk.StringVar(value="KẾT QUẢ CUỐI CÙNG: Chưa nhận dạng")
        tk.Label(
            banner,
            textvariable=self.final_var,
            font=("Arial", 14, "bold"),
            fg="#1D4ED8",
            bg="#EFF6FF",
        ).pack(anchor=tk.W)

        self.sub_var = tk.StringVar(
            value=f"Mẫu dùng chung: '{self.dataset_dir}' + '{self.external_dir}' | Tải ảnh lên hoặc vẽ rồi bấm 'Nhận dạng'"
        )
        tk.Label(
            banner,
            textvariable=self.sub_var,
            font=("Arial", 10),
            fg="#374151",
            bg="#EFF6FF",
        ).pack(anchor=tk.W)

        main = tk.Frame(root, padx=8, pady=4)
        main.pack(fill=tk.BOTH, expand=True)

        left = tk.LabelFrame(main, text="Ảnh đã chọn / Bảng vẽ", padx=6, pady=6)
        left.pack(side=tk.LEFT, padx=4)

        self.canvas = tk.Canvas(
            left,
            width=self.canvas_size,
            height=self.canvas_size,
            bg="#F0F0F0",
            bd=2,
            relief=tk.GROOVE,
        )
        self.canvas.pack()
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)

        right = tk.LabelFrame(main, text="Ảnh kết quả & chi tiết", padx=6, pady=6)
        right.pack(side=tk.LEFT, padx=8, fill=tk.BOTH, expand=True)

        self.result_img_label = tk.Label(
            right, text="Chưa có ảnh kết quả", bg="#E5E7EB", width=38, height=12
        )
        self.result_img_label.pack(pady=4)

        self.output_text = tk.Text(right, height=6, width=42)
        self.output_text.pack(fill=tk.BOTH, expand=True, pady=4)

    def _show_preview(self, gray: np.ndarray):
        preview = cv2.resize(gray, (self.canvas_size, self.canvas_size), interpolation=cv2.INTER_AREA)
        self.tk_preview = ImageTk.PhotoImage(Image.fromarray(preview))
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.tk_preview)

    def clear_draw(self):
        self.canvas.delete("all")
        self.draw_img.fill(240)
        self.current_gray = None
        self.tk_preview = None
        self.last_x = None
        self.last_y = None
        self.final_var.set("KẾT QUẢ CUỐI CÙNG: Chưa nhận dạng")

    def on_press(self, event):
        if self.current_gray is not None and self.tk_preview is not None:
            self.canvas.delete("all")
            self.draw_img.fill(240)
            self.tk_preview = None
        self.current_gray = None
        self.last_x, self.last_y = event.x, event.y
        self.draw_seg(event.x, event.y, event.x, event.y)

    def on_drag(self, event):
        if self.last_x is not None and self.last_y is not None:
            self.draw_seg(self.last_x, self.last_y, event.x, event.y)
        self.last_x, self.last_y = event.x, event.y

    def on_release(self, _event):
        self.last_x = None
        self.last_y = None

    def draw_seg(self, x1: int, y1: int, x2: int, y2: int):
        r = self.brush_radius
        self.canvas.create_line(
            x1, y1, x2, y2, fill="#181818", width=r * 2, capstyle=tk.ROUND, smooth=True
        )
        cv2.line(self.draw_img, (x1, y1), (x2, y2), color=24, thickness=r * 2)

    def pick_image(self):
        path = filedialog.askopenfilename(
            title="Chọn ảnh chữ số",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.webp"), ("All files", "*.*")],
        )
        if not path:
            return
        gray = read_gray_image(path)
        if gray is None:
            messagebox.showerror("Lỗi", "Không đọc được file ảnh này.")
            return
        self.current_gray = gray
        self._show_preview(gray)
        self.sub_var.set(f"Ảnh đầu vào: {Path(path).name}")

    def rotate_current(self):
        if self.current_gray is not None:
            self.current_gray = rotate_gray_image(self.current_gray, 90)
            self._show_preview(self.current_gray)
        else:
            self.draw_img = rotate_gray_image(self.draw_img, 90)
            self._show_preview(self.draw_img)

    def recognize(self):
        img_gray = self.current_gray if self.current_gray is not None else self.draw_img
        mode = self.mode_var.get()
        method = self.method_var.get()
        orient_mode = self.orient_var.get()
        k_req = int(self.k_var.get())

        X, y = load_combined_dataset(
            dir_a4=self.dataset_dir,
            dir_external=self.external_dir,
            method=method,
            target_size=28,
        )
        if len(y) == 0:
            messagebox.showwarning(
                "Thiếu dữ liệu mẫu",
                f"Chưa có mẫu nào trong '{self.dataset_dir}/0..9' hoặc '{self.external_dir}/0..9'. "
                "Hãy chạy tao_mau_dep.py hoặc thêm ảnh vào thư mục mẫu.",
            )
            return

        k = max(1, min(k_req, len(y)))
        nb, knn = build_models(k=k)
        nb.fit(X, y)
        knn.fit(X, y)

        self.output_text.delete("1.0", tk.END)

        if mode == "1 số":
            if orient_mode == "Tự động":
                best = predict_digit_auto_angle(
                    img_gray, nb, knn, method=method, target_size=28
                )
                pred_knn = best["pred_knn"]
                pred_nb = best["pred_nb"]
                box = best["box"]
                vis = cv2.cvtColor(best["gray"], cv2.COLOR_GRAY2BGR)
                angle_info = f" | Góc xoay chọn: {best['angle']}°"
            else:
                binary = binarize_image(img_gray, method=method)
                box, char_img = extract_single_digit_region(
                    binary, min_area=None, target_size=28
                )
                feat = extract_handcrafted_features(char_img).reshape(1, -1)
                pred_knn = str(knn.predict(feat)[0])
                pred_nb = str(nb.predict(feat)[0])
                vis = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
                angle_info = " | Góc xoay: 0°"

            self.final_var.set(f"KẾT QUẢ CUỐI CÙNG: Số {pred_knn}  (k-NN)")
            self.sub_var.set(
                f"k-NN (k={k}): Số {pred_knn} | Naive Bayes: Số {pred_nb} | Ngưỡng: {method}{angle_info} | Tổng mẫu: {len(y)}"
            )

            if box is not None:
                x, y_b, w, h = box
                cv2.rectangle(vis, (x, y_b), (x + w, y_b + h), (0, 180, 0), 3)
                cv2.putText(
                    vis,
                    f"So {pred_knn}",
                    (x, max(24, y_b - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 0, 220),
                    2,
                )

            self.output_text.insert(tk.END, f"k-NN (k={k}) dự đoán: {pred_knn}\n")
            self.output_text.insert(tk.END, f"Naive Bayes dự đoán: {pred_nb}\n")
            if orient_mode == "Tự động":
                self.output_text.insert(tk.END, f"Tự động chọn góc xoay: {best['angle']}°\n")
        else:
            binary = binarize_image(img_gray, method=method)
            chars = segment_characters(binary, min_area=None, target_size=28)
            vis = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
            if not chars:
                self.final_var.set("KẾT QUẢ CUỐI CÙNG: Không phát hiện chữ số")
                return

            knn_seq, nb_seq = [], []
            for idx, ((x, y_b, w, h), char_img) in enumerate(chars, start=1):
                feat = extract_handcrafted_features(char_img).reshape(1, -1)
                p_knn = str(knn.predict(feat)[0])
                p_nb = str(nb.predict(feat)[0])
                knn_seq.append(p_knn)
                nb_seq.append(p_nb)

                cv2.rectangle(vis, (x, y_b), (x + w, y_b + h), (0, 180, 0), 3)
                cv2.putText(
                    vis,
                    p_knn,
                    (x, max(22, y_b - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 220),
                    2,
                )
                self.output_text.insert(tk.END, f"Vùng #{idx}: k-NN = {p_knn} | Bayes = {p_nb}\n")

            self.final_var.set(f"KẾT QUẢ CUỐI CÙNG: {''.join(knn_seq)}  (k-NN)")
            self.sub_var.set(
                f"Naive Bayes: {''.join(nb_seq)} | Số vùng tách được: {len(chars)} | Tổng mẫu: {len(y)}"
            )

        rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        pil_res = Image.fromarray(rgb).resize((290, 210), Image.Resampling.LANCZOS)
        self.tk_result = ImageTk.PhotoImage(pil_res)
        self.result_img_label.config(image=self.tk_result, text="", width=290, height=210)
        cv2.imwrite("result_predicted.png", vis)


if __name__ == "__main__":
    root = tk.Tk()
    app = AppNhanDangA4(root, dataset_dir="mau_a4", external_dir="mau_ngoai")
    root.mainloop()