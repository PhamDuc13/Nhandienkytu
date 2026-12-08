from pathlib import Path
from tkinter import filedialog, messagebox
import tkinter as tk
import cv2
from PIL import Image, ImageTk

from core_pipeline import (
    binarize_image,
    read_gray_image,
    rotate_gray_image,
    segment_characters,
)


class CatMauA4App:
    def __init__(self, root: tk.Tk, out_dir: str = "mau_a4"):
        self.root = root
        self.root.title("Tách & lưu mẫu từ giấy A4")
        self.out_dir = Path(out_dir)

        self.gray = None
        self.segments = []
        self.idx = 0
        self.tk_img = None

        top = tk.Frame(root, padx=8, pady=6)
        top.pack(fill=tk.X)

        tk.Button(top, text="Chọn ảnh tờ A4", command=self.load_sheet).pack(side=tk.LEFT, padx=4)
        tk.Button(top, text="Xoay 90°", command=self.rotate_sheet).pack(side=tk.LEFT, padx=4)

        tk.Label(top, text="Nhãn số (0-9):").pack(side=tk.LEFT, padx=(10, 2))
        self.label_var = tk.StringVar(value="0")
        tk.Spinbox(top, from_=0, to=9, width=4, textvariable=self.label_var).pack(side=tk.LEFT, padx=2)

        tk.Button(
            top, text="Lưu vùng này", bg="#16A34A", fg="white", command=self.save_current
        ).pack(side=tk.LEFT, padx=8)
        tk.Button(top, text="Bỏ qua", command=self.next_seg).pack(side=tk.LEFT, padx=4)

        self.info_var = tk.StringVar(value="Chọn ảnh tờ A4 vẽ tay để tách từng chữ số")
        tk.Label(root, textvariable=self.info_var, fg="#1D4ED8", padx=8).pack(anchor=tk.W)

        self.img_label = tk.Label(root, text="Chưa có vùng nào", bg="#E5E7EB", width=40, height=16)
        self.img_label.pack(padx=8, pady=8)

    def _resegment(self):
        if self.gray is None:
            return
        binary = binarize_image(self.gray, method="adaptive")
        self.segments = segment_characters(binary, min_area=None, target_size=28)
        self.idx = 0
        if not self.segments:
            self.info_var.set("Không tìm thấy vùng chữ số nào trên ảnh này.")
            self.img_label.config(image="", text="Không có vùng")
            return
        self.show_current()

    def load_sheet(self):
        path = filedialog.askopenfilename(
            title="Chọn ảnh tờ giấy A4",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.webp"), ("All files", "*.*")],
        )
        if not path:
            return
        gray = read_gray_image(path)
        if gray is None:
            messagebox.showerror("Lỗi", "Không đọc được file ảnh này.")
            return

        self.gray = gray
        self._resegment()

    def rotate_sheet(self):
        if self.gray is None:
            return
        self.gray = rotate_gray_image(self.gray, 90)
        self._resegment()

    def show_current(self):
        if not self.segments or self.idx >= len(self.segments):
            self.info_var.set("Đã duyệt hết các vùng trên tờ A4.")
            self.img_label.config(image="", text="Hoàn tất")
            return

        (x, y, w, h), _ = self.segments[self.idx]
        pad = 15
        h_img, w_img = self.gray.shape
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(w_img, x + w + pad)
        y2 = min(h_img, y + h + pad)

        patch = self.gray[y1:y2, x1:x2]
        pil = Image.fromarray(patch).resize((240, 240), Image.Resampling.LANCZOS)
        self.tk_img = ImageTk.PhotoImage(pil)
        self.img_label.config(image=self.tk_img, text="", width=240, height=240)
        self.info_var.set(
            f"Vùng {self.idx + 1}/{len(self.segments)} — Nhập nhãn đúng rồi bấm 'Lưu vùng này'"
        )

    def save_current(self):
        if not self.segments or self.idx >= len(self.segments):
            return
        label = self.label_var.get().strip()
        if label not in {str(i) for i in range(10)}:
            messagebox.showwarning("Nhãn sai", "Nhãn phải từ 0 đến 9.")
            return

        (x, y, w, h), _ = self.segments[self.idx]
        pad = 15
        h_img, w_img = self.gray.shape
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(w_img, x + w + pad)
        y2 = min(h_img, y + h + pad)

        out_folder = self.out_dir / label
        out_folder.mkdir(parents=True, exist_ok=True)
        count = len(list(out_folder.glob("*.png"))) + len(list(out_folder.glob("*.jpg")))
        out_path = out_folder / f"a4_{label}_{count:02d}.png"
        cv2.imwrite(str(out_path), self.gray[y1:y2, x1:x2])

        self.idx += 1
        self.show_current()

    def next_seg(self):
        self.idx += 1
        self.show_current()


if __name__ == "__main__":
    root = tk.Tk()
    CatMauA4App(root, out_dir="mau_a4")
    root.mainloop()