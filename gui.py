import os
import sys
import time
import math
import threading
import tkinter as tk
from tkinter import filedialog, messagebox
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageTk
import customtkinter as ctk

# YOLO & dilimleme
try:
    from pcb_tahmin import CLASS_NAMES, sliced_inference
except ImportError:
    CLASS_NAMES = [
        'battery','button','buzzer','capacitor','clock','connector',
        'diode','display','fuse','heatsink','ic','inductor','led',
        'pads','pins','potentiometer','relay','resistor','switch',
        'transducer','transformer','transistor'
    ]

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

# MACOS DARK RENK PALETİ
C = {
    # Ana yüzeyler
    "bg":           "#141414",   # En koyu arka plan
    "surface":      "#1c1c1e",   # macOS koyu arka plan
    "elevated":     "#2c2c2e",   # Yükseltilmiş yüzey (kartlar)
    "elevated2":    "#3a3a3c",   # İkincil yüzey (inputlar)
    "separator":    "#38383a",   # Ayırıcı çizgi
    "border":       "#48484a",   # Kenarlık

    # Vurgular
    "accent":       "#0a84ff",   # macOS mavi
    "accent_dark":  "#0071e3",   # Koyu mavi (hover)
    "accent_cyan":  "#32ade6",   # Açık mavi-cyan
    "green":        "#30d158",   # macOS yeşil
    "red":          "#ff453a",   # macOS kırmızı
    "amber":        "#ffd60a",   # macOS sarı
    "orange":       "#ff9f0a",   # macOS turuncu
    "purple":       "#bf5af2",   # macOS mor

    # Yazı
    "text":         "#ffffff",
    "text_sec":     "#ebebf5",   # Biraz soluk beyaz
    "text_muted":   "#8e8e93",   # macOS ikincil metin
    "text_dim":     "#636366",   # Çok soluk metin

    # Toolbar & sidebar
    "toolbar":      "#1c1c1e",
    "sidebar_bg":   "#161618",
    "sidebar_sel":  "#2c2c2e",
}

# Bileşen renkleri
CLASS_COLORS = {
    'resistor':      ("#ffd60a", (0, 214, 255)),
    'capacitor':     ("#ff375f", (95, 55, 255)),
    'ic':            ("#ff453a", (58, 69, 255)),
    'diode':         ("#ff9f0a", (10, 159, 255)),
    'led':           ("#30d158", (88, 209, 48)),
    'transistor':    ("#0a84ff", (255, 132, 10)),
    'connector':     ("#32ade6", (230, 173, 50)),
    'pads':          ("#8e8e93", (147, 142, 142)),
    'pins':          ("#aeaeb2", (178, 174, 174)),
    'button':        ("#bf5af2", (242, 90, 191)),
    'potentiometer': ("#5ac8fa", (250, 200, 90)),
    'fuse':          ("#ff6961", (105, 61, 255)),
    'clock':         ("#40c8e0", (224, 200, 64)),
    'buzzer':        ("#ff2d55", (85, 45, 255)),
    'switch':        ("#ffcc00", (0, 204, 255)),
}

def get_hex(name):
    return CLASS_COLORS.get(name, ("#0a84ff", (255, 132, 10)))[0]

def get_bgr(name):
    return CLASS_COLORS.get(name, ("#0a84ff", (255, 132, 10)))[1]

def safe_imread(path):
    try:
        arr = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except:
        return None

def safe_imwrite(path, img):
    try:
        ext = Path(path).suffix
        ok, buf = cv2.imencode(ext, img)
        if ok:
            buf.tofile(str(path))
            return True
    except:
        pass
    return False


# Zoom/Pan Canvas
class ZoomCanvas(tk.Canvas):
    """Mouse tekerleği ile zoom, sürükle ile pan destekli Canvas."""
    ZOOM_MIN = 0.1
    ZOOM_MAX = 10.0

    def __init__(self, parent, bg="#141414", **kw):
        super().__init__(parent, bg=bg, highlightthickness=0,
                         cursor="crosshair", **kw)
        self._pil_img   = None   # Orijinal PIL görsel
        self._tk_img    = None   # Tkinter PhotoImage
        self._img_id    = None   # Canvas item id
        self._zoom      = 1.0
        self._pan_x     = 0.0
        self._pan_y     = 0.0
        self._drag_x    = 0
        self._drag_y    = 0

        self.bind("<MouseWheel>",       self._on_wheel)       # Windows
        self.bind("<Button-4>",         self._on_wheel)       # Linux scroll up
        self.bind("<Button-5>",         self._on_wheel)       # Linux scroll down
        self.bind("<ButtonPress-1>",    self._on_drag_start)
        self.bind("<B1-Motion>",        self._on_drag)
        self.bind("<Double-Button-1>",  self._reset_view)
        self.bind("<Configure>",        self._on_resize)

    def set_image(self, pil_img, reset=True):
        self._pil_img = pil_img
        if reset:
            self._fit_to_canvas()
        else:
            self._redraw()

    def _fit_to_canvas(self):
        if self._pil_img is None:
            return
        self.update_idletasks()
        cw = self.winfo_width()  or 800
        ch = self.winfo_height() or 600
        iw, ih = self._pil_img.size
        self._zoom = min(cw / iw, ch / ih) * 0.92
        self._pan_x = (cw - iw * self._zoom) / 2
        self._pan_y = (ch - ih * self._zoom) / 2
        self._redraw()

    def _redraw(self):
        if self._pil_img is None:
            return
        iw, ih = self._pil_img.size
        nw = max(1, int(iw * self._zoom))
        nh = max(1, int(ih * self._zoom))
        resized = self._pil_img.resize((nw, nh), Image.LANCZOS)
        self._tk_img = ImageTk.PhotoImage(resized)
        if self._img_id is None:
            self._img_id = self.create_image(
                int(self._pan_x), int(self._pan_y),
                anchor="nw", image=self._tk_img)
        else:
            self.coords(self._img_id, int(self._pan_x), int(self._pan_y))
            self.itemconfig(self._img_id, image=self._tk_img)

    def _on_wheel(self, event):
        if self._pil_img is None:
            return
        # Fare konumunu al
        cx = event.x
        cy = event.y
        # Zoom miktarı
        if hasattr(event, "delta") and event.delta != 0:
            factor = 1.12 if event.delta > 0 else 1 / 1.12
        elif event.num == 4:
            factor = 1.12
        else:
            factor = 1 / 1.12

        new_zoom = max(self.ZOOM_MIN, min(self.ZOOM_MAX, self._zoom * factor))
        scale = new_zoom / self._zoom
        # Zoom'u fare konumuna göre hizala
        self._pan_x = cx - scale * (cx - self._pan_x)
        self._pan_y = cy - scale * (cy - self._pan_y)
        self._zoom = new_zoom
        self._redraw()

    def _on_drag_start(self, event):
        self._drag_x = event.x
        self._drag_y = event.y
        self.configure(cursor="fleur")

    def _on_drag(self, event):
        dx = event.x - self._drag_x
        dy = event.y - self._drag_y
        self._pan_x += dx
        self._pan_y += dy
        self._drag_x = event.x
        self._drag_y = event.y
        self._redraw()
        self.configure(cursor="fleur")

    def _on_resize(self, event):
        if self._pil_img and self._img_id is None:
            self._fit_to_canvas()

    def _reset_view(self, event=None):
        self._fit_to_canvas()

    def get_zoom_pct(self):
        return int(self._zoom * 100)


# ANA UYGULAMA
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

FONT_TITLE  = ("SF Pro Display", 15, "bold")
FONT_LABEL  = ("SF Pro Text",    12)
FONT_SMALL  = ("SF Pro Text",    11)
FONT_MICRO  = ("SF Pro Text",    10)
FONT_BADGE  = ("SF Pro Text",    10, "bold")

# Sistem fontlari
import platform
if platform.system() == "Windows":
    FONT_TITLE = ("Segoe UI", 15, "bold")
    FONT_LABEL = ("Segoe UI", 12)
    FONT_SMALL = ("Segoe UI", 11)
    FONT_MICRO = ("Segoe UI", 10)
    FONT_BADGE = ("Segoe UI", 10, "bold")


class PCBDashboard(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("PCB-Vision AI")
        self.geometry("1440x900")
        self.minsize(1100, 700)
        self.configure(fg_color=C["bg"])

        # State
        self.model         = None
        self.model_path    = "best.pt"
        self.cv_image      = None
        self.cv_processed  = None
        self.pil_original  = None
        self.pil_processed = None
        self.detections    = []
        self.active_tab    = "original"
        self._zoom_lbl_var = tk.StringVar(value="100%")

        # Layout
        self.grid_rowconfigure(1, weight=1)
        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1)
        self.grid_columnconfigure(2, weight=0)

        self._build_titlebar()
        self._build_sidebar()
        self._build_viewer()
        self._build_right_panel()

        # Modeli arka planda yukle
        threading.Thread(target=self._load_model, daemon=True).start()

    # 
    # macOS-style Title Bar
    # 
    def _build_titlebar(self):
        tb = ctk.CTkFrame(self, fg_color=C["toolbar"], height=52,
                          corner_radius=0,
                          border_width=1, border_color=C["separator"])
        tb.grid(row=0, column=0, columnspan=3, sticky="ew")
        tb.grid_propagate(False)
        tb.grid_columnconfigure(1, weight=1)

        # Sol: Traffic lights (dekoratif) + başlık
        left = ctk.CTkFrame(tb, fg_color="transparent")
        left.grid(row=0, column=0, padx=16, pady=0, sticky="ns")

        # Traffic light circles
        lights = ctk.CTkFrame(left, fg_color="transparent")
        lights.pack(side="left", padx=(0, 16))
        for col in [C["red"], C["amber"], C["green"]]:
            c = tk.Canvas(lights, width=13, height=13, bg=C["toolbar"],
                          highlightthickness=0)
            c.create_oval(1, 1, 12, 12, fill=col, outline="")
            c.pack(side="left", padx=3)

        # App title
        ctk.CTkLabel(
            left, text="PCB-Vision AI",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=C["text"],
        ).pack(side="left", padx=(0, 6))

        ctk.CTkLabel(
            left, text="MEGES Circuit Analytics",
            font=ctk.CTkFont(size=12),
            text_color=C["text_muted"],
        ).pack(side="left")

        # Merkez: Tab Kontrol (kayan pill)
        tab_container = ctk.CTkFrame(
            tb, fg_color=C["elevated2"],
            corner_radius=10, height=34,
        )
        tab_container.grid(row=0, column=1, padx=0, pady=9)

        self.tab_orig_btn = ctk.CTkButton(
            tab_container,
            text="PCB Görüntüsü",
            height=30, width=150, corner_radius=8,
            fg_color=C["elevated"],  hover_color=C["elevated"],
            border_width=0,
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=C["text"],
            command=lambda: self._switch_tab("original"),
        )
        self.tab_orig_btn.pack(side="left", padx=3, pady=2)

        self.tab_anal_btn = ctk.CTkButton(
            tab_container,
            text="Analiz Görüntüsü",
            height=30, width=160, corner_radius=8,
            fg_color="transparent", hover_color=C["elevated"],
            border_width=0,
            font=ctk.CTkFont(size=12),
            text_color=C["text_muted"],
            state="disabled",
            command=lambda: self._switch_tab("analyzed"),
        )
        self.tab_anal_btn.pack(side="left", padx=3, pady=2)

        # Sağ: Durum + Zoom
        right = ctk.CTkFrame(tb, fg_color="transparent")
        right.grid(row=0, column=2, padx=16, pady=0, sticky="ns")

        # Zoom label
        ctk.CTkLabel(
            right, textvariable=self._zoom_lbl_var,
            font=ctk.CTkFont(size=11),
            text_color=C["text_muted"],
        ).pack(side="right", padx=(6, 0))
        ctk.CTkLabel(
            right, text="Zoom:",
            font=ctk.CTkFont(size=11),
            text_color=C["text_dim"],
        ).pack(side="right")

        # Durum indikatörü
        self.conn_dot = ctk.CTkLabel(
            right,
            text="● YÜKLENİYOR",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=C["text_muted"],
            fg_color=C["elevated"], corner_radius=8,
            padx=10, pady=3,
        )
        self.conn_dot.pack(side="right", padx=(0, 12))

    # 
    # Sol Sidebar
    # 
    def _build_sidebar(self):
        sb = ctk.CTkFrame(self, fg_color=C["sidebar_bg"], width=240,
                          corner_radius=0,
                          border_width=1, border_color=C["separator"])
        sb.grid(row=1, column=0, sticky="nsew")
        sb.grid_propagate(False)
        sb.grid_columnconfigure(0, weight=1)

        r = 0

        # Dosya grubu
        _grp(sb, "GÖRSEL", r); r += 1

        # Görsel seç butonu
        self.btn_load = _mac_btn(
            sb, "Görsel Seç…", r,
            icon="📁", color=C["elevated2"],
            text_color=C["text"],
            command=self.load_image,
        ); r += 1

        # Dosya adı
        self.lbl_file = ctk.CTkLabel(
            sb, text="Henüz seçilmedi",
            font=ctk.CTkFont(size=10),
            text_color=C["text_dim"],
            anchor="w", wraplength=200,
        )
        self.lbl_file.grid(row=r, column=0, padx=14, pady=(0, 6), sticky="w"); r += 1

        _div(sb, r); r += 1

        # Analiz grubu
        _grp(sb, "ANALİZ", r); r += 1

        self.btn_analyze = ctk.CTkButton(
            sb,
            text="Analiz Et",
            height=38,
            corner_radius=10,
            fg_color="#141416",
            hover_color="#20354c",
            border_width=1,
            border_color="#2c2c2e",
            text_color="#636366",
            text_color_disabled="#636366",
            font=ctk.CTkFont(size=12, weight="bold"),
            state="disabled",
            command=self.start_analysis,
            anchor="center",
        )
        self.btn_analyze.grid(row=r, column=0, padx=14, pady=(4, 4), sticky="ew")
        r += 1

        # Progress bar
        self.progress = ctk.CTkProgressBar(
            sb, height=3,
            progress_color=C["accent"],
            fg_color=C["separator"],
            corner_radius=2,
        )
        self.progress.set(0)
        self.progress.grid(row=r, column=0, padx=14, pady=(0, 10), sticky="ew"); r += 1

        # Status text
        self.lbl_status = ctk.CTkLabel(
            sb, text="Model yükleniyor…",
            font=ctk.CTkFont(size=10),
            text_color=C["text_dim"],
            anchor="w", wraplength=200, justify="left",
        )
        self.lbl_status.grid(row=r, column=0, padx=14, pady=(0, 8), sticky="w"); r += 1

        _div(sb, r); r += 1

        # Model grubu
        _grp(sb, "MODEL AĞIRLIĞI", r); r += 1

        model_row = ctk.CTkFrame(sb, fg_color="transparent")
        model_row.grid(row=r, column=0, padx=14, pady=(2, 10), sticky="ew"); r += 1
        model_row.grid_columnconfigure(0, weight=1)

        self.model_entry = ctk.CTkEntry(
            model_row,
            placeholder_text="best.pt",
            fg_color=C["elevated2"],
            border_color=C["border"],
            border_width=1,
            text_color=C["text"],
            font=ctk.CTkFont(size=11),
            height=30, corner_radius=8,
        )
        self.model_entry.insert(0, self.model_path)
        self.model_entry.grid(row=0, column=0, sticky="ew", padx=(0, 6))

        ctk.CTkButton(
            model_row, text="Seç", width=42, height=30,
            corner_radius=8,
            fg_color=C["elevated2"], hover_color=C["border"],
            border_width=1, border_color=C["separator"],
            font=ctk.CTkFont(size=11),
            text_color=C["text_sec"],
            command=self.browse_model,
        ).grid(row=0, column=1)

        _div(sb, r); r += 1

        # Dışa Aktar grubu
        _grp(sb, "DIŞA AKTAR", r); r += 1

        self.btn_save = _mac_btn(
            sb, "Görseli Kaydet", r,
            icon="🖼",
            color=C["elevated2"], hover=C["elevated"],
            text_color=C["text_sec"],
            state="disabled",
            command=self.save_image,
        ); r += 1

        self.btn_csv = _mac_btn(
            sb, "CSV Aktar", r,
            icon="📄",
            color=C["elevated2"], hover=C["elevated"],
            text_color=C["text_sec"],
            state="disabled",
            command=self.export_csv,
        ); r += 1

        _div(sb, r); r += 1

        # Görünüm grubu
        _grp(sb, "GÖRÜNÜM", r); r += 1

        # Zoom butonlari
        zoom_bar = ctk.CTkFrame(sb, fg_color=C["elevated2"], corner_radius=8)
        zoom_bar.grid(row=r, column=0, padx=14, pady=(2, 8), sticky="ew"); r += 1
        zoom_bar.grid_columnconfigure((0, 1, 2), weight=1)

        for col, (txt, cmd) in enumerate([
            ("−",    self._zoom_out),
            ("Sıfırla", self._zoom_reset),
            ("+",    self._zoom_in),
        ]):
            ctk.CTkButton(
                zoom_bar, text=txt,
                height=28, corner_radius=8,
                fg_color="transparent", hover_color=C["elevated"],
                font=ctk.CTkFont(size=12 if txt in "−+" else 10),
                text_color=C["text"],
                command=cmd,
            ).grid(row=0, column=col, padx=2, pady=2, sticky="ew")

        self.theme_opt = ctk.CTkOptionMenu(
            sb, values=["Dark", "Light", "System"],
            fg_color=C["elevated2"],
            button_color=C["elevated2"],
            button_hover_color=C["border"],
            dropdown_fg_color=C["elevated"],
            dropdown_hover_color=C["elevated2"],
            text_color=C["text_sec"],
            font=ctk.CTkFont(size=11),
            height=30, corner_radius=8,
            command=lambda v: ctk.set_appearance_mode(v.lower()),
        )
        self.theme_opt.grid(row=r, column=0, padx=14, pady=(0, 12), sticky="ew"); r += 1

        # Dikey doldurucu
        ctk.CTkFrame(sb, fg_color="transparent").grid(row=99, column=0, sticky="nsew")
        sb.grid_rowconfigure(99, weight=1)

    # 
    # Orta: Zoom/Pan Canvas Viewer
    # 
    def _build_viewer(self):
        outer = ctk.CTkFrame(self, fg_color=C["surface"],
                             corner_radius=0,
                             border_width=1, border_color=C["separator"])
        outer.grid(row=1, column=1, sticky="nsew")
        outer.grid_rowconfigure(0, weight=1)
        outer.grid_columnconfigure(0, weight=1)

        self.canvas = ZoomCanvas(outer, bg=C["bg"])
        self.canvas.grid(row=0, column=0, sticky="nsew", padx=0, pady=0)

        # Zoom degisince etiketi guncelle
        orig_redraw = self.canvas._redraw
        def _patched_redraw():
            orig_redraw()
            self._zoom_lbl_var.set(f"{self.canvas.get_zoom_pct()}%")
        self.canvas._redraw = _patched_redraw

        # Placeholder text
        self._placeholder = self.canvas.create_text(
            400, 300,
            text="📁  Bir PCB görseli seçin\n\nTekerlek: Yakınlaştır   •   Sürükle: Kaydır   •   Çift tık: Sıfırla",
            fill=C["text_dim"],
            font=("Segoe UI", 13),
            justify="center",
        )

    def _hide_placeholder(self):
        self.canvas.delete(self._placeholder)
        self._placeholder = None

    # 
    # Sağ Panel: İstatistikler + Tespit Listesi
    # 
    def _build_right_panel(self):
        rp = ctk.CTkFrame(self, fg_color=C["sidebar_bg"], width=290,
                          corner_radius=0,
                          border_width=1, border_color=C["separator"])
        rp.grid(row=1, column=2, sticky="nsew")
        rp.grid_propagate(False)
        rp.grid_columnconfigure(0, weight=1)
        # row 0: metrik şerit (sabit)  row 1: liste başlığı (sabit)  row 2: scroll (esnek)
        rp.grid_rowconfigure(0, weight=0)
        rp.grid_rowconfigure(1, weight=0)
        rp.grid_rowconfigure(2, weight=1)

        # Metrik Şerit (yatay, sabit yükseklik)
        metrics = ctk.CTkFrame(rp, fg_color="transparent")
        metrics.grid(row=0, column=0, padx=10, pady=(10, 4), sticky="ew")
        metrics.grid_columnconfigure(0, weight=1)
        metrics.grid_columnconfigure(1, weight=0)   # ince ayırıcı
        metrics.grid_columnconfigure(2, weight=1)

        def metric_block(col, icon, title, attr, unit):
            """Sol ikon + sağ değer bloğu — sabit yükseklik."""
            blk = ctk.CTkFrame(metrics, fg_color=C["elevated"],
                               corner_radius=10,
                               border_width=1, border_color=C["separator"],
                               height=72)
            blk.grid(row=0, column=col, sticky="ew",
                     padx=(0, 4) if col == 0 else (4, 0))
            blk.grid_propagate(False)
            blk.grid_columnconfigure(0, weight=1)

            ctk.CTkLabel(blk, text=icon,
                         font=ctk.CTkFont(size=18),
                         text_color=C["text_dim"]
                         ).place(relx=0.5, rely=0.22, anchor="center")

            val_lbl = ctk.CTkLabel(blk, text="—",
                                   font=ctk.CTkFont(size=20, weight="bold"),
                                   text_color=C["text"])
            val_lbl.place(relx=0.5, rely=0.58, anchor="center")

            ctk.CTkLabel(blk, text=f"{title}" + (f" {unit}" if unit else ""),
                         font=ctk.CTkFont(size=9),
                         text_color=C["text_dim"]
                         ).place(relx=0.5, rely=0.88, anchor="center")

            setattr(self, attr, val_lbl)

        metric_block(0, "🔍", "Tespit",  "lbl_total", "")
        metric_block(2, "⏱",  "Süre",    "lbl_speed", "sn")

        # Liste Başlığı
        hdr = ctk.CTkFrame(rp, fg_color="transparent")
        hdr.grid(row=1, column=0, padx=10, pady=(6, 0), sticky="ew")
        hdr.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(hdr, text="BİLEŞENLER",
                     font=ctk.CTkFont(size=9, weight="bold"),
                     text_color=C["text_dim"]
                     ).grid(row=0, column=0, sticky="w")

        self.lbl_count_sum = ctk.CTkLabel(
            hdr, text="",
            font=ctk.CTkFont(size=9),
            text_color=C["text_dim"])
        self.lbl_count_sum.grid(row=0, column=1, sticky="e")

        tk.Frame(rp, bg=C["separator"], height=1).grid(
            row=1, column=0, sticky="ew", padx=0, pady=(4, 0))

        # Kaydırılabilir Bileşen Listesi
        self.det_scroll = ctk.CTkScrollableFrame(
            rp, fg_color="transparent",
            scrollbar_button_color=C["elevated2"],
            scrollbar_button_hover_color=C["accent"],
        )
        self.det_scroll.grid(row=2, column=0, sticky="nsew", padx=6, pady=(4, 6))
        self.det_scroll.grid_columnconfigure(0, weight=1)

        self._reset_det_list()

    # 
    # Tab geçişi
    # 
    def _switch_tab(self, tab):
        self.active_tab = tab
        if tab == "original":
            self.tab_orig_btn.configure(
                fg_color=C["elevated"], text_color=C["text"],
                font=ctk.CTkFont(size=12, weight="bold"))
            self.tab_anal_btn.configure(
                fg_color="transparent", text_color=C["text_muted"],
                font=ctk.CTkFont(size=12))
            if self.pil_original:
                self.canvas.set_image(self.pil_original, reset=False)
        else:
            self.tab_orig_btn.configure(
                fg_color="transparent", text_color=C["text_muted"],
                font=ctk.CTkFont(size=12))
            self.tab_anal_btn.configure(
                fg_color=C["elevated"], text_color=C["text"],
                font=ctk.CTkFont(size=12, weight="bold"))
            if self.pil_processed:
                self.canvas.set_image(self.pil_processed, reset=False)

    # 
    # Zoom butonları
    # 
    def _zoom_in(self):
        self.canvas._zoom = min(ZoomCanvas.ZOOM_MAX, self.canvas._zoom * 1.2)
        self.canvas._redraw()

    def _zoom_out(self):
        self.canvas._zoom = max(ZoomCanvas.ZOOM_MIN, self.canvas._zoom / 1.2)
        self.canvas._redraw()

    def _zoom_reset(self):
        self.canvas._fit_to_canvas()

    # 
    # Status helper
    # 
    def _set_status(self, msg, color=None):
        self.lbl_status.configure(
            text=msg,
            text_color=color or C["text_dim"],
        )

    def _reset_det_list(self):
        for w in self.det_scroll.winfo_children():
            w.destroy()
        ctk.CTkLabel(
            self.det_scroll,
            text="Henüz analiz yapılmadı.",
            font=ctk.CTkFont(size=11),
            text_color=C["text_dim"],
        ).pack(pady=24)

    # 
    # Model yükle
    # 
    def _load_model(self):
        path = self.model_entry.get().strip()
        if not os.path.exists(path):
            self.after(0, lambda: (
                self.conn_dot.configure(text="● MODEL YOK", text_color=C["red"]),
                self._set_status("Model dosyası bulunamadı!", C["red"])
            ))
            return
        if YOLO is None:
            self.after(0, lambda: self._set_status("ultralytics kurulu değil!", C["red"]))
            return
        try:
            self.after(0, lambda: self.progress.set(0.3))
            self.model = YOLO(path)
            self.after(0, self._on_model_loaded)
        except Exception as e:
            # Python, except blogu bitince "e" degiskenini siler; mesaj once kopyalanir
            msg = str(e)
            self.after(0, lambda m=msg: (
                self.conn_dot.configure(text="● HATA", text_color=C["red"]),
                self._set_status(f"Model yüklenemedi: {m}", C["red"])
            ))

    def _on_model_loaded(self):
        self.progress.set(1.0)
        self.conn_dot.configure(text="● HAZIR", text_color=C["green"])
        self._set_status("Model hazır.", C["green"])
        if self.cv_image is not None:
            self.btn_analyze.configure(
                state="normal",
                text="Analiz Et",
                fg_color="#182535",
                border_color="#2c4c70",
                text_color="#52a0ff"
            )

    # 
    # Görsel yükle
    # 
    def load_image(self):
        path = filedialog.askopenfilename(
            title="PCB Görseli Seç",
            filetypes=[("Görsel", "*.png;*.jpg;*.jpeg;*.bmp;*.tiff")]
        )
        if not path:
            return
        img = safe_imread(path)
        if img is None:
            messagebox.showerror("Hata", "Görsel okunamadı.")
            return

        self.cv_image      = img
        self.cv_processed  = None
        self.pil_processed = None
        self.detections    = []

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.pil_original = Image.fromarray(rgb)

        fname = Path(path).name
        short = fname if len(fname) < 30 else fname[:27] + "…"
        self.lbl_file.configure(text=short, text_color=C["text_sec"])

        h, w = img.shape[:2]
        self._set_status(f"{fname}  •  {w}×{h} px", C["text_muted"])

        # Placeholder sil
        if self._placeholder:
            self._hide_placeholder()

        self.canvas.set_image(self.pil_original, reset=True)
        self._switch_tab("original")
        self._reset_det_list()
        self.lbl_total.configure(text="—")
        self.lbl_speed.configure(text="—")
        self.tab_anal_btn.configure(state="disabled",
                                    fg_color="transparent",
                                    text_color=C["text_dim"])
        self.progress.set(0)
        self.btn_save.configure(state="disabled")
        self.btn_csv.configure(state="disabled")

        if self.model is not None:
            self.btn_analyze.configure(
                state="normal",
                text="Analiz Et",
                fg_color="#182535",
                border_color="#2c4c70",
                text_color="#52a0ff"
            )

    # 
    # Analiz
    # 
    def start_analysis(self):
        if self.cv_image is None:
            messagebox.showwarning("Uyarı", "Önce bir görsel seçin.")
            return
        if self.model is None:
            messagebox.showerror("Hata", "Model henüz yüklenmedi.")
            return
        self.btn_analyze.configure(
            state="disabled",
            text="Analiz Ediliyor...",
            fg_color="#141416",
            border_color="#2c2c2e",
            text_color="#636366"
        )
        self.btn_load.configure(state="disabled")
        self.progress.set(0.05)
        self._set_status("YOLO çıkarımı yapılıyor…", C["accent"])
        threading.Thread(target=self._run_inference, daemon=True).start()

    def _run_inference(self):
        conf   = 0.25
        nms    = 0.45
        device = 0 if torch.cuda.is_available() else "cpu"
        t0     = time.time()
        try:
            try:
                preds = sliced_inference(
                    model=self.model, image=self.cv_image,
                    slice_size=512, overlap_ratio=0.25,
                    conf_threshold=conf, nms_threshold=nms,
                    imgsz=512, device=device,
                )
            except Exception as slice_err:
                print(f"[UYARI] Dilimli cikarim calismadi, standart tahmine geciliyor: {slice_err!r}")
                results = self.model.predict(
                    self.cv_image, conf=conf, iou=nms,
                    verbose=False, device=device, imgsz=512
                )[0]
                preds = []
                if len(results.boxes) > 0:
                    for i in range(len(results.boxes)):
                        preds.append({
                            'box':      list(results.boxes.xyxy[i].cpu().numpy()),
                            'score':    float(results.boxes.conf[i]),
                            'class_id': int(results.boxes.cls[i]),
                        })

            duration = time.time() - t0
            out = self.cv_image.copy()
            detections = []

            for p in preds:
                x1, y1, x2, y2 = map(int, p['box'])
                sc   = float(p['score'])
                name = CLASS_NAMES[p['class_id']] if p['class_id'] < len(CLASS_NAMES) else f"cls_{p['class_id']}"
                detections.append({"name": name, "score": sc, "box": (x1, y1, x2, y2)})

                color  = get_bgr(name)
                H, W   = out.shape[:2]
                thick  = max(2, min(W, H) // 350)
                fs     = max(0.38, min(W, H) / 950)
                ov     = out.copy()
                cv2.rectangle(ov, (x1, y1), (x2, y2), color, -1)
                cv2.addWeighted(ov, 0.22, out, 0.78, 0, out)
                cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
                label  = f"{name}  {sc*100:.0f}%"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
                cv2.rectangle(out, (x1, y1 - th - 8), (x1 + tw + 6, y1), (18, 18, 20), -1)
                cv2.putText(out, label, (x1 + 3, y1 - 3),
                            cv2.FONT_HERSHEY_SIMPLEX, fs, color,
                            max(1, thick // 2), cv2.LINE_AA)

            self.detections    = detections
            self.cv_processed  = out
            rgb                = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
            self.pil_processed = Image.fromarray(rgb)

            self.after(0, lambda: self._on_inference_done(duration))
        except Exception as e:
            msg = str(e)
            self.after(0, lambda m=msg: self._on_inference_error(m))

    def _on_inference_done(self, duration):
        self.progress.set(1.0)
        self.btn_analyze.configure(
            state="normal",
            text="Analiz Et",
            fg_color="#182535",
            border_color="#2c4c70",
            text_color="#52a0ff"
        )
        self.btn_load.configure(state="normal")
        self.btn_save.configure(state="normal")
        self.btn_csv.configure(state="normal")

        n = len(self.detections)
        self.lbl_total.configure(text=str(n))
        self.lbl_speed.configure(text=f"{duration:.2f}")

        self.tab_anal_btn.configure(state="normal")
        self._switch_tab("analyzed")
        self._fill_det_list()
        self._set_status(
            f"✓  {n} bileşen tespit edildi  •  {duration:.2f}s",
            C["green"]
        )

    def _on_inference_error(self, err):
        self.progress.set(0)
        self.btn_analyze.configure(
            state="normal",
            text="Analiz Et",
            fg_color="#182535",
            border_color="#2c4c70",
            text_color="#52a0ff"
        )
        self.btn_load.configure(state="normal")
        messagebox.showerror("Analiz Hatası", f"Çıkarım başarısız:\n{err}")
        self._set_status("Analiz başarısız!", C["red"])

    # 
    # Tespit Listesi (kart tarzı)
    # 
    def _fill_det_list(self):
        for w in self.det_scroll.winfo_children():
            w.destroy()

        # Gruplama ve filtreleme
        groups = {}
        for d in self.detections:
            if d["score"] < 0.25:
                continue
            groups.setdefault(d["name"], []).append(d["score"])

        n_types = len(groups)
        n_total = sum(len(v) for v in groups.values())
        self.lbl_count_sum.configure(
            text=f"{n_types} tür  •  {n_total} adet")

        if not groups:
            ctk.CTkLabel(self.det_scroll,
                         text="Eşik altı — tespit yok.",
                         font=ctk.CTkFont(size=11),
                         text_color=C["text_dim"]).pack(pady=20)
            return

        for name, scores in sorted(groups.items(), key=lambda x: -len(x[1])):
            count = len(scores)
            avg   = sum(scores) / count * 100
            hc    = get_hex(name)

            # Kart wrapper
            card = tk.Frame(self.det_scroll,
                            bg=C["elevated"],
                            highlightbackground=C["separator"],
                            highlightthickness=1)
            card.pack(fill="x", pady=2, padx=0)

            # Sol renk cizgisi
            tk.Frame(card, bg=hc, width=3).pack(side="left", fill="y")

            # İçerik (Grid layout)
            inner = tk.Frame(card, bg=C["elevated"])
            inner.pack(side="left", fill="both", expand=True,
                       padx=8, pady=6)
            inner.columnconfigure(0, weight=1)
            inner.columnconfigure(1, weight=0)

            # İsim (sol üst)
            tk.Label(inner, text=name.upper(),
                     bg=C["elevated"], fg=hc,
                     font=("Segoe UI", 10, "bold"),
                     anchor="w").grid(row=0, column=0, sticky="w")

            # Adet pill (sağ üst) - Belirgin macOS stili
            pill = tk.Label(inner,
                            text=f" {count} adet ",
                            bg="#1e1e20", fg="#ffffff",
                            font=("Segoe UI", 9, "bold"),
                            relief="flat", bd=0, padx=6, pady=2)
            pill.grid(row=0, column=1, sticky="e", padx=(8, 0))

            # Progress bar (sol alt)
            bar_wrap = ctk.CTkFrame(inner, fg_color="transparent", height=14)
            bar_wrap.grid(row=1, column=0, sticky="ew", pady=(4, 0))
            bar_wrap.pack_propagate(False)

            bar = ctk.CTkProgressBar(
                bar_wrap,
                height=4,
                progress_color=hc,
                fg_color=C["separator"],
                corner_radius=2,
            )
            bar.set(avg / 100)
            bar.pack(fill="x", expand=True, pady=5)

            # Yüzde etiketi (sağ alt)
            tk.Label(inner,
                     text=f"%{avg:.0f}",
                     bg=C["elevated"], fg=C["text_muted"],
                     font=("Segoe UI", 9, "bold"),
                     width=4, anchor="e").grid(row=1, column=1, sticky="e", pady=(4, 0), padx=(8, 0))

    # 
    # Diğer
    # 
    def browse_model(self):
        path = filedialog.askopenfilename(
            title="YOLO Ağırlığı Seç",
            filetypes=[("PyTorch", "*.pt")]
        )
        if path:
            self.model_path = path
            self.model_entry.delete(0, "end")
            self.model_entry.insert(0, path)
            self.model = None
            self.conn_dot.configure(text="● YÜKLENİYOR", text_color=C["text_muted"])
            self.progress.set(0)
            threading.Thread(target=self._load_model, daemon=True).start()

    def save_image(self):
        if self.cv_processed is None:
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")]
        )
        if path:
            if safe_imwrite(path, self.cv_processed):
                messagebox.showinfo("Kaydedildi", "Görsel kaydedildi.")
                self._set_status("Görsel kaydedildi.", C["green"])
            else:
                messagebox.showerror("Hata", "Kayıt başarısız!")

    def export_csv(self):
        if not self.detections:
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv")]
        )
        if path:
            try:
                import csv
                with open(path, "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(["Bileşen", "Güven", "x1", "y1", "x2", "y2"])
                    for d in self.detections:
                        x1, y1, x2, y2 = d["box"]
                        w.writerow([d["name"], f"{d['score']:.4f}", x1, y1, x2, y2])
                messagebox.showinfo("Kaydedildi", "CSV kaydedildi.")
                self._set_status("CSV kaydedildi.", C["green"])
            except Exception as e:
                messagebox.showerror("Hata", f"CSV yazılamadı:\n{e}")


# YARDIMCI FONKSİYONLAR
def _grp(parent, text, row):
    """Grup başlığı."""
    ctk.CTkLabel(
        parent, text=text,
        font=ctk.CTkFont(size=9, weight="bold"),
        text_color=C["text_dim"],
        anchor="w",
    ).grid(row=row, column=0, padx=16, pady=(10, 2), sticky="w")

def _div(parent, row):
    """Yatay ince çizgi ayırıcı."""
    tk.Frame(parent, bg=C["separator"], height=1).grid(
        row=row, column=0, sticky="ew", padx=0, pady=4)

def _mac_btn(parent, text, row, icon="", color=None, hover=None,
             text_color=None, state="normal", command=None):
    """macOS tarzı tam genişlik buton."""
    btn = ctk.CTkButton(
        parent,
        text=f"{icon}  {text}" if icon else text,
        height=36, corner_radius=9,
        fg_color=color or C["elevated2"],
        hover_color=hover or C["border"],
        text_color=text_color or C["text"],
        font=ctk.CTkFont(size=12),
        state=state,
        command=command,
        anchor="w",
    )
    btn.grid(row=row, column=0, padx=14, pady=(2, 2), sticky="ew")
    return btn


# ÇALIŞTIR
if __name__ == "__main__":
    app = PCBDashboard()
    app.mainloop()