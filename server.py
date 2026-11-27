import io
import os
import time
from pathlib import Path

# Guvenlik sinirlari
MAX_UPLOAD_BYTES = 25 * 1024 * 1024      # 25 MB
MAX_IMAGE_PIXELS = 80_000_000            # ~8K x 10K

# OpenCV, bu sinirdan buyuk goruntuleri hic acmaz (cv2 import edilmeden once ayarlanmali)
os.environ.setdefault("CV_IO_MAX_IMAGE_PIXELS", str(MAX_IMAGE_PIXELS))

import cv2
import numpy as np
import torch
from PIL import Image
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from ultralytics import YOLO

from pcb_tahmin import sliced_inference, CLASS_NAMES, MAX_SLICES

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(
    title="PCB-Vision AI Backend API",
    version="1.1.0"
)

# Varsayilan olarak yalnizca bu bilgisayardan erisim (PCB_HOST=0.0.0.0 ile ag erisimi acilabilir)
HOST = os.environ.get("PCB_HOST", "127.0.0.1")
PORT = int(os.environ.get("PCB_PORT", "8000"))

# PIL'in kendi "decompression bomb" korumasi da ayni sinirla calissin
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

# CORS: yalnizca yerel arayuzler (dashboard ve Vite gelistirme sunucusu)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        f"http://localhost:{PORT}", f"http://127.0.0.1:{PORT}",
        "http://localhost:5173", "http://127.0.0.1:5173",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.middleware("http")
async def limit_body_size(request: Request, call_next):
    """Buyuk istek govdesini, sunucu onu okuyup diske yazmadan once reddeder."""
    if request.method == "POST":
        length = request.headers.get("content-length")
        if length is None:
            return JSONResponse(status_code=411, content={"detail": "Content-Length gerekli."})
        try:
            too_big = int(length) > MAX_UPLOAD_BYTES + 1024 * 1024  # form alanlari icin 1 MB pay
        except ValueError:
            return JSONResponse(status_code=400, content={"detail": "Gecersiz Content-Length."})
        if too_big:
            return JSONResponse(status_code=413, content={"detail": "Dosya 25 MB sinirini asiyor."})
    return await call_next(request)


# YOLO Modelini Yukle
model_path = BASE_DIR / "best.pt"
if not model_path.exists():
    raise RuntimeError(f"YOLO model dosyasi bulunamadi: {model_path}")

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Model yukleniyor ({device})...")
model = YOLO(str(model_path))
print("Model basariyla yuklendi.")


def check_image_header(image_bytes: bytes):
    """Goruntuyu acmadan once basliktan boyutunu okur; asiri buyukse reddeder."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as im:
            w, h = im.size
    except Image.DecompressionBombError:
        raise HTTPException(status_code=413, detail="Gorsel cozunurlugu cok yuksek.")
    except Exception:
        raise HTTPException(status_code=400, detail="Gecersiz gorsel dosyasi.")
    if w * h > MAX_IMAGE_PIXELS:
        raise HTTPException(status_code=413, detail="Gorsel cozunurlugu cok yuksek.")


# Not: "async" degil; FastAPI bu fonksiyonu ayri bir is parcaciginda calistirir,
# boylece uzun suren tahmin diger istekleri bekletmez.
@app.post("/predict")
def predict_pcb(
    file: UploadFile = File(...),
    conf: float = Form(0.25),
    nms: float = Form(0.45),
    use_slicing: bool = Form(True),
    slice_size: int = Form(512),
    overlap: float = Form(0.25)
):
    """
    PCB goruntusu uzerinde YOLO modeli ile tahmin yapar.
    """
    # Parametre dogrulama (gecersiz degerler asiri yuke yol acabilir)
    if not (0.0 < conf <= 1.0 and 0.0 < nms <= 1.0):
        raise HTTPException(status_code=422, detail="conf ve nms 0 ile 1 arasinda olmali.")
    if not (128 <= slice_size <= 2048):
        raise HTTPException(status_code=422, detail="slice_size 128 ile 2048 arasinda olmali.")
    if not (0.0 <= overlap <= 0.5):
        raise HTTPException(status_code=422, detail="overlap 0 ile 0.5 arasinda olmali.")

    try:
        # Gorseli oku (boyut sinirli)
        image_bytes = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(image_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Dosya 25 MB sinirini asiyor.")

        # Cozunurluk kontrolu goruntu acilmadan once yapilir
        check_image_header(image_bytes)

        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="Gecersiz gorsel dosyasi.")

        H, W = img.shape[:2]
        device_str = 0 if torch.cuda.is_available() else "cpu"

        t_start = time.time()

        # Dilimleme (SAHI) veya standart tahmin
        if use_slicing:
            try:
                preds = sliced_inference(
                    model=model,
                    image=img,
                    slice_size=slice_size,
                    overlap_ratio=overlap,
                    conf_threshold=conf,
                    nms_threshold=nms,
                    imgsz=512,
                    device=device_str
                )
            except ValueError as ve:
                # Ornek: dilim sayisi MAX_SLICES sinirini asiyor
                raise HTTPException(status_code=422, detail=str(ve))
        else:
            results = model.predict(
                img,
                conf=conf,
                iou=nms,
                verbose=False,
                device=device_str,
                imgsz=512
            )[0]
            preds = []
            if len(results.boxes) > 0:
                xyxy = results.boxes.xyxy.cpu().numpy()
                conf_vals = results.boxes.conf.cpu().numpy()
                cls_ids = results.boxes.cls.cpu().numpy().astype(int)
                for i in range(len(xyxy)):
                    preds.append({
                        'box': list(xyxy[i]),
                        'score': conf_vals[i],
                        'class_id': cls_ids[i]
                    })

        t_duration = time.time() - t_start

        # Tespit sonuclarini formatla
        detections = []
        for p in preds:
            x1, y1, x2, y2 = map(int, p['box'])
            cls_id = int(p['class_id'])
            name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"Class_{cls_id}"

            detections.append({
                "name": name,
                "confidence": float(p['score']),
                "box": [x1, y1, x2, y2]
            })

        return JSONResponse(content={
            "status": "success",
            "detections": detections,
            "duration": round(t_duration, 3),
            "image_size": [W, H]
        })

    except HTTPException:
        raise
    except Exception as e:
        # Ic hata ayrintisi istemciye degil, sunucu konsoluna yazilir
        print(f"[HATA] /predict: {e!r}")
        raise HTTPException(status_code=500, detail="Tahmin sirasinda hata olustu.")


@app.get("/", response_class=FileResponse)
def read_index():
    """
    Web arayuzu ana sayfasini doner.
    """
    return FileResponse(BASE_DIR / "pcb_vision_dashboard.html")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT)
