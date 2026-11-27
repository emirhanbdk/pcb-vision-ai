<!-- English summary -->
> **PCB-Vision AI** — Automatic detection of 22 classes of electronic components on
> high-resolution PCB images, using YOLOv8 with sliced inference (SAHI) and class-wise NMS.
> Achieves **64.2% mAP@50**, a +14.8 point improvement over the baseline.
> *Full documentation below is in Turkish.*

---

# PCB-Vision AI

> Yüksek çözünürlüklü PCB fotoğraflarında **22 sınıf** elektronik bileşeni otomatik tespit
> eden kalite kontrol sistemi. YOLOv8 + dilimlenmiş çıkarım (SAHI) ile **%64,2 mAP@50**.

`YOLOv8` · `SAHI` · `PyTorch` · `OpenCV` · `FastAPI` · `React` · `CustomTkinter`

![örnek tespit](docs/ornek_tespit.png)

---

## Problem

Bir PCB fotoğrafında 1 mm'lik bir direnç ile 40 mm'lik bir pil yuvası yan yana durur.
Standart nesne tespit modelleri görüntüyü 512×512'ye küçültürken o milimetrik bileşeni
**birkaç piksele** indirger ve kaybeder.

8K çözünürlüğe kadar çıkan kart fotoğraflarında bu, kalite kontrol otomasyonunun
önündeki temel engeldir.

## Çözüm: hibrit dilimlenmiş çıkarım

```
Girdi görüntüsü (8K'ya kadar)
   │
   ├─► Kanal 1: Tam görüntü üzerinde tahmin ──► büyük bileşenler
   │            (röle, pil, ekran, trafo)         yakalanır
   │
   └─► Kanal 2: %25 çakışmalı dilimlere böl,
                her dilimde ayrı tahmin,      ──► milimetrik bileşenler
                koordinatları global uzaya        yakalanır
                geri dönüştür
                     │
                     ▼
        Sınıf bazlı NMS (torchvision.ops.nms + sınıf offset'i)
        → dilim sınırlarındaki mükerrer kutular elenir
                     │
                     ▼
              Nihai tespit listesi
```

Dilim boyutu görüntü genişliğine göre otomatik seçilir.

## Sonuçlar

| Model | Eğitim çözünürlüğü | Veri | Çıkarım | mAP@50 |
| :--- | :---: | :--- | :--- | ---: |
| Baseline (v1) | 512 px | Ham | Standart | %49,40 |
| v2 | 640 px | Ham | Standart | %44,43 |
| Optimized v3 | 640 px | Ham + hiperparametre | Standart | %44,75 |
| Cleaned & Augmented (v4) | 512 px | **Temizlenmiş** | Standart | %58,20 |
| **Sliced (v5)** | 512 px | **Temizlenmiş + dilimlenmiş** | **SAHI hibrit** | **%64,20** |

**Baseline'a göre +14,8 puan.**

### Asıl kazanç mimariden değil veriden geldi

Model mimarisinde değişikliğe gidilmeden önce veri seti üzerinde çalışıldı:

- `switch` olarak yanlış etiketlenmiş bileşenler `button` sınıfına düzeltildi ve
  56 yeni buton görseli eklendi. Buton sınıfının mAP değeri **%22'den %73'e** çıktı.
- IoU > %85 olan mükerrer kutular otomatik temizlendi.
- Veri setinde neredeyse hiç örneği olmayan sınıflar için kırpma ve çoğaltma ile
  sentetik görsel üretildi.

Aynı eğitim çözünürlüğünde (512 px) veri temizliği tek başına **+8,8 puan** kazandırdı
(v1 → v4). Dilimlenmiş çıkarım bunun üzerine **+6 puan** daha ekledi (v4 → v5).
640 px denemeleri (v2, v3) ham veriyle daha düşük sonuç verdiği için 512 px'te devam edildi.

### Donanım kısıtı

Eğitim **2 GB VRAM'li bir dizüstü ekran kartında** yapıldı. Python sürecinin öncelik
seviyesi yükseltilip bellek kullanımı adım adım izlenerek eğitim hızı yaklaşık
**üç katına** çıkarıldı.

## Kurulum

```bash
git clone https://github.com/emirhanbdk/pcb-vision-ai.git
cd pcb-vision-ai
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

`best.pt` model ağırlıkları (5,96 MB) repoya dahildir, ayrıca indirmeye gerek yoktur.

## Kullanım

**Web dashboard (FastAPI):**
```bash
python server.py
```
Ardından tarayıcıdan `http://localhost:8000`

Sunucu varsayılan olarak yalnızca bu bilgisayardan erişilebilir (`127.0.0.1`).
Yerel ağdan erişim gerekiyorsa bilinçli olarak açın: `set PCB_HOST=0.0.0.0`.

API'nin sınırları:
- 25 MB'tan büyük istekler, dosya okunmadan önce reddedilir.
- Çözünürlüğü 80 megapikseli aşan görüntüler, açılmadan önce başlıktan okunup reddedilir.
- Aralık dışı parametreler (`conf`, `nms`, `slice_size`, `overlap` en fazla 0,5) ve
  400'den fazla dilim üretecek ayarlar reddedilir.

**React arayüzü (geliştirme sunucusu, Node.js 18+ gerekir):**
```bash
python server.py          # ayrı bir terminalde açık kalsın
cd frontend
npm install
npm run dev
```
Ardından `http://localhost:5173`. Vite, `/predict` isteklerini `127.0.0.1:8000`'e yönlendirir.

**Masaüstü uygulaması:**
```bash
python gui.py
```

**Komut satırından tek görüntü:**
```bash
python pcb_tahmin.py --model best.pt --image sample_images/PCBA_101.jpg --conf 0.25 --slice-size 512
```

`sample_images/` klasöründe test setinden seçilmiş 5 örnek görüntü bulunur; veri setini
indirmeden sistemi deneyebilirsiniz.

**API'ye istek:**
```bash
curl -X POST http://localhost:8000/predict -F "file=@ornek.jpg" -F "conf=0.25" -F "use_slicing=true"
```

## Proje yapısı

```
pcb-vision-ai/
├── pcb_tahmin.py             SAHI çıkarım motoru, sınıf bazlı NMS, mAP@50 hesabı
├── server.py                 FastAPI backend, dashboard host
├── gui.py                    CustomTkinter masaüstü uygulaması
├── pcb_vision_dashboard.html Web dashboard (Tailwind + Vanilla JS, zoom/pan)
├── frontend/                 React + Vite arayüz
├── best.pt                   YOLOv8 ağırlıkları (22 sınıf)
├── sample_images/            Test setinden 5 örnek görüntü
├── docs/mimari.md            Mimari, çıkarım akışı ve veri hazırlığı notları
└── requirements.txt
```

## Veri seti

Model, Kaggle'daki [PCB Component Detection Consolidated Dataset](https://www.kaggle.com/datasets/aryanstein/pcb-component-detection-consolidated-dataset)
(Aryanstein, Apache 2.0 lisansı) üzerinde eğitilmiştir. Bu veri seti; pcb-oriented-detection,
FICS-PCB, PCB-Vision, CompDetect ve pcb-component-detection veri setlerinin YOLO formatında
birleştirilmiş hâlidir. Etiket düzeltmeleri, mükerrer kutu temizliği ve eklenen sentetik
görseller bu çalışmada yapılmıştır. `sample_images/` klasöründeki görseller bu veri
setinin test bölümünden alınmıştır.

Eğitim veri seti boyutu nedeniyle repoya dahil edilmemiştir. Veri seti üzerinde
değerlendirme çalıştırmak için `PCB_DATASET_ROOT` ortam değişkenini veri seti
klasörüne ayarlayın:

```bash
set PCB_DATASET_ROOT=D:\yol\pcb-detection
python pcb_tahmin.py --eval
```

Veri hazırlama ve temizlik adımlarının ayrıntısı [`docs/mimari.md`](docs/mimari.md) dosyasındadır.

## Bilinen sınırlamalar

- Test setinde yeterli örneği bulunmayan sınıflarda başarım düşüktür; ilgili sınıflar
  sentetik veriyle desteklenmiştir.
- Model 2 GB VRAM kısıtıyla eğitilmiştir; daha uzun eğitim ve daha büyük YOLOv8
  varyantlarıyla daha yüksek mAP mümkündür.
- Dilimleme çıkarım süresini artırır (tam görüntü + N dilim).

## Lisans

Bu repodaki kod MIT lisanslıdır.

Model eğitimi ve çıkarım [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
ile yapılmıştır. Ultralytics kütüphanesi ve onunla eğitilen `best.pt` ağırlıkları
[AGPL-3.0](https://www.ultralytics.com/license) koşullarına tabidir. Projeyi ticari
bir üründe kullanmak için Ultralytics lisans koşullarını ayrıca inceleyin.
