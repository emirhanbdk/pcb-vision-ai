# PCB-Vision AI

English: Detection of 22 electronic component classes on high-resolution PCB images using
YOLOv8 with sliced inference (SAHI) and class-wise NMS. 64.2% mAP@50 on the test set,
14.8 points above the baseline model. Documentation is in Turkish.

Yüksek çözünürlüklü PCB fotoğraflarında 22 sınıf elektronik bileşeni tespit eden bir
kalite kontrol aracı. YOLOv8 ile eğittiğim modeli dilimli çıkarımla (SAHI) çalıştırıyorum.
Test setinde mAP@50 değeri %64,2.

Kullanılan araçlar: YOLOv8, SAHI, PyTorch, OpenCV, FastAPI, React, CustomTkinter

![örnek tespit](docs/ornek_tespit.png)

## Neden dilimli çıkarım

Bir PCB fotoğrafında 1 mm'lik bir direnç ile 40 mm'lik bir pil yuvası yan yana
durabiliyor. Model görüntüyü 512×512'ye küçülttüğünde küçük bileşenler birkaç piksele
iniyor ve kayboluyor. 8K'ya varan kart fotoğraflarında bu, otomatik kalite kontrolün
önündeki en büyük engel.

Bu yüzden tahmini iki kanalda yapıyorum:

1. Görüntünün tamamında tahmin. Röle, pil, ekran ve trafo gibi büyük bileşenler burada
   yakalanıyor.
2. Görüntüyü %25 çakışmalı dilimlere bölüp her dilimde ayrı tahmin. Küçük bileşenler
   burada yakalanıyor, kutular sonra tam görüntünün koordinatlarına taşınıyor.

İki kanalın sonuçlarını sınıf bazlı NMS ile birleştiriyorum (torchvision.ops.nms ve
sınıf offset'i). Böylece dilim sınırlarında aynı bileşen için oluşan tekrar kutular
eleniyor. Dilim boyutu görüntünün genişliğine göre otomatik seçiliyor.

## Sonuçlar

| Model | Eğitim çözünürlüğü | Veri | Çıkarım | mAP@50 |
| :--- | :---: | :--- | :--- | ---: |
| v1 (başlangıç) | 512 px | Ham | Standart | %49,40 |
| v2 | 640 px | Ham | Standart | %44,43 |
| v3 | 640 px | Ham, hiperparametre ayarı | Standart | %44,75 |
| v4 | 512 px | Temizlenmiş ve çoğaltılmış | Standart | %58,20 |
| v5 | 512 px | Temizlenmiş ve dilimlenmiş | SAHI (iki kanal) | %64,20 |

v5, başlangıç modelinden 14,8 puan yüksek.

### Kazancın çoğu veri temizliğinden geldi

Modeli değiştirmeden önce veri seti üzerinde çalıştım:

- `switch` olarak yanlış etiketlenmiş bileşenleri `button` sınıfına taşıdım ve 56 yeni
  buton görseli ekledim. Buton sınıfının mAP değeri %22'den %73'e çıktı.
- IoU değeri %85'in üstündeki tekrar kutuları otomatik olarak temizledim.
- Neredeyse hiç örneği olmayan sınıflar için kırpma ve çoğaltmayla sentetik görsel ürettim.

Aynı çözünürlükte (512 px) veri temizliği tek başına 8,8 puan kazandırdı (v1'den v4'e).
Dilimli çıkarım bunun üzerine 6 puan daha ekledi (v4'ten v5'e). 640 px denemeleri (v2,
v3) ham veriyle daha düşük sonuç verdiği için 512 px'te devam ettim.

### Donanım

Eğitimi 2 GB VRAM'li bir dizüstü ekran kartında yaptım. Python sürecinin önceliğini
yükseltip bellek kullanımını adım adım izleyerek eğitimi yaklaşık üç kat hızlandırdım.

## Kurulum

```bash
git clone https://github.com/emirhanbdk/pcb-vision-ai.git
cd pcb-vision-ai
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Model ağırlıkları (`best.pt`, 5,96 MB) repoda, ayrıca indirmeniz gerekmiyor.

## Kullanım

Web arayüzü (FastAPI):
```bash
python server.py
```
Ardından tarayıcıda `http://localhost:8000` adresini açın.

Sunucu varsayılan olarak yalnızca bu bilgisayardan erişilebilir (`127.0.0.1`). Yerel
ağdan erişmek gerekirse `set PCB_HOST=0.0.0.0` ile açabilirsiniz.

Sunucu şu istekleri işlemeden reddediyor:
- 25 MB'tan büyük istekler (dosya okunmadan önce)
- Çözünürlüğü 80 megapikseli aşan görüntüler (görüntü açılmadan, başlığından kontrol ediliyor)
- Aralık dışı parametreler (`conf`, `nms`, `slice_size`; `overlap` en fazla 0,5) ve
  400'den fazla dilim üretecek ayarlar

React arayüzü (geliştirme sunucusu, Node.js 18 veya üzeri gerekiyor):
```bash
python server.py          # ayrı bir terminalde açık kalsın
cd frontend
npm install
npm run dev
```
Ardından `http://localhost:5173`. Vite, `/predict` isteklerini `127.0.0.1:8000`'e yönlendiriyor.

Masaüstü uygulaması:
```bash
python gui.py
```

Komut satırından tek görüntü:
```bash
python pcb_tahmin.py --model best.pt --image sample_images/PCBA_101.jpg --conf 0.25 --slice-size 512
```

`sample_images/` klasöründe test setinden 5 örnek görüntü var. Veri setini indirmeden
denemek için bunları kullanabilirsiniz.

API'ye doğrudan istek:
```bash
curl -X POST http://localhost:8000/predict -F "file=@ornek.jpg" -F "conf=0.25" -F "use_slicing=true"
```

## Dosyalar

```
pcb-vision-ai/
├── pcb_tahmin.py             Dilimli çıkarım, sınıf bazlı NMS, mAP@50 hesabı
├── server.py                 FastAPI sunucusu ve web arayüzü
├── gui.py                    CustomTkinter masaüstü uygulaması
├── pcb_vision_dashboard.html Web arayüzü (Tailwind ve JavaScript, yakınlaştırma/kaydırma)
├── frontend/                 React + Vite arayüzü
├── best.pt                   YOLOv8 ağırlıkları (22 sınıf)
├── sample_images/            Test setinden 5 örnek görüntü
├── docs/mimari.md            Çıkarım akışı ve veri hazırlığı notları
└── requirements.txt
```

## Veri seti

Modeli Kaggle'daki [PCB Component Detection Consolidated Dataset](https://www.kaggle.com/datasets/aryanstein/pcb-component-detection-consolidated-dataset)
üzerinde eğittim (Aryanstein, Apache 2.0 lisansı). Bu set pcb-oriented-detection,
FICS-PCB, PCB-Vision, CompDetect ve pcb-component-detection veri setlerinin YOLO
formatında birleştirilmiş hâli. Etiket düzeltmelerini, tekrar kutu temizliğini ve
sentetik görselleri ben ekledim. `sample_images/` klasöründeki görseller aynı setin test
bölümünden.

Veri setini boyutu nedeniyle repoya koymadım. Değerlendirme çalıştırmak için
`PCB_DATASET_ROOT` ortam değişkenini veri setinin klasörüne ayarlayın:

```bash
set PCB_DATASET_ROOT=D:\yol\pcb-detection
python pcb_tahmin.py --eval
```

Veri hazırlığının ayrıntıları [`docs/mimari.md`](docs/mimari.md) dosyasında.

## Bilinen sınırlamalar

- Test setinde az örneği olan sınıflarda başarım düşük. Bu sınıfları sentetik veriyle
  destekledim.
- Modeli 2 GB VRAM ile eğittim. Daha uzun eğitim ve daha büyük bir YOLOv8 modeliyle mAP
  yükselebilir.
- Dilimleme çıkarım süresini uzatıyor (tam görüntü artı her dilim için ayrı tahmin).

## Lisans

Kod MIT lisanslı.

Eğitim ve çıkarımda [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
kullandım. Ultralytics kütüphanesi ve onunla eğitilen `best.pt` ağırlıkları
[AGPL-3.0](https://www.ultralytics.com/license) koşullarına tabi. Ticari bir üründe
kullanmadan önce Ultralytics'in lisans koşullarını inceleyin.
