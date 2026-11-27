# Mimari ve tasarım notları

Bu belge, PCB-Vision AI'nin nasıl çalıştığını ve geliştirme sırasında alınan temel
kararları özetler. Kurulum ve kullanım için ana [README](../README.md) dosyasına bakınız.

## Bileşenler

| Dosya | Görevi |
| :--- | :--- |
| `pcb_tahmin.py` | Çıkarım motoru: dilimleme, sınıf bazlı NMS, mAP@50 hesabı, komut satırı arayüzü |
| `server.py` | FastAPI servisi: `/predict` uç noktası ve web arayüzünün sunulması |
| `pcb_vision_dashboard.html` | Tarayıcı arayüzü (Tailwind + JavaScript), yakınlaştırma ve kaydırma destekli |
| `frontend/` | Aynı arayüzün React + Vite sürümü |
| `gui.py` | Sunucu gerektirmeyen masaüstü uygulaması (CustomTkinter) |
| `best.pt` | 22 sınıf için eğitilmiş YOLOv8 ağırlıkları |

Üç arayüz de aynı çıkarım fonksiyonunu kullanır; web arayüzleri buna `server.py`
üzerinden, masaüstü uygulaması doğrudan erişir.

## Çıkarım akışı

1. Görüntü önce bütün hâliyle modele verilir. Bu adım röle, pil, ekran gibi büyük
   bileşenleri yakalar.
2. Aynı görüntü %25 çakışmalı karelere bölünür (varsayılan 512 piksel) ve her kare ayrı
   ayrı değerlendirilir. Küçük bileşenler bu adımda yakalanır.
3. Karelerden gelen kutular görüntünün genel koordinat sistemine taşınır.
4. İki adımın sonuçları birleştirilir ve sınıf bazlı NMS uygulanır. Böylece kare
   sınırlarında aynı bileşen için oluşan mükerrer kutular elenir; farklı sınıflardaki
   üst üste binen kutular birbirini bastırmaz.

## Veri hazırlığı

Doğruluktaki asıl artış model mimarisinden değil, veri setinin düzeltilmesinden geldi:

- `switch` olarak yanlış etiketlenmiş örnekler `button` sınıfına taşındı ve 56 yeni
  buton görseli eklendi.
- IoU değeri %85'in üzerindeki mükerrer etiketler otomatik olarak temizlendi.
- Örnek sayısı çok düşük sınıflar için kırpma ve çoğaltmayla ek görseller üretildi.

Aynı eğitim çözünürlüğünde (512 px) bu düzenlemeler mAP@50 değerini %49,40'tan
%58,20'ye çıkardı; dilimlenmiş çıkarım sonucu %64,20'ye taşıdı.

## Güvenlik ve sınırlar

- Sunucu varsayılan olarak yalnızca yerel makineden erişilebilir (`127.0.0.1`).
- CORS yalnızca yerel arayüz adreslerine açıktır.
- 25 MB'tan büyük istekler, gövde okunmadan önce `Content-Length` üzerinden reddedilir.
- Görüntünün çözünürlüğü dosya açılmadan önce başlıktan okunur; 80 megapikseli aşanlar
  işlenmez. OpenCV'nin kendi sınırı da aynı değere ayarlıdır.
- Tek görüntüde en fazla 400 dilim çalıştırılır; `overlap` en fazla 0,5 olabilir.
- Tahmin işlemi ayrı bir iş parçacığında çalışır, uzun bir analiz diğer istekleri bekletmez.
- Sunucuya ulaşılamadığında arayüz örnek veya tahmini sonuç göstermez; kullanıcıya
  açık bir hata mesajı verir.

## Geliştirmeye açık alanlar

- Daha büyük bir YOLOv8 varyantı ve daha uzun eğitim (mevcut model 2 GB VRAM ile eğitildi).
- Dilim sayısı arttıkça çıkarım süresi uzuyor; kareler toplu (batch) işlenerek
  hızlandırılabilir.
- Örneği az olan sınıflar için gerçek veriyle genişletilmiş bir veri seti.
