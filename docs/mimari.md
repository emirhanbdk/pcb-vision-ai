# Mimari ve tasarım notları

PCB-Vision AI'nin nasıl çalıştığına ve geliştirirken verdiğim kararlara dair notlar.
Kurulum ve kullanım için ana [README](../README.md) dosyasına bakabilirsiniz.

## Bileşenler

| Dosya | Görevi |
| :--- | :--- |
| `pcb_tahmin.py` | Çıkarım: dilimleme, sınıf bazlı NMS, mAP@50 hesabı ve komut satırı kullanımı |
| `server.py` | FastAPI sunucusu: `/predict` uç noktası ve web arayüzü |
| `pcb_vision_dashboard.html` | Tarayıcı arayüzü (Tailwind ve JavaScript), yakınlaştırma ve kaydırma destekli |
| `frontend/` | Aynı arayüzün React + Vite sürümü |
| `gui.py` | Sunucu gerektirmeyen masaüstü uygulaması (CustomTkinter) |
| `best.pt` | 22 sınıf için eğitilmiş YOLOv8 ağırlıkları |

Üç arayüz de aynı çıkarım fonksiyonunu kullanıyor. Web arayüzleri buna `server.py`
üzerinden, masaüstü uygulaması doğrudan erişiyor.

## Çıkarım akışı

1. Görüntü önce bütün olarak modele veriliyor. Röle, pil ve ekran gibi büyük bileşenler
   bu adımda yakalanıyor.
2. Aynı görüntü %25 çakışmalı karelere bölünüyor (varsayılan 512 piksel) ve her kare ayrı
   değerlendiriliyor. Küçük bileşenler bu adımda yakalanıyor.
3. Karelerden gelen kutular görüntünün genel koordinatlarına taşınıyor.
4. İki adımın sonuçları birleştirilip sınıf bazlı NMS uygulanıyor. Kare sınırlarında aynı
   bileşen için oluşan tekrar kutular eleniyor. Farklı sınıflardan üst üste binen kutular
   birbirini bastırmıyor.

## Veri hazırlığı

Doğruluktaki artışın çoğu modelden değil, veri setindeki düzeltmelerden geldi:

- `switch` olarak yanlış etiketlenmiş örnekleri `button` sınıfına taşıdım ve 56 yeni
  buton görseli ekledim.
- IoU değeri %85'in üzerindeki tekrar etiketleri otomatik olarak temizledim.
- Örneği çok az olan sınıflar için kırpma ve çoğaltmayla ek görseller ürettim.

Aynı eğitim çözünürlüğünde (512 px) bu düzenlemeler mAP@50 değerini %49,40'tan %58,20'ye
çıkardı. Dilimli çıkarım sonucu %64,20'ye taşıdı.

## Güvenlik ve sınırlar

- Sunucu varsayılan olarak yalnızca yerel makineden erişilebilir (`127.0.0.1`).
- CORS yalnızca yerel arayüz adreslerine açık.
- 25 MB'tan büyük istekler, gövde okunmadan `Content-Length` üzerinden reddediliyor.
- Görüntünün çözünürlüğü dosya açılmadan başlığından okunuyor. 80 megapikseli aşan
  görüntüler işlenmiyor; OpenCV'nin kendi sınırı da aynı değere ayarlı.
- Tek görüntüde en fazla 400 dilim çalıştırılıyor, `overlap` en fazla 0,5 olabiliyor.
- Tahmin ayrı bir iş parçacığında çalışıyor. Uzun bir analiz diğer istekleri bekletmiyor.
- Sunucuya ulaşılamadığında arayüz örnek ya da uydurma sonuç göstermiyor, açık bir hata
  mesajı veriyor.

## Geliştirilebilecekler

- Daha büyük bir YOLOv8 modeli ve daha uzun eğitim (mevcut model 2 GB VRAM ile eğitildi).
- Dilim sayısı arttıkça çıkarım süresi uzuyor. Kareler toplu (batch) işlenerek
  hızlandırılabilir.
- Örneği az olan sınıflar için gerçek görsellerle genişletilmiş bir veri seti.
