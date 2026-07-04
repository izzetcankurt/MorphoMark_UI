# MorphoMark — 3D Kraniyofasiyal Landmark Arayüzü

Bir `.ply` yüz taramasını yükleyip eğitilmiş MVLM modeliyle **23 anatomik
landmark**'ı tahmin eden ve sonucu 3D olarak (mesh + üzerinde işaretli noktalar)
gösteren web arayüzü. Mevcut tahmin pipeline'ını (`predict_custom.CustomDeepMVLM`)
doğrudan import eder.

## Mimari

```
MorphoMark_UI/
├── Custom-Landmarks_C.json        # model config
├── model_best.pth                 # eğitilmiş checkpoint (~290 MB)
├── predict_custom.py              # CustomDeepMVLM (pipeline)
├── parse_config.py, model/, prediction/, utils/, utils3d/, ...
├── requirements_app.txt           # web uygulaması ek bağımlılıkları
└── app/
    ├── backend/
    │   ├── main.py                # FastAPI uygulaması
    │   └── pipeline.py            # model singleton + tahmin sarmalayıcısı
    ├── frontend/
    │   ├── index.html             # tek sayfa arayüz
    │   ├── style.css              # koyu tema
    │   └── app.js                 # three.js viewer + upload akışı
    └── uploads/                   # yüklenen .ply dosyaları (otomatik oluşur)
```

- Model ve config **sunucu açılırken bir kez** yüklenir (global singleton).
- Backend, frontend'i de statik olarak servis eder → tek port, ayrı bir frontend
  sunucusuna gerek yok.

## Önkoşullar

Pipeline bağımlılıkları (torch, vtk, numpy, scipy, scikit-image, imageio,
matplotlib, pillow) zaten kurulu bir Python ortamı. Bu repoda kullanılan ortam:
`~/Desktop/Deep-MVLM/.venv` (Python 3.13, torch 2.8, vtk 9.5). Web bağımlılıkları
o ortama kuruldu.

Kendi ortamına kurmak için:

```bash
pip install -r requirements_app.txt   # fastapi, uvicorn[standard], python-multipart
# pipeline bağımlılıkları zaten kuruluysa başka bir şey gerekmez
```

## Çalıştırma

```bash
cd app/backend
# bu repoda mevcut ortamı kullanarak:
~/Desktop/Deep-MVLM/.venv/bin/python -m uvicorn main:app --reload --port 8000
# veya ortam aktifse:
# uvicorn main:app --reload --port 8000
```

Sonra tarayıcıda: **http://localhost:8000**

> Not: `--reload` ile çalışırken model her yeniden yüklemede tekrar belleğe
> alınır. Sık değişiklik yapmıyorsan `--reload` olmadan başlat.

### Kullanım
1. Açılış ekranında bir `.ply` dosyasını sürükle-bırak veya **Dosya Seç**.
2. Loading ekranı (tahmin bu makinede CPU'da ~7 sn sürüyor; daha büyük taramalar
   veya GPU yoksa daha uzun olabilir).
3. 3D viewer: mesh + 23 renkli landmark küresi, etiketler, döndür/yakınlaş/kaydır.
   Sağ panelden bir landmark'a tıklayınca kamera oraya odaklanır. Sonuçları
   `.txt` (x y z, 23 satır) ve `.json` olarak indirebilirsin.

## API

| Endpoint | Açıklama |
|---|---|
| `POST /api/predict` | multipart `.ply` alır, `app/uploads/<uuid>.ply` olarak kaydeder, tahmini çalıştırır. Dönüş: `{ "mesh_url": "/uploads/<uuid>.ply", "landmarks": [ {"index":0,"name":"Tr","x":..,"y":..,"z":..}, ... ] }` |
| `POST /api/classify` | JSON `{ "landmarks": [{"name","x","y","z"}×23], "gender": "M"\|"F" }` alır, **Fold 2 Logistic Regression** ile iskeletsel sınıfı tahmin eder. Dönüş: `{ "predicted_class":"Class2", "predicted_index":1, "probabilities":{"Class1":..,"Class2":..,"Class3":..}, "fold":"fold2", "classifier":"LogisticRegression" }` |
| `GET /uploads/<f>` | yüklenen `.ply`'yi statik servis eder (three.js yükler) |
| `GET /api/health` | `{"status":"ok","device":"cuda"/"cpu","classifier":"ok"}` |
| `GET /` | tek sayfa arayüz |

## İskeletsel sınıf sınıflandırması (Class 1 / 2 / 3)

3B görünümde landmark'lar gösterildikten sonra **Sınıflandır** ile ayrı bir ekrana
geçilir; biyolojik cinsiyet seçilip analiz çalıştırılır ve ortodontik iskeletsel
sınıf (I / II / III) olasılıklarıyla gösterilir.

- **Model:** en başarılı olarak belirlenen **Fold 2 Logistic Regression**. Altı
  joblib dosyası `classification_models/` altında, sunucu açılışında bir kez
  yüklenir (`app/backend/classifier.py`): sınıflandırıcı + GPA referans şekli +
  RobustScaler + koordinat PCA + SelectKBest + PolynomialFeatures.
- **Ön işleme** `app/backend/classifier.py`, kök dizindeki `predict_class.py`
  fonksiyonlarını **doğrudan import ederek** CLI ile birebir aynı sonucu üretir:
  Nasion-merkezleme → Mid-Sagittal Plane projeksiyonu → GPA hizalama (ref. şekle)
  → klinik açı/oran/mesafe + GPA derinlik öznitelikleri → koordinatlara PCA →
  poly etkileşimleri → ölçekleme → SelectKBest → LogReg `predict_proba`.
- **Girdi:** 3B görünümde zaten tahmin edilmiş 23 landmark (mm) tekrar kullanılır;
  ağır MVLM modeli yeniden çalıştırılmaz.
- **Bağımlılık:** joblib modelleri `scikit-learn==1.8.0` ile kaydedildi; sürüm
  uyumsuzluğu `InconsistentVersionWarning` + olası geçersiz sonuç demektir
  (`requirements_app.txt`'te sabitli).

## Landmark sırası (ÖNEMLİ)

Modelin çıktı indeksi 0..22 → isim eşlemesi, ConfigC checkpoint'i için
**ampirik olarak doğrulandı** (görev promptundaki sıra bu modele ait değildi ve
yanlıştı). `data/raw/`'daki ground-truth dosyalarına karşı Hungarian eşleştirme
ile her taramada aynı sıra doğrulandı:

```
0 Tr  1 G  2 Pg  3 Gn  4 Me  5 Ex_R  6 End_R  7 End_L  8 Ex_L
9 Al_R  10 Al_L  11 Ch_R  12 N  13 Ch_L  14 Go_R  15 Go_L
16 Prn  17 Col  18 Sn  19 Phi  20 Ls  21 Stm  22 Li
```

İsimlendirme projenin GT dosyaları / `compare_landmarks.py` ile uyumludur:
`Col` = Columella (prompttaki "C"), `End_R/End_L` = Endocanthion (promptaki
"En_*"). idx 2 (Pg) ve 3 (Gn) bitişik çene noktalarıdır; sıraları taramaların
çoğunluğuna göredir. Sırayı değiştirmek için tek nokta: `app/backend/pipeline.py`
içindeki `LANDMARK_NAMES`.

Tahmin edilen landmark'lar `.ply` köşeleriyle **aynı koordinat uzayında** (mm)
olduğundan three.js'te ekstra dönüşüm olmadan mesh'in üzerine oturur.

## Dikkat / Tuzaklar

- **macOS + VTK ana thread kısıtı:** VTK macOS'ta Cocoa render penceresini
  yalnızca *ana thread*'de oluşturabilir. Bu yüzden tahmin, FastAPI threadpool'u
  yerine event-loop (ana) thread'inde **senkron** çalışır ve tek tahmin süresince
  loop'u bloklar (yerel tek kullanıcı için sorun değil). Headless Linux/GPU
  sunucuda bu kısıt yoktur; `MORPHOMARK_THREADPOOL=1` ile threadpool'a geçilebilir
  (Linux'ta zaten varsayılan açık).
- **`weights_only=False`:** Checkpoint bir `ConfigParser` nesnesi pickle'lıyor.
  Backend repo kökünden import edebildiği için (`pipeline.py` repo kökünü
  `sys.path`'e ekler ve cwd'yi repo köküne alır) `torch.load` sorunsuz çalışır.
- **Model bir kez yüklenir:** açılışta (~2 sn), her istekte değil.
- **Hız:** `n_views=48` render maliyetlidir. Hızlı önizleme için config'te
  `data_loader.args.n_views` değerini 16–24'e düşürebilirsin (doğruluk biraz
  düşer). Production'da 48 bırak.
- **Büyük dosyalar:** yüz taramaları onlarca MB olabilir; upload chunk'lar
  hâlinde diske yazılır, uvicorn'da varsayılan boyut limiti yoktur.

## Config / model yolları

Varsayılanlar repo kökünden alınır; ortam değişkenleriyle değiştirilebilir:

- `MORPHOMARK_CONFIG` → varsayılan `Custom-Landmarks_C.json`
- `MORPHOMARK_MODEL`  → varsayılan `model_best.pth`
