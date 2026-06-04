# 🎙️ Fake Voice Detection System V3 (Deepfake Audio Detector)

Yapay zeka (AI) tabanlı, bir ses kaydının gerçek bir insana mı yoksa bir yapay zekaya (Deepfake) mı ait olduğunu tespit eden güçlü bir masaüstü uygulaması ve derin öğrenme projesidir.

## 🚀 Özellikler

- **Kullanıcı Dostu Arayüz:** PyQt5 ile geliştirilmiş, sürükle-bırak desteği olan modern ve karanlık temalı (Dark Theme) masaüstü uygulaması.
- **Yüksek Başarımlı Model:** Mel-Spektrogram özellik çıkarımı ve özelleştirilmiş **ResNet18** mimarisi kullanılarak yüksek doğruluk oranlı ikili sınıflandırma (Binary Classification).
- **Geniş Dosya Desteği:** `.wav`, `.mp3`, `.flac`, `.ogg` ve `.m4a` ses formatlarını destekler.
- **Gerçek Zamanlı Analiz:** Modelin verdiği "Gerçek" ve "Sahte" olma olasılıklarını yüzdelik (% probability) olarak anlık gösterim.
- **Esnek Veri Seti Desteği:** Klasör tabanlı (örn. `real/`, `fake/` klasörleri) veya ASVspoof 2019 protokol formatı ile kolayca yeni model eğitebilme imkanı.

## 🛠️ Teknolojiler ve Bağımlılıklar

Proje aşağıdaki temel kütüphaneler üzerine inşa edilmiştir:

- **Programlama Dili:** Python 3.8+
- **Derin Öğrenme:** PyTorch, TorchVision, TorchAudio
- **Arayüz (GUI):** PyQt5
- **Ses İşleme:** Librosa, TorchAudio Transforms
- **Veri Bilimi ve Görselleştirme:** NumPy, Pandas, Scikit-Learn, Matplotlib, SciPy

## 📥 Kurulum

1. **Projeyi Klonlayın:**
   ```bash
   git clone https://github.com/kullanici_adiniz/FakeVoiceDetectionV3.git
   cd FakeVoiceDetectionV3
   ```

2. **Sanal Ortam (Virtual Environment) Oluşturun (Önerilen):**
   ```bash
   python -m venv venv
   # Windows için:
   venv\Scripts\activate
   # Linux/macOS için:
   source venv/bin/activate
   ```

3. **Gerekli Paketleri Yükleyin:**
   ```bash
   pip install -r requirements.txt
   ```

## 🎮 Kullanım

### Masaüstü Uygulamasını Çalıştırma (GUI)

Hazır eğitilmiş bir modeli test etmek veya görsel arayüz üzerinden ses analizi yapmak için masaüstü uygulamasını çalıştırın:

```bash
python desktop_app.py
```
> **Not:** Uygulamanın düzgün çalışabilmesi için eğitilmiş model ağırlıklarının `checkpoints/best_model.pth` yolunda bulunması gerekmektedir. Eğer bu dosya yoksa, uygulama sizi uyaracak ve test amaçlı rastgele sonuçlar üretecektir.

### Kendi Modelinizi Eğitme

Kendi veri setinizle modeli sıfırdan eğitmek için `train.py` dosyasını kullanabilirsiniz. 

Veri setinizi `data/` klasörü altına `real` (gerçek sesler) ve diğer isimlerle (sahte/deepfake sesler için ayrı klasör) klasörleyerek ekleyin. Ardından aşağıdaki komutu çalıştırın:

```bash
python train.py --train_dir data --batch_size 32 --epochs 10 --learning_rate 0.0001
```

Eğitim bittiğinde, en iyi model ağırlıkları otomatik olarak `checkpoints/best_model.pth` konumuna kaydedilecektir.

## 📂 Proje Yapısı

```text
FakeVoiceDetectionV3/
│
├── desktop_app.py         # PyQt5 Masaüstü GUI Uygulaması Ana Dosyası
├── train.py               # Modeli eğitmek için kullanılan eğitim scripti
├── model.py               # ResNet18 tabanlı yapay zeka modelinin mimarisi
├── dataset.py             # Ses verilerinin PyTorch Dataset yapısına çevrilmesi
├── preprocess.py          # Ses dosyalarının kırpılması, filtrelenmesi vb. ön işlemler
├── evaluate.py            # Eğitilmiş modeli test veri seti ile değerlendirme
├── predict.py             # Tekil ses dosyaları üzerinden CLI tahmini yapma
├── requirements.txt       # Projenin çalışması için gereken Python bağımlılıkları listesi
├── data/                  # Eğitim ve test ses verilerinin bulunduğu ana klasör
└── checkpoints/           # Eğitilmiş model (.pth) ağırlıklarının kaydedildiği klasör
```

## 📊 Model Mimarisi Hakkında

Projede, aslen görüntü işleme alanında kendini kanıtlamış olan **ResNet18** mimarisi kullanılmıştır. 
Ancak, bu mimarinin ses verilerini işleyebilmesi için aşağıdaki adımlar uygulanmıştır:
1. Ses verileri önce `AudioPreprocessor` ile standart 16kHz örnekleme hızına ve 4 saniye uzunluğa getirilir.
2. `Torchaudio` kullanılarak **Mel-Spektrogram** (64 mel bin) dönüşümü yapılır. Bu işlem, işitsel bir veriyi 1 kanallı (Grayscale) bir görüntüye (spektrogram) dönüştürür.
3. ResNet18'in ilk evrişim (Conv1) katmanı, standart 3 kanallı (RGB) yerine 1 kanallı spektrogram girişini kabul edecek şekilde modifiye edilmiştir.
4. Çıkış katmanı ise 2 sınıflı (0: Gerçek İnsan Sesi, 1: Sahte/Deepfake Ses) sınıflandırma yapacak şekilde ayarlanmıştır.

## 🤝 Katkıda Bulunma

Projeyi geliştirmeye yönelik her türlü katkıya (Pull Request, Bug Report, Feature Request) açığız. Karşılaştığınız sorunlar için lütfen bir Issue oluşturmaktan çekinmeyin.
