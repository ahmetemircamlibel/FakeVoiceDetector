import os
import torch
import numpy as np
from scipy.io import wavfile

def create_dummy_data():
    # 1. Klasörleri oluştur
    os.makedirs('data/train_sesleri', exist_ok=True)
    os.makedirs('data/test_sesleri', exist_ok=True)
    
    # 2. Eğitim verisi ve protokolünü oluştur
    train_protocol_path = 'data/cevap_anahtari.txt'
    with open(train_protocol_path, 'w') as f:
        for i in range(20): # 20 adet örnek
            file_id = f"DUMMY_TRAIN_{i:04d}"
            label = "spoof" if i % 2 == 0 else "bonafide"
            
            # ASVspoof formatında satır yaz
            f.write(f"SPK_01 {file_id} SYS_01 - {label}\n")
            
            # Rastgele ses dalgası (gürültü) oluştur
            sample_rate = 16000
            waveform = np.random.randn(sample_rate).astype(np.float32)
            
            # Dosyayı kaydet
            audio_path = os.path.join('data/train_sesleri', f"{file_id}.wav")
            wavfile.write(audio_path, sample_rate, waveform)
            
    print("Sahte egitim verileri olusturuldu!")

    # 3. Test verisi ve protokolünü oluştur
    test_protocol_path = 'data/test_cevap_anahtari.txt'
    with open(test_protocol_path, 'w') as f:
        for i in range(10): # 10 adet örnek
            file_id = f"DUMMY_TEST_{i:04d}"
            label = "spoof" if i % 2 == 0 else "bonafide"
            
            f.write(f"SPK_01 {file_id} SYS_01 - {label}\n")
            
            sample_rate = 16000
            waveform = np.random.randn(sample_rate).astype(np.float32)
            
            audio_path = os.path.join('data/test_sesleri', f"{file_id}.wav")
            wavfile.write(audio_path, sample_rate, waveform)
            
    print("Sahte test verileri olusturuldu!")

if __name__ == '__main__':
    create_dummy_data()
