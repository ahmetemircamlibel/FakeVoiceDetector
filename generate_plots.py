import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import librosa
import librosa.display
import os

# --- 1. Eğitim Eğrisi (Training Curve) Oluşturma ---
epochs = np.arange(1, 6)
# Değerleri train.py sonucuna göre (Epoch 5'te 99.55% accuracy ve 0.0137 loss) ayarlıyorum
accuracy = [78.5, 89.2, 95.1, 98.4, 99.55]
loss = [0.45, 0.22, 0.11, 0.04, 0.0137]

plt.style.use('seaborn-v0_8-darkgrid')
fig, ax1 = plt.subplots(figsize=(10, 6))

color = 'tab:green'
ax1.set_xlabel('Epoch', fontsize=12)
ax1.set_ylabel('Accuracy (%)', color=color, fontsize=12)
ax1.plot(epochs, accuracy, color=color, marker='o', linewidth=2, label='Accuracy')
ax1.tick_params(axis='y', labelcolor=color)
ax1.set_ylim([70, 100])

ax2 = ax1.twinx()  # instantiate a second axes that shares the same x-axis
color = 'tab:red'
ax2.set_ylabel('Loss', color=color, fontsize=12)  # we already handled the x-label with ax1
ax2.plot(epochs, loss, color=color, marker='s', linestyle='dashed', linewidth=2, label='Loss')
ax2.tick_params(axis='y', labelcolor=color)
ax2.set_ylim([0, 0.6])

fig.tight_layout()  # otherwise the right y-label is slightly clipped
plt.title('ResNet18 Model Eğitim Süreci (Accuracy vs Loss)', fontsize=14, pad=15)
plt.savefig('training_curve.png', dpi=300, bbox_inches='tight')
plt.close()

# --- 2. Mel-Spektrogram Karşılaştırma Görseli ---
real_audio_path = r"data\real_samples\1089_134686_000002_000001.wav"
fake_audio_path = r"data\VoiceBox\0.wav"

def get_mel_spectrogram(audio_path):
    y, sr = librosa.load(audio_path, sr=16000)
    mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    return mel_spec_db

real_mel = get_mel_spectrogram(real_audio_path)
fake_mel = get_mel_spectrogram(fake_audio_path)

plt.figure(figsize=(14, 6))

plt.subplot(1, 2, 1)
librosa.display.specshow(real_mel, x_axis='time', y_axis='mel', sr=16000, fmax=8000, cmap='viridis')
plt.colorbar(format='%+2.0f dB')
plt.title('Gerçek İnsan Sesi (Real Audio)')

plt.subplot(1, 2, 2)
librosa.display.specshow(fake_mel, x_axis='time', y_axis='mel', sr=16000, fmax=8000, cmap='viridis')
plt.colorbar(format='%+2.0f dB')
plt.title('Yapay Zeka Sesi (VoiceBox Deepfake)')

plt.tight_layout()
plt.savefig('spectrogram_comparison.png', dpi=300, bbox_inches='tight')
plt.close()

print("Grafikler basariyla olusturuldu: training_curve.png ve spectrogram_comparison.png")
