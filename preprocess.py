import torch
import torchaudio
import librosa
import numpy as np
import scipy.signal

class AudioPreprocessor:
    def __init__(self, target_sample_rate=16000, target_duration=4.0):
        self.target_sample_rate = target_sample_rate
        self.target_duration = target_duration # in seconds
        self.target_length = int(target_sample_rate * target_duration)

    def process(self, filepath):
        """
        Preprocesses the audio file:
        1. Resamples to target_sample_rate (16 kHz)
        2. Trims silence
        3. Applies noise filtering (high-pass filter)
        4. Normalizes length to target_duration (pads or truncates)
        """
        # 1. Load and resample using librosa
        try:
            waveform, sr = librosa.load(filepath, sr=self.target_sample_rate)
        except Exception as e:
            print(f"Error loading {filepath}: {e}")
            # Return silence if error
            waveform = np.zeros(self.target_length)
        
        # 2. Silence trimming (trims parts quieter than 30db from reference)
        waveform, _ = librosa.effects.trim(waveform, top_db=30)
        
        # 3. Noise filtering (Butterworth high-pass filter to remove low freq noise)
        nyquist = self.target_sample_rate / 2.0
        cutoff = 80.0 # 80 Hz cutoff
        b, a = scipy.signal.butter(4, cutoff / nyquist, btype='highpass')
        waveform = scipy.signal.lfilter(b, a, waveform)
        
        # 4. Audio length normalization
        if len(waveform) > self.target_length:
            # Truncate
            waveform = waveform[:self.target_length]
        elif len(waveform) < self.target_length:
            # Pad with zeros
            padding = self.target_length - len(waveform)
            waveform = np.pad(waveform, (0, padding), 'constant')
            
        # Convert to torch tensor and add channel dimension (1, Length)
        waveform_tensor = torch.tensor(waveform, dtype=torch.float32).unsqueeze(0)
        
        return waveform_tensor

if __name__ == "__main__":
    # Test preprocessor logic
    preprocessor = AudioPreprocessor()
    print("Preprocessor initialized.")
    # test_wav = "dummy.wav"
    # out = preprocessor.process(test_wav)
    # print(out.shape)
