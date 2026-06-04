import os
import torch
from torch.utils.data import Dataset
import torchaudio.transforms as T
from preprocess import AudioPreprocessor

class ASVspoofDataset(Dataset):
    def __init__(self, data_dir, protocol_file, target_sample_rate=16000, target_duration=4.0, feature_type='mel', n_mels=64, n_mfcc=40):
        """
        Args:
            data_dir (str): Path to the folder containing .flac/.wav audio files.
            protocol_file (str): Path to the ASVspoof protocol text file.
            feature_type (str): 'mel' for Mel-Spectrogram, 'mfcc' for MFCC.
        """
        self.data_dir = data_dir
        self.preprocessor = AudioPreprocessor(target_sample_rate=target_sample_rate, target_duration=target_duration)
        self.feature_type = feature_type
        self.target_sample_rate = target_sample_rate
        
        # Parse protocol file or folder structure
        self.samples = []
        if protocol_file and os.path.exists(protocol_file):
            print(f"Loading from protocol file: {protocol_file}")
            with open(protocol_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    # ASVspoof 2019 LA format: SPEAKER_ID AUDIO_FILE_NAME SYSTEM_ID - LABEL
                    if len(parts) >= 5:
                        file_id = parts[1]
                        label_str = parts[4].lower()
                        label = 1 if label_str == 'spoof' else 0
                        file_path = os.path.join(self.data_dir, f"{file_id}.flac")
                        if not os.path.exists(file_path):
                            file_path = os.path.join(self.data_dir, f"{file_id}.wav")
                        self.samples.append((file_path, label))
        else:
            # Check for folder-based structure dynamically
            if os.path.isdir(self.data_dir):
                print(f"\nScanning directory: {self.data_dir}")
                subdirs = [d for d in os.listdir(self.data_dir) if os.path.isdir(os.path.join(self.data_dir, d))]
                
                if not subdirs:
                    print(f"Warning: No subdirectories found in {self.data_dir}")
                else:
                    for subdir in subdirs:
                        # Eğer klasör adı 'real', 'real_samples' vb. ise Gerçek (0), 
                        # FlashSpeech, OpenAI gibi diğer tüm klasörleri Sahte (1) olarak etiketle.
                        is_real = subdir.lower() in ['real', 'real_samples', 'bonafide']
                        label = 0 if is_real else 1
                        
                        folder_path = os.path.join(self.data_dir, subdir)
                        print(f" - Found folder '{subdir}' -> Label: {'Real (0)' if is_real else 'Fake (1)'}")
                        
                        for filename in os.listdir(folder_path):
                            if filename.endswith(('.wav', '.flac', '.mp3', '.m4a', '.ogg')):
                                self.samples.append((os.path.join(folder_path, filename), label))
            else:
                print(f"Warning: Protocol file '{protocol_file}' not found AND directory '{self.data_dir}' does not exist.")

        # Transforms for Feature Extraction
        if self.feature_type == 'mel':
            self.transform = T.MelSpectrogram(
                sample_rate=self.target_sample_rate,
                n_mels=n_mels,
                n_fft=1024,
                hop_length=512
            )
            self.amplitude_to_db = T.AmplitudeToDB()
        elif self.feature_type == 'mfcc':
            self.transform = T.MFCC(
                sample_rate=self.target_sample_rate,
                n_mfcc=n_mfcc,
                melkwargs={'n_mels': n_mels, 'n_fft': 1024, 'hop_length': 512}
            )
        else:
            raise ValueError("feature_type must be either 'mel' or 'mfcc'")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        file_path, label = self.samples[idx]
        
        # 1. Preprocess waveform (Resample, Trim, Filter, Normalize Length)
        waveform = self.preprocessor.process(file_path)
        
        # 2. Extract Features (Mel-Spectrogram or MFCC)
        features = self.transform(waveform)
        if self.feature_type == 'mel':
            features = self.amplitude_to_db(features)
            
        return features, torch.tensor(label, dtype=torch.long)
