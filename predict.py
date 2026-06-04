import argparse
import torch
import torchaudio.transforms as T
from preprocess import AudioPreprocessor
from model import ResNet18FakeVoiceDetector

def predict(audio_path, model_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 1. Initialize Preprocessor and Transforms
    preprocessor = AudioPreprocessor(target_sample_rate=16000, target_duration=4.0)
    mel_transform = T.MelSpectrogram(
        sample_rate=16000,
        n_mels=64,
        n_fft=1024,
        hop_length=512
    )
    amplitude_to_db = T.AmplitudeToDB()

    # 2. Process audio
    print(f"Processing audio: {audio_path}")
    waveform = preprocessor.process(audio_path)
    features = mel_transform(waveform)
    features = amplitude_to_db(features)
    # Add batch dimension
    features = features.unsqueeze(0).to(device)

    # 3. Load Model
    print("Loading model...")
    model = ResNet18FakeVoiceDetector(pretrained=False).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # 4. Inference
    with torch.no_grad():
        outputs = model(features)
        probs = torch.softmax(outputs, dim=1)
        spoof_prob = probs[0, 1].item()
        
    print("\n" + "="*30)
    print(f"File: {audio_path}")
    print(f"Spoof Probability: {spoof_prob:.4f}")
    if spoof_prob >= 0.5:
        print("Prediction: FAKE (AI-Generated / Spoof)")
    else:
        print("Prediction: REAL (Bonafide Human Voice)")
    print("="*30)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Predict if an audio file is real or fake.")
    parser.add_argument('--audio', type=str, default='data/test_sesleri/DUMMY_TEST_0000.wav', help='Path to the audio file (.wav, .flac)')
    parser.add_argument('--model', type=str, default='checkpoints/best_model.pth', help='Path to trained model weights (.pth)')
    
    args = parser.parse_args()
    predict(args.audio, args.model)
