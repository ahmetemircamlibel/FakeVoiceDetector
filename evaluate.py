import os
import argparse
import torch
import numpy as np
from sklearn.metrics import accuracy_score, roc_curve
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import ASVspoofDataset
from model import ResNet18FakeVoiceDetector

def compute_eer(labels, scores):
    """
    Computes Equal Error Rate (EER)
    """
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr
    # Find the threshold where FPR and FNR are closest
    idx = np.nanargmin(np.absolute((fnr - fpr)))
    eer_threshold = thresholds[idx]
    eer = fpr[idx]
    return eer, eer_threshold

def evaluate(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    eval_dataset = ASVspoofDataset(
        data_dir=args.eval_dir,
        protocol_file=args.eval_protocol,
        target_sample_rate=16000,
        target_duration=4.0,
        feature_type='mel'
    )
    
    eval_loader = DataLoader(
        eval_dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=args.num_workers
    )

    model = ResNet18FakeVoiceDetector(pretrained=False).to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()
    
    all_labels = []
    all_scores = []  # Store probabilities for the 'spoof' class
    
    progress_bar = tqdm(eval_loader, desc="Evaluating")
    with torch.no_grad():
        for features, labels in progress_bar:
            features, labels = features.to(device), labels.to(device)
            
            outputs = model(features)
            # Apply softmax to get probabilities
            probs = torch.softmax(outputs, dim=1)
            # Probability of class 1 (Spoof)
            spoof_probs = probs[:, 1].cpu().numpy()
            
            all_labels.extend(labels.cpu().numpy())
            all_scores.extend(spoof_probs)
            
    all_labels = np.array(all_labels)
    all_scores = np.array(all_scores)
    
    if len(all_labels) == 0:
        print("No evaluation data found!")
        return

    # Calculate Metrics
    preds = (all_scores >= 0.5).astype(int)
    accuracy = accuracy_score(all_labels, preds)
    
    try:
        eer, eer_thresh = compute_eer(all_labels, all_scores)
    except ValueError:
        eer, eer_thresh = 0.0, 0.0
        print("Warning: Could not compute EER. Make sure dataset contains both classes.")
    
    print("\n--- Evaluation Results ---")
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Equal Error Rate (EER): {eer * 100:.2f}%")
    print(f"EER Threshold: {eer_thresh:.4f}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluate Fake Voice Detection Model")
    parser.add_argument('--eval_dir', type=str, default='data', help='Path to evaluation audio files')
    parser.add_argument('--eval_protocol', type=str, default='', help='Path to evaluation protocol file')
    parser.add_argument('--model_path', type=str, default='checkpoints/best_model.pth', help='Path to trained model weights (.pth)')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--num_workers', type=int, default=0, help='DataLoader workers')
    
    args = parser.parse_args()
    evaluate(args)
