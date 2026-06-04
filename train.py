import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import ASVspoofDataset
from model import ResNet18FakeVoiceDetector

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 1. Dataset & DataLoader
    train_dataset = ASVspoofDataset(
        data_dir=args.train_dir,
        protocol_file=args.train_protocol,
        target_sample_rate=16000,
        target_duration=4.0,
        feature_type='mel'
    )
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=True, 
        num_workers=args.num_workers
    )

    # 2. Model
    model = ResNet18FakeVoiceDetector(pretrained=True).to(device)
    
    # 3. Loss and Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    
    # 4. Training Loop
    best_loss = float('inf')
    os.makedirs(args.save_dir, exist_ok=True)
    
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for features, labels in progress_bar:
            features, labels = features.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(features)
            
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            progress_bar.set_postfix({'Loss': loss.item(), 'Acc': 100 * correct / total})
            
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100 * correct / total
        print(f"Epoch {epoch+1} Summary: Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.2f}%")
        
        # Save best model
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(model.state_dict(), os.path.join(args.save_dir, 'best_model.pth'))
            print("Saved new best model.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train Fake Voice Detection Model")
    parser.add_argument('--train_dir', type=str, default='data', help='Path to training audio files (or parent of real/fake)')
    parser.add_argument('--train_protocol', type=str, default='', help='Path to training protocol file (leave empty for folder-based)')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs')
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--num_workers', type=int, default=0, help='DataLoader workers')
    parser.add_argument('--save_dir', type=str, default='checkpoints', help='Directory to save model weights')
    
    args = parser.parse_args()
    train(args)
