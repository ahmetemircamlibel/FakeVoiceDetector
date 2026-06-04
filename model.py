import torch
import torch.nn as nn
import torchvision.models as models

class ResNet18FakeVoiceDetector(nn.Module):
    def __init__(self, num_classes=2, pretrained=True):
        super(ResNet18FakeVoiceDetector, self).__init__()
        # Load the base ResNet18 model
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.resnet = models.resnet18(weights=weights)
        
        # Modify the first conv layer to accept 1-channel input (Mel-Spectrogram/MFCC)
        original_conv = self.resnet.conv1
        self.resnet.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        
        # If using pretrained weights, initialize the 1-channel conv1 by summing
        # the weights across the 3 input channels of the original conv1
        if pretrained:
            with torch.no_grad():
                self.resnet.conv1.weight.copy_(original_conv.weight.sum(dim=1, keepdim=True))
                
        # Modify the final fully connected layer for binary classification (0: Bonafide, 1: Spoof)
        num_ftrs = self.resnet.fc.in_features
        self.resnet.fc = nn.Linear(num_ftrs, num_classes)

    def forward(self, x):
        return self.resnet(x)

if __name__ == "__main__":
    # Test model initialization and forward pass
    model = ResNet18FakeVoiceDetector(pretrained=False)
    # Batch size 4, 1 channel, 64 mel bins, 126 time steps
    dummy_input = torch.randn(4, 1, 64, 126) 
    output = model(dummy_input)
    print("Model initialized successfully.")
    print("Output shape:", output.shape) # Expected: [4, 2]
