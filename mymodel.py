import torch.nn as nn
from torchvision import models

class SimpleCNN(nn.Module):
    def __init__(self, num_classes=2, pretrained=True):
        super().__init__()
        
        backbone = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT if pretrained else None
        )
        
        in_feats = backbone.fc.in_features
        
        backbone.fc = nn.Sequential(
            nn.Linear(in_feats, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        
        self.backbone = backbone

    def forward(self, x):
        return self.backbone(x)

def build_model(num_classes=2, pretrained=True):
    return SimpleCNN(num_classes=num_classes, pretrained=pretrained)
