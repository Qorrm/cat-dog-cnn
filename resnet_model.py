import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.transforms import Normalize


def build_resnet18():
    model = resnet18(weights=ResNet18_Weights.DEFAULT)

    for p in model.parameters():
        p.requires_grad = False

    for p in model.layer4.parameters():
        p.requires_grad = True

    model.fc = nn.Linear(model.fc.in_features, 2)
    normalize = Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    return nn.Sequential(normalize, model)


if __name__ == "__main__":
    model = build_resnet18()
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("total params:", total)
    print("trainable params:", trainable)
    print(model(torch.zeros(4, 3, 128, 128)).shape)
