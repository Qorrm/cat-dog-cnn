import torch
from torch import nn


def cnn_block(in_ch, out_ch, use_bn):
    layers = [nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)]
    if use_bn:
        layers.append(nn.BatchNorm2d(out_ch))
    layers += [nn.LeakyReLU(0.1), nn.MaxPool2d(2)]

    return layers


def fc_block(in_ch, out_ch, use_bn, use_ac=True, use_drop=False):
    layers = [nn.Linear(in_ch, out_ch)]
    if use_bn:
        layers.append(nn.BatchNorm1d(out_ch))

    if use_ac:
        layers.append(nn.ReLU())

    if use_drop:
        layers.append(nn.Dropout(0.5))

    return layers


class SimpleCNN(nn.Module):
    def __init__(self, use_bn=False, use_drop=False):
        super().__init__()
        self.features = nn.Sequential(
            *cnn_block(3, 32, use_bn),
            *cnn_block(32, 64, use_bn),
            *cnn_block(64, 128, use_bn),
            *cnn_block(128, 256, use_bn),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            *fc_block(16384, 128, use_bn=use_bn, use_ac=True, use_drop=use_drop),
            *fc_block(128, 2, use_bn=False, use_ac=False, use_drop=False),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)

        return x
