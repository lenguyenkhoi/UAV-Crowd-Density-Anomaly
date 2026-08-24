"""CSRNet - kien truc kinh dien cho crowd density map regression.

Reference: Li, Zhang, Chen (2018) - "CSRNet: Dilated Convolutional Neural Networks for
Understanding the Highly Congested Scenes". Kien truc gom:
  - Frontend: 10 lop conv dau cua VGG16 (co the load pretrained ImageNet), giu nguyen
    kien truc VGG16 chuan (khong thay bang layer khac).
  - Backend: 6 lop dilated convolution (dilation rate = 2) de mo rong receptive field ma
    khong giam do phan giai spatial (khong dung pooling o backend).
  - Output layer: 1x1 conv ra 1 kenh (density map), upsample len ve gan bang kich thuoc
    anh dau vao (do frontend VGG16 co 3 lop maxpool -> downsample x8).

Day la baseline hoc tap, KHONG claim so lieu benchmark - moi ket qua phai lay tu training
that.
"""

from typing import List

import torch
import torch.nn as nn
from torchvision import models


def _make_layers(cfg: List, in_channels: int = 3, dilation: bool = False) -> nn.Sequential:
    """Sinh 1 chuoi conv/relu/(maxpool) tu cfg kieu VGG (int = so channel, 'M' = maxpool)."""
    d_rate = 2 if dilation else 1
    layers = []
    for v in cfg:
        if v == "M":
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        else:
            conv2d = nn.Conv2d(in_channels, v, kernel_size=3, padding=d_rate, dilation=d_rate)
            layers += [conv2d, nn.ReLU(inplace=True)]
            in_channels = v
    return nn.Sequential(*layers)


# 10 lop conv dau cua VGG16 (block 1-4, truoc block 5) - dung lam frontend CSRNet
FRONTEND_CFG = [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512]
# 6 lop dilated conv cua backend CSRNet (dilation=2)
BACKEND_CFG = [512, 512, 512, 256, 128, 64]


class CSRNet(nn.Module):
    def __init__(self, pretrained_backbone: bool = True):
        super().__init__()
        self.frontend = _make_layers(FRONTEND_CFG, in_channels=3, dilation=False)
        self.backend = _make_layers(BACKEND_CFG, in_channels=512, dilation=True)
        self.output_layer = nn.Conv2d(64, 1, kernel_size=1)

        if pretrained_backbone:
            self._load_vgg16_frontend_weights()

    def _load_vgg16_frontend_weights(self) -> None:
        """Copy weight cua 10 lop conv dau tu VGG16 pretrained ImageNet vao frontend."""
        vgg16 = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        vgg16_layers = list(vgg16.features.children())
        frontend_layers = list(self.frontend.children())

        for i in range(len(frontend_layers)):
            if isinstance(frontend_layers[i], nn.Conv2d) and isinstance(vgg16_layers[i], nn.Conv2d):
                frontend_layers[i].weight.data.copy_(vgg16_layers[i].weight.data)
                frontend_layers[i].bias.data.copy_(vgg16_layers[i].bias.data)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.frontend(x)
        x = self.backend(x)
        x = self.output_layer(x)
        return x
