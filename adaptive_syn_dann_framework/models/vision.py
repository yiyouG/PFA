from __future__ import annotations

from typing import Iterable

import torch
from torch import nn
import torch.nn.functional as F
from torchvision import models


SUPPORTED_MODELS = ("resnet50", "convnext", "squeezenet1_1", "vgg19", "simple_cnn")


def get_supported_models() -> Iterable[str]:
    return SUPPORTED_MODELS


def _weights_or_none(factory_weights, pretrained: bool):
    return factory_weights.DEFAULT if pretrained else None


def _attach_resnet_features(model: nn.Module) -> nn.Module:
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        return torch.flatten(x, 1)

    model.feature_dim = int(model.fc.in_features)
    model.get_features = get_features.__get__(model, model.__class__)
    return model


def _attach_convnext_features(model: nn.Module) -> nn.Module:
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        return torch.flatten(x, 1)

    in_features = int(model.classifier[2].in_features)
    model.feature_dim = in_features
    model.get_features = get_features.__get__(model, model.__class__)
    return model


def _attach_vgg_features(model: nn.Module) -> nn.Module:
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        for layer in list(self.classifier.children())[:-1]:
            x = layer(x)
        return x

    model.feature_dim = int(model.classifier[-1].in_features)
    model.get_features = get_features.__get__(model, model.__class__)
    return model


def _attach_squeezenet_features(model: nn.Module) -> nn.Module:
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        return torch.flatten(x, 1)

    model.feature_dim = int(model.classifier[1].in_channels)
    model.get_features = get_features.__get__(model, model.__class__)
    return model


def build_model(model_name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    name = model_name.lower()
    if name == "resnet50":
        model = models.resnet50(weights=_weights_or_none(models.ResNet50_Weights, pretrained))
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return _attach_resnet_features(model)
    if name == "convnext":
        model = models.convnext_base(weights=_weights_or_none(models.ConvNeXt_Base_Weights, pretrained))
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)
        return _attach_convnext_features(model)
    if name == "squeezenet1_1":
        model = models.squeezenet1_1(weights=_weights_or_none(models.SqueezeNet1_1_Weights, pretrained))
        model.classifier[1] = nn.Conv2d(512, num_classes, kernel_size=(1, 1), stride=(1, 1))
        return _attach_squeezenet_features(model)
    if name == "vgg19":
        model = models.vgg19(weights=_weights_or_none(models.VGG19_Weights, pretrained))
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)
        return _attach_vgg_features(model)
    if name == "simple_cnn":
        return SimpleCNN(num_classes)
    raise ValueError(f"Unsupported model {model_name!r}. Supported: {', '.join(SUPPORTED_MODELS)}")


def set_stage1_trainable(model: nn.Module, model_name: str, use_dann: bool) -> None:
    for param in model.parameters():
        param.requires_grad = False

    name = model_name.lower()
    modules = []
    if name == "resnet50":
        modules = [model.fc]
        if use_dann:
            modules.append(model.layer4)
    elif name == "convnext":
        modules = [model.classifier[2]]
        if use_dann:
            modules.append(model.features[-1])
    elif name == "squeezenet1_1":
        modules = [model.classifier]
        if use_dann:
            modules.extend(list(model.features.children())[-2:])
    elif name == "vgg19":
        modules = [model.classifier]
        if use_dann:
            modules.extend(list(model.features.children())[28:])
    elif name == "simple_cnn":
        modules = [model.classifier]
        if use_dann:
            modules.append(model.features)

    for module in modules:
        for param in module.parameters():
            param.requires_grad = True


def set_all_trainable(model: nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad = True


class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.feature_dim = 32
        self.classifier = nn.Linear(self.feature_dim, num_classes)

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        return torch.flatten(self.features(x), 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.get_features(x))


def trainable_parameters(model: nn.Module, extra=None):
    params = [p for p in model.parameters() if p.requires_grad]
    if extra is not None:
        params.extend(p for p in extra.parameters() if p.requires_grad)
    return params

