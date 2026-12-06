import os
from collections import OrderedDict
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models as tv_models

try:
    from torchvision.models import dinov2 as tv_dinov2
except ImportError:
    tv_dinov2 = tv_models


def _extract_state_dict(checkpoint):
    if isinstance(checkpoint, OrderedDict):
        return checkpoint
    if isinstance(checkpoint, dict):
        for key in ["model_state_dict", "state_dict", "model", "net"]:
            if key in checkpoint and isinstance(checkpoint[key], (dict, OrderedDict)):
                return checkpoint[key]
    raise ValueError("Could not find a model state_dict in checkpoint.")


def _strip_known_prefixes(state_dict):
    cleaned = OrderedDict()
    for key, value in state_dict.items():
        new_key = key
        for prefix in ["module.", "model.", "backbone."]:
            if new_key.startswith(prefix):
                new_key = new_key[len(prefix) :]
        cleaned[new_key] = value
    return cleaned


def _load_state_dict_into_model(model: nn.Module, checkpoint_path: str, model_label: str) -> nn.Module:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = _strip_known_prefixes(_extract_state_dict(checkpoint))
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"[WARN] {model_label} missing keys: {missing[:8]}{'...' if len(missing) > 8 else ''}")
    if unexpected:
        print(f"[WARN] {model_label} unexpected keys: {unexpected[:8]}{'...' if len(unexpected) > 8 else ''}")
    return model


def infer_classifier_architecture(state_dict: Dict[str, torch.Tensor]) -> str:
    if "fc.weight" in state_dict:
        return "resnet50"
    if "classifier.2.weight" in state_dict and any(key.startswith("features.") for key in state_dict):
        return "convnext"
    if "classifier.6.weight" in state_dict:
        return "vgg19"
    classifier1 = state_dict.get("classifier.1.weight")
    if classifier1 is not None and getattr(classifier1, "ndim", 0) == 4:
        return "squeezenet1_1"
    raise ValueError("Could not infer classifier architecture from checkpoint state_dict.")


def load_resnet50(checkpoint_path: str, num_classes: int, device: torch.device) -> nn.Module:
    model = tv_models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    _load_state_dict_into_model(model, checkpoint_path, "ResNet50")
    model.to(device)
    model.eval()
    return model


def load_convnext(checkpoint_path: str, num_classes: int, device: torch.device) -> nn.Module:
    model = tv_models.convnext_base(weights=None)
    model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)
    _load_state_dict_into_model(model, checkpoint_path, "ConvNeXt")
    model.to(device)
    model.eval()
    return model


def load_classifier_model(
    checkpoint_path: str,
    num_classes: int,
    device: torch.device,
    model_name: Optional[str] = None,
) -> nn.Module:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = _strip_known_prefixes(_extract_state_dict(checkpoint))
    arch = (model_name or infer_classifier_architecture(state_dict)).lower()
    if arch == "resnet50":
        return load_resnet50(checkpoint_path, num_classes, device)
    if arch == "convnext":
        return load_convnext(checkpoint_path, num_classes, device)
    raise ValueError(
        f"Unsupported classifier checkpoint architecture {arch!r}. "
        "Supported dynamic syn refresh models: resnet50, convnext."
    )


class DinoFeatureExtractor(nn.Module):
    def __init__(
        self,
        model_name: str,
        pretrained: bool,
        feature_type: str,
        allow_torch_hub_fallback: bool = True,
    ):
        super().__init__()
        if feature_type not in {"cls", "patch_mean"}:
            raise ValueError(f"Unsupported DINOv2 feature_type: {feature_type}")
        if hasattr(tv_dinov2, model_name):
            factory = getattr(tv_dinov2, model_name)
            self.backbone = _build_dinov2(factory, pretrained)
        elif allow_torch_hub_fallback:
            print(
                "[WARN] torchvision.models.dinov2 is unavailable or missing "
                f"{model_name}; trying torch.hub facebookresearch/dinov2."
            )
            if not pretrained:
                print("[WARN] torch.hub DINOv2 fallback loads pretrained weights by default.")
            self.backbone = _load_dinov2_from_hub(model_name)
        else:
            available = sorted(name for name in dir(tv_dinov2) if name.startswith("dinov2_"))
            raise ValueError(f"torchvision.models.dinov2 has no {model_name!r}. Available: {available}")
        self.feature_type = feature_type
        self.feature_dim = self._infer_feature_dim()

        for param in self.backbone.parameters():
            param.requires_grad_(False)
        self.backbone.eval()

    def _infer_feature_dim(self) -> int:
        if hasattr(self.backbone, "hidden_dim"):
            return int(self.backbone.hidden_dim)
        if hasattr(self.backbone, "heads") and hasattr(self.backbone.heads, "head"):
            head = self.backbone.heads.head
            if hasattr(head, "in_features"):
                return int(head.in_features)
        with torch.inference_mode():
            dummy = torch.zeros(1, 3, 224, 224)
            feat = self.forward(dummy)
        return int(feat.shape[1])

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if hasattr(self.backbone, "forward_features"):
            features = self.backbone.forward_features(images)
            if isinstance(features, dict):
                if self.feature_type == "cls":
                    if "x_norm_clstoken" in features:
                        return features["x_norm_clstoken"]
                    if "cls_token" in features:
                        return features["cls_token"]
                if self.feature_type == "patch_mean":
                    if "x_norm_patchtokens" in features:
                        return features["x_norm_patchtokens"].mean(dim=1)
                    if "patch_tokens" in features:
                        return features["patch_tokens"].mean(dim=1)
            if torch.is_tensor(features):
                return features

        output = self.backbone(images)
        if output.ndim > 2:
            output = output.mean(dim=tuple(range(1, output.ndim - 1)))
        return output


def _build_dinov2(factory, pretrained: bool) -> nn.Module:
    if pretrained:
        try:
            return factory(weights="DEFAULT")
        except Exception as exc:
            print(f"[WARN] Could not load DINOv2 DEFAULT weights ({exc}); trying uninitialized model.")
    try:
        return factory(weights=None)
    except TypeError:
        return factory()


def _load_dinov2_from_hub(model_name: str) -> nn.Module:
    try:
        import config
    except ImportError:
        config = None

    local_repo = getattr(config, "DINOV2_LOCAL_REPO", None) if config is not None else None
    torch_home = getattr(config, "DINOV2_TORCH_HOME", None) if config is not None else None
    use_local_hub = bool(getattr(config, "DINOV2_USE_LOCAL_HUB", False)) if config is not None else False

    if torch_home:
        os.environ["TORCH_HOME"] = torch_home

    if use_local_hub:
        if not local_repo or not os.path.exists(os.path.join(local_repo, "hubconf.py")):
            raise FileNotFoundError(
                "DINOV2_USE_LOCAL_HUB=True, but local hubconf.py was not found at "
                f"{local_repo!r}."
            )
        return torch.hub.load(local_repo, model_name, source="local", pretrained=True)

    return torch.hub.load("facebookresearch/dinov2", model_name, pretrained=True)


class DinoLinearClassifier(nn.Module):
    def __init__(self, feature_dim: int, num_classes: int):
        super().__init__()
        self.classifier = nn.Linear(feature_dim, num_classes)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.classifier(features)


def load_dinov2_backbone(
    model_name: str,
    pretrained: bool,
    feature_type: str,
    device: torch.device,
    allow_torch_hub_fallback: bool = True,
) -> DinoFeatureExtractor:
    extractor = DinoFeatureExtractor(
        model_name=model_name,
        pretrained=pretrained,
        feature_type=feature_type,
        allow_torch_hub_fallback=allow_torch_hub_fallback,
    )
    extractor.to(device)
    extractor.eval()
    return extractor


def load_dinov2_classifier(
    model_name: str,
    pretrained: bool,
    feature_type: str,
    head_path: str,
    num_classes: int,
    device: torch.device,
    allow_torch_hub_fallback: bool = True,
) -> Tuple[DinoFeatureExtractor, DinoLinearClassifier, Optional[Dict]]:
    extractor = load_dinov2_backbone(
        model_name,
        pretrained,
        feature_type,
        device,
        allow_torch_hub_fallback=allow_torch_hub_fallback,
    )
    head = DinoLinearClassifier(extractor.feature_dim, num_classes)

    metadata = None
    if not os.path.exists(head_path):
        raise FileNotFoundError(f"DINOv2 classifier head not found: {head_path}")
    checkpoint = torch.load(head_path, map_location="cpu")
    if isinstance(checkpoint, dict) and "classifier_state_dict" in checkpoint:
        head.load_state_dict(checkpoint["classifier_state_dict"])
        metadata = checkpoint
    else:
        head.load_state_dict(_extract_state_dict(checkpoint))

    head.to(device)
    head.eval()
    return extractor, head, metadata


@torch.inference_mode()
def extract_features(extractor: DinoFeatureExtractor, dataloader, device: torch.device):
    all_features = []
    all_labels = []
    all_paths = []
    all_class_names = []
    for images, labels, paths, class_names in dataloader:
        images = images.to(device, non_blocking=True)
        features = extractor(images)
        features = F.normalize(features, dim=1)
        all_features.append(features.cpu())
        all_labels.append(labels.cpu())
        all_paths.extend(paths)
        all_class_names.extend(class_names)
    return (
        torch.cat(all_features, dim=0),
        torch.cat(all_labels, dim=0),
        all_paths,
        all_class_names,
    )
