import torch.nn as nn
import torchvision.models as models


def _replace_head(in_features, num_classes, dropout=0.0):
    head = []
    if dropout and dropout > 0:
        head.append(nn.Dropout(p=dropout))
    head.append(nn.Linear(in_features, num_classes))
    return nn.Sequential(*head)


def build_model(name: str, num_classes: int, pretrained: bool = True, dropout: float = 0.0):
    name = name.lower()
    if name == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        model.fc = _replace_head(model.fc.in_features, num_classes, dropout)
        return model
    if name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        in_features = model.classifier[1].in_features
        model.classifier[1] = _replace_head(in_features, num_classes, dropout)
        return model
    if name == "densenet121":
        model = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT if pretrained else None)
        model.classifier = _replace_head(model.classifier.in_features, num_classes, dropout)
        return model
    raise ValueError(f"Unsupported model name: {name}")


