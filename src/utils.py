import json
import os
from torchvision import transforms

def get_default_transform():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

def load_num_classes_from_config(model_path):
    config_path = model_path + ".json"
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            config = json.load(f)
            return config.get("num_classes")
    else:
        raise FileNotFoundError(f"Config file not found at {config_path}")
