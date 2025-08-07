import torch

SUPPORTED_MODELS = ["ResNet18", "ResNet50"]

def get_resnet18():
    # TODO: Implement loading of ResNet18 model here
    pass

def get_resnet50():
    # TODO: Implement loading of ResNet50 model here
    pass

MODEL_LOADERS = {
    "ResNet18": get_resnet18,
    "ResNet50": get_resnet50,
}

_loaded_model = None
_loaded_model_name = None

def get_supported_models():
    return SUPPORTED_MODELS

def load_model(model_name: str):
    global _loaded_model, _loaded_model_name
    if model_name not in MODEL_LOADERS:
        raise ValueError(f"Model {model_name} is not supported.")
    _loaded_model = MODEL_LOADERS[model_name]()
    _loaded_model_name = model_name

def process_image(image):
    # TODO: Implement image preprocessing and inference here
    pass
