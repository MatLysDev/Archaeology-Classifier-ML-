import torch
import torchvision.transforms as transforms
from PIL import Image


SUPPORTED_MODELS = ["ResNet18", "ResNet50"]

# helper methods to load only necessary models
def get_resnet18():
    from torchvision.models import resnet18, ResNet18_Weights
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    weights = ResNet18_Weights.DEFAULT
    return model.eval(), weights

def get_resnet50():
    from torchvision.models import resnet50, ResNet50_Weights
    model = resnet50(weights=ResNet50_Weights.DEFAULT)
    weights = ResNet50_Weights.DEFAULT
    return model.eval(), weights

MODEL_LOADERS = {
    "ResNet18": get_resnet18,
    "ResNet50": get_resnet50,
}

_loaded_model = None
_loaded_model_name = None
_loaded_model_weights = None

def get_supported_models():
    return SUPPORTED_MODELS

def load_model(model_name: str):
    global _loaded_model, _loaded_model_name, _loaded_model_weights

    if model_name not in MODEL_LOADERS:
        raise ValueError(f"Model {model_name} is not supported.")

    _loaded_model, _loaded_model_weights = MODEL_LOADERS[model_name]()
    _loaded_model_name = model_name

def process_image(image, top_k=5):

    global _loaded_model, _loaded_model_name, _loaded_model_weights
    
    # Make sure a model is loaded before we try to use it.
    if _loaded_model is None:
        raise RuntimeError("No model loaded yet. Call load_model first.")
    
    # If the image is NOT already in the special PIL Image format, convert it.
    # This is needed because the model’s preprocessing only understands PIL Images.
    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)

    # Apply preprocessing to the image, and then add a "batch dimension"
    # shape [1, channels, height, width]
    transform_pipeline = _loaded_model_weights.transforms()
    input_tensor = transform_pipeline(image).unsqueeze(0)

    # speed optmisation since no training
    with torch.no_grad():
        # Pass the image through the model to get raw scores (logits) for each possible class.
        outputs = _loaded_model(input_tensor)
        
        # Convert the raw scores into probabilities (0 to 1) that sum to 1.
        # Example: [0.1, 0.7, 0.2] → 10%, 70%, 20%
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)  
    
    # Pick the top 'k' probabilities and their class indexes.
    # Example: top 5 most likely labels for the image.
    top_probs, top_idxs = torch.topk(probabilities, top_k)

    # Turn those top predictions into readable text like "cat: 85.23%"
    predictions = []
    
    for i in range(len(top_probs)):  # loop from 0 to length-1
     prob = top_probs[i]          # get probability at position i
     idx = top_idxs[i]            # get matching index at position i
    
    # Look up the human-readable class name
     class_name = _loaded_model_weights.meta["categories"][idx]
    
     # Format and store the prediction
     predictions.append(f"{class_name}: {prob.item() * 100:.2f}%")

    # Combine everything into one text block to return.
    result = f"Top {top_k} predictions (model: {_loaded_model_name}):\n" + "\n".join(predictions)
    return result

