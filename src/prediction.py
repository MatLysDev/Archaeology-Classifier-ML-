import torch
from PIL import Image
from src.utils import get_default_transform

# Preprocess the input image for model prediction.
def preprocess_image(image, device):
    
   
    # Convert from numpy array to PIL Image if needed
    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)
        
    # Apply the default transform pipeline )
    transform = get_default_transform()
    
    # Apply transforms and add a batch dimension with unsqueeze(0)
    input_tensor = transform(image).unsqueeze(0)
    
    # Move tensor to the device (CPU or GPU)
    return input_tensor.to(device)

#Predict the top classes for the input image using the model.
def predict_image(model_wrapper, image, top_k=5):

    # Set model to evaluation mode 
    model_wrapper.eval_mode()

    # Preprocess the image and move it to the device
    input_tensor = preprocess_image(image, model_wrapper.device)

    with torch.no_grad():  # Disable gradient calculations for inference
        # Forward pass through the model
        outputs = model_wrapper.model(input_tensor)
        # Apply softmax to get class probabilities (batch size, num_classes)
        probs = torch.nn.functional.softmax(outputs, dim=1)
        # Get the top_k probabilities and their corresponding indices
        top_probs, top_idxs = torch.topk(probs, k=top_k, dim=1)

    # Convert from tensor to Python lists
    top_probs = top_probs[0].cpu().tolist()  
    top_idxs = top_idxs[0].cpu().tolist()    

    # Convert probabilities to percentage
    top_probs_percent = [p * 100 for p in top_probs]

    return top_idxs, top_probs_percent
