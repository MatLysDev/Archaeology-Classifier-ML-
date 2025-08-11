import torch
from torchvision import models
from torch import nn
import os
import json

class SimpleModel:
    def __init__(self, num_classes, model_path=None, device=None):
        # Use provided model_path or default to './models/...' inside project
        self.model_path = model_path or "./models/pottery_shard_identifier_1000.pth" 
        # Automatically choose device: GPU if available, else CPU
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.num_classes = num_classes # This can change in Training

        # Load pretrained ResNet50 and replace final layer
        self.model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
         # Replace the final fully connected (fc) layer to output num_classes predictions
        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)
        # Move model parameters to the selected device (CPU/GPU)
        self.model = self.model.to(self.device)

        self.eval_mode()  # Default to eval mode

    def save_model(self):
        # Ensure the directory for saving the model exists
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        # Save model weights
        torch.save(self.model.state_dict(), self.model_path)
        # Save config with num_classes
        config_path = self.model_path + ".json"
        # Save model configuration as JSON for easy loading later
        with open(config_path, "w") as f:
            json.dump({"num_classes": self.num_classes}, f)
        print(f"Model and config saved to {self.model_path} and {config_path}")

    def load_model(self):
        try:
            # Load and verify config file if it exists
            config_path = self.model_path + ".json"
            if os.path.exists(config_path):
                with open(config_path, "r") as f:
                    config = json.load(f)
                    if config.get("num_classes") != self.num_classes:
                        print(f"Warning: num_classes in config ({config.get('num_classes')}) "
                              f"differs from init value ({self.num_classes})")
            else:
                print("Warning: Config file missing, cannot verify num_classes.")
                
            # Load saved model weights to the correct device (CPU/GPU)
            self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
            
            # Set model to eval mode for default 
            self.eval_mode()
            
            print(f"Model loaded from {self.model_path}")
            
        except FileNotFoundError:
            print(f"Error: Model file not found at {self.model_path}. Please train the model first.")
        except Exception as e:
            print(f"Error loading model: {e}")
    
    
    # Move input tensor to the selected device.
    def to_device(self, tensor):
        return tensor.to(self.device)

    def train_mode(self):
        self.model.train()

    def eval_mode(self):
        self.model.eval()
