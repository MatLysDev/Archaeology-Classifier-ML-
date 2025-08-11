import os
import torch
import time

from torchvision import datasets
from torch.utils.data import DataLoader
from torch import nn, optim
from src.utils import get_default_transform


# Helper check if directory contains any image files in subfolders
def has_images_in_subfolders(directory):
   # Valid extensions
    image_extensions = (".jpg", ".jpeg", ".png")
    # Check if directory exists
    if not os.path.exists(directory):
        return False
    # Check if there are any image files in the directory or its subdirectories.
    # os.walk returns three values: current directory path, subdirectories, and files.
    for current_dir, subdirs, filenames in os.walk(directory):
     for filename in filenames:
        if filename.lower().endswith(image_extensions):
            return True
            
    return False


# Main training function with optional validation
def train_model(model_wrapper, train_dir, val_dir=None, batch_size=16, epochs=3):
   
    transform = get_default_transform()
    
    print(f"Loading training dataset from {train_dir}...")
    
    train_dataset = datasets.ImageFolder(train_dir, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    print(f"Training dataset loaded: {len(train_dataset)} samples in {len(train_dataset.classes)} classes.")
    
    ### !!! if adding validation step make sure to laod data set

    # Freeze all parameters except the final fully connected layer
    for param in model_wrapper.model.parameters():
        param.requires_grad = False
    for param in model_wrapper.model.fc.parameters():
        param.requires_grad = True

    criterion = nn.CrossEntropyLoss()  # Loss function for classification
    optimizer = optim.Adam(model_wrapper.model.fc.parameters(), lr=0.001)  # Optimizer for trainable params

    for epoch in range(epochs):
        
        print(f"\nEpoch {epoch + 1}/{epochs} starting...")
        start_time = time.time()
        model_wrapper.train_mode()  # Set model to training mode

        running_loss = 0.0
        total_samples = 0
        batch_count = 0

        # Training loop over batches
        for images, labels in train_loader:
            batch_count += 1
            print(f" Processing batch {batch_count} with {images.size(0)} images...")

            # Move tensors to device (CPU or GPU)
            images, labels = images.to(model_wrapper.device), labels.to(model_wrapper.device)

            optimizer.zero_grad()  # Reset gradients
            outputs = model_wrapper.model(images)  # Forward pass
            loss = criterion(outputs, labels)  # Compute loss
            loss.backward()  # Backpropagation
            optimizer.step()  # Update weights

            running_loss += loss.item() * images.size(0)
            total_samples += images.size(0)

        avg_loss = running_loss / total_samples  # Average loss per sample
        epoch_time = time.time() - start_time
        print(f"Epoch {epoch+1} completed. Avg Loss: {avg_loss:.4f} - Time: {epoch_time:.2f}s - Samples: {total_samples}")

        ### !!! Validation phase add here possible for validation after training
       

    print("Saving model...")
    model_wrapper.save_model()  # Save model weights and config
    print("Model saved.")


# Wrapper function to check data presence before training
def train_if_data_exists(model_wrapper, train_dir, val_dir=None, batch_size=32, epochs=3):
  
    if not has_images_in_subfolders(train_dir):
        print(f"No images found in training directory: {train_dir}. Skipping training.")
        return

    if val_dir and not has_images_in_subfolders(val_dir):
        print(f"No images found in validation directory: {val_dir}. Skipping validation.")
        val_dir = None  # Disable validation if empty

    train_model(model_wrapper, train_dir, val_dir=val_dir, batch_size=batch_size, epochs=epochs)
