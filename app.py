import os
import gradio as gr
from torchvision import datasets
from src.model import SimpleModel
from src.prediction import predict_image
from src.training import train_if_data_exists
from src.utils import get_default_transform

# Paths
TRAIN_DIR = "./data/train"
VAL_DIR = "./data/val"
MODELS_DIR = "./models"

# Helper: get list of models
def list_models():
    models = [f for f in os.listdir(MODELS_DIR) if f.endswith(".pth")]
    return ["Create New Model"] + models if models else ["Create New Model"]

# Globals
model_wrapper = None
class_names = []
current_model_path = None  # To store current model save path if new

# Load or create model
def select_model(model_choice):
    global model_wrapper, class_names, current_model_path
    transform = get_default_transform()
    train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=transform)
    num_classes = len(train_dataset.classes)
    class_names = train_dataset.classes

    current_model_path = None  # reset path on model change

    if model_choice == "Create New Model":
        model_wrapper = SimpleModel(num_classes)
        model_wrapper.class_names = class_names
        return "New model created with {} classes. Please enter a name and train to save.".format(num_classes)
    else:
        model_path = os.path.join(MODELS_DIR, model_choice)
        model_wrapper = SimpleModel(num_classes, model_path=model_path)
        model_wrapper.class_names = class_names
        model_wrapper.load_model()
        return f"Model '{model_choice}' loaded successfully."

# Show/hide new model name input
def toggle_new_model_name(model_choice):
    return gr.update(visible=(model_choice == "Create New Model"))

# Train model, save with new name if creating new
def start_training(train_dir, batch_size, epochs, new_model_name):
    global model_wrapper, current_model_path

    if model_wrapper is None:
        return "Please select or create a model first."

    if current_model_path is None and new_model_name:
        # Sanitize new_model_name to avoid invalid filenames
        new_model_name = new_model_name.strip().replace(" ", "_")
        if not new_model_name.endswith(".pth"):
            new_model_name += ".pth"
        current_model_path = os.path.join(MODELS_DIR, new_model_name)
        model_wrapper.model_path = current_model_path

    # Make sure the directory exists
    os.makedirs(MODELS_DIR, exist_ok=True)

    train_if_data_exists(
        model_wrapper, train_dir, VAL_DIR,
        batch_size=batch_size, epochs=int(epochs)
    )
    return f"Training complete with batch_size={batch_size}, epochs={epochs}. Model saved as '{os.path.basename(model_wrapper.model_path)}'."

# Predict
def make_prediction(image):
    if model_wrapper is None:
        return "Please select or create a model first."
    if image is None:
        return "Please upload an image."

    top_k = min(5, len(model_wrapper.class_names))  # Ensure top_k <= num classes
    top_indices, top_probs = predict_image(model_wrapper, image, top_k=top_k)

    results = []
    for idx, prob in zip(top_indices, top_probs):
        class_label = model_wrapper.class_names[idx]
        results.append(f"{class_label}: {prob*100:.2f}%")
    return "\n".join(results)


# Launch UI
def launch_ui():
    # Ensure data directories exist before launching UI
    os.makedirs(TRAIN_DIR, exist_ok=True)
    os.makedirs(VAL_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    with gr.Blocks() as interface:
        gr.Markdown("# Pottery Shard Identifier 1000")

        with gr.Tab("Model"):
            model_dropdown = gr.Dropdown(label="Select Model", choices=list_models(), value="Create New Model")
            new_model_name_input = gr.Textbox(label="New Model Name", visible=False, placeholder="Enter new model name (without extension)")
            model_status = gr.Textbox(label="Model Status", interactive=False)
            refresh_button = gr.Button("Refresh Model List")

            model_dropdown.change(fn=select_model, inputs=model_dropdown, outputs=model_status)
            model_dropdown.change(fn=toggle_new_model_name, inputs=model_dropdown, outputs=new_model_name_input)
            refresh_button.click(fn=lambda: gr.update(choices=list_models()), inputs=None, outputs=model_dropdown)

        with gr.Tab("Train"):
            train_dir_input = gr.Textbox(label="Training Data Folder Path", value=TRAIN_DIR)
            batch_size_slider = gr.Slider(minimum=16, maximum=64, step=1, value=32, label="Batch Size", info="Number of images processed in each training batch")
            epoch_input = gr.Number(value=3, precision=0, label="Number of Epochs", info="How many times the model trains on the entire dataset")
            train_button = gr.Button("Start Training")
            train_output = gr.Textbox(label="Training Status")

            train_button.click(
                fn=start_training,
                inputs=[train_dir_input, batch_size_slider, epoch_input, new_model_name_input],
                outputs=train_output
            )

        with gr.Tab("Predict"):
            image_input = gr.Image(type="pil", label="Upload Image")
            predict_button = gr.Button("Predict")
            prediction_output = gr.Textbox(label="Prediction")

            predict_button.click(fn=make_prediction, inputs=image_input, outputs=prediction_output)

    interface.launch()


if __name__ == "__main__":
    launch_ui()
