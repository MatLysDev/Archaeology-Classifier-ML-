### AI Archaeology Image Classifier
## Background and Inspiration
This project is inspired by ongoing research and initiatives exploring the intersection of AI and archaeology.


## Project Status
This project is experimental and evolving.
This is an active learning project — its structure, code, and features have been rebuilt and improved multiple times as new skills and ideas were applied.<img width="1549" height="734" alt="Screenshot 2026-12-07 022100" src="https://github.com/user-


## Current Capabilities
-Model Selection – Switch seamlessly between available custom-trained models.
-Image Processing Pipeline – Automatically handles resizing, normalization, and batching to prepare images for inference.
-Prediction Interface – Displays the top classification results alongside their confidence scores.
-Custom Model Training – Utilizes transfer learning to fine-tune pretrained networks on ancient coin datasets.
-Gradio User Interface – Intuitive workflow:

  1. Select a model.
  2. Train (optional).
  3. Upload an image to get predictions.
-Modular Project Architecture – Clear separation of functionality for loading, prediction, and user interface, making the codebase easier to maintain and extend.

## Project Goals
This project is an experimental exploration into building an AI-based image classifier focused on archaeological artifacts. The primary goals right now are to:

-Set up the development environment and tools.
-Develop familiarity with key AI tools and libraries, including PyTorch for model building image analysis.
-Explore and evaluate the performance of existing pretrained machine learning models on archaeological image datasets.
-Document the learning process, challenges, and changes as the project evolves.
-The exact scope and final form of the classifier will be refined over time based on findings and experiments.

## How to Use

1. Launch the app with python app.py.

2. Select an existing model from the dropdown or create a new model.
<img width="1594" height="499" alt="Screenshot 2026-12-07 022110" src="https://github.com/user-attachments/assets/f47989a8-263f-4ef5-a266-d867ceb5ce94" />


2.b Optionally train the model on your own data by specifying data paths, batch size, and epochs.
<img width="1520" height="549" alt="Screenshot 2026-12-07 022121" src="https://github.com/user-attachments/assets/478ac122-db93-465b-9fdb-a991dc4a167b" />

3. Upload an image to receive classification results showing the top guesses with confidence percentages.
<img width="1549" height="734" alt="Screenshot 2026-12-07 022100" src="https://github.com/user-attachments/assets/b8b1abf4-6f9a-4466-b31a-6e1bf58bc666" />


## Installation / Setup
1. Clone this repository.

2. Create and activate a Python virtual environment (optional but recommended).

3. Install required dependencies with:

   -pip install -r requirements.txt

4. Prepare your training and validation datasets in folders structured for PyTorch’s ImageFolder format (each class in a separate subfolder inside ./data/train and ./data/val(currently not implemented)).

5. Run the app: 

   -python app.py 

## Project Structure
-src/model.py: Defines the model architecture and wrapper class.
-src/prediction.py: Functions for image preprocessing and prediction.
-src/training.py: Training logic including data loading and transfer learning.
-src/utils.py: Utility functions such as image transformations.
-app.py: Main application script defining the Gradio UI and application flow.
-data/: Folder containing your datasets organized by class.
-models/: Directory where trained models are saved and loaded from.

This modular design separates concerns cleanly, making it easier to maintain, extend, and debug the project.

## Future Work / Next Steps
Planned improvements and possible additions include:
 -Add evaluation metrics during training such as accuracy and loss visualization.
 -Implement better data augmentation and preprocessing strategies to improve model robustness.
 -Support classification of a broader range of archaeological artifacts beyond coins.
 -Enhance the Gradio UI for better usability and feedback during training and prediction.
 -Optimize model size and inference speed for deployment on low-resource devices or the web.
 -Integrate continuous training or incremental learning capabilities.
 -Link classes to names in Jason so user doesn't accidently delete part of the data
## Challenges & Reflections
Originally, the primary goal was to build a classifier to identify pottery shards, which are notoriously difficult even for archaeologists to classify visually. Pottery shard identification often requires rich contextual information—such as excavation location, associated finds, and expert domain knowledge—which is beyond the current capabilities of this image-only AI approach. Because of this complexity, the project shifted focus toward classifying ancient coin mints, which have more distinctive visual features that are more readily learned by machine learning models. Even so, coin classification could be further improved by identifying finer details like the year or era of minting, which remains a potential avenue for future development.

## Disclaimer:
This is an experimental project built for learning purposes — results are not production-grade and may contain classification errors.
