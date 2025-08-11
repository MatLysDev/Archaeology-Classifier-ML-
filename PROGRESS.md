# Progress Log

## [1/8/2025]

**Goals:**  
- Set up development environment and tools.  
- Explore pretrained models for archaeological images.  
- Start documenting the process.

**What I accomplished:**  
- Installed and configured Python, Git, and VS Code.  
- Created project folder and initialized Git repository.  
- Strengthened Python fundamentals.  
- Identified potential pretrained models and datasets.  
- Drafted initial README and project goals.

**Next steps:**  
- Learn PyTorch basics and/or build the app UI.  
- Continue updating documentation.

## [6/8/2025]

**Summary:**  
Progressed on core processing code structure and implemented the user interface using Gradio.

**What I accomplished:**  
- Created processing module with supported model list.  
- Defined placeholder functions for loading ResNet18 and ResNet50 models.  
- Set up global variables for the loaded model and its name.  
- Implemented a model loader dictionary to map model names to loader functions.  
- Added stub functions for `load_model` and `process_image`.  
- Built the Gradio UI interface featuring:  
 - Model selection dropdown linked to supported models.  
 - Load Model button to initialize and transition UI.  
 - Image upload and preview components.  
 - Process and Clear buttons with placeholder actions.  
 - State management to track the current model.  
 - Smooth UI transitions between model selection and classification sections.

**Next steps:**  
- Start learning PyTorch basics to implement model loading and inference.  
- Continue developing the app UI and integrate real image processing.  
- Keep updating documentation to reflect progress and challenges.

[7/8/2025]
**Summary:** 
Got the pretrained models working to recognize images.

**What I accomplished:**  
-Wrote code to load ResNet18 and ResNet50 models with ready-made weights.
-Made sure images are changed into the right format so the models can understand them.
-Made a function that uses the models to guess what’s in an image.
-Made the code show the top guesses with how sure the model is.
-Checked that loading a model, giving it an image, and getting a result all works.
-Made the guessing faster by turning off training features since we only want to predict.
-Connected the model code to the user interface so it’s easy to use.

**Next steps:** 
-Start getting and preparing my own images to train a model.
-Possibly learn how to adjust pretrained models for my own data.
-Write code to train and check how well my model works.


[8-10/8/2025]
**Summary:** 
Set up transfer learning to create multiple custom models.

**What I accomplished:**  
-Set up the loading pipeline, prediction pipeline, and model structure — a major rework of the entire project.
-Integrated training functionality directly into the app.
-Successfully trained a model on a dataset of ancient coins using transfer learning.
-Improved the Gradio layout for smoother navigation between model selection, dataset handling, and training.
-Added training parameter controls (batch size, epochs) to the UI.
-Left placeholders for evaluation steps to be implemented later.

**Next steps:** 
-Adding evaluation after training.

