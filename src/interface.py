import gradio as gr
from processing import process_image, load_model, get_supported_models


def next_ui_section(model_choice: str):
    load_model(model_choice)  # Load and cache model
    model_name_str = f"**Model:** {model_choice}"

    return (
        gr.update(visible=False),           # hide model selector
        gr.update(visible=True),            # show classifier section
        model_choice,                       # update model_state (just a string now)
        model_name_str                      # show model name
    )

# UI setup
with gr.Blocks() as ui:
    model_state = gr.State(None)  # Just stores the string model name

    gr.Markdown("# ⛏️🏺 AI Architecture Classifier 🏺⛏️")
    gr.Markdown("<br>", elem_id="spacer1")

    # Section 1: Model Selector
    with gr.Group(visible=True) as model_selector_section:
        gr.Markdown("## 1: Select Model")
        model_dropdown = gr.Dropdown(
            choices=get_supported_models(),
            value="ResNet18",
            label="Select Model",
            type="value"
        )
        continue_button = gr.Button("Load Model")
        gr.Markdown("<br>", elem_id="spacer2")

    # Section 2: Classifier
    with gr.Group(visible=False) as classifier_section:
        model_name_display = gr.Markdown("")         
        gr.Markdown("## 2: Upload Image")
        gr.Markdown("<br>", elem_id="spacer3")

        image_input = gr.Image(type="numpy", label="Upload Image")
        image_preview = gr.Image(label="Image Preview")
        results_output = gr.Textbox(label="Prediction")

        with gr.Row():
            process_button = gr.Button("Process")
            clear_button = gr.Button("Clear")

    # When model is selected
    continue_button.click(
        fn=next_ui_section,
        inputs=[model_dropdown],
        outputs=[model_selector_section, classifier_section, model_state, model_name_display]
    )

    # Show preview when user uploads image
    image_input.change(
        fn=lambda img: img,
        inputs=image_input,
        outputs=image_preview
    )

    # Run prediction when "Process" is clicked
    process_button.click(
        fn=process_image,
        inputs=[image_input],
        outputs=results_output
    )

    # Clear inputs and outputs
    clear_button.click(
        fn=lambda: (None, "", None),
        inputs=None,
        outputs=[image_input, results_output, image_preview]
    )
 