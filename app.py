
import gradio as gr
import plotly.graph_objects as go

from inference import translate_sentence, tokenize


def attention_visualizer(sentence):

    if not sentence.strip():
        return "Please enter an English sentence.", None

    translation, attention = translate_sentence(sentence)

    source_tokens = tokenize(sentence)[:39] + ["<EOS>"]
    french_tokens = translation.split()

    attention_array = attention.detach().cpu().numpy()

    if len(french_tokens) == 0 or attention_array.size == 0:
        return translation, None

    fig = go.Figure(
        go.Heatmap(
            z=attention_array,
            x=source_tokens,
            y=french_tokens,
            colorscale="Viridis",
            colorbar={"title": "Attention Weight"},
            hovertemplate=(
                "English: %{x}<br>"
                "French: %{y}<br>"
                "Weight: %{z:.4f}"
                "<extra></extra>"
            )
        )
    )

    fig.update_layout(
        title="Bahdanau Attention Heatmap",
        xaxis_title="English Input Words",
        yaxis_title="French Output Words",
        height=650,
        autosize=True
    )

    return translation, fig


with gr.Blocks(title="Attention Visualizer") as demo:

    gr.Markdown("# Attention Visualizer for Machine Translation")
    gr.Markdown("English to French translation using Bahdanau Attention.")

    english_input = gr.Textbox(
        label="English Sentence",
        placeholder="I love you"
    )

    translate_button = gr.Button("Translate & Visualize")

    french_output = gr.Textbox(label="French Translation")

    attention_output = gr.Plot(label="Attention Heatmap")

    translate_button.click(
        fn=attention_visualizer,
        inputs=english_input,
        outputs=[french_output, attention_output]
    )


if __name__ == "__main__":
    demo.launch(share=True)
