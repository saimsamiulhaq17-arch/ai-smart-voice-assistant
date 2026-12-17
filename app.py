
import gradio as gr

from voice_assistant import voice_assistant
from whisper_module import speech_to_text
from audio_classification import classify_audio


# Speech-to-Text Function
def convert_audio(audio_file):

    if audio_file is None:
        return "Please upload an audio file first."

    try:
        return speech_to_text(audio_file)

    except Exception as e:
        return f"Error: {str(e)}"


# Voice Assistant Error Handling
def run_voice_assistant(audio_file):

    try:
        return voice_assistant(audio_file)

    except Exception as e:
        return f"Error: {str(e)}"


# Audio Classification Error Handling
def run_classification(audio_file):

    try:
        return classify_audio(audio_file)

    except Exception as e:
        return f"Error: {str(e)}"


# Professional Dashboard
custom_css = """
.gradio-container {
    max-width: 1100px !important;
    margin: auto !important;
}

#main-title {
    text-align: center;
    padding: 25px;
    border-radius: 15px;
}

#main-title h1 {
    font-size: 34px;
    font-weight: bold;
}

.module-button {
    min-height: 45px;
    font-weight: bold;
}
"""


with gr.Blocks(
    title="AI Smart Voice Assistant",
    theme=gr.themes.Soft(),
    css=custom_css
) as app:

    gr.Markdown(
        """
        <div id="main-title">

        # 🤖 AI SMART VOICE ASSISTANT

        ### Speech and Audio Artificial Intelligence System

        An intelligent system for voice commands,
        speech recognition and environmental sound classification.

        </div>
        """
    )

    gr.Markdown("## 🚀 Select Your AI Module")

    with gr.Tabs():

        # MODULE 1
        with gr.Tab("🎙️ Voice Assistant"):

            gr.Markdown(
                """
                ### AI Voice Assistant

                Give voice commands and let your assistant respond.
                You can ask for the time, date, or open websites.
                """
            )

            voice_input = gr.Audio(
                sources=["microphone", "upload"],
                type="filepath",
                label="Record or Upload Your Voice"
            )

            voice_button = gr.Button(
                "🎤 Run Voice Command",
                variant="primary",
                elem_classes="module-button"
            )

            voice_output = gr.Textbox(
                label="Assistant Response",
                lines=4
            )

            voice_button.click(
                fn=run_voice_assistant,
                inputs=voice_input,
                outputs=voice_output
            )

        # MODULE 2
        with gr.Tab("📝 Speech-to-Text"):

            gr.Markdown(
                """
                ### Whisper Speech Recognition

                Convert spoken audio into written text
                using the OpenAI Whisper model.
                """
            )

            audio_input = gr.Audio(
                sources=["microphone", "upload"],
                type="filepath",
                label="Upload or Record Audio"
            )

            convert_button = gr.Button(
                "📝 Convert Speech to Text",
                variant="primary",
                elem_classes="module-button"
            )

            text_output = gr.Textbox(
                label="Recognized Speech",
                lines=5
            )

            convert_button.click(
                fn=convert_audio,
                inputs=audio_input,
                outputs=text_output
            )

        # MODULE 3
        with gr.Tab("🔊 Audio Classification"):

            gr.Markdown(
                """
                ### CLAP Environmental Sound Classification

                Identify sounds such as dogs barking,
                rain, birds, alarms and people talking.
                """
            )

            sound_input = gr.Audio(
                sources=["microphone", "upload"],
                type="filepath",
                label="Upload or Record Sound"
            )

            classify_button = gr.Button(
                "🔍 Classify Audio",
                variant="primary",
                elem_classes="module-button"
            )

            classification_output = gr.Textbox(
                label="Top 3 Sound Predictions",
                lines=4
            )

            classify_button.click(
                fn=run_classification,
                inputs=sound_input,
                outputs=classification_output
            )

    gr.Markdown(
        """
        ---

        ### 🛠️ Technologies Used

        | Technology | Purpose |
        |---|---|
        | Python | Programming Language |
        | OpenAI Whisper | Speech Recognition |
        | CLAP | Audio Classification |
        | Gradio | User Interface |
        | PyTorch | Deep Learning Framework |

        ---

        <center>
        **AI Smart Voice Assistant | Artificial Intelligence Semester Project**
        </center>
        """
    )


app.launch()
