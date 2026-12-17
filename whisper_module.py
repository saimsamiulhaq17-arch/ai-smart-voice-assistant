
import whisper

print("Loading Whisper model...")

model = whisper.load_model("base")

print("Whisper model loaded successfully!")


def speech_to_text(audio_file):

    result = model.transcribe(
        audio_file,
        language="en",
        fp16=False
    )

    return result["text"]


if __name__ == "__main__":

    audio_path = "whisper_test.wav"

    print("\nProcessing audio...")

    text = speech_to_text(audio_path)

    print("\nRecognized Speech:")
    print(text)
