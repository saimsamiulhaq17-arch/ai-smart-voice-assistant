
import librosa
import torch
from transformers import ClapModel, ClapProcessor

print("Loading CLAP model...")

model_name = "laion/clap-htsat-unfused"

processor = ClapProcessor.from_pretrained(model_name)
model = ClapModel.from_pretrained(model_name)

print("CLAP model loaded successfully!")


def classify_audio(audio_file):

    if audio_file is None:
        return "Please upload an audio file."

    audio, sample_rate = librosa.load(
        audio_file,
        sr=48000,
        mono=True
    )

    labels = [
        "The sound of a dog barking",
        "The sound of rain falling",
        "The sound of birds singing",
        "The sound of a car horn",
        "The sound of a thunderstorm",
        "The sound of a clock alarm",
        "The sound of people talking",
        "The sound of a door closing"
    ]

    inputs = processor(
        text=labels,
        audios=audio,
        sampling_rate=48000,
        return_tensors="pt",
        padding=True
    )

    with torch.no_grad():
        outputs = model(**inputs)

    scores = outputs.logits_per_audio.softmax(dim=1)[0]

    top_results = torch.topk(scores, k=3)

    results = []

    for score, index in zip(
        top_results.values,
        top_results.indices
    ):
        label = labels[index.item()]
        confidence = score.item() * 100

        results.append(
            f"{label}: {confidence:.2f}%"
        )

    return "\n".join(results)


if __name__ == "__main__":
    print(classify_audio("recorded_audio.wav"))
