
import os
import pandas as pd
import librosa
import torch
from transformers import ClapModel, ClapProcessor

print("Loading ESC-50 dataset...")

csv_path = "ESC-50-master/meta/esc50.csv"
audio_folder = "ESC-50-master/audio"

df = pd.read_csv(csv_path)

# Use all 50 sound categories
categories = sorted(df["category"].unique())

labels = [
    "The sound of " + category.replace("_", " ")
    for category in categories
]

print("Total categories:", len(categories))

print("\nLoading CLAP model...")

model_name = "laion/clap-htsat-unfused"

processor = ClapProcessor.from_pretrained(model_name)
model = ClapModel.from_pretrained(model_name)

model.eval()

print("CLAP model loaded successfully!")

correct_top1 = 0
correct_top3 = 0
total = 0

# Initially test only 50 audio files
test_data = df.groupby("category").head(10)

print("\nStarting evaluation...")

for index, row in test_data.iterrows():

    audio_path = os.path.join(audio_folder, row["filename"])

    audio, sample_rate = librosa.load(
        audio_path,
        sr=48000,
        mono=True
    )

    inputs = processor(
        text=labels,
        audios=audio,
        sampling_rate=48000,
        return_tensors="pt",
        padding=True
    )

    with torch.no_grad():
        outputs = model(**inputs)

    scores = outputs.logits_per_audio[0]

    top3_indices = torch.topk(scores, k=3).indices.tolist()

    actual_category = row["category"]
    actual_index = categories.index(actual_category)

    if top3_indices[0] == actual_index:
        correct_top1 += 1

    if actual_index in top3_indices:
        correct_top3 += 1

    total += 1

    print(
        f"{total}/{len(test_data)} | Actual: {actual_category} | "
        f"Predicted: {categories[top3_indices[0]]}"
    )

top1_accuracy = (correct_top1 / total) * 100
top3_accuracy = (correct_top3 / total) * 100

print("\n========== CLAP EVALUATION RESULTS ==========")

print("Total tested audio files:", total)
print("Top-1 Correct:", correct_top1)
print("Top-3 Correct:", correct_top3)

print("Top-1 Accuracy:", round(top1_accuracy, 2), "%")
print("Top-3 Accuracy:", round(top3_accuracy, 2), "%")
