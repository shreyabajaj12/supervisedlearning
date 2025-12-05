import time
import os
import joblib

MODEL_PATH = "pipeline.pkl"
INPUT_FILE = "transcription.txt"

# Load model
model = joblib.load(MODEL_PATH)

print("Model loaded. Waiting for transcription...")

last_seen = ""

while True:
    if os.path.exists(INPUT_FILE):
        with open(INPUT_FILE, "r") as f:
            text = f.read().strip()

        # Only react when there is new text
        if text and text != last_seen:
            print("\n--- New Transcription Detected ---")
            print("User said:", text)

            prediction = model.predict([text])[0]
            print("Model Prediction:", prediction)

            last_seen = text

    time.sleep(1)  # check every second
