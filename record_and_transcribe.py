from vosk import Model, KaldiRecognizer
import pyaudio
import json
import time
import sys

# ---------- SETTINGS ----------
STOP_KEYWORD = "stop recording"     # phrase to end the program
OUTPUT_FILE = "transcription.txt"   # file to store all text
MODEL_PATH = "model"                # folder containing vosk model
# ---------------------------------

try:
    # Load model
    print("Loading model...")
    model = Model(MODEL_PATH)
    print("Model loaded successfully")
except Exception as e:
    print(f"Error loading model: {e}")
    print("Make sure the model folder exists and is valid")
    sys.exit(1)

rec = KaldiRecognizer(model, 16000)
rec.SetWords(True)  # Enable word-level timestamps for better debugging

# Create output file (empty it first)
with open(OUTPUT_FILE, "w") as f:
    f.write("")

try:
    # Audio Setup with better configuration
    pa = pyaudio.PyAudio()

    # List available audio devices for debugging
    print("\nAvailable audio devices:")
    for i in range(pa.get_device_count()):
        dev_info = pa.get_device_info_by_index(i)
        print(f"Device {i}: {dev_info['name']} - Input Channels: {dev_info['maxInputChannels']}")

    # Find the default input device
    default_input = pa.get_default_input_device_info()
    print(f"\nUsing default input device: {default_input['name']}")

    stream = pa.open(format=pyaudio.paInt16,
                     channels=1,
                     rate=16000,
                     input=True,
                     frames_per_buffer=8000,  # Increased buffer size
                     input_device_index=default_input['index'])

    stream.start_stream()
    print("Listening... (say 'stop recording' to stop)")
    print("Speak clearly into your microphone...")

    silence_counter = 0
    max_silence = 50  # Number of silent iterations before warning

    while True:
        data = stream.read(4000, exception_on_overflow=False)

        # Check if audio data contains sound (basic check)
        audio_level = max(abs(int.from_bytes(data[i:i+2], 'little', signed=True))
                         for i in range(0, len(data), 2))

        if audio_level < 100:  # Very quiet - likely silence
            silence_counter += 1
            if silence_counter == max_silence:
                print("\n[Debug] No audio detected. Check your microphone!")
                print("[Debug] Make sure your microphone is not muted and is selected as input device")
        else:
            silence_counter = 0

        # Feed audio to Vosk
        if rec.AcceptWaveform(data):
            result = json.loads(rec.Result())
            text = result["text"]

            if text.strip() != "":
                print(">>", text)

                # Save text to file
                with open(OUTPUT_FILE, "a") as f:
                    f.write(text + "\n")

                # Stop on keyword
                if STOP_KEYWORD in text.lower():
                    print("\nStopping because you said the keyword!")
                    break
        else:
            # Get partial results for real-time feedback
            partial_result = json.loads(rec.PartialResult())
            partial_text = partial_result.get("partial", "")
            if partial_text.strip():
                print(f"Partial: {partial_text}", end="\r")

except KeyboardInterrupt:
    print("\nStopped by user")
except Exception as e:
    print(f"Error: {e}")
finally:
    # Cleanup
    if 'stream' in locals():
        stream.stop_stream()
        stream.close()
    if 'pa' in locals():
        pa.terminate()
    print("Finished. Full transcription saved to", OUTPUT_FILE)
    print("Saved transcription. Model will pick it up automatically.")
