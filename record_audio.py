import sounddevice as sd
import numpy as np
from scipy.io.wavfile import write
import os
DESKTOP = os.path.join(os.path.expanduser("~"), "OneDrive", "Desktop")
OUTPUT_FILE = os.path.join(DESKTOP, "xmos_recording.wav")

SAMPLE_RATE = 32000
CHANNELS = 8
DURATION = 10

print("Recording...")
print(f"Sample rate : {SAMPLE_RATE} Hz")
print(f"Channels    : {CHANNELS}")
print(f"Duration    : {DURATION} seconds")
audio = sd.rec(
    int(DURATION * SAMPLE_RATE),
    samplerate=SAMPLE_RATE,
    channels=CHANNELS,
    dtype="int16"
)
sd.wait()

print("Recording finished!")
write(OUTPUT_FILE, SAMPLE_RATE, audio)
print(f"File saved: {OUTPUT_FILE}")
print("\nRecording information:")
print("Samples:", audio.shape[0])
print("Channels:", audio.shape[1])
print("Sample rate:", SAMPLE_RATE, "Hz")
print("Data type:", audio.dtype)
print("Duration:", audio.shape[0] / SAMPLE_RATE, "seconds")
print("\nFirst 10 samples:")
print(audio[:10])