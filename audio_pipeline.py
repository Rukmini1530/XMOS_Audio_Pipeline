import os
import sounddevice as sd
import numpy as np
import webrtcvad
from scipy.io.wavfile import write, read
from scipy.signal import resample_poly
from faster_whisper import WhisperModel
from config import (
    RECORD_DURATION,
    XMOS_SAMPLE_RATE,
    XMOS_CHANNELS,
    SAMPLE_RATE,
    CHUNK_DURATION
)
def find_xmos():
    devices = sd.query_devices()
    for i, device in enumerate(devices):
        if "xmos" in device["name"].lower() and device["max_input_channels"] >= 8:
            print("✓ XMOS device found")
            print("  Name           :", device["name"])
            print("  Device index   :", i)
            print("  Input channels :", device["max_input_channels"])
            print("  Sample rate    :", device["default_samplerate"])
            return i
    return None
def record_audio(device, folder):
    print("\n[2] AUDIO CAPTURE")
    print("Recording...")
    print("Duration       :", RECORD_DURATION, "seconds")
    print("Sample rate    :", XMOS_SAMPLE_RATE, "Hz")
    print("Channels       :", XMOS_CHANNELS)
    print("Buffer         : enabled")
    audio = []
    def callback(indata, frames, time, status):
        if status:
            print("Audio:", status)
        audio.append(indata.copy())
    try:
        with sd.InputStream(
            device=device,
            samplerate=XMOS_SAMPLE_RATE,
            channels=XMOS_CHANNELS,
            dtype="int16",
            callback=callback,
            blocksize=1024
        ):
            sd.sleep(RECORD_DURATION * 1000)
    except Exception as e:
        print("✗ Audio capture failed")
        print("Reason:", e)
        return None
    if not audio:
        print("✗ No audio captured")
        return None
    audio = np.concatenate(audio)
    needed = RECORD_DURATION * XMOS_SAMPLE_RATE
    audio = audio[:needed]
    print("✓ Recording finished")
    print("Captured samples:", len(audio))
    print(
        "Captured duration:",
        round(len(audio) / XMOS_SAMPLE_RATE, 2),
        "sec"
    )
    os.makedirs(folder, exist_ok=True)
    filename = os.path.join(
        folder,
        "xmos_raw_8channel.wav"
    )
    write(
        filename,
        XMOS_SAMPLE_RATE,
        audio
    )
    print("✓ Raw recording saved:")
    print(" ", filename)
    return audio
def convert_audio(audio, folder):
    print("\n[3] AUDIO FORMAT")
    print("Converting audio...")
    mono = np.mean(
        audio.astype(np.float32),
        axis=1
    )
    mono = resample_poly(
        mono,
        SAMPLE_RATE,
        XMOS_SAMPLE_RATE
    )
    mono = mono.astype(np.int16)
    filename = os.path.join(
        folder,
        "xmos_audio_16khz_mono.wav"
    )
    write(
        filename,
        SAMPLE_RATE,
        mono
    )
    print("✓ Conversion complete")
    print("  Sample rate :", SAMPLE_RATE, "Hz")
    print("  Channels    :", 1)
    print("  Encoding    : 16-bit PCM")
    print("  File        :", filename)
    return filename
def create_chunks(audio_file, folder):
    print("\n[4] AUDIO CHUNKING")
    os.makedirs(folder, exist_ok=True)
    rate, audio = read(audio_file)
    size = CHUNK_DURATION * rate
    chunks = []
    for start in range(0, len(audio), size):
        end = start + size
        chunk = audio[start:end]
        if len(chunk) < rate * 5:
            break
        filename = os.path.join(
            folder,
            f"chunk_{len(chunks) + 1:03d}.wav"
        )
        write(
            filename,
            rate,
            chunk
        )
        chunks.append(filename)
        print(
            f"✓ {os.path.basename(filename)} "
            f"({len(chunk) / rate:.2f} sec)"
        )
    print("Total chunks:", len(chunks))
    return chunks
def analyze_audio(filename):
    rate, audio = read(filename)
    audio = audio.astype(np.float32) / 32768
    rms = np.sqrt(np.mean(audio ** 2))
    peak = np.max(np.abs(audio))
    return {
        "duration": round(len(audio) / rate, 2),
        "rms": round(float(rms), 4),
        "peak": round(float(peak), 4)
    }
def detect_speech(filename):
    rate, audio = read(filename)
    vad = webrtcvad.Vad(2)
    frame_size = int(rate * 0.03)
    speech = 0
    total = 0
    for start in range(
        0,
        len(audio) - frame_size,
        frame_size
    ):
        frame = audio[
            start:start + frame_size
        ]
        if vad.is_speech(
            frame.tobytes(),
            rate
        ):
            speech += 1
        total += 1
    if total == 0:
        return False, 0
    ratio = speech / total
    return speech > 0, ratio
model = None
def speech_to_text(filename):
    global model
    if model is None:
        print("Loading Whisper...")
        model = WhisperModel(
            "tiny",
            device="cpu",
            compute_type="int8"
        )
    segments, info = model.transcribe(
        filename,
        language="en"
    )
    text = ""
    for segment in segments:
        text += segment.text.strip() + " "
    return text.strip()