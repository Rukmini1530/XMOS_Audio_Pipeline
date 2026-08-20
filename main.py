import os
import json

from audio_pipeline import (
    find_xmos,
    record_audio,
    convert_audio,
    create_chunks,
    analyze_audio,
    detect_speech,
    speech_to_text
)
BASE = os.path.dirname(
    os.path.abspath(__file__)
)
RECORDINGS = os.path.join(
    BASE,
    "recordings"
)
CHUNKS = os.path.join(
    BASE,
    "chunks"
)
OUTPUT = os.path.join(
    BASE,
    "output"
)
def main():
    print("=" * 60)
    print("          XMOS AUDIO PIPELINE")
    print("=" * 60)
    print("\n[1] DEVICE DISCOVERY")
    device = find_xmos()
    if device is None:
        print("✗ XMOS device not found")
        print("Pipeline stopped safely")
        return
    audio = record_audio(
        device,
        RECORDINGS
    )
    if audio is None:
        print("Pipeline stopped safely")
        return
    audio_file = convert_audio(
        audio,
        RECORDINGS
    )
    chunks = create_chunks(
        audio_file,
        CHUNKS
    )
    print("\n[5] AUDIO ANALYSIS + VAD + STT")
    results = []
    for chunk in chunks:
        name = os.path.basename(chunk)
        analysis = analyze_audio(chunk)
        speech, ratio = detect_speech(chunk)
        print("\n", name)
        print(
            "  Duration:",
            analysis["duration"],
            "sec"
        )
        print(
            "  RMS:",
            analysis["rms"]
        )
        print(
            "  Peak:",
            analysis["peak"]
        )
        print(
            "  Speech ratio:",
            round(ratio, 3)
        )
        if speech:
            print("  VAD: SPEECH")
            print("  → Sending to Whisper")
            text = speech_to_text(
                chunk
            )
            print(
                "  Transcript:",
                text
            )
        else:
            print("  VAD: SILENCE")
            print("  → STT skipped")
            text = ""
        results.append({
            "chunk": name,
            "duration": analysis["duration"],
            "rms": analysis["rms"],
            "peak": analysis["peak"],
            "speech_ratio": round(ratio, 3),
            "speech_detected": speech,
            "transcript": text
        })
    print("\n[6] STRUCTURED METADATA")
    os.makedirs(
        OUTPUT,
        exist_ok=True
    )
    file = os.path.join(
        OUTPUT,
        "metadata.json"
    )
    with open(
        file,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            results,
            f,
            indent=4
        )
    print("✓ Metadata saved:")
    print(file)
if __name__ == "__main__":
    main()