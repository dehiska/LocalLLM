# extractors/audio_extractor.py

from faster_whisper import WhisperModel

# Module-level cache so the model is only loaded once even if
# multiple audio files are processed in the same run.
_whisper_model = None


def _get_model():
    """
    Lazy-load the Whisper model. Uses the "base" model by default.

    Model sizes (CPU RAM usage):
      - "tiny"   ~75 MB  — fastest, lowest accuracy
      - "base"   ~150 MB — good balance for lectures (RECOMMENDED)
      - "small"  ~500 MB — better accuracy, 2x slower
      - "medium" ~1.5 GB — high accuracy, 4x slower

    compute_type="int8" enables INT8 quantization which is significantly
    faster on CPU than float32. This is the key optimization for CPU usage.
    """
    global _whisper_model
    if _whisper_model is None:
        print("  Loading Whisper model (base, int8)... first time takes ~30s")
        _whisper_model = WhisperModel(
            "base",
            device="cpu",
            compute_type="int8"   # Critical for CPU speed
        )
    return _whisper_model


def extract(file_path: str) -> str:
    """
    Transcribe an audio file to text using faster-whisper.

    Supports: .mp3, .wav, .m4a, .ogg, .flac (anything ffmpeg can decode)

    The transcription includes timestamps which we discard — we only
    keep the text. If you want timestamps later (for a "jump to lecture
    moment" feature), modify this to return segment objects instead.

    Args:
        file_path: Absolute path to an audio file

    Returns:
        Full transcription as a single string, sentences separated by spaces
    """
    model = _get_model()

    # transcribe() returns (segments_generator, info)
    # segments are lazy — we iterate to get text
    segments, info = model.transcribe(
        file_path,
        beam_size=5,          # Higher = more accurate, slightly slower
        language="en",        # Set explicitly to skip language detection (saves time)
        vad_filter=True,      # Voice Activity Detection — skips silence, 2x faster
    )

    print(f"  Transcribing: {file_path}")
    print(f"  Detected language: {info.language} (probability {info.language_probability:.2f})")
    print(f"  Audio duration: {info.duration:.1f}s")

    # Collect all segment texts
    texts = []
    for segment in segments:
        texts.append(segment.text.strip())

    full_text = " ".join(texts)
    print(f"  Transcription complete: {len(full_text):,} characters")
    return full_text
