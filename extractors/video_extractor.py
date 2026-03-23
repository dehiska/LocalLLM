# extractors/video_extractor.py

import subprocess
import tempfile
import os
import pysrt


def _extract_subtitles_ffmpeg(video_path: str) -> str | None:
    """
    Attempt to extract an embedded subtitle track from a video file.

    Most lecture videos from Zoom, Panopto, YouTube, or LMS platforms
    embed subtitles as a separate stream (not burned into the video frames).
    Extracting this stream is instant — no AI, no transcription, just copying bytes.

    How it works:
      1. ffprobe checks if the video has a subtitle stream
      2. If yes, ffmpeg copies the subtitle stream to a .srt file
      3. pysrt parses the .srt and concatenates all text lines

    Returns None if no subtitle stream is found, so the caller can fall back
    to audio transcription.
    """
    # Step 1: Check if subtitle streams exist using ffprobe
    try:
        probe = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-select_streams", "s",            # "s" = subtitle streams only
                "-show_entries", "stream=index,codec_name",
                "-of", "csv=p=0",
                video_path
            ],
            capture_output=True, text=True, timeout=30
        )
    except FileNotFoundError:
        print("  WARNING: ffmpeg/ffprobe not found on PATH. Install ffmpeg.")
        return None

    if not probe.stdout.strip():
        print("  No embedded subtitle track found in video.")
        return None

    print(f"  Found subtitle stream: {probe.stdout.strip()}")

    # Step 2: Extract the first subtitle stream to a temp .srt file
    with tempfile.NamedTemporaryFile(suffix=".srt", delete=False, mode='w') as tmp:
        srt_path = tmp.name

    try:
        subprocess.run(
            [
                "ffmpeg", "-y",                      # overwrite output
                "-i", video_path,
                "-map", "0:s:0",                     # first subtitle stream
                "-c:s", "srt",                       # convert to SRT format
                srt_path
            ],
            capture_output=True, text=True, timeout=120
        )

        # Step 3: Parse the SRT file with pysrt
        subs = pysrt.open(srt_path)
        texts = [sub.text.replace('\n', ' ').strip() for sub in subs]
        full_text = " ".join(texts)
        print(f"  Extracted {len(subs)} subtitle segments ({len(full_text):,} chars)")
        return full_text

    finally:
        # Clean up temp file
        if os.path.exists(srt_path):
            os.unlink(srt_path)


def _extract_audio_track(video_path: str) -> str:
    """
    Extract the audio track from a video to a temp .wav file.
    This is used as input for faster-whisper when no subtitles are found.

    ffmpeg extracts and converts the audio in one step:
      - "-vn" = no video
      - "-acodec pcm_s16le" = 16-bit WAV (universally compatible)
      - "-ar 16000" = 16kHz sample rate (what Whisper expects)
      - "-ac 1" = mono (Whisper only uses one channel anyway)
    """
    audio_path = video_path + ".temp_audio.wav"
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", video_path,
            "-vn",                       # drop video
            "-acodec", "pcm_s16le",      # 16-bit PCM WAV
            "-ar", "16000",              # 16kHz — Whisper's expected sample rate
            "-ac", "1",                  # mono
            audio_path
        ],
        capture_output=True, text=True, timeout=600  # 10 min max for long videos
    )
    return audio_path


def extract(file_path: str) -> str:
    """
    Extract text from a video file.

    Strategy:
      1. Try subtitle extraction first (instant, highest quality)
      2. Fall back to audio transcription via faster-whisper

    Args:
        file_path: Absolute path to a .mp4, .mkv, or .webm file

    Returns:
        Full text content as a string
    """
    # Try subtitles first — instant and perfect quality
    subtitle_text = _extract_subtitles_ffmpeg(file_path)
    if subtitle_text and len(subtitle_text) > 50:  # sanity check: not just a few words
        return subtitle_text

    # Fallback: transcribe the audio track
    print("  Falling back to audio transcription (this takes a while on CPU)...")
    audio_path = _extract_audio_track(file_path)
    try:
        from .audio_extractor import extract as extract_audio
        return extract_audio(audio_path)
    finally:
        # Clean up temp audio file
        if os.path.exists(audio_path):
            os.unlink(audio_path)
