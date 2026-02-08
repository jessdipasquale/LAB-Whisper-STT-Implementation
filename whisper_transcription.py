import os
import re
import json
import subprocess
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

# --------------------------------------------------
# Setup
# --------------------------------------------------
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

AUDIO_PATH = Path.home() / "audio_test" / "audio.mp3"
assert AUDIO_PATH.exists(), f"❌ File audio not found: {AUDIO_PATH}"

print("🎧 Audio file found, starting transcription...")

# --------------------------------------------------
# STEP 4 — Transcription WITHOUT prompt
# --------------------------------------------------
with AUDIO_PATH.open("rb") as audio_file:
    transcript_plain = client.audio.transcriptions.create(
        model="gpt-4o-mini-transcribe",
        file=audio_file,
    )

# --------------------------------------------------
# STEP 4 — Transcription WITH prompt
# --------------------------------------------------
CONTEXT_PROMPT = """
This audio is an informal spoken English conversation about a space mission.
The speakers discuss astronauts returning from the Moon, spacecraft rendezvous,
future space exploration, and collecting lunar rocks and soil samples.
The speech is conversational, with hesitations, repetitions, and incomplete sentences.
Please transcribe faithfully, preserving the informal tone, pauses, and wording,
including expressions such as "you know", corrections, and speculative language.
"""

with AUDIO_PATH.open("rb") as audio_file:
    transcript_prompted = client.audio.transcriptions.create(
        model="gpt-4o-mini-transcribe",
        file=audio_file,
        prompt=CONTEXT_PROMPT,
    )

print("\n📝 Transcription WITHOUT prompt")
print("-" * 40)
print(transcript_plain.text)

print("\n📝 Transcription WITH prompt")
print("-" * 40)
print(transcript_prompted.text)

output = {
    "file_name": AUDIO_PATH.name,
    "model": "gpt-4o-mini-transcribe",
    "prompt_used": CONTEXT_PROMPT.strip(),
    "transcription_without_prompt": transcript_plain.text,
    "transcription_with_prompt": transcript_prompted.text,
}

with open("step4_transcription_comparison.json", "w", encoding="utf-8") as f:
    json.dump(output, f, indent=2, ensure_ascii=False)

print("\n💾 Results saved to step4_transcription_comparison.json")

# ==================================================
# STEP 7 — Transcribe CHUNKS with timestamps (readable TXT)
# ==================================================
print("\n⏱️ STEP 7 — Transcribing chunks with timestamps...")

CHUNKS_DIR = Path("audio_chunks")
assert CHUNKS_DIR.exists(), f"❌ Folder not found: {CHUNKS_DIR.resolve()}"

chunk_files = sorted(CHUNKS_DIR.glob("chunk_*.mp3"))
assert len(chunk_files) > 0, "❌ No chunk files found"

def parse_chunk_index(name: str) -> int:
    m = re.search(r"chunk_(\d+)", name)
    if not m:
        raise ValueError(f"Cannot parse chunk index from: {name}")
    return int(m.group(1))

def fmt_hhmmss(total_seconds: float) -> str:
    s = int(total_seconds)
    hh = s // 3600
    mm = (s % 3600) // 60
    ss = s % 60
    return f"{hh:02d}:{mm:02d}:{ss:02d}"

# ==================================================
# NEW — Exporting with Timestamps (TXT + SRT + JSON)
# We will:
#  - transcribe each chunk in "verbose_json" format with segment timestamps
#  - compute absolute timestamps via cumulative offsets (using ffprobe durations)
#  - export to exports/*.txt, *.srt, *.json
# ==================================================
EXPORT_DIR = Path("exports")
EXPORT_DIR.mkdir(exist_ok=True)

def ffprobe_duration_seconds(path: Path) -> float:
    """
    Get duration of an audio file in seconds using ffprobe (installed with ffmpeg).
    """
    result = subprocess.run(
        ["ffprobe", "-i", str(path), "-show_entries", "format=duration", "-v", "quiet", "-of", "csv=p=0"],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(result.stdout.strip())

def srt_time(seconds: float) -> str:
    """
    Convert seconds to SRT timestamp: HH:MM:SS,mmm
    """
    if seconds < 0:
        seconds = 0.0
    total_ms = int(round(seconds * 1000))
    hh = total_ms // 3600000
    total_ms %= 3600000
    mm = total_ms // 60000
    total_ms %= 60000
    ss = total_ms // 1000
    ms = total_ms % 1000
    return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"
# ---- A) Human-readable TXT (chunk headers) ----
combined_readable = []
combined_readable.append("FULL TRANSCRIPTION WITH TIMESTAMPS (chunked)\n")

# ---- B) JSON entries (chunk timestamps) ----
chunks_out = []  # one entry per chunk (start/end + text)

offset = 0.0  # running offset across chunks (accurate, uses ffprobe durations)

for chunk_path in chunk_files:
    duration = ffprobe_duration_seconds(chunk_path)
    idx = parse_chunk_index(chunk_path.name)

    start_abs = offset
    end_abs = offset + duration

    print(f"🤖 Transcribing {chunk_path.name} (offset {fmt_hhmmss(start_abs)})...")

    with chunk_path.open("rb") as f:
        tr = client.audio.transcriptions.create(
            model="gpt-4o-mini-transcribe",
            file=f,
        )

    text = tr.text.strip()

    # Human-readable chunk-level transcript
    combined_readable.append(f"[{fmt_hhmmss(start_abs)}] {chunk_path.name}")
    combined_readable.append(text)
    combined_readable.append("")

    chunks_out.append({
        "chunk_file": chunk_path.name,
        "chunk_index": idx,
        "start": start_abs,
        "end": end_abs,
        "text": text,
    })

    offset += duration

# --------------------------------------------------
# Export 1) Human-readable TXT (chunk-level)
# --------------------------------------------------
chunk_txt_path = EXPORT_DIR / "step7_chunked_transcription.txt"
chunk_txt_path.write_text("\n".join(combined_readable), encoding="utf-8")

# --------------------------------------------------
# Export 2) SRT subtitles (1 subtitle per chunk)
# --------------------------------------------------
srt_path = EXPORT_DIR / "transcription_with_timestamps.srt"
with srt_path.open("w", encoding="utf-8") as f:
    for i, ch in enumerate(chunks_out, start=1):
        f.write(f"{i}\n")
        f.write(f"{srt_time(ch['start'])} --> {srt_time(ch['end'])}\n")
        f.write(f"{ch['text']}\n\n")

# --------------------------------------------------
# Export 3) JSON (structured chunks)
# --------------------------------------------------
json_path = EXPORT_DIR / "transcription_with_timestamps.json"
with json_path.open("w", encoding="utf-8") as f:
    json.dump(
        {
            "source_audio": str(AUDIO_PATH),
            "chunks_dir": str(CHUNKS_DIR),
            "num_chunks": len(chunk_files),
            "chunks": chunks_out,
        },
        f,
        indent=2,
        ensure_ascii=False,
    )

print("\n✅ Export complete:")
print(f"- Chunk TXT:   {chunk_txt_path.resolve()}")
print(f"- SRT:         {srt_path.resolve()}")
print(f"- JSON:        {json_path.resolve()}")
print(f"- Exports dir: {EXPORT_DIR.resolve()}")