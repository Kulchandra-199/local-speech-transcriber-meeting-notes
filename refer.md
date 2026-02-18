The core idea (simple but powerful)

You have two timelines for the same audio:

1️⃣ Transcription segments (from Whisper)
[
  { "start": 0.50, "end": 2.10, "text": "Let's start the meeting" },
  { "start": 2.30, "end": 4.90, "text": "Timeline is tight" }
]

2️⃣ Diarization segments (who spoke when)
[
  { "start": 0.00, "end": 3.00, "speaker": "SPEAKER_0" },
  { "start": 3.00, "end": 6.00, "speaker": "SPEAKER_1" }
]

Alignment rule (this is the key)

A transcription segment belongs to the speaker whose diarization segment overlaps the most in time.

That’s it. No ML needed here.

Step-by-step alignment logic
For each transcription segment:

Find all diarization segments that overlap

Compute overlap duration

Pick the speaker with max overlap

Assign that speaker to the text

Overlap math (important)
overlap = max(0, min(t_end, d_end) - max(t_start, d_start))

Clean, production-ready Python code ✅
Data models (recommended)
from dataclasses import dataclass

@dataclass
class TranscriptionSegment:
    start: float
    end: float
    text: str

@dataclass
class DiarizationSegment:
    start: float
    end: float
    speaker: str

Alignment function (THIS is what you want)
def align_transcript_with_diarization(transcripts, diarization):
    aligned = []

    for t in transcripts:
        best_speaker = "UNKNOWN"
        max_overlap = 0.0

        for d in diarization:
            overlap = max(
                0.0,
                min(t.end, d.end) - max(t.start, d.start)
            )

            if overlap > max_overlap:
                max_overlap = overlap
                best_speaker = d.speaker

        aligned.append({
            "speaker": best_speaker,
            "start": round(t.start, 2),
            "end": round(t.end, 2),
            "text": t.text.strip()
        })

    return aligned

Example output
[
  {
    "speaker": "SPEAKER_0",
    "start": 0.5,
    "end": 2.1,
    "text": "Let's start the meeting"
  },
  {
    "speaker": "SPEAKER_1",
    "start": 2.3,
    "end": 4.9,
    "text": "Timeline is tight"
  }
]


This is now meeting-grade data.

IMPORTANT edge cases (real meetings)
1️⃣ No overlap found

Happens due to VAD mismatch.

Fallback:

if max_overlap == 0:
    best_speaker = last_known_speaker

2️⃣ Rapid speaker switching

Solution:

Merge consecutive segments with same speaker

Add a min_segment_duration (e.g. 0.5s)

3️⃣ Overlapping speech

You’ll still assign dominant speaker, which is acceptable for notes.

How this fits YOUR current FastAPI code
Modify Whisper loop
transcripts = []
for segment in segments:
    transcripts.append(
        TranscriptionSegment(
            start=segment.start,
            end=segment.end,
            text=segment.text
        )
    )

Diarization output → DiarizationSegment[]

Then:

aligned_output = align_transcript_with_diarization(
    transcripts,
    diarization_segments
)


Save this as: