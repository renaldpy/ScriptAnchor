"""
engine/speaking_rate.py

Phase 1: the one global conversion from master-script word index to
seconds, measured from the recordings' own word-level anchors.

No recording reads the master script aloud, so nothing gives a direct
word-to-seconds map. Each recording's matched words do: they pair a
master word index with the time that word is spoken in the recording.
The slope of that pairing is that recording's speaking rate, and the
median across recordings is the one rate used for every placement.

Pure arithmetic. No file I/O, no alignment, no timeline decisions.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import statistics

MIN_RATE_ANCHORS = 10
MIN_RATE_SPAN_SECONDS = 10.0

# (master word index, time in seconds within the recording)
RateSample = tuple[int, float]


@dataclass(frozen=True)
class RecordingRate:
    recording_file: str
    words_per_second: float


@dataclass(frozen=True)
class SpeakingRate:
    words_per_second: float
    per_recording: tuple[RecordingRate, ...]
    skipped: tuple[str, ...]


def measure_recording_rate(samples: Sequence[RateSample]) -> float | None:
    """
    Least-squares slope of master word index against recording time,
    in words per second. None when there are too few anchors, the
    anchors span too little time to trust, or the slope isn't
    positive (the word index must advance as the audio does).
    """
    if len(samples) < MIN_RATE_ANCHORS:
        return None

    times = [time for _, time in samples]
    if max(times) - min(times) < MIN_RATE_SPAN_SECONDS:
        return None

    words = [float(word) for word, _ in samples]
    mean_time = statistics.fmean(times)
    mean_word = statistics.fmean(words)

    covariance = sum(
        (time - mean_time) * (word - mean_word)
        for time, word in zip(times, words)
    )
    variance = sum((time - mean_time) ** 2 for time in times)

    slope = covariance / variance
    return slope if slope > 0 else None


def measure_speaking_rate(
    samples_by_recording: Mapping[str, Sequence[RateSample]],
) -> SpeakingRate | None:
    """
    The global rate: the median of every recording that has its own
    rate. Recordings without one are listed in `skipped` rather than
    guessed. None when no recording qualifies.
    """
    per_recording: list[RecordingRate] = []
    skipped: list[str] = []

    for recording_file in sorted(samples_by_recording):
        rate = measure_recording_rate(samples_by_recording[recording_file])
        if rate is None:
            skipped.append(recording_file)
        else:
            per_recording.append(RecordingRate(recording_file, rate))

    if not per_recording:
        return None

    return SpeakingRate(
        words_per_second=statistics.median(
            r.words_per_second for r in per_recording
        ),
        per_recording=tuple(per_recording),
        skipped=tuple(skipped),
    )
