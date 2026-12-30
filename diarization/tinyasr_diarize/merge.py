"""Combines a transcript with speaker turns. Pure functions, so that they can be tested without any model."""

from bisect import bisect_left
from itertools import accumulate, groupby

Turn = tuple[float, float, int]  # start, end, speaker

FLICKER_SECONDS = 0.6
# A word at the edge of a sentence moves to the rest of it only if it touches that and a pause separates it from the other
TOUCHING_SECONDS = 0.1
PAUSE_SECONDS = 0.3
SENTENCE_ENDS = tuple(".?!…。？！।؟۔")


def letter_label(speaker: int) -> str:
    """OpenAI's style: A to Z, then AA, AB and so on."""
    label = ""
    speaker += 1
    while speaker:
        speaker, letter = divmod(speaker - 1, 26)
        label = chr(ord("A") + letter) + label
    return label


def whisper_label(speaker: int) -> str:
    """The style of Whisper ASR Webservice."""
    return f"SPEAKER_{speaker:02d}"


def assign_speakers(words: list[dict], turns: list[Turn]) -> list[int]:
    """The speaker of each word: the one whose turns overlap it most, else the one of the nearest turn."""
    turns = sorted(turns)
    starts = [start for start, _, _ in turns]
    # The latest end among the turns up to each one, and which turn that is
    latest = list(accumulate(((end, index) for index, (_, end, _) in enumerate(turns)), max))
    speakers = []
    for word in words:
        start, end = word["start"], word["end"]
        after = bisect_left(starts, end)
        overlaps: dict[int, float] = {}
        index = after - 1
        while index >= 0 and latest[index][0] > start:
            turn_start, turn_end, speaker = turns[index]
            overlap = min(end, turn_end) - max(start, turn_start)
            if overlap > 0:
                overlaps[speaker] = overlaps.get(speaker, 0) + overlap
            index -= 1
        if overlaps:
            best = max(overlaps.values())
            tied = [speaker for speaker, overlap in overlaps.items() if overlap > best - 1e-6]
            # Overlapping speech: stay with the previous word's speaker
            speakers.append(speakers[-1] if speakers and speakers[-1] in tied else tied[-1])
            continue
        nearest = [turns[latest[after - 1][1]]] if after else []
        nearest += turns[after : after + 1]
        speakers.append(min(nearest, key=lambda turn: max(turn[0] - end, start - turn[1], 0))[2])
    return speakers


def smooth(words: list[dict], speakers: list[int], sentence_starts: set[int]) -> list[int]:
    """
    Corrects single words that the turn boundaries put with the wrong speaker. A word that is a sentence of its own,
    such as a short reply, is never changed. sentence_starts holds the indexes of the words that begin a segment.
    """
    speakers = list(speakers)

    def ends_sentence(i: int) -> bool:
        return i + 1 == len(words) or i + 1 in sentence_starts or words[i]["word"].rstrip().endswith(SENTENCE_ENDS)

    def starts_sentence(i: int) -> bool:
        return i == 0 or i in sentence_starts or ends_sentence(i - 1)

    for i in range(1, len(words) - 1):
        word, previous, following = words[i], speakers[i - 1], speakers[i + 1]
        starts, ends = starts_sentence(i), ends_sentence(i)
        if speakers[i] == previous == following:
            continue
        if (starts and ends) or word["end"] - word["start"] >= FLICKER_SECONDS:
            continue
        gap_before = word["start"] - words[i - 1]["end"]
        gap_after = words[i + 1]["start"] - word["end"]
        if previous == following:
            speakers[i] = previous
        elif ends and speakers[i] == following and gap_before <= TOUCHING_SECONDS and gap_after >= PAUSE_SECONDS:
            speakers[i] = previous
        elif starts and speakers[i] == previous and gap_after <= TOUCHING_SECONDS and gap_before >= PAUSE_SECONDS:
            speakers[i] = following
    return speakers


def split_by_speaker(segments: list[dict], turns: list[Turn]) -> list[dict]:
    """
    Splits the segments wherever the speaker changes. The new segments and their words have a "speaker" number, counted
    from 0 in the order of first appearance. Without turns, everything is one speaker.
    """
    words = [word for segment in segments for word in segment["words"]]
    if not words:
        return []
    sentence_starts = set(accumulate((len(segment["words"]) for segment in segments), initial=0))
    raw = smooth(words, assign_speakers(words, turns), sentence_starts) if turns else [0] * len(words)
    numbers: dict[int, int] = {}
    speakers = iter([numbers.setdefault(speaker, len(numbers)) for speaker in raw])

    result = []
    for segment in segments:
        labelled = [(next(speakers), word) for word in segment["words"]]
        runs = [(speaker, [word for _, word in run]) for speaker, run in groupby(labelled, key=lambda item: item[0])]
        for position, (speaker, run) in enumerate(runs):
            piece = dict(segment)
            if len(runs) > 1:
                text = "".join(word["word"] for word in run)
                piece.update(
                    start=segment["start"] if position == 0 else run[0]["start"],
                    end=segment["end"] if position == len(runs) - 1 else run[-1]["end"],
                    text=text,
                    formatted=text,
                )
            piece.update(id=len(result), speaker=speaker, words=[{**word, "speaker": speaker} for word in run])
            result.append(piece)
    return result
