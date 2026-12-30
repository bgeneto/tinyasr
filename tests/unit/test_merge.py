import copy

from tinyasr_diarize.merge import assign_speakers, letter_label, split_by_speaker, whisper_label


def word(text, start, end):
    return {"word": text, "start": start, "end": end}


def timed(text, start=0.0, length=0.3, gap=0.05, space=" "):
    """Words of equal length, one after the other."""
    return [
        word(space + item, round(start + i * (length + gap), 3), round(start + i * (length + gap) + length, 3))
        for i, item in enumerate(text.split())
    ]


def segment(words, index=0):
    text = "".join(w["word"] for w in words)
    return {
        "id": index,
        "start": words[0]["start"],
        "end": words[-1]["end"],
        "text": text,
        "formatted": text,
        "words": words,
    }


def speakers_of(result):
    return [w["speaker"] for s in result for w in s["words"]]


def all_words(segments):
    return [(w["word"], w["start"], w["end"]) for s in segments for w in s["words"]]


def test_greatest_overlap_wins():
    assert assign_speakers([word(" a", 1.0, 2.0)], [(0, 1.3, 0), (1.3, 3, 1)]) == [1]


def test_overlaps_of_one_speaker_are_added_up():
    # Speaker 1 has the longest single turn under the first word, speaker 0 the most time
    turns = [(0, 1.35, 0), (1.35, 1.75, 1), (1.75, 3, 0)]
    assert assign_speakers([word(" a", 1.0, 2.0)], turns) == [0]
    assert assign_speakers([word(" a", 1.3, 1.8)], turns) == [1]


def test_word_in_a_gap_gets_the_nearest_turn():
    turns = [(0, 1, 0), (5, 6, 1)]
    words = [word(" a", 1.2, 1.5), word(" b", 4.0, 4.8), word(" c", 8, 9), word(" d", 0.5, 0.5)]
    assert assign_speakers(words, turns) == [0, 1, 1, 0]


def test_word_before_the_first_turn():
    assert assign_speakers([word(" a", 0, 0.5)], [(2, 3, 7), (4, 5, 1)]) == [7]


def test_nested_turn_and_tie_in_overlapping_speech():
    turns = [(0, 20, 0), (10, 11, 1)]
    words = [word(" a", 5, 5.3), word(" b", 10.2, 10.5), word(" c", 15, 15.3)]
    assert assign_speakers(words, turns) == [0, 0, 0]


def test_long_earlier_turn_is_found_behind_short_ones():
    turns = [(0, 100, 0), (1, 2, 1), (3, 4, 2), (5, 6, 3)]
    assert assign_speakers([word(" a", 50, 51)], turns) == [0]


def test_splits_where_the_speaker_changes_and_keeps_every_word():
    words = timed("So how are you? Fine thanks, and you?")
    boundary = words[3]["end"] + 0.02
    segments = [segment(words)]
    original = copy.deepcopy(segments)

    result = split_by_speaker(segments, [(0, boundary, 0), (boundary, 10, 1)])

    assert [s["text"] for s in result] == [" So how are you?", " Fine thanks, and you?"]
    assert [s["speaker"] for s in result] == [0, 1]
    assert [s["id"] for s in result] == [0, 1]
    assert [(s["start"], s["end"]) for s in result] == [(0.0, words[3]["end"]), (words[4]["start"], words[-1]["end"])]
    assert all_words(result) == all_words(original)
    assert segments == original, "the input must not be changed"


def test_unsplit_segment_keeps_its_times_and_line_breaks():
    words = timed("One two three.", start=1)
    whole = segment(words) | {"start": 0.9, "end": 2.5, "formatted": "\n\nOne two three."}
    [result] = split_by_speaker([whole], [(0, 5, 3)])
    assert (result["start"], result["end"], result["formatted"], result["speaker"]) == (0.9, 2.5, "\n\nOne two three.", 0)


def test_speakers_are_numbered_by_first_appearance():
    first, second, third = timed("A b c.", 0), timed("D e f.", 2), timed("G h i.", 4)
    turns = [(0, 1.5, 5), (1.5, 3.5, 2), (3.5, 6, 5)]
    result = split_by_speaker([segment(first, 0), segment(second, 1), segment(third, 2)], turns)
    assert [s["speaker"] for s in result] == [0, 1, 0]


def test_no_turns_means_one_speaker():
    segments = [segment(timed("One two.", 0), 0), segment(timed("Three four.", 3), 1)]
    result = split_by_speaker(segments, [])
    assert [s["speaker"] for s in result] == [0, 0]
    assert [s["text"] for s in result] == [s["text"] for s in segments]


def test_no_words_means_nothing():
    assert split_by_speaker([], [(0, 1, 0)]) == []
    assert split_by_speaker([], []) == []
    empty = {"id": 0, "start": 0, "end": 1, "text": "", "formatted": "", "words": []}
    assert split_by_speaker([empty], [(0, 1, 0)]) == []


def one_word_turn(words, index):
    """Speaker 1 for the word at index, speaker 0 around it."""
    start, end = words[index]["start"], words[index]["end"]
    return [(0, start, 0), (start, end, 1), (end, 100, 0)]


def test_flicker_in_the_middle_of_a_sentence_is_absorbed():
    words = timed("we went to the old town.")
    result = split_by_speaker([segment(words)], one_word_turn(words, 2))
    assert len(result) == 1
    assert speakers_of(result) == [0] * 6
    assert all_words(result) == all_words([segment(words)])


def test_alternating_flickers_are_absorbed():
    words = timed("a b c d e f g.")
    turns = [(w["start"], w["end"], i % 2 if 0 < i < 6 else 0) for i, w in enumerate(words)]
    assert speakers_of(split_by_speaker([segment(words)], turns)) == [0] * 7


def test_short_reply_of_its_own_survives():
    words = timed("Então é isso. Exato. Vamos continuar agora.")
    result = split_by_speaker([segment(words)], one_word_turn(words, 3))
    assert [(s["text"], s["speaker"]) for s in result] == [
        (" Então é isso.", 0),
        (" Exato.", 1),
        (" Vamos continuar agora.", 0),
    ]


def test_short_reply_in_a_segment_of_its_own_survives_without_punctuation():
    first, reply, last = timed("so that is it", 0), timed("right", 1.6), timed("let us go", 2.2)
    result = split_by_speaker([segment(first, 0), segment(reply, 1), segment(last, 2)], one_word_turn(reply, 0))
    assert [s["speaker"] for s in result] == [0, 1, 0]


def test_long_single_word_is_not_a_flicker():
    words = [word(" we", 0, 0.3), word(" absolutely", 0.35, 1.2), word(" agree.", 1.25, 1.5)]
    assert speakers_of(split_by_speaker([segment(words)], one_word_turn(words, 1))) == [0, 1, 0]


def test_two_word_interjection_is_not_a_flicker():
    words = timed("we went oh really to town.")
    turns = [(0, words[2]["start"], 0), (words[2]["start"], words[3]["end"], 1), (words[3]["end"], 100, 0)]
    assert speakers_of(split_by_speaker([segment(words)], turns)) == [0, 0, 1, 1, 0, 0]


def test_last_word_of_a_sentence_returns_to_it_when_a_pause_separates_the_next():
    words = [word(" we", 0, 0.3), word(" went", 0.35, 0.6), word(" home.", 0.62, 0.9)]
    words += [word(" And", 1.5, 1.8), word(" then?", 1.85, 2.2)]
    result = split_by_speaker([segment(words)], [(0, 0.61, 0), (0.61, 5, 1)])
    assert [s["text"] for s in result] == [" we went home.", " And then?"]


def test_first_word_of_a_sentence_joins_it_when_a_pause_separates_the_previous():
    words = [word(" Are", 0, 0.3), word(" you?", 0.35, 0.6), word(" I", 1.2, 1.4), word(" am", 1.42, 1.7)]
    result = split_by_speaker([segment(words)], [(0, 1.41, 0), (1.41, 5, 1)])
    assert [s["text"] for s in result] == [" Are you?", " I am"]


def test_word_at_a_sentence_edge_stays_without_clear_timing():
    words = [word(" we", 0, 0.3), word(" went", 0.35, 0.6), word(" home.", 0.62, 0.9), word(" And", 0.95, 1.2)]
    assert speakers_of(split_by_speaker([segment(words)], [(0, 0.61, 0), (0.61, 5, 1)])) == [0, 0, 1, 1]


def test_languages_without_spaces():
    words = timed("今 天 很 好 。 是 的 。", space="")
    words = [words[0], words[1], words[2], words[3] | {"word": "好。"}, words[5], words[6] | {"word": "的。"}]
    result = split_by_speaker([segment(words)], [(0, words[4]["start"], 0), (words[4]["start"], 10, 1)])
    assert [(s["text"], s["speaker"]) for s in result] == [("今天很好。", 0), ("是的。", 1)]
    assert all_words(result) == all_words([segment(words)])


def test_more_than_26_speakers():
    segments = [segment(timed("Hello there.", 2 * i), i) for i in range(30)]
    turns = [(2 * i, 2 * i + 2, 100 - i) for i in range(30)]
    result = split_by_speaker(segments, turns)
    assert [s["speaker"] for s in result] == list(range(30))


def test_labels():
    assert [letter_label(n) for n in (0, 1, 25, 26, 27, 51, 52, 701, 702)] == [
        "A", "B", "Z", "AA", "AB", "AZ", "BA", "ZZ", "AAA",
    ]  # fmt: skip
    assert [whisper_label(n) for n in (0, 9, 26, 100)] == ["SPEAKER_00", "SPEAKER_09", "SPEAKER_26", "SPEAKER_100"]
