"""
The GPU transcriber with a fake recogniser. It needs NumPy, tinyasr-kit and upstream's "app" package, so it only runs
inside the built image; a GPU and ONNX Runtime are not needed.
"""

import ctypes
import gc
import logging
import os
import subprocess
import sys
import weakref
from itertools import pairwise
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("app.config")

from tinyasr_diarize import gpu  # noqa: E402
from tinyasr_diarize.config import Config  # noqa: E402
from tinyasr_kit.results import Segment, Word  # noqa: E402

RATE = 16000


class Recording:
    """
    Audio in which every word is a stretch of samples of one value, which numbers the word, and the rest is silence. A
    recogniser can therefore tell which words any piece of it holds.
    """

    def __init__(self):
        self.texts, self.times, self.length = [], [], 0.0

    def say(self, text: str, pause: float = 0.2, length: float = 0.3) -> "Recording":
        for word in text.split():
            self.texts.append(word)
            self.times.append((round(self.length, 3), round(self.length + length, 3)))
            self.length += length + pause
        return self

    def rest(self, seconds: float) -> "Recording":
        self.length += seconds
        return self

    @property
    def audio(self):
        audio = np.zeros(round(self.length * RATE), dtype=np.float32)
        for number, (start, end) in enumerate(self.times, start=1):
            audio[round(start * RATE) : round(end * RATE)] = number / 10000
        return audio

    def recognize(self, piece):
        """The tokens and times that onnx-asr would report: two tokens for every word."""
        numbers = np.rint(piece * 10000).astype(int)
        edges = np.flatnonzero(np.diff(numbers, prepend=0, append=0))
        tokens, starts, ends = [], [], []
        for start, end in pairwise(edges.tolist()):
            if numbers[start]:
                text, middle = self.texts[numbers[start] - 1], (start + end) / 2
                tokens += [" " + text[:1], text[1:]]
                # Late, as the real model is
                starts += [start / RATE + gpu.EMISSION_DELAY, middle / RATE + gpu.EMISSION_DELAY]
                ends += [middle / RATE + gpu.EMISSION_DELAY, end / RATE + gpu.EMISSION_DELAY]
        return SimpleNamespace(tokens=tokens, timestamps=starts, end_timestamps=ends)


class Model:
    def __init__(self, recording, fail_on_batch=None):
        self.recording, self.fail_on_batch, self.batches = recording, fail_on_batch, []

    def recognize(self, waveforms, language):
        assert language == "en" and gpu._gpu_lock.locked()
        self.batches.append([len(waveform) for waveform in waveforms])
        if len(self.batches) == self.fail_on_batch:
            raise RuntimeError("CUDA out of memory")
        return [self.recording.recognize(waveform) for waveform in waveforms]


@pytest.fixture
def create(monkeypatch, tmp_path):
    """create(recording) returns a transcriber with a fake model; `freed` lists the models whose memory was freed."""
    freed = []
    monkeypatch.setattr(gpu, "_transcribers", weakref.WeakSet())
    monkeypatch.setattr(gpu, "_fetch", lambda name, model_dir: model_dir)
    monkeypatch.setattr(gpu, "_free_memory", freed.append)
    fetched = []
    monkeypatch.setattr(gpu, "fetch_model", lambda name, model_dir: fetched.append(name))

    def make(recording, batch_size=2, paragraphs=False, fail_on_batch=None):
        # A new model on every call, so that only the transcriber holds it
        monkeypatch.setattr(gpu, "_load_model", lambda directory: Model(recording, fail_on_batch))
        transcriber = gpu.GpuTranscriber(
            "en-ru-uk.tzf", "en", batch_size, threads=1, paragraphs=paragraphs, model_dir=tmp_path
        )
        transcriber.load_model()
        return transcriber

    make.freed, make.fetched = freed, fetched
    return make


@pytest.fixture
def cpu(monkeypatch):
    """Replaces the CPU engine with one that knows the recording; returns the calls made to it."""
    calls = []

    def install(recording):
        def stream(self, audio, language=None, **options):
            calls.append((len(audio), language, options))
            result = recording.recognize(audio)
            for start, end, first, second in zip(
                result.timestamps[::2], result.end_timestamps[1::2], result.tokens[::2], result.tokens[1::2]
            ):
                start, end = start - gpu.EMISSION_DELAY, end - gpu.EMISSION_DELAY
                yield Segment([Word(first + second, start, end)], language)

        monkeypatch.setattr(gpu.Transcriber, "stream", stream)
        return calls

    return install


def words(segments):
    return [word for segment in segments for word in segment.words]


def lines(segments):
    return [segment.text for segment in segments]


def long_recording() -> Recording:
    recording = Recording()
    for i in range(30):
        recording.say("one two three four five six seven eight nine", pause=0.15)
        recording.say(f"sentence{i}." if i % 3 else "and", pause=3.5 if i % 7 == 6 else 0.4)
    return recording


def test_windows_are_cut_in_pauses():
    audio = Recording().say("word " * 200).audio
    points = gpu._cut_points(audio)
    assert points[0] == 0 and points[-1] == len(audio)
    assert all(14 * RATE <= end - start <= 20 * RATE for start, end in pairwise(points[:-1]))
    assert 0 < points[-1] - points[-2] <= 20 * RATE
    for point in points[1:-1]:
        assert not audio[point - RATE // 20 : point + RATE // 20].any()


def test_every_word_once_in_order_with_the_times_of_the_audio(create):
    recording = long_recording()
    transcriber = create(recording, batch_size=3)
    spoken = words(transcriber.stream(recording.audio, "en"))
    assert [word.text for word in spoken] == [" " + text for text in recording.texts]
    assert [(word.start, word.end) for word in spoken] == [pytest.approx(times, abs=0.002) for times in recording.times]
    sizes = [len(batch) for batch in transcriber._model.batches]
    assert sizes[:-1] == [3] * (len(sizes) - 1) and len(sizes) > 2


def test_segments_do_not_depend_on_the_batch_size(create):
    recording = long_recording()
    results = [list(create(recording, batch_size=n).stream(recording.audio, "en")) for n in (1, 2, 64)]
    assert results[0] == results[1] == results[2]
    assert all(segment.language == "en" and segment.end - segment.start <= 20 for segment in results[0])


def test_segments_come_after_each_batch(create):
    recording = long_recording()
    transcriber = create(recording, batch_size=1)
    next(transcriber.stream(recording.audio, "en"))
    assert len(transcriber._model.batches) == 1


def test_segments_end_with_sentences_and_long_pauses(create):
    recording = Recording().say("How are you? Fine… He said \"no.\" Then").say("came", pause=3.1).say("silence")
    recording.say("Yes!", pause=2.0).say("end")
    assert lines(create(recording).stream(recording.audio, "en")) == [
        "How are you?", "Fine…", 'He said "no."', "Then came", "silence Yes!", "end",
    ]  # fmt: skip


def test_a_long_sentence_is_cut_at_its_longest_pause(create):
    recording = Recording().say("a " * 19).say("b", pause=1.5).say("c " * 30).say("d " * 100)
    segments = list(create(recording).stream(recording.audio, "en"))
    assert segments[0].words[-1].text == " b"
    assert all(segment.end - segment.start <= 20 for segment in segments)
    # Without a pause that stands out, a segment takes as much as it may
    assert all(segment.end - segment.start > 19 for segment in segments[1:-1])
    assert len(words(segments)) == len(recording.texts)


def test_words_from_tokens():
    late = gpu.EMISSION_DELAY
    result = SimpleNamespace(
        tokens=["ing", " ", "ab", " ", " cd", "."],
        timestamps=[0.0, late + 0.4, late + 0.48, late + 0.9, late + 1.0, late + 1.2],
        end_timestamps=[late + 0.08, late + 0.48, late + 1.4, late + 1.0, late + 1.2, 9.0],
    )
    assert gpu._words(result, 10.0, 2.0) == [
        Word(" ing", 10.0, 10.08),  # not before the start of the window
        Word(" ab", 10.4, 11.0),  # not beyond the start of the next word
        Word(" cd.", 11.0, 12.0),  # nor the end of the window
    ]


@pytest.mark.parametrize("paragraphs", [True, False])
def test_paragraphs(create, paragraphs):
    recording = Recording()
    for i in range(12):
        # About 100 characters each; only some are followed by a pause of a second
        recording.say("something " * 9 + "done.", pause=0.1, length=0.2).rest(0.2 if i == 3 else 1.2)
    segments = list(create(recording, paragraphs=paragraphs).stream(recording.audio, "en"))
    assert len(segments) == 12
    starts = [i for i, segment in enumerate(segments) if segment.words[0].text.startswith("\n\n")]
    # Every fourth sentence reaches 300 characters; the pause before the fifth is too short
    assert starts == ([5, 9] if paragraphs else [])
    assert all(word.text.startswith(" ") for i, s in enumerate(segments) for word in s.words[i in starts :])
    assert segments[0].words[0].text == " something"


@pytest.mark.parametrize("fail_on_batch", [1, 3])
def test_a_gpu_failure_leaves_the_rest_to_the_cpu(create, cpu, caplog, fail_on_batch):
    recording = long_recording()
    calls = cpu(recording)
    transcriber = create(recording, batch_size=1, fail_on_batch=fail_on_batch)
    with caplog.at_level(logging.WARNING, logger=gpu.logger.name):
        spoken = words(transcriber.stream(recording.audio, "en"))
    assert [word.text for word in spoken] == [" " + text for text in recording.texts]
    assert [(word.start, word.end) for word in spoken] == [pytest.approx(times, abs=0.002) for times in recording.times]
    done = sum(sum(batch) for batch in transcriber._model.batches[:-1])
    assert calls == [(len(recording.audio) - done, "en", {})]
    assert "CUDA out of memory" in caplog.text


@pytest.mark.parametrize("options", [{"beam_size": 4}, {"keywords": iter(["TinyASR"])}, {"prompt": "A meeting"}])
def test_what_the_gpu_cannot_do_is_done_on_the_cpu(create, cpu, options):
    recording = Recording().say("hello there.")
    calls = cpu(recording)
    transcriber = create(recording)
    assert lines(transcriber.stream(recording.audio, "en", **options)) == ["hello", "there."]
    [(length, language, passed)] = calls
    assert (length, language) == (len(recording.audio), "en")
    assert passed["beam_size"] == options.get("beam_size", 1) and passed["prompt"] == options.get("prompt")
    assert passed["keywords"] == (["TinyASR"] if "keywords" in options else [])
    assert not transcriber._model.batches


def test_nothing_to_recognise(create):
    transcriber = create(Recording())
    assert list(transcriber.stream(np.zeros(0, dtype=np.float32), "en")) == []
    assert list(transcriber.stream(np.zeros(RATE // 20, dtype=np.float32), "en")) == []
    assert transcriber.transcribe(np.zeros(0, dtype=np.float32), "en").segments == []
    assert not transcriber._model.batches


def test_idle_memory_is_freed_once_and_never_during_a_transcription(create):
    recording = long_recording()
    transcriber = create(recording, batch_size=1)
    gpu.free_idle(0)
    assert create.freed == []  # loading leaves nothing to free

    stream = transcriber.stream(recording.audio, "en")
    next(stream)
    gpu.free_idle(0)
    assert create.freed == []
    list(stream)
    gpu.free_idle(1000)
    assert create.freed == []
    gpu.free_idle(0)
    gpu.free_idle(0)
    assert create.freed == [transcriber._model]

    list(transcriber.stream(recording.audio, "en"))
    gpu.free_idle(0)
    assert create.freed == [transcriber._model] * 2


def test_the_idle_thread_survives_errors(create, monkeypatch, caplog):
    recording = Recording().say("hello")
    transcriber = create(recording)
    list(transcriber.stream(recording.audio, "en"))
    attempts, sleeps = [], []

    def fail(model):
        attempts.append(model)
        raise RuntimeError("no memory to free memory")

    def sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) > 3:
            raise KeyboardInterrupt

    monkeypatch.setattr(gpu, "_free_memory", fail)
    monkeypatch.setattr(gpu.time, "sleep", sleep)
    with pytest.raises(KeyboardInterrupt):
        gpu._watch(1e-9)
    assert attempts == [transcriber._model] and len(sleeps) == 4
    assert "Could not free GPU memory" in caplog.text


def test_dropping_the_transcriber_frees_its_model(create):
    recording = Recording().say("hello")
    transcriber = create(recording)
    list(transcriber.stream(recording.audio, "en"))
    gpu.free_idle(0)
    create.freed.clear()
    model = weakref.ref(transcriber._model)
    gc.disable()  # reference counting alone must do it
    try:
        del transcriber
        assert model() is None
    finally:
        gc.enable()


def test_install_replaces_the_loader_for_supported_models(create, caplog):
    create(Recording())  # for its fakes
    loaded = []
    asr_model = SimpleNamespace(_load=lambda name, language: loaded.append((name, language)) or "on the CPU")
    gpu.install(asr_model, Config(device="cuda", gpu_batch_size=5))
    with caplog.at_level(logging.INFO, logger=gpu.logger.name):
        transcriber = asr_model._load("en-es-it-pt.tzf", "pt")
        assert asr_model._load("he.tzf", "he") == "on the CPU"
    assert isinstance(transcriber, gpu.GpuTranscriber)
    assert (transcriber.languages, transcriber.batch_size) == (["pt"], 5)
    assert loaded == [("he.tzf", "he")]
    assert "he.tzf has no ONNX conversion" in caplog.text


def test_the_files_of_the_cpu_engine_are_fetched_too(create):
    create(Recording())
    assert create.fetched == ["en-ru-uk.tzf", "silero_vad.onnx"]
    create.fetched.clear()
    create(Recording(), paragraphs=True)
    assert create.fetched == ["en-ru-uk.tzf", "silero_vad.onnx", "tinypar.tpar"]


def test_a_model_that_does_not_fit_is_loaded_later(create, cpu, monkeypatch, caplog):
    recording = Recording().say("hello there.")
    calls = cpu(recording)
    create(recording)  # for its fakes
    load_model = gpu._load_model

    def fail(directory):
        raise RuntimeError("CUDA out of memory")

    asr_model = SimpleNamespace(_load=None)
    gpu.install(asr_model, Config(device="cuda"))
    monkeypatch.setattr(gpu, "_load_model", fail)
    with pytest.raises(RuntimeError, match="out of memory"):  # the first model shows whether the GPU works at all
        asr_model._load("en-ru-uk.tzf", "en")
    monkeypatch.setattr(gpu, "_load_model", load_model)
    asr_model._load("en-ru-uk.tzf", "en")

    monkeypatch.setattr(gpu, "_load_model", fail)
    transcriber = asr_model._load("en-ru-uk.tzf", "en")
    assert "Could not load the model en-ru-uk.tzf on the GPU" in caplog.text
    assert [word.text for word in words(transcriber.stream(recording.audio, "en"))] == [" hello", " there."]
    assert len(calls) == 1
    gpu.free_idle(0)  # nothing to free, and no error
    assert create.freed == []
    monkeypatch.setattr(gpu, "_load_model", load_model)
    assert lines(transcriber.stream(recording.audio, "en")) == ["hello there."] and len(calls) == 1


def test_cuda_without_a_gpu_is_refused():
    try:
        ctypes.CDLL("libcuda.so.1")
        pytest.skip("there is an NVIDIA driver here")
    except OSError:
        pass
    result = subprocess.run(
        [sys.executable, "-m", "tinyasr_diarize"],
        env=os.environ | {"DEVICE": "cuda"}, capture_output=True, text=True, timeout=30,
    )  # fmt: skip
    assert result.returncode == 1
    assert result.stderr.startswith("Error: DEVICE=cuda") and len(result.stderr.splitlines()) == 1
