"""
TinyASR on an NVIDIA GPU: ONNX Runtime runs the models that have an ONNX conversion, the others stay on the CPU.

Only imported with DEVICE=cuda. onnx_asr and onnxruntime are imported where they are needed, so that the unit tests
also run in the CPU image, which has neither.
"""

import logging
import re
import time
from collections.abc import Iterable, Iterator
from itertools import pairwise
from pathlib import Path
from threading import Lock, Thread
from weakref import WeakSet

import numpy as np
from tinyasr_kit import SAMPLE_RATE, Transcriber
from tinyasr_kit.audio import AudioSource, load_audio
from tinyasr_kit.downloads import fetch
from tinyasr_kit.models import MODEL_FILES, PARAGRAPH_FILE, VAD_FILE, fetch_model
from tinyasr_kit.results import Segment, Word

from app.config import CONFIG
from tinyasr_diarize import ptbr
from tinyasr_diarize.config import Config

logger = logging.getLogger(__name__)

REPOSITORY = "istupakov/tinyasr-onnx"
REVISION = "0581053930cfdbe9fa4b5ba105046b0f258f5e70"
# The SHA-256 checksums of the files of every model that has an ONNX conversion
MODELS = {
    "en-ru-uk.tzf": {
        "config.json": "b0867daa581ff96ac12a2130d8e2fdeafc68be89049ddc286ecb5450f0289fae",
        "tokens.json": "008f37348ae8075df2ba0ad6a0772d5a924dfe54da2c23948d9e34cc4032093d",
        "encoder.fp16.onnx": "658ca839e52a57f840c813b6ace33ac4e9e1da13dbce587f37f371fc00141415",
        "decoder.fp16.onnx": "d95182b00f07f05743f37cfc738070fc4d7a2e195213eabd2cf74009e39b53c6",
        "joiner.fp16.onnx": "bf07abbda12c3c57659aff52362dfd370a4b9a55b3027c6f3207d3c24026269f",
    },
    "en-es-it-pt.tzf": {
        "config.json": "b6f0df0a575a2064a5621bf98f2fc5ea5ce77800d4cc2f16d3e1a3ae709c14f6",
        "tokens.json": "cc4e4f55f92782678576ee99898a2fe25e55600481f00598aa5e147254223d37",
        "encoder.fp16.onnx": "9b2d3cabf3210e949510729a250c8f36642c4f8462877b1ee013b3265a6f2748",
        "decoder.fp16.onnx": "ec0ae4c83110c5f58dc794d3c6a95e1618353dfed3ecf04a73e0f230cf33d9c9",
        "joiner.fp16.onnx": "bac256c637be4c892845f85b2be907114c7f3eee5bcd28178565bfddcfd30454",
    },
    "fr-de.tzf": {
        "config.json": "52c2156ea193dd62c33e4e9204565fb46fe43444cc99a882ee9b156c2820dbbd",
        "tokens.json": "9a5f5da9d45c8379c7256940be33547310a60463857e37a880441e780b7a6669",
        "encoder.fp16.onnx": "14d178356ecc07b8bf6fe6b0675d3ec0ffc106396e3e136e4a77709574ecc3cc",
        "decoder.fp16.onnx": "bb5a056394cf706d0759464be286d1c91b83a3e2df86b7e2edfe00f1358077ca",
        "joiner.fp16.onnx": "0521737ff88e32d18236f3c5ee19181cc39f4bf7352b74ebc0cdf88276399fe5",
    },
}

# The model hears at most this much at once. Each cut is made at the quietest spot near the end of the window; windows
# do not overlap, because overlapping them made the results worse.
WINDOW = 20 * SAMPLE_RATE
SEARCH = 6 * SAMPLE_RATE
QUIET = SAMPLE_RATE // 10
STEP = SAMPLE_RATE // 100
# onnx-asr refuses anything shorter
MIN_WINDOW = SAMPLE_RATE // 10

# The ONNX model writes tokens this long after they are said: the median difference to the times of the CPU engine,
# which match the audio, measured on English and Portuguese
EMISSION_DELAY = 0.32

# Seconds: a pause that ends a segment, the longest segment, and the pause that may start a paragraph
PAUSE = 3.0
MAX_SEGMENT = 20.0
PARAGRAPH_PAUSE = 1.0
PARAGRAPH_LENGTH = 300  # characters
SENTENCE_END = re.compile(r"""[.?!…]["'”’“»)\]]*$""")

# One batch at a time, over all requests and models, which bounds the GPU memory
_gpu_lock = Lock()
# Weak, so that dropping a transcriber frees its model
_transcribers: WeakSet["GpuTranscriber"] = WeakSet()


class GpuTranscriber(Transcriber):
    """
    A transcriber of one speech model that runs it on the GPU. What the GPU decoder cannot do (beam search, keywords,
    prompts) and what the GPU fails at is left to the CPU engine that it inherits, which loads its models on first use.
    """

    def __init__(self, name: str, language: str, batch_size: int, *, paragraphs: bool, **options):
        super().__init__([language], paragraphs=paragraphs, **options)
        self.name = name
        self.batch_size = batch_size
        self._directory = _fetch(name, self.model_dir)
        # The CPU engine's files too, so that it can step in without a network
        for file in (name, VAD_FILE, *([PARAGRAPH_FILE] if paragraphs else [])):
            fetch_model(file, self.model_dir)
        self._model = None
        # The transcriptions in progress; adding to and removing from a set needs no lock
        self._users: set[object] = set()
        # Whether working memory may have been taken since it was last freed
        self._used = False
        self._last_used = 0.0
        _transcribers.add(self)

    def load_model(self):
        with _gpu_lock:
            if self._model is None:
                self._model = _load_model(self._directory)

    def stream(
        self,
        audio: AudioSource,
        language: str | None = None,
        *,
        beam_size: int = 1,
        keywords: Iterable[str] = (),
        prompt: str | None = None,
    ) -> Iterator[Segment]:
        keywords = list(keywords)
        if beam_size > 1 or keywords or prompt:
            yield from super().stream(audio, language, beam_size=beam_size, keywords=keywords, prompt=prompt)
            return
        audio = load_audio(audio)
        language = self._find_languages([language], MODEL_FILES)[0] if language else self.languages[0]
        windows = [(start, end) for start, end in pairwise(_cut_points(audio)) if end - start >= MIN_WINDOW]
        segmenter = _Segmenter(language, self.paragraphs)
        user = object()
        self._users.add(user)
        try:
            failed_at = None
            for first in range(0, len(windows), self.batch_size):
                batch = windows[first : first + self.batch_size]
                try:
                    self.load_model()  # unless it is loaded already; earlier there may have been no memory for it
                    with _gpu_lock:
                        self._used = True
                        results = self._model.recognize([audio[start:end] for start, end in batch], language=language)
                except Exception as e:
                    logger.warning("The GPU failed, so the rest of the audio is transcribed on the CPU: %s", str(e))
                    failed_at = batch[0][0]
                    break
                for (start, end), result in zip(batch, results, strict=True):
                    for word in _words(result, start / SAMPLE_RATE, (end - start) / SAMPLE_RATE):
                        yield from segmenter.add(word)
            yield from segmenter.flush()
            if failed_at is not None:
                offset = failed_at / SAMPLE_RATE
                for segment in super().stream(audio[failed_at:], language):
                    for word in segment.words:
                        word.start, word.end = word.start + offset, word.end + offset
                    yield segment
        finally:
            self._users.discard(user)
            self._last_used = time.monotonic()

    def free_if_idle(self, timeout: float):
        """Frees the GPU's working memory once, if nothing has been transcribed for `timeout` seconds."""
        with _gpu_lock:
            if not self._used or self._users or time.monotonic() - self._last_used < timeout:
                return
            self._used = False
            _free_memory(self._model)
        logger.info("Freed the GPU's working memory of the model %s, idle for %gs", self.name, timeout)


class _Segmenter:
    """
    Gathers words into segments of about a sentence, which may span windows and batches, and marks paragraphs in the
    words as the CPU engine does.
    """

    def __init__(self, language: str, paragraphs: bool):
        self.language = language
        self.paragraphs = paragraphs
        self.words: list[Word] = []
        self.paragraph_length = 0
        # The last word of the previous segment
        self.last: Word | None = None

    def add(self, word: Word) -> Iterator[Segment]:
        if self.words and word.start - self.words[-1].end >= PAUSE:
            yield from self.flush()
        self.words.append(word)
        while len(self.words) > 1 and word.end - self.words[0].start > MAX_SEGMENT:
            # At the longest pause, the latest of equally long ones
            pauses = enumerate(pairwise(self.words), start=1)
            yield self._cut(max((round(after.start - before.end, 3), i) for i, (before, after) in pauses)[1])
        if SENTENCE_END.search(word.text):
            yield from self.flush()

    def flush(self) -> Iterator[Segment]:
        if self.words:
            yield self._cut(len(self.words))

    def _cut(self, count: int) -> Segment:
        words, self.words = self.words[:count], self.words[count:]
        if (
            self.paragraphs
            and self.paragraph_length >= PARAGRAPH_LENGTH
            and SENTENCE_END.search(self.last.text)
            and words[0].start - self.last.end >= PARAGRAPH_PAUSE
        ):
            words[0].text = "\n\n" + words[0].text.lstrip()
            self.paragraph_length = 0
        self.paragraph_length += sum(len(word.text) for word in words)
        self.last = words[-1]
        return Segment(words, self.language)


def _cut_points(audio: np.ndarray) -> list[int]:
    """Where the windows start and end: at the middle of the quietest 100 ms of the last seconds of each."""
    points = [0]
    centres = np.arange(0, SEARCH, STEP)
    while len(audio) - points[-1] > WINDOW:
        first = points[-1] + WINDOW - SEARCH
        region = audio[first - QUIET // 2 : points[-1] + WINDOW + QUIET // 2]
        total = np.concatenate([[0.0], np.cumsum(np.square(region, dtype=np.float64))])
        energy = total[np.minimum(centres + QUIET, len(region))] - total[centres]
        points.append(first + int(centres[energy.argmin()]))
    points.append(len(audio))
    return points


def _words(result, offset: float, duration: float) -> list[Word]:
    """
    Joins the tokens of a window into words, which a token starting with a space begins. Their times are counted from
    the start of the recording and do not leave the window.
    """
    words = []
    for token, start, end in zip(result.tokens, result.timestamps, result.end_timestamps, strict=True):
        if token.startswith(" ") or not words:
            words.append(Word(" " + token.lstrip(), start, end))
        else:
            words[-1].text += token
            words[-1].end = end
    words = [word for word in words if word.text.strip()]
    # The next word, or the end of the window, limits where a word ends
    limits = [word.start for word in words[1:]] + [duration + EMISSION_DELAY]
    for word, limit in zip(words, limits, strict=False):
        start = max(word.start - EMISSION_DELAY, 0)
        word.end = round(offset + max(min(word.end, limit) - EMISSION_DELAY, start), 3)
        word.start = round(offset + start, 3)
    return words


def _fetch(name: str, model_dir: Path) -> Path:
    """Returns the directory of the ONNX model, downloading what is not cached or built into the image."""
    if name == ptbr.NAME:
        return ptbr.onnx_directory()
    folder = name.removesuffix(".tzf")
    directory = model_dir / f"onnx-{REVISION[:12]}" / folder
    for file, sha256 in MODELS[name].items():
        fetch(directory / file, REPOSITORY, REVISION, f"{folder}/{file}", sha256)
    return directory


def _load_model(directory: Path):
    import onnx_asr
    import onnxruntime as rt

    options = rt.SessionOptions()
    options.log_severity_level = 3  # it warns about the shape operations that it rightly leaves on the CPU
    # Little is computed on the CPU, and threads that wait by spinning would take it from other work
    options.intra_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    cuda = {"arena_extend_strategy": "kSameAsRequested", "cudnn_conv_algo_search": "HEURISTIC"}
    cpu = {"sess_options": options, "providers": ["CPUExecutionProvider"]}
    model = onnx_asr.load_model(
        "tinyasr",
        path=directory,
        quantization="fp16",
        sess_options=options,
        # For the features and the encoder
        providers=[("CUDAExecutionProvider", cuda), "CPUExecutionProvider"],
        # The many small steps of the decoder and joiner are faster on the CPU
        decoder_config=cpu,
        resampler_config=cpu,  # never used, as the audio is already at 16 kHz
    ).with_timestamps()
    # ONNX Runtime only warns and carries on without the GPU
    if "CUDAExecutionProvider" not in model.asr._encoder.get_providers():
        raise RuntimeError("ONNX Runtime cannot use the GPU (CUDA), see its messages above; or set DEVICE=cpu")
    return model


def _free_memory(model):
    """
    Has ONNX Runtime return the memory that its GPU arenas hold but do not use, which it does at the end of a run. The
    features and the encoder each have an arena.
    """
    import onnxruntime as rt

    options = rt.RunOptions()
    options.add_run_config_entry("memory.enable_memory_arena_shrinkage", "gpu:0")
    silence = {"waveforms": np.zeros((1, 3200), dtype=np.float32), "waveforms_lens": np.array([3200])}
    model.asr._preprocessor._preprocessor.run(None, silence, options)
    features = {
        "features": np.zeros((1, 16, 80), dtype=np.float32),
        "features_lens": np.array([16]),
        "language_id": np.array([0]),
    }
    model.asr._encoder.run(None, features, options)


def free_idle(timeout: float):
    # A function of its own, so that the idle thread holds no transcriber while it sleeps
    for transcriber in list(_transcribers):
        transcriber.free_if_idle(timeout)


def _watch(timeout: float):
    while True:
        time.sleep(max(min(timeout / 4, 15), 0.1))
        try:
            free_idle(timeout)
        except Exception:
            logger.exception("Could not free GPU memory")


def install(asr_model, config: Config):
    """Has upstream's TinyASR load the models that have an ONNX conversion on the GPU."""
    load_on_cpu = asr_model._load
    gpu_works = False

    def load(name: str, language: str) -> Transcriber:
        nonlocal gpu_works
        if name not in MODELS and name != ptbr.NAME:
            logger.info("The model %s has no ONNX conversion, so it runs on the CPU", name)
            return load_on_cpu(name, language)
        start = time.time()
        transcriber = GpuTranscriber(
            name,
            language,
            config.gpu_batch_size,
            threads=CONFIG.CPU_THREADS,
            paragraphs=CONFIG.PARAGRAPHS,
            model_dir=CONFIG.MODEL_PATH,
        )
        try:
            transcriber.load_model()
        except Exception as e:
            if not gpu_works:
                raise  # something is wrong with the setup, which must not go unnoticed
            logger.warning("Could not load the model %s on the GPU; each request will try again: %s", name, str(e))
            return transcriber
        gpu_works = True
        logger.info("Loaded the model %s on the GPU in %.1fs", name, time.time() - start)
        return transcriber

    asr_model._load = load
    if config.gpu_idle_timeout > 0:
        Thread(target=_watch, args=(config.gpu_idle_timeout,), daemon=True).start()
