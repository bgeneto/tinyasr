import pytest
from tinyasr_diarize.config import Config, load


def test_defaults():
    assert load({}) == Config(
        device="cpu",
        asr_pt_model="pt-br",
        gpu_batch_size=4,
        gpu_idle_timeout=0,
        enabled=True,
        engine="nemotron",
        threads=4,
        threshold=0.85,
        concurrency=1,
        timeout=1800,
    )


def test_empty_means_default():
    names = ("ENABLED", "ENGINE", "THREADS", "THRESHOLD", "CONCURRENCY", "TIMEOUT")
    environ = {f"DIARIZATION_{name}": "  " for name in names}
    environ |= dict.fromkeys(("DEVICE", "ASR_PT_MODEL", "GPU_BATCH_SIZE", "GPU_IDLE_TIMEOUT"), "  ")
    assert load(environ) == Config()


def test_the_earlier_name_of_the_gpu_device_still_works():
    assert load({"DEVICE": "cuda"}).device == "gpu"


def test_values_are_read():
    environ = {
        "DEVICE": "gpu",
        "ASR_PT_MODEL": "original",
        "GPU_BATCH_SIZE": "64",
        "GPU_IDLE_TIMEOUT": "300.5",
        "DIARIZATION_ENABLED": "False",
        "DIARIZATION_ENGINE": "sherpa",
        "DIARIZATION_THREADS": "2",
        "DIARIZATION_THRESHOLD": "0.5",
        "DIARIZATION_CONCURRENCY": "3",
        "DIARIZATION_TIMEOUT": "60",
    }
    assert load(environ) == Config(
        device="gpu",
        asr_pt_model="original",
        gpu_batch_size=64,
        gpu_idle_timeout=300.5,
        enabled=False,
        engine="sherpa",
        threads=2,
        threshold=0.5,
        concurrency=3,
        timeout=60,
    )


@pytest.mark.parametrize(
    "name, value",
    [
        ("DEVICE", "nvidia"),
        ("DEVICE", "GPU"),
        ("ASR_PT_MODEL", "pt"),
        ("ASR_PT_MODEL", "PT-BR"),
        ("GPU_BATCH_SIZE", "0"),
        ("GPU_BATCH_SIZE", "65"),
        ("GPU_BATCH_SIZE", "1.5"),
        ("GPU_IDLE_TIMEOUT", "-1"),
        ("GPU_IDLE_TIMEOUT", "86401"),
        ("GPU_IDLE_TIMEOUT", "nan"),
        ("DIARIZATION_ENGINE", "pyannote"),
        ("DIARIZATION_ENABLED", "yes"),
        ("DIARIZATION_THREADS", "0"),
        ("DIARIZATION_THREADS", "1.5"),
        ("DIARIZATION_THREADS", "many"),
        ("DIARIZATION_THRESHOLD", "0"),
        ("DIARIZATION_THRESHOLD", "1.01"),
        ("DIARIZATION_THRESHOLD", "nan"),
        ("DIARIZATION_THRESHOLD", "0,85"),
        ("DIARIZATION_CONCURRENCY", "0"),
        ("DIARIZATION_CONCURRENCY", "-1"),
        ("DIARIZATION_TIMEOUT", "0"),
        ("DIARIZATION_TIMEOUT", "inf"),
        ("DIARIZATION_TIMEOUT", "30m"),
    ],
)
def test_invalid_value_names_the_variable(name, value):
    with pytest.raises(ValueError, match=name):
        load({name: value})
