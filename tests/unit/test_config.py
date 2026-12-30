import pytest
from tinyasr_diarize.config import Config, load


def test_defaults():
    assert load({}) == Config(enabled=True, threads=4, threshold=0.85, concurrency=1, timeout=1800)


def test_empty_means_default():
    names = ("ENABLED", "THREADS", "THRESHOLD", "CONCURRENCY", "TIMEOUT")
    assert load({f"DIARIZATION_{name}": "  " for name in names}) == Config()


def test_values_are_read():
    environ = {
        "DIARIZATION_ENABLED": "False",
        "DIARIZATION_THREADS": "2",
        "DIARIZATION_THRESHOLD": "0.5",
        "DIARIZATION_CONCURRENCY": "3",
        "DIARIZATION_TIMEOUT": "60",
    }
    assert load(environ) == Config(enabled=False, threads=2, threshold=0.5, concurrency=3, timeout=60)


@pytest.mark.parametrize(
    "name, value",
    [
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
