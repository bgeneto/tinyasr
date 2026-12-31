"""Stacks shared by the integration tests. Each is removed, with its volume, when the tests end or are interrupted."""

import signal

import pytest
from harness import Stack


def _interrupt(signum, frame):
    raise KeyboardInterrupt


# So that terminating pytest removes the stacks, as Ctrl-C does
signal.signal(signal.SIGTERM, _interrupt)


@pytest.fixture(scope="session")
def start_stack():
    """start_stack(SETTING="value", ...) returns a running stack with those settings, starting it if necessary."""
    stacks: dict[tuple, Stack] = {}

    def start(**settings) -> Stack:
        key = tuple(sorted(settings.items()))
        if key not in stacks or stacks[key].stopped:
            stack = stacks[key] = Stack(settings)
            try:
                stack.up()
            except BaseException:
                stack.down()
                raise
        return stacks[key]

    try:
        yield start
    finally:
        for stack in stacks.values():
            stack.down()


@pytest.fixture(scope="session")
def stack(start_stack) -> Stack:
    """The stack with default settings and ASR_LANGUAGES=en,pt."""
    return start_stack()


@pytest.fixture(scope="session")
def api(stack):
    with stack.client() as client:
        yield client


@pytest.fixture(scope="session")
def sherpa_stack(start_stack) -> Stack:
    """The slower diarization engine, also for tests that need a diarization to take a while."""
    return start_stack(ASR_LANGUAGES="en", MAX_PENDING_REQUESTS="2", DIARIZATION_ENGINE="sherpa")


@pytest.fixture(scope="session")
def restricted_stack(start_stack) -> Stack:
    """Diarization off and small limits."""
    return start_stack(
        ASR_LANGUAGES="en",
        ASR_CPU_THREADS="1",
        DIARIZATION_ENABLED="false",
        MAX_PENDING_REQUESTS="1",
        MAX_UPLOAD_SIZE_MB="20",
        TMP_SIZE="8m",
    )


@pytest.fixture(scope="session")
def restricted_api(restricted_stack):
    with restricted_stack.client() as client:
        yield client


@pytest.fixture(scope="session")
def jfk(sample) -> bytes:
    """11 seconds of English speech."""
    return sample("jfk.flac").read_bytes()
