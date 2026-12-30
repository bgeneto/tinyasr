import sys

from tinyasr_diarize.config import load

try:
    config = load()
except ValueError as e:
    sys.exit(f"Error: {e}")

# Only now: importing upstream reads its settings and lists its models
from app import webservice  # noqa: E402

from tinyasr_diarize import api  # noqa: E402

api.install(webservice.app, config)
webservice.start()
