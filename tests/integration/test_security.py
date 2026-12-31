"""The API key and the hardening of the container."""

import json

import httpx
import pytest
from harness import MEMORY_LIMIT, PROJECT_PREFIX, compose_command, ok, openai_error, run, silence

AUDIO = silence(0.5)
MCP_REQUEST = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
MCP_ACCEPT = {"Accept": "application/json, text/event-stream"}


def _transcription(**data) -> dict:
    return {"data": {"model": "whisper-1", **data}, "files": {"file": ("a.wav", AUDIO)}}


ENDPOINTS = {
    "models": ("GET", "/v1/models", {}),
    "model": ("GET", "/v1/models/whisper-1", {}),
    "transcriptions": ("POST", "/v1/audio/transcriptions", _transcription()),
    "transcriptions-stream": ("POST", "/v1/audio/transcriptions", _transcription(stream="true")),
    "transcriptions-diarized": ("POST", "/v1/audio/transcriptions", _transcription(response_format="diarized_json")),
    "asr": ("POST", "/asr", {"files": {"audio_file": ("a.wav", AUDIO)}}),
    "asr-diarized": ("POST", "/asr?diarize=true", {"files": {"audio_file": ("a.wav", AUDIO)}}),
    "detect-language": ("POST", "/detect-language", {"files": {"audio_file": ("a.wav", AUDIO)}}),
    "mcp": ("POST", "/mcp", {"json": MCP_REQUEST}),
}


def send(stack, endpoint: str, headers: dict) -> httpx.Response:
    method, path, options = ENDPOINTS[endpoint]
    with httpx.Client(base_url=stack.url, timeout=60, trust_env=False) as client:
        return client.request(method, path, headers={**MCP_ACCEPT, **headers}, **options)


@pytest.mark.parametrize("credentials", ["none", "wrong-bearer", "wrong-x-api-key", "key-as-basic"])
@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_rejected_without_the_right_key(stack, endpoint, credentials):
    headers = {
        "none": {},
        "wrong-bearer": {"Authorization": "Bearer wrong"},
        "wrong-x-api-key": {"X-API-Key": "wrong"},
        "key-as-basic": {"Authorization": f"Basic {stack.api_key}"},
    }[credentials]
    response = send(stack, endpoint, headers)
    if ENDPOINTS[endpoint][1].startswith("/v1/"):
        assert openai_error(response, 401)["code"] == "invalid_api_key"
    else:
        assert response.status_code == 401, response.text


@pytest.mark.parametrize("header", ["Authorization", "X-API-Key"])
@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_accepted_with_either_header(stack, endpoint, header):
    value = f"Bearer {stack.api_key}" if header == "Authorization" else stack.api_key
    ok(send(stack, endpoint, {header: value}))


PROCESSES = """
import json, os
processes = []
for pid in filter(str.isdigit, os.listdir("/proc")):
    try:
        with open(f"/proc/{pid}/status") as status:
            fields = dict(line.rstrip("\\n").split(":\\t", 1) for line in status)
    except OSError:
        continue
    processes.append({key: fields[key].split() for key in ("Uid", "CapEff", "NoNewPrivs")})
print(json.dumps(processes))
"""


def test_every_process_is_unprivileged(stack):
    processes = json.loads(stack.exec_python(PROCESSES))
    assert len(processes) >= 3  # init, the service and this check
    for process in processes:
        assert set(process["Uid"]) == {"10001"}, processes
        assert int(process["CapEff"][0], 16) == 0, processes
        assert process["NoNewPrivs"] == ["1"], processes


def test_root_filesystem_is_read_only(stack):
    code = """
import errno, tempfile
for directory in ("/", "/app", "/usr"):
    try:
        tempfile.TemporaryFile(dir=directory).close()
        print(directory, "writable")
    except OSError as error:
        print(directory, errno.errorcode[error.errno])
tempfile.TemporaryFile(dir="/tmp").close()
"""
    assert stack.exec_python(code).split("\n")[:3] == ["/ EROFS", "/app EROFS", "/usr EROFS"]


def test_container_settings(stack):
    container = stack.inspect()
    host = container["HostConfig"]
    assert container["Config"]["User"] == "10001:10001"
    assert host["ReadonlyRootfs"] is True
    assert host["CapDrop"] == ["ALL"] and not host["CapAdd"]
    assert any(option.startswith("no-new-privileges") for option in host["SecurityOpt"])
    assert host["Privileged"] is False
    assert host["Memory"] == host["MemorySwap"] == MEMORY_LIMIT
    assert 0 < host["PidsLimit"] <= 4096


def test_limits_are_in_force(stack):
    code = "for name in ('memory.max', 'memory.swap.max', 'pids.max'): print(open('/sys/fs/cgroup/' + name).read())"
    pids = str(stack.inspect()["HostConfig"]["PidsLimit"])
    assert stack.exec_python(code).split() == [str(MEMORY_LIMIT), "0", pids]


def test_published_on_loopback_only(stack):
    bindings = stack.inspect()["NetworkSettings"]["Ports"]["9000/tcp"]
    assert bindings and {binding["HostIp"] for binding in bindings} == {"127.0.0.1"}


def test_key_is_not_logged(stack):
    for header in ({"Authorization": f"Bearer {stack.api_key}"}, {"X-API-Key": stack.api_key}):
        ok(send(stack, "transcriptions", header))
    send(stack, "transcriptions", {"Authorization": f"Basic {stack.api_key}"})
    logs = stack.logs()
    assert "Rejected a request" in logs
    # Not an assert on the logs themselves, whose failure message would repeat the key
    found = stack.api_key in logs
    assert not found, "the API key appears in the logs"


@pytest.mark.parametrize("content", ["API_KEY=\n", "HOST_PORT=9000\n"], ids=["empty", "missing"])
def test_compose_refuses_to_run_without_a_key(tmp_path, content):
    env_file = tmp_path / "env"
    env_file.write_text(content)
    result = run(compose_command(PROJECT_PREFIX + "no-key", env_file, "config", "--quiet"), check=False)
    assert result.returncode != 0
    assert "API_KEY is required" in result.stderr.decode()
