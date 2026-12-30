#!/usr/bin/env bash
# Checks a running service. Usage: scripts/smoke-test.sh [audio-file]
# BASE_URL, API_KEY and HOST_PORT come from the environment; the last two fall back to the repository's .env.
set -euo pipefail

if (($# > 1)); then
    echo "usage: $0 [audio-file]" >&2
    exit 2
fi
audio=${1:-}
if [[ $# -eq 1 && ! (-f $audio && -r $audio) ]]; then
    echo "FAIL cannot read audio file: $audio" >&2
    exit 2
fi

script_dir=${BASH_SOURCE[0]%/*}
[[ $script_dir != "${BASH_SOURCE[0]}" ]] || script_dir=.
env_file=$script_dir/../.env

# Reads one setting from .env without executing the file.
env_value() {
    [[ -f $env_file ]] || return 0
    local value
    value=$(sed -n "s/^[[:space:]]*$1[[:space:]]*=[[:space:]]*//p" "$env_file" | sed -n '$p')
    value=${value%$'\r'}
    case $value in
        \"*) value=${value#\"} && value=${value%%\"*} ;;
        \'*) value=${value#\'} && value=${value%%\'*} ;;
        *)
            value=${value%%[[:space:]]#*}
            value=${value%"${value##*[![:space:]]}"}
            ;;
    esac
    printf '%s' "$value"
}

port=${HOST_PORT:-$(env_value HOST_PORT)}
base_url=${BASE_URL:-http://127.0.0.1:${port:-9000}}
base_url=${base_url%/}
api_key=${API_KEY:-$(env_value API_KEY)}
if [[ -z $api_key ]]; then
    echo "FAIL API_KEY is not set, neither in the environment nor in .env" >&2
    exit 2
fi

failures=0
ok() { echo "ok   $1"; }
fail() {
    echo "FAIL $1"
    failures=$((failures + 1))
}

# request <timeout-seconds> <curl arguments...>: sets $status (000 if curl failed) and $body.
request() {
    local timeout=$1 output
    shift
    if output=$(curl -sS --connect-timeout 5 --max-time "$timeout" -w '\n%{http_code}' "$@"); then
        status=${output##*$'\n'}
        body=${output%$'\n'*}
    else
        status=000
        body=
    fi
}

# The key goes to curl on stdin (-H @-), so that it does not show up in the process list.
auth_header="Authorization: Bearer $api_key"

echo "Testing $base_url"

request 10 "$base_url/health"
if [[ $status == 200 ]]; then
    ok "/health is 200"
else
    fail "/health: expected 200, got $status $body"
fi

request 10 "$base_url/v1/models"
if [[ $status == 401 ]]; then
    ok "/v1/models without a key is 401"
else
    fail "/v1/models without a key: expected 401, got $status"
fi

request 10 -H @- "$base_url/v1/models" <<<"$auth_header"
if [[ $status == 200 && $body == *'"whisper-1"'* ]]; then
    ok "/v1/models with the key is 200 and lists whisper-1"
else
    fail "/v1/models with the key: expected 200 listing whisper-1, got $status $body"
fi

if [[ -n $audio ]]; then
    # Quoted for curl, which otherwise treats ; and , in a file name as separators.
    quoted=${audio//\\/\\\\}
    quoted=${quoted//\"/\\\"}
    request 600 -H @- -F "file=@\"$quoted\"" --form-string model=whisper-1 \
        "$base_url/v1/audio/transcriptions" <<<"$auth_header"
    if [[ $status == 200 ]] && grep -q '"text":[[:space:]]*"[^"]' <<<"$body"; then
        ok "transcription is 200 with text"
    else
        fail "transcription: expected 200 with non-empty text, got $status"
    fi
    printf '%s\n' "$body"
fi

if ((failures)); then
    echo "$failures check(s) failed"
    exit 1
fi
echo "All checks passed"
