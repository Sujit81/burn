"""Check a fresh loopback RACE service against the verified generation CLI."""

from contextlib import contextmanager
from http.client import HTTPConnection
import json
from pathlib import Path
import resource
from runpy import run_path
from select import select
from socket import create_connection
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep


ROOT = Path(__file__).resolve().parents[2]
TIMEOUT = 20
TRAIN_AND_EXPORT = run_path(str(Path(__file__).with_name("race-e05-generate-smoke.py")))["train_and_export"]


@contextmanager
def serve(binary, model, max_sessions=4, file_limit=None, readout=None):
    def limit_files():
        _, hard_limit = resource.getrlimit(resource.RLIMIT_NOFILE)
        resource.setrlimit(resource.RLIMIT_NOFILE, (file_limit, hard_limit))

    command = [
        binary, "serve", "--model", model, "--listen", "127.0.0.1:0",
        "--max-sessions", str(max_sessions), "--queue-capacity", "4", "--stream-capacity", "1",
    ]
    if readout is not None:
        command.extend(("--readout", readout))
    with subprocess.Popen(
        command,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        preexec_fn=limit_files if file_limit is not None else None,
    ) as process:
        try:
            ready, _, _ = select([process.stdout], [], [], TIMEOUT)
            assert ready, "service did not announce its loopback address"
            address = process.stdout.readline().strip()
            if not address:
                _, errors = process.communicate(timeout=TIMEOUT)
                raise AssertionError(f"service exited before binding: {errors}")
            host, port = address.rsplit(":", 1)
            assert host == "127.0.0.1" and 0 < int(port) < 65536, address
            yield int(port)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.communicate(timeout=TIMEOUT)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.communicate(timeout=TIMEOUT)


@contextmanager
def request(port, route, payload=None, timeout=TIMEOUT):
    connection = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        if payload is None:
            connection.request("GET", route)
        else:
            connection.request(
                "POST", route, json.dumps(payload).encode("utf-8"),
                {"Content-Type": "application/json"},
            )
        with connection.getresponse() as response:
            yield response
    finally:
        connection.close()


def post_json(port, payload):
    with request(port, "/generate", payload) as response:
        data = response.read()
        assert response.status == 200, (response.status, data)
        return json.loads(data)


def stream_report(port, payload):
    with request(port, "/generate", {**payload, "stream": True}) as response:
        assert response.status == 200, (response.status, response.read())
        assert response.getheader("Content-Type").startswith("text/event-stream")
        emitted = []
        terminal = None
        event = None
        data = []
        for raw in response:
            line = raw.decode("utf-8").rstrip("\r\n")
            if line.startswith("event:"):
                event = line.removeprefix("event:").strip()
            elif line.startswith("data:"):
                data.append(line.removeprefix("data:").lstrip())
            elif not line and data:
                assert terminal is None, "stream emitted an event after completion"
                message = json.loads("\n".join(data))
                if event == "delta":
                    emitted.append(message["text"])
                elif event == "done":
                    emitted.append(message["delta"])
                    terminal = message["report"]
                else:
                    raise AssertionError((event, message))
                event, data = None, []
        assert terminal is not None, "stream ended without a completion"
        assert "".join(emitted) == terminal["text"], (emitted, terminal)
        return terminal


def cli(binary, model, *args):
    result = subprocess.run(
        [binary, "generate", "--model", model, *args],
        capture_output=True, text=True, check=False, timeout=TIMEOUT,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def main(training, binary):
    assert training != binary
    with TemporaryDirectory(dir=ROOT / "target", prefix="race-f04-") as directory:
        model, _ = TRAIN_AND_EXPORT(training, Path(directory), "paper-ratio-learned")
        before = {path.name: path.read_bytes() for path in model.iterdir()}
        with serve(binary, model) as port:
            with request(port, "/health") as response:
                assert response.status == 200
                assert json.loads(response.read())["status"] == "ok"

            for prompt in ["red blue", "green gold", "ping pong", "key value", "north south"]:
                greedy = cli(binary, model, "--prompt", prompt, "--max-new-tokens", "8", "--greedy")
                words = greedy["text"].split()
                if len(words) >= 2:
                    break
            else:
                raise AssertionError("the real artifact must generate two words to exercise a cross-token stop")

            basic = {"prompt": prompt, "max_new_tokens": 8}
            assert post_json(port, basic) == stream_report(port, basic) == greedy

            sampling = {"temperature": 0.9, "top_k": 8, "top_p": 0.85, "seed": 41}
            token_prompt = {"tokens": [3, 4, 5], "prepend_bos": True, "max_new_tokens": 4, **sampling}
            expected = cli(
                binary, model, "--tokens", "3,4,5", "--prepend-bos", "--max-new-tokens", "4",
                "--temperature", "0.9", "--top-k", "8", "--top-p", "0.85", "--seed", "41",
            )
            assert post_json(port, token_prompt) == stream_report(port, token_prompt) == expected

            cut = max(1, len(words[0]) // 2)
            marker = words[0][cut:] + " " + words[1][:1]
            stopping = {**basic, "stop": [marker]}
            stopped = stream_report(port, stopping)
            assert post_json(port, stopping) == stopped
            assert stopped["text"] == words[0][:cut] and stopped["stop_reason"] == "stop_sequence", stopped
            assert stopped["generated_ids"] == greedy["generated_ids"][:2]
            assert stopped["committed_position"] == stopped["prompt_token_count"] + 1

            for malformed in [
                {**basic, "max_new_tokens": 0},
                {**basic, "tokens": [3]},
                {**basic, "stop": [""]},
                {**basic, "seed": 2},
            ]:
                with request(port, "/generate", malformed) as response:
                    assert response.status == 400 and response.read()
            with request(port, "/generate", {**basic, "prompt": "a" * (2 * 1024 * 1024)}) as response:
                assert response.status == 413 and response.read()
            assert post_json(port, basic) == greedy

        with serve(binary, model, max_sessions=1) as port:
            with request(port, "/generate", {**basic, "stream": True}) as response:
                assert response.status == 200
                # Close the client without draining the event stream.
            deadline = monotonic() + TIMEOUT
            while True:
                with request(port, "/generate", basic) as response:
                    data = response.read()
                    if response.status == 200:
                        assert json.loads(data) == greedy
                        break
                    assert response.status == 429 and monotonic() < deadline, (response.status, data)
                sleep(0.02)

        with serve(binary, model, file_limit=24) as port:
            with request(port, "/health") as response:
                assert response.status == 200
                response.read()
            held = []
            try:
                for _ in range(28):
                    held.append(create_connection(("127.0.0.1", port), timeout=1))
                sleep(0.2)
            finally:
                for connection in held:
                    connection.close()
            deadline = monotonic() + 5
            while True:
                try:
                    with request(port, "/health", timeout=2) as response:
                        assert response.status == 200 and json.loads(response.read())["status"] == "ok"
                        break
                except (OSError, TimeoutError):
                    if monotonic() >= deadline:
                        raise
                    sleep(0.1)
        assert before == {path.name: path.read_bytes() for path in model.iterdir()}

    print("Loopback greedy text and seeded token-ID generation matched the CLI in JSON and reconstructed SSE.")
    print("The cross-token stop stayed out of the reconstructed text, and the single service slot was reusable after disconnect.")
    print("The service accepted requests again after the child listener recovered from file descriptor pressure.")


if __name__ == "__main__":
    main(*(Path(argument).resolve() for argument in sys.argv[1:]))
