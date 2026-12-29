"""Run Qwen2.5-Coder-1.5B Base fill-in-the-middle from local files."""

import argparse
import json
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener


ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "qwen2.5-coder-1.5b-base-q4_k_m.gguf"
MARKER = "<FILL>"
DEMO = (
    "def square_numbers(numbers):\n    "
    "<FILL>\n\nassert square_numbers([2, 3]) == [4, 9]\n"
)


def infill(prefix, suffix):
    server = next((ROOT / "runtime").rglob("llama-server.exe"), None)
    if server is None or not MODEL.is_file():
        raise RuntimeError("Keep the runtime folder and GGUF next to run_fim.py.")

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]

    base_url = f"http://127.0.0.1:{port}"
    http = build_opener(ProxyHandler({}))
    command = [
        str(server), "--offline", "--host", "127.0.0.1", "--port", str(port),
        "--model", str(MODEL), "--ctx-size", "4096", "--parallel", "1",
    ]
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen(
            command,
            cwd=server.parent,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        try:
            deadline = time.monotonic() + 90
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    with http.open(f"{base_url}/health", timeout=2):
                        break
                except (URLError, TimeoutError):
                    time.sleep(0.25)
            else:
                log.seek(0)
                details = log.read().decode("utf-8", errors="replace")[-2500:]
                raise RuntimeError(f"llama.cpp did not start.\n{details}")

            request = Request(
                f"{base_url}/infill",
                data=json.dumps({
                    "input_prefix": prefix,
                    "input_suffix": suffix,
                    "n_predict": 128,
                    "temperature": 0,
                    "stream": False,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with http.open(request, timeout=120) as response:
                return json.load(response)["content"]
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, nargs="?",
        help=f"UTF-8 code file containing one {MARKER} marker. Omit for the demo.",
    )
    args = parser.parse_args()
    source = args.source.read_text(encoding="utf-8") if args.source else DEMO
    if source.count(MARKER) != 1:
        parser.error(f"The input must contain exactly one {MARKER} marker.")
    prefix, suffix = source.split(MARKER)
    sys.stdout.write(infill(prefix, suffix))


if __name__ == "__main__":
    main()
