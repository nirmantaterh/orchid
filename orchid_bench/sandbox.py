"""Explicit, digest-pinned, local Docker backend. Never runs candidates on host.

The operator must provision the image separately and trust Docker isolation.
This is a benchmark sandbox, not an adversarial-code security boundary.
"""
import json
import re
import subprocess
import tempfile
from dataclasses import dataclass
from uuid import uuid4


@dataclass(frozen=True)
class DockerSandbox:
    image: str
    explicitly_enabled: bool = False
    timeout_seconds: int = 15

    def __post_init__(self):
        if not self.explicitly_enabled:
            raise ValueError("container execution requires explicit operator opt-in")
        if not re.fullmatch(r"[a-zA-Z0-9._:/-]+@sha256:[0-9a-f]{64}", self.image):
            raise ValueError("image must be pinned by SHA256 digest")
        if not 1 <= self.timeout_seconds <= 60:
            raise ValueError("timeout must be in [1,60]")

    def command(self, name):
        return ["docker", "run", "--rm", "--pull=never", "--name", name,
                "--network=none", "--read-only", "--cap-drop=ALL",
                "--security-opt=no-new-privileges", "--pids-limit=32",
                "--memory=256m", "--cpus=1", "--user=65534:65534",
                "--tmpfs=/tmp:rw,noexec,nosuid,size=16m", "--log-driver=none",
                "-i", self.image, "python", "-I", "-c", _CONTAINER_RUNNER]

    def grade(self, code, key):
        from .graders import Grade
        payload = json.dumps({"code": code, "prefix": key.get("prefix", ""), "tests": key["test_code"]})
        name = "orchid-bench-" + uuid4().hex
        # File capture prevents a candidate from exhausting host RAM with stdout.
        # Container output still uses temporary disk. Use on a quota-limited worker.
        try:
            with tempfile.TemporaryFile() as output:
                result = subprocess.run(self.command(name), input=payload.encode(), stdout=output, stderr=subprocess.DEVNULL, timeout=self.timeout_seconds, check=False)
                output.seek(0)
                data = output.read(128)
                if result.returncode == 125:
                    return Grade("skip", "container unavailable or image not provisioned")
                ok = result.returncode == 0 and data == b"ORCHID_BENCH_TESTS_PASSED\n"
                return Grade("pass" if ok else "fail", "isolated public code tests")
        except FileNotFoundError:
            return Grade("skip", "Docker executable unavailable")
        except subprocess.TimeoutExpired:
            return Grade("fail", "isolated code timeout")
        finally:
            # Killing docker's client does not guarantee its container stops.
            try:
                subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5, check=False)
            except (OSError, subprocess.TimeoutExpired):
                pass


_CONTAINER_RUNNER = '''
import contextlib, io, json, os, sys
payload = json.load(sys.stdin)
namespace = {"__name__": "__candidate__"}
with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
    exec(compile(payload["prefix"] + "\\n" + payload["code"], "candidate", "exec"), namespace)
    exec(compile(payload["tests"], "tests", "exec"), namespace)
print("ORCHID_BENCH_TESTS_PASSED")
'''
