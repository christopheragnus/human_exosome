"""A sequential RPC connection to one isolated Intel inference process."""

import json
import subprocess

from ..msa import ROOT


class IntelSession:
    def __init__(self, python, device, env):
        self.python, self.device, self.env = python, device, env
        self.process = None

    def start(self, log):
        with log.open("a") as handle:
            self.process = subprocess.Popen(
                [
                    self.python,
                    ROOT / "scripts/run_colabfold.py",
                    "_serve",
                    str(self.device),
                ],
                env=self.env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=handle,
            )

    def predict(self, job, output, log):
        if self.process is None:
            self.start(log)
        try:
            msg = dict(job=job, output=str(output), log=str(log))
            self.process.stdin.write(json.dumps(msg).encode() + b"\n")
            self.process.stdin.flush()
            reply = self.process.stdout.readline()
            if not reply:
                raise RuntimeError(f"Intel worker exited for {job['name']}")
            error = json.loads(reply)["error"]
            if error:
                raise RuntimeError(error)
        except (OSError, RuntimeError, ValueError):
            self.close()
            raise

    def close(self):
        if self.process:
            try:
                self.process.stdin.close()
            except BrokenPipeError:
                pass
            self.process.stdout.close()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self.process = None
