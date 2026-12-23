import asyncio
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from google.protobuf.struct_pb2 import Struct
from grpclib.client import Channel
from viam.proto.app.robot import ComponentConfig
from viam.proto.module import AddResourceRequest, ModuleServiceStub

ROOT = Path(__file__).resolve().parent.parent


async def test_sigterm_exits_with_open_connection():
    # viam-server keeps its connection open while it sends SIGTERM; the module must still exit promptly.
    sock = os.path.join(tempfile.mkdtemp(dir="/tmp"), "m.sock")  # short: macOS caps socket paths at 104 bytes
    env = {k: v for k, v in os.environ.items() if k != "VIAM_MODULE_DATA"}  # cached weights in .cache
    p = subprocess.Popen([sys.executable, str(ROOT / "src" / "main.py"), sock],
                         env={**env, "PYTHONPATH": str(ROOT / "src")},
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ch = None
    try:
        for _ in range(300):
            if os.path.exists(sock):
                break
            await asyncio.sleep(0.1)
        ch = Channel(path=sock)
        attrs = Struct()
        attrs.update({"cameras": ["cam"], "labels": ["mug"], "model": "owlvit-b32"})
        await ModuleServiceStub(ch).AddResource(AddResourceRequest(config=ComponentConfig(
            name="owl", api="rdk:service:vision", model="devrel:owl-vision:detector", attributes=attrs)))
        start = time.monotonic()
        p.send_signal(signal.SIGTERM)
        while p.poll() is None and time.monotonic() - start < 5:
            await asyncio.sleep(0.1)
        assert p.poll() is not None, "module still running 5 s after SIGTERM"
    finally:
        if ch:
            ch.close()
        if p.poll() is None:
            p.kill()
