import argparse
import asyncio
import json
import signal
import time

import numpy as np
from PIL import Image
from viam.module.module import Module

from models.detector import Detector  # noqa: F401  (importing registers the model)


def selftest(path: str, labels: list[str], model: str) -> int:
    if not labels:
        raise SystemExit("--labels is required with --selftest")
    from owl.engine import Engine
    from owl.filters import filter_dets
    from owl.weights import fetch, weights_dir
    engine = Engine(model, fetch(model, weights_dir()))
    img = np.array(Image.open(path).convert("RGB"))
    t = time.time()
    dets = filter_dets(engine.detect(img, labels), 0.1, 0.3, 50)
    ms = round((time.time() - t) * 1000)
    print(json.dumps({"model": model, "labels": labels, "found": len(dets), "ms": ms}))
    return 0 if dets else 1


async def serve() -> None:
    # The SDK's grpclib server answers SIGTERM by closing the listener, then waits for open connections.
    # viam-server keeps its connection open, so on Python 3.12 the module hung until SIGKILL.
    # Cancel the serve task instead; Module.start's finally still runs Module.stop.
    task = asyncio.ensure_future(Module.run_from_registry())
    await asyncio.sleep(0)  # let the SDK install its signal handlers, then replace them
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, task.cancel)
    try:
        await task
    except asyncio.CancelledError:
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", metavar="PATH")
    ap.add_argument("--labels", default="")
    ap.add_argument("--model", default="owlv2")
    args, _ = ap.parse_known_args()  # viam-server passes the socket path positionally
    if args.selftest:
        raise SystemExit(selftest(args.selftest, [s.strip() for s in args.labels.split(",") if s.strip()], args.model))
    asyncio.run(serve())
