"""Lossy UDP proxy for live demos.

Forwards every datagram from --listen to --target, dropping a fraction of them
according to the same two statistical channels used in the experiments
(`network.channel`): iid Bernoulli loss and a Gilbert-Elliott burst channel
(mean burst length --burst). All drops are seeded, so a demo run is
reproducible.

Run it standalone (e.g. for the demo, or against `tc netem` instead):

    python proxy.py --listen 127.0.0.1:9000 --target 127.0.0.1:9001 \
        --loss 5 --model gilbert --seed 0

`python main.py demo` spawns this automatically.
"""
from __future__ import annotations

import argparse
import signal
import socket
import sys


def _drops(n: int, loss: float, model: str, rng, burst: float = 4.0):
    import numpy as np
    if loss <= 0:
        return np.zeros(n, bool)
    if model == "bernoulli":
        return rng.random(n) < loss
    p_bg = 1.0 / burst
    p_gb = loss * p_bg / (1.0 - loss)
    u = rng.random(n)
    bad = np.empty(n, bool)
    state = rng.random() < loss
    for i in range(n):
        bad[i] = state
        state = (u[i] >= p_bg) if state else (u[i] < p_gb)
    return bad


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--listen", default="127.0.0.1:9000", help="host:port to receive datagrams on")
    p.add_argument("--target", default="127.0.0.1:9001", help="host:port to forward datagrams to")
    p.add_argument("--loss", type=float, default=5.0, help="drop probability in percent (default 5)")
    p.add_argument("--model", choices=["bernoulli", "gilbert"], default="bernoulli")
    p.add_argument("--burst", type=float, default=4.0, help="Gilbert-Elliott mean burst length")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    import numpy as np

    l_host, l_port = args.listen.rsplit(":", 1)
    t_host, t_port = args.target.rsplit(":", 1)
    rng = np.random.default_rng(args.seed)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((l_host, int(l_port)))
    sock.settimeout(0.5)
    target = (t_host, int(t_port))
    print(f"proxy: {args.listen} -> {args.target}  loss {args.loss:g}% ({args.model}"
          + (f", burst {args.burst:g}" if args.model == "gilbert" else "") + f")  seed {args.seed}",
          flush=True)

    n = dropped = 0
    stopping = False

    def stop(_sig, _frm):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    while not stopping:
        try:
            data, _addr = sock.recvfrom(65535)
        except socket.timeout:
            continue
        except OSError:
            break
        if _drops(1, args.loss / 100.0, args.model, rng, args.burst)[0]:
            dropped += 1
        else:
            sock.sendto(data, target)
        n += 1
        if n % 200 == 0:
            print(f"proxy: {n} datagrams, dropped {dropped} ({100.0 * dropped / max(1, n):.1f}%)", flush=True)
    print(f"proxy: done, {n} datagrams, dropped {dropped} ({100.0 * dropped / max(1, n):.1f}%)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
