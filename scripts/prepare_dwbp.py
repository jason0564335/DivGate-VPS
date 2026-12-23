import argparse
from pathlib import Path

from divgate_vps.data.dwbp import PROTOCOLS, DWBPGenerator, read_index
from divgate_vps.data.index import build_index


def main():
    parser = argparse.ArgumentParser()
    for name in ("root", "index", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--protocol", choices=PROTOCOLS, required=True)
    parser.add_argument("--manifest-only", action="store_true")
    args = parser.parse_args()
    if not args.index.exists():
        build_index(args.root, args.index)
    g = DWBPGenerator(args.root, read_index(args.index), args.protocol)
    h = g.export(args.output)
    print(args.protocol, len(g.allowed), g.manifest()["coverage"], h)
    if not args.manifest_only:
        print(g.generate(args.output, args.workers))


if __name__ == "__main__":
    main()
