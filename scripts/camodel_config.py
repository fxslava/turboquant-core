import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Create an isolated CAModel topology")
    parser.add_argument("cores", type=int, choices=range(1, 33), metavar="1..32")
    args = parser.parse_args()
    source = Path(
        "/usr/local/Ascend/cann-9.2.1/x86_64-linux/simulator/dav_3510/lib/config_stars.json"
    )
    config = json.loads(source.read_text())
    config["model_top"]["num_aic"] = args.cores
    config["model_top"]["num_aiv"] = 2 * args.cores
    payload = (json.dumps(config, indent=2) + "\n").encode()
    dest = (
        Path("/workspace/build") / f"camodel-config-{args.cores}" / "config_stars.json"
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with dest.open("xb") as stream:
            stream.write(payload)
    except FileExistsError:
        if dest.read_bytes() != payload:
            raise SystemExit(f"refusing to overwrite differing model config: {dest}")
    digest = hashlib.sha256(payload).hexdigest()
    print(
        f"CAMODEL_CONFIG aic={args.cores} aiv={2 * args.cores} "
        f"sha256={digest} path={dest}"
    )


if __name__ == "__main__":
    main()
