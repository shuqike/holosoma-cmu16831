"""Runtime provenance without importing Torch or initializing either simulator."""
from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim2sim.common import capture, digest, file_digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=["isaacgym", "mjwarp"], required=True)
    args = parser.parse_args()
    packages = {dist.metadata["Name"].lower(): dist.version for dist in importlib.metadata.distributions()}
    required = ["torch", "numpy", "tensordict", "warp-lang", "pydantic", "tyro", "onnxruntime"]
    required += ["isaacgym"] if args.target == "isaacgym" else ["mujoco", "mujoco-warp"]
    missing = [key for key in required if key not in packages]
    if missing:
        raise RuntimeError("Missing runtime packages: " + ", ".join(missing))
    gpu = capture(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])
    if gpu["returncode"] != 0:
        raise RuntimeError(gpu["stderr"])
    info = {"target": args.target, "python": platform.python_version(), "machine": platform.machine(),
            "packages": packages, "gpu": sorted(gpu["stdout"].splitlines()),
            "libc": platform.libc_ver()}
    libraries = Path(sys.prefix) / "lib"
    info["runtime_libraries"] = {name: file_digest(libraries / name)
                                 for name in ["libstdc++.so.6", "libgcc_s.so.1"]
                                 if (libraries / name).is_file()}
    package = "isaacgym" if args.target == "isaacgym" else "mujoco_warp"
    spec = importlib.util.find_spec(package)
    if spec is None or spec.origin is None:
        raise RuntimeError("Cannot locate " + package)
    location = Path(spec.origin).parent
    if args.target == "isaacgym":
        binaries = sorted(location.glob("_bindings/linux-x86_64/*.so"))
        info["native_binaries"] = {p.name: file_digest(p) for p in binaries}
        if not binaries:
            raise RuntimeError("Isaac Gym native bindings not found")
    else:
        # Editable Warp installs need source hashes, not just the 0.0.1 version label.
        sources = {str(p.relative_to(location)): file_digest(p) for p in sorted(location.rglob("*.py"))}
        info["warp_source_sha256"] = digest(sources)
    print(json.dumps(info, sort_keys=True))


if __name__ == "__main__":
    main()
