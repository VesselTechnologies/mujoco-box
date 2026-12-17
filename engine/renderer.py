"""Offscreen MuJoCo PNG renderer (importable class + isolated subprocess CLI).

Running offscreen OpenGL/EGL/OSMesa rendering in a short-lived subprocess avoids
GL context conflicts with MuJoCo Studio WebViewer's active rendering context.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
import zlib
from pathlib import Path
from typing import Any

import mujoco
import numpy as np


def write_png_rgb(path: Path, rgb: np.ndarray) -> None:
    """Dependency-free 8-bit RGB PNG writer (stdlib + numpy only)."""
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB array, got shape {arr.shape}")
    height, width, _ = arr.shape

    def chunk(chunk_type: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + chunk_type + data + struct.pack("!I", crc)

    raw_rows = b"".join(b"\x00" + arr[y].tobytes() for y in range(height))
    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw_rows, level=6))
        + chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png_bytes)


class OffscreenRenderer:
    """Captures PNG snapshots via subprocess while caching the first working MUJOCO_GL backend."""

    def __init__(self) -> None:
        self.working_backend: str | None = None

    def capture(
        self,
        scene_path: Path,
        out_path: Path,
        state_payload: dict[str, Any],
        *,
        camera: str | None = None,
        azimuth: float = 135.0,
        elevation: float = -25.0,
        distance: float = 0.0,
        lookat: list[float] | None = None,
        width: int = 640,
        height: int = 480,
    ) -> dict[str, Any]:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        state_file = out_path.parent / f".state_{out_path.stem}.json"
        state_file.write_text(json.dumps(state_payload), encoding="utf-8")

        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--scene",
            str(scene_path),
            "--state",
            str(state_file),
            "--out",
            str(out_path),
            "--width",
            str(int(width)),
            "--height",
            str(int(height)),
            "--azimuth",
            str(float(azimuth)),
            "--elevation",
            str(float(elevation)),
            "--distance",
            str(float(distance)),
        ]
        if camera:
            cmd.extend(["--camera", camera])
        if lookat:
            cmd.extend(["--lookat", json.dumps([float(x) for x in lookat[:3]])])

        preset = os.environ.get("MUJOCO_GL")
        if self.working_backend is not None:
            candidates = [self.working_backend]
        elif preset:
            candidates = [preset, "egl", "osmesa", ""]
        else:
            candidates = ["egl", "osmesa", ""]

        errors: list[str] = []
        try:
            for backend in dict.fromkeys(candidates):
                env = os.environ.copy()
                if backend:
                    env["MUJOCO_GL"] = backend
                else:
                    env.pop("MUJOCO_GL", None)

                res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=30)
                if res.returncode == 0 and out_path.exists():
                    self.working_backend = backend
                    meta = json.loads(res.stdout.strip().splitlines()[-1])
                    meta["backend"] = backend or "default"
                    return meta

                tail = (res.stderr or res.stdout).strip()[-350:]
                errors.append(f"MUJOCO_GL={backend or '<default>'}: {tail}")
        finally:
            if state_file.exists():
                state_file.unlink()

        raise RuntimeError(
            "Offscreen rendering failed on all GL backends. "
            "On headless Linux, install libosmesa6 or libegl1 (e.g. `apt install libosmesa6 libgl1`) "
            "or set MUJOCO_GL=osmesa or egl. Details:\n" + "\n".join(errors)
        )


def _cli_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", required=True)
    parser.add_argument("--state", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--camera", default="")
    parser.add_argument("--azimuth", type=float, default=135.0)
    parser.add_argument("--elevation", type=float, default=-25.0)
    parser.add_argument("--distance", type=float, default=0.0)
    parser.add_argument("--lookat", default="")
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(args.scene)
    data = mujoco.MjData(model)

    state = json.loads(Path(args.state).read_text(encoding="utf-8"))
    if state.get("qpos") and len(state["qpos"]) == model.nq:
        data.qpos[:] = np.asarray(state["qpos"], dtype=np.float64)
    if state.get("qvel") and len(state["qvel"]) == model.nv:
        data.qvel[:] = np.asarray(state["qvel"], dtype=np.float64)
    if state.get("ctrl") and len(state["ctrl"]) == model.nu:
        data.ctrl[:] = np.asarray(state["ctrl"], dtype=np.float64)
    data.time = float(state.get("time", 0.0))
    mujoco.mj_forward(model, data)

    max_w = int(getattr(model.vis.global_, "offwidth", 640)) or 640
    max_h = int(getattr(model.vis.global_, "offheight", 480)) or 480
    width = max(64, min(int(args.width), max_w))
    height = max(64, min(int(args.height), max_h))

    if args.camera:
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, args.camera) < 0:
            avail = [
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i)
                for i in range(model.ncam)
            ]
            raise ValueError(f"Camera '{args.camera}' not found. Available: {avail}")
        cam: Any = args.camera
    else:
        cam_obj = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam_obj)
        cam_obj.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam_obj.lookat[:] = (
            [float(x) for x in json.loads(args.lookat)[:3]]
            if args.lookat
            else model.stat.center
        )
        cam_obj.distance = (
            float(args.distance)
            if args.distance > 0
            else max(1.8, float(model.stat.extent) * 1.8)
        )
        cam_obj.azimuth = float(args.azimuth)
        cam_obj.elevation = float(args.elevation)
        cam = cam_obj

    renderer = mujoco.Renderer(model, height=height, width=width)
    try:
        renderer.update_scene(data, camera=cam)
        rgb = renderer.render()
    finally:
        renderer.close()

    write_png_rgb(Path(args.out), rgb)
    print(json.dumps({"width": width, "height": height, "out": args.out}))


if __name__ == "__main__":
    _cli_main()
