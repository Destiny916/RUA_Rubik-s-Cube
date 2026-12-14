"""Client for the EVA-CLIENT AgiBot G2 ZMQ wire protocol.

The adapter receives complete 30 Hz observations and publishes one 24-DoF
joint-position target at a time. EVA's hardware process still runs on the G2
host and owns the 100 Hz GDK servo loop.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import msgpack
import numpy as np
import zmq


G2_ACTION_DIMENSION = 24
_OBSERVATION_QUEUE_SIZE = 16
G2_OBSERVATION_STATE_SHAPES = {
    "left_arm": (8,),
    "right_arm": (8,),
    "head": (3,),
    "body": (5,),
}
G2_CAMERA_KEYS = ("top_head", "hand_left", "hand_right")


class EVAObservationError(ValueError):
    """Raised when a G2 observation does not match the EVA wire contract."""


@dataclass(frozen=True)
class EVAObservation:
    """One fresh G2 observation in EVA action order and RGB camera format."""

    capture_time_s: float
    qpos: np.ndarray
    images_rgb: dict[str, np.ndarray]

    @property
    def observation_ref(self) -> str:
        return f"eva:{self.capture_time_s:.9f}"


class EVAZMQClient:
    """Receive G2 state/images and send full-robot joint-position targets.

    ``observation_endpoint`` is the endpoint where the EVA hardware node binds
    its observation PUB socket. ``action_endpoint`` is where it binds its
    action SUB socket. The client connects a SUB socket to observations and a
    PUB socket to actions, matching EVA's documented G2 transport topology.
    Use each client from a single thread.
    """

    def __init__(
        self,
        observation_endpoint: str = "tcp://127.0.0.1:5555",
        action_endpoint: str = "tcp://127.0.0.1:5556",
        *,
        context: zmq.Context | None = None,
    ) -> None:
        self._context = context or zmq.Context.instance()
        self._observation_socket = self._context.socket(zmq.SUB)
        self._observation_socket.setsockopt(zmq.SUBSCRIBE, b"")
        self._action_socket = self._context.socket(zmq.PUB)
        try:
            self._observation_socket.setsockopt(zmq.RCVHWM, _OBSERVATION_QUEUE_SIZE)
            self._observation_socket.connect(observation_endpoint)
            self._action_socket.setsockopt(zmq.SNDHWM, 1)
            self._action_socket.connect(action_endpoint)
        except zmq.ZMQError:
            self._observation_socket.close(linger=0)
            self._action_socket.close(linger=0)
            raise
        self._packer = msgpack.Packer(default=_pack_numpy_array)
        self._last_capture_time_s = -float("inf")
        self._closed = False

    def receive_observation(self, timeout_s: float = 2.0) -> EVAObservation:
        """Return the freshest complete observation newer than the last one."""
        if self._closed:
            raise RuntimeError("EVA ZMQ client is closed")
        if not np.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be positive and finite")

        deadline = time.monotonic() + timeout_s
        poller = zmq.Poller()
        poller.register(self._observation_socket, zmq.POLLIN)
        while time.monotonic() < deadline:
            remaining_ms = max(1, round((deadline - time.monotonic()) * 1000))
            if not dict(poller.poll(remaining_ms)).get(self._observation_socket, 0) & zmq.POLLIN:
                break

            newest: EVAObservation | None = None
            for _ in range(_OBSERVATION_QUEUE_SIZE):
                try:
                    payload = self._observation_socket.recv(flags=zmq.NOBLOCK)
                except zmq.Again:
                    break
                try:
                    observation = _decode_observation(payload)
                except EVAObservationError:
                    continue
                if observation.capture_time_s <= self._last_capture_time_s:
                    continue
                if newest is None or observation.capture_time_s > newest.capture_time_s:
                    newest = observation
            if newest is not None:
                self._last_capture_time_s = newest.capture_time_s
                return newest

        raise TimeoutError("no fresh EVA G2 observation arrived before the timeout")

    def send_joint_target(self, qpos: np.ndarray | list[float]) -> None:
        """Publish one finite 24-element target using best-effort ZMQ PUB."""
        if self._closed:
            raise RuntimeError("EVA ZMQ client is closed")
        target = np.asarray(qpos, dtype=np.float32)
        if target.shape != (G2_ACTION_DIMENSION,):
            raise ValueError(f"G2 target must have shape ({G2_ACTION_DIMENSION},)")
        if not np.all(np.isfinite(target)):
            raise ValueError("G2 target must contain only finite joint positions")

        payload = {"t": time.monotonic(), "action": target, "target": "real"}
        self._action_socket.send(self._packer.pack(payload))

    def close(self) -> None:
        """Close both transport sockets. Repeated calls are safe."""
        if self._closed:
            return
        self._closed = True
        self._observation_socket.close(linger=0)
        self._action_socket.close(linger=0)

    def __enter__(self) -> EVAZMQClient:
        if self._closed:
            raise RuntimeError("EVA ZMQ client is closed")
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


def _decode_observation(payload: bytes) -> EVAObservation:
    try:
        raw = msgpack.unpackb(payload, object_hook=_unpack_numpy_array, raw=False)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise EVAObservationError("observation payload is not valid EVA msgpack-numpy data") from exc
    if not isinstance(raw, dict):
        raise EVAObservationError("observation payload must be a mapping")

    capture_time_s = raw.get("t")
    if type(capture_time_s) not in (int, float) or not np.isfinite(capture_time_s):
        raise EVAObservationError("observation capture time must be finite")

    state = raw.get("state")
    if not isinstance(state, dict):
        raise EVAObservationError("observation state must be a mapping")
    state_parts = []
    for group_name, expected_shape in G2_OBSERVATION_STATE_SHAPES.items():
        value = state.get(group_name)
        if value is None:
            raise EVAObservationError(f"observation is missing state group {group_name!r}")
        try:
            group = np.asarray(value, dtype=np.float32)
        except (TypeError, ValueError, OverflowError) as exc:
            raise EVAObservationError(f"state group {group_name!r} must be numeric") from exc
        if group.shape != expected_shape or not np.all(np.isfinite(group)):
            raise EVAObservationError(
                f"state group {group_name!r} must have shape {expected_shape} and finite values"
            )
        state_parts.append(group)

    images = raw.get("images")
    if not isinstance(images, dict):
        raise EVAObservationError("observation images must be a mapping")
    images_rgb = {}
    for camera_key in G2_CAMERA_KEYS:
        image = images.get(camera_key)
        if image is None:
            raise EVAObservationError(f"observation is missing camera image {camera_key!r}")
        frame_bgr = image
        if (
            not isinstance(frame_bgr, np.ndarray)
            or frame_bgr.dtype != np.uint8
            or frame_bgr.ndim != 3
            or frame_bgr.shape[2] != 3
            or frame_bgr.size == 0
        ):
            raise EVAObservationError(f"camera image {camera_key!r} must be an HxWx3 uint8 frame")
        images_rgb[camera_key] = frame_bgr[:, :, ::-1].copy()

    return EVAObservation(
        capture_time_s=float(capture_time_s),
        qpos=np.concatenate(state_parts),
        images_rgb=images_rgb,
    )


def _pack_numpy_array(value):
    """Encode the numeric ndarray representation used by EVA's msgpack-numpy."""
    if not isinstance(value, (np.ndarray, np.generic)):
        raise TypeError(f"unsupported EVA wire value {type(value).__name__}")
    if value.dtype.kind not in "buif":
        raise ValueError(f"unsupported EVA wire dtype {value.dtype}")
    if isinstance(value, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": value.tobytes(),
            b"dtype": value.dtype.str,
            b"shape": value.shape,
        }
    return {
        b"__npgeneric__": True,
        b"data": value.item(),
        b"dtype": value.dtype.str,
    }


def _unpack_numpy_array(value):
    if b"__ndarray__" not in value and b"__npgeneric__" not in value:
        return value
    dtype = np.dtype(value[b"dtype"])
    if dtype.kind not in "buif":
        raise ValueError(f"unsupported EVA wire dtype {dtype}")
    if b"__ndarray__" in value:
        return np.ndarray(buffer=value[b"data"], dtype=dtype, shape=value[b"shape"])
    return dtype.type(value[b"data"])
