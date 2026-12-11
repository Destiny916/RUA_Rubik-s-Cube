import time

import numpy as np
import pytest

zmq = pytest.importorskip("zmq")
msgpack = pytest.importorskip("msgpack")

from eva_zmq_transport import EVAObservationError, EVAZMQClient, _decode_observation  # noqa: E402


def _wire_array(array):
    return {
        b"__ndarray__": True,
        b"data": array.tobytes(),
        b"dtype": array.dtype.str,
        b"shape": array.shape,
    }


def _local_endpoints(context):
    observation_publisher = context.socket(zmq.PUB)
    observation_publisher.bind("tcp://127.0.0.1:*")
    observation_endpoint = observation_publisher.getsockopt(zmq.LAST_ENDPOINT).decode("utf-8")

    action_subscriber = context.socket(zmq.SUB)
    action_subscriber.setsockopt(zmq.SUBSCRIBE, b"")
    action_subscriber.bind("tcp://127.0.0.1:*")
    action_endpoint = action_subscriber.getsockopt(zmq.LAST_ENDPOINT).decode("utf-8")
    return observation_publisher, action_subscriber, observation_endpoint, action_endpoint


def _observation_payload(capture_time_s):
    return {
        "t": capture_time_s,
        "images": {
            key: _wire_array(np.tile(np.array([1, 2, 3], dtype=np.uint8), (2, 4, 1)))
            for key in ("top_head", "hand_left", "hand_right")
        },
        "state": {
            "left_arm": _wire_array(np.arange(8, dtype=np.float32)),
            "right_arm": _wire_array(np.arange(8, 16, dtype=np.float32)),
            "head": _wire_array(np.arange(16, 19, dtype=np.float32)),
            "body": _wire_array(np.arange(19, 24, dtype=np.float32)),
        },
    }


def test_eva_wire_observation_and_action_round_trip():
    context = zmq.Context()
    observation_publisher, action_subscriber, observation_endpoint, action_endpoint = _local_endpoints(
        context
    )
    client = EVAZMQClient(observation_endpoint, action_endpoint, context=context)
    poller = zmq.Poller()
    poller.register(action_subscriber, zmq.POLLIN)
    try:
        time.sleep(0.1)
        observation_publisher.send(msgpack.packb(_observation_payload(100.0)))
        observation = client.receive_observation(timeout_s=1.0)

        assert observation.capture_time_s == 100.0
        assert observation.observation_ref == "eva:100.000000000"
        np.testing.assert_array_equal(observation.qpos, np.arange(24, dtype=np.float32))
        np.testing.assert_array_equal(observation.images_rgb["hand_left"][0, 0], [3, 2, 1])

        target = np.linspace(-0.5, 0.5, 24, dtype=np.float32)
        action = None
        for _ in range(10):
            client.send_joint_target(target)
            if dict(poller.poll(100)).get(action_subscriber, 0) & zmq.POLLIN:
                action = msgpack.unpackb(action_subscriber.recv(), raw=False)
                break
        assert action is not None, "EVA action subscriber did not receive the joint target"
        assert action["target"] == "real"
        assert action["action"] == {
            b"__ndarray__": True,
            b"data": target.tobytes(),
            b"dtype": "<f4",
            b"shape": [24],
        }
        assert np.isfinite(action["t"])
    finally:
        client.close()
        observation_publisher.close(linger=0)
        action_subscriber.close(linger=0)
        context.term()


def test_receive_observation_returns_newest_buffered_capture():
    context = zmq.Context()
    observation_publisher, action_subscriber, observation_endpoint, action_endpoint = _local_endpoints(
        context
    )
    client = EVAZMQClient(observation_endpoint, action_endpoint, context=context)
    try:
        time.sleep(0.1)
        observation_publisher.send(msgpack.packb(_observation_payload(200.0)))
        observation_publisher.send(msgpack.packb(_observation_payload(201.0)))
        observation_publisher.send(msgpack.packb({"t": 202.0, "state": {}}))
        observation = client.receive_observation(timeout_s=1.0)
        assert observation.capture_time_s == 201.0

        observation_publisher.send(msgpack.packb(_observation_payload(201.0)))
        with pytest.raises(TimeoutError, match="no fresh EVA G2 observation"):
            client.receive_observation(timeout_s=0.05)
    finally:
        client.close()
        observation_publisher.close(linger=0)
        action_subscriber.close(linger=0)
        context.term()


def test_invalid_g2_joint_targets_are_rejected():
    context = zmq.Context()
    observation_publisher, action_subscriber, observation_endpoint, action_endpoint = _local_endpoints(
        context
    )
    client = EVAZMQClient(observation_endpoint, action_endpoint, context=context)
    try:
        with pytest.raises(ValueError, match=r"shape \(24,\)"):
            client.send_joint_target(np.zeros(23, dtype=np.float32))
        invalid = np.zeros(24, dtype=np.float32)
        invalid[3] = np.nan
        with pytest.raises(ValueError, match="finite"):
            client.send_joint_target(invalid)
    finally:
        client.close()
        observation_publisher.close(linger=0)
        action_subscriber.close(linger=0)
        context.term()


@pytest.mark.parametrize("shape", [(2, 4), (0, 4, 3)])
def test_malformed_eva_camera_frame_is_rejected(shape):
    payload = _observation_payload(300.0)
    payload["images"]["hand_right"] = _wire_array(np.zeros(shape, dtype=np.uint8))

    with pytest.raises(EVAObservationError, match="HxWx3 uint8"):
        _decode_observation(msgpack.packb(payload))
