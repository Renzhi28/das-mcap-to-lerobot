"""Generate synthetic DAS Protobuf/H264 recordings for regression tests."""

from fractions import Fraction

import av
import numpy as np
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
from mcap_protobuf.writer import Writer


def types():
    fd = descriptor_pb2.FileDescriptorProto(name="test_das.proto", package="test_das", syntax="proto3")
    definitions = {
        "Header": [("timestamp", 4, None)],
        "Position": [(n, 1, None) for n in ("x", "y", "z")],
        "Quaternion": [(n, 1, None) for n in ("x", "y", "z", "w")],
        "Pose": [("position", 11, "Position"), ("orientation", 11, "Quaternion")],
        "PoseInFrame": [("pose", 11, "Pose"), ("frame_id", 9, None), ("header", 11, "Header")],
        "CompressedImage": [("data", 12, None), ("format", 9, None), ("header", 11, "Header")],
        "MagneticEncoderMeasurement": [("value", 1, None), ("header", 11, "Header")],
    }
    for name, fields in definitions.items():
        message = fd.message_type.add(name=name)
        for i, (field_name, kind, type_name) in enumerate(fields, 1):
            f = message.field.add(name=field_name, number=i, type=kind, label=1)
            if type_name:
                f.type_name = f".test_das.{type_name}"
    pool = descriptor_pool.DescriptorPool()
    pool.Add(fd)
    return {
        n: message_factory.GetMessageClass(pool.FindMessageTypeByName(f"test_das.{n}")) for n in definitions
    }


def recording(path, *, images=True, mismatch=False, duplicate=False, start_ns=10**9):
    messages = types()
    encoders = []
    for _ in range(2):
        c = av.CodecContext.create("libx264", "w")
        c.width, c.height, c.pix_fmt = 64, 48, "yuv420p"
        c.time_base, c.framerate = Fraction(1, 30), Fraction(30)
        c.options = {
            "preset": "ultrafast",
            "tune": "zerolatency",
            "x264-params": "repeat-headers=1:keyint=10",
        }
        c.open()
        encoders.append(c)
    with Writer(str(path)) as writer:
        for i in range(12):
            t = start_ns + round(i * 10**9 / 30)
            for hand, c in enumerate(encoders):
                pref = f"/robot{hand}"
                if images:
                    image = np.zeros((48, 64, 3), dtype="uint8")
                    image[:, :, hand] = 60 + i * 10
                    f = av.VideoFrame.from_ndarray(image, format="rgb24")
                    f.pts = i
                    m = messages["CompressedImage"](
                        data=b"".join(bytes(x) for x in c.encode(f)), format="h264"
                    )
                    m.header.timestamp = t
                    writer.write_message(pref + "/sensor/camera0/compressed", m, log_time=t, publish_time=t)
                pose = messages["PoseInFrame"](frame_id="other" if mismatch and hand else "world")
                pose.pose.position.x = hand + i * 0.01
                pose.pose.orientation.w = -1 if i % 2 else 1
                pose.header.timestamp = t
                writer.write_message(pref + "/vio/eef_pose", pose, log_time=t, publish_time=t)
                if duplicate and i == 3 and hand == 1:
                    writer.write_message(pref + "/vio/eef_pose", pose, log_time=t, publish_time=t)
                grip = messages["MagneticEncoderMeasurement"](value=0.03 + hand * 0.01)
                grip.header.timestamp = t
                writer.write_message(pref + "/sensor/magnetic_encoder", grip, log_time=t, publish_time=t)
