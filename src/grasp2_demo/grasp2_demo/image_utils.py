# -*- coding: utf-8 -*-
"""sensor_msgs/Image 与 numpy 的最小平滑转换（不依赖 cv_bridge）。"""
import numpy as np
from sensor_msgs.msg import Image


def image_to_numpy(msg: Image) -> np.ndarray:
    """Image -> numpy 副本，兼容常见彩色/深度编码与行对齐 step。

    深度返回原始数值（16UC1=毫米，32FC1=米），并用 ``depth_to_mm`` 统一到毫米。
    """
    if msg.encoding in ('rgb8', 'bgr8'):
        channels = 3
        dtype = np.dtype('uint8')
    elif msg.encoding in ('mono8',):
        channels = 1
        dtype = np.dtype('uint8')
    elif msg.encoding == '16UC1':
        channels = 1
        dtype = np.dtype('uint16')
    elif msg.encoding == '32FC1':
        channels = 1
        dtype = np.dtype('float32')
    else:
        raise ValueError(f'不支持的图像编码: {msg.encoding}')

    itemsize = dtype.itemsize
    row_elems = msg.step // itemsize
    buf = np.frombuffer(msg.data, dtype=dtype)
    rows = buf[:msg.height * row_elems].reshape(msg.height, row_elems)
    if channels > 1:
        arr = rows[:, :msg.width * channels].reshape(msg.height, msg.width, channels)
    else:
        arr = rows[:, :msg.width]
    return arr.copy()


def depth_to_mm(depth: np.ndarray) -> np.ndarray:
    """深度统一成 float32 毫米（GraspNet 预处理约定）。"""
    if depth.dtype == np.uint16:
        return depth.astype(np.float32)
    return depth.astype(np.float32) * 1000.0


def numpy_to_image(arr: np.ndarray, frame_id: str, stamp, encoding: str) -> Image:
    """numpy 数组 -> 紧凑行优先的 sensor_msgs/Image。"""
    arr = np.ascontiguousarray(arr)
    msg = Image()
    msg.header.frame_id = frame_id
    msg.header.stamp = stamp
    msg.height, msg.width = int(arr.shape[0]), int(arr.shape[1])
    msg.encoding = encoding
    msg.is_bigendian = 0
    msg.step = int(arr.shape[1] * (3 if arr.ndim == 3 else arr.itemsize))
    msg.data = arr.tobytes()
    return msg
