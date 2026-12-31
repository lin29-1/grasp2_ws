#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MoveIt 执行桥接：FollowJointTrajectory -> /grasp2/control/move_j。

agx_arm_ctrl 使用自定义 CAN 驱动。直接逐关节高频写 CPV 会让 SDK 在每次
``move_cpv_pos`` 内重发运动模式帧，从而反复打断固件内部平滑规划。本节点改为：

* 按轨迹自带的位置/速度做三次 Hermite 插值，按 ``ctrl_rate`` 连续下发 MoveJ 关节流；
* 对重采样后的位置序列做零相位 Savitzky-Golay 平滑（端点/偏差受控），去掉
  OMPL 折线和 TOTG 加减速带来的速度方向突变（jerk）；
* agx_arm_ctrl 只在运动模式真正变化（或空闲后重新开始）时发送一次模式帧；
* 第一拍使用当前关节反馈，必要时用一小段平滑过渡对齐到轨迹起点，避免首拍跳变；
* 若重采样后的单拍步长超过 ``max_step_deg``，先对整条轨迹统一时间缩放，再执行；
* 200Hz 关节反馈由独立节点 + SingleThreadedExecutor 采集，避免 rclpy
  MultiThreadedExecutor 忙轮询抢 GIL 把定时发布线程拖出停顿；
* 下发线程被调度拖晚时不“跳拍追赶”，宁可放慢也不把多拍挤在一起补发，避免突跳。
"""
import bisect
import math
import threading
import time

import numpy as np
import rclpy
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState

ARM_JOINTS = [f'joint{i}' for i in range(1, 7)]

# URDF 硬限位；只作为最后防线，正常轨迹由 MoveIt 保证在限位内。
LO = np.array([-2.6179938, 0.0, -2.9670597, -1.7453292, -1.2217304, -2.9670597])
HI = np.array([2.6179938, 3.1415926, 0.0, 1.7453292, 1.2217304, 2.9670597])


def _hermite(q0, v0, q1, v1, dt, s):
    """Unit-interval cubic Hermite interpolation with explicit end velocities."""
    s2 = s * s
    s3 = s2 * s
    h00 = 2.0 * s3 - 3.0 * s2 + 1.0
    h10 = s3 - 2.0 * s2 + s
    h01 = -2.0 * s3 + 3.0 * s2
    h11 = s3 - s2
    return h00 * q0 + h10 * (dt * v0) + h01 * q1 + h11 * (dt * v1)


def _savgol_smooth(qs, window, polyorder, max_dev):
    """零相位 Savitzky-Golay 平滑 (n,6) 位置序列。

    * 端点强制保持原值（起止点不能漂）；
    * 平滑偏差（相对原轨迹的最大关节角偏差）超过 ``max_dev`` 时按比例回缩，
      保证不会把轨迹改得离原规划太远。
    返回 (q_smooth, max_dev_rad)。
    """
    from scipy.signal import savgol_filter
    qs = np.asarray(qs, dtype=np.float64)
    n = len(qs)
    if n < 5 or int(window) < 5:
        return qs, 0.0
    w = int(window)
    if w % 2 == 0:
        w += 1
    w = min(w, n if n % 2 == 1 else n - 1)
    if w < 5:
        return qs, 0.0
    order = max(1, min(int(polyorder), w - 2))
    q_s = savgol_filter(qs, w, order, axis=0, mode='interp')
    dev = float(np.max(np.abs(q_s - qs)))
    if max_dev is not None and float(max_dev) > 0.0 and dev > float(max_dev):
        alpha = float(max_dev) / max(dev, 1e-12)
        q_s = qs + alpha * (q_s - qs)
        dev = float(max_dev)
    q_s = np.array(q_s, dtype=np.float64, copy=True)
    q_s[0] = qs[0]
    q_s[-1] = qs[-1]
    return q_s, dev


class _FeedbackCache(Node):
    """只负责把 200Hz 关节反馈写进 MoveItBridge 缓存，不参与动作执行。"""

    def __init__(self, owner: 'MoveItBridge'):
        """创建独立反馈订阅节点，best-effort/depth=1 只保留最新一帧。"""
        super().__init__(
            'moveit_bridge_feedback', namespace=owner.get_namespace())
        self._owner = owner
        # 控制只需要“最新一帧”，best-effort + depth=1 丢掉积压旧帧。
        qos = QoSProfile(
            depth=1,
            history=HistoryPolicy.KEEP_LAST,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.create_subscription(
            JointState, str(owner.g('feedback_topic')), self._on_feedback, qos)

    def _on_feedback(self, msg):
        """把独立节点收到的关节反馈转交主节点缓存。"""
        self._owner._cb_feedback(msg)


class MoveItBridge(Node):
    """把 MoveIt FollowJointTrajectory 轨迹重采样为实机 MoveJ 关节流的桥接节点。"""
    def __init__(self):
        """声明控制参数，创建动作服务器、控制发布器和独立反馈采集节点。"""
        super().__init__('moveit_bridge')
        p = self.declare_parameter
        p('action_ns', 'arm_controller/follow_joint_trajectory')
        p('control_topic', 'control/move_j')
        p('feedback_topic', 'feedback/joint_states')
        p('ctrl_rate', 50.0)            # 与 config/grasp2.yaml 默认值保持一致
        p('max_step_deg', 3.0)
        p('use_velocity', True)
        p('smooth_enabled', False)      # 真机 A/B 默认关闭，可在线打开
        p('smooth_window_s', 0.12)      # Savitzky-Golay 窗口时长（s）
        p('smooth_polyorder', 3)
        p('smooth_max_dev_deg', 1.0)    # 平滑相对原轨迹允许的最大关节偏差（度）
        p('start_blend_s', 0.20)
        p('start_blend_min_deg', 0.2)
        p('start_tolerance_deg', 12.0)
        p('feedback_max_age_s', 1.0)
        p('max_time_scale', 3.0)
        p('pos_tol_deg', 2.0)
        p('stable_s', 0.3)
        p('wait_for_convergence', False)
        p('completion_drain_s', 0.10)
        p('settle_timeout_s', 10.0)
        p('timeout_scale', 2.5)

        g = lambda name: self.get_parameter(name).value
        self.g = g
        self._cb_group = ReentrantCallbackGroup()
        self._exec_lock = threading.Lock()
        self._executing = False
        self._stop = threading.Event()
        self._cur = None
        self._cur_mono = 0.0
        self._cur_lock = threading.Lock()

        # 关键：不要把 200Hz 的 joint_states 订阅直接挂在 MultiThreadedExecutor 上。
        # rclpy 的 MultiThreadedExecutor 在高频回调持续就绪时会进入忙轮询，主线程
        # 长时间持有 GIL，把 20ms 定时发布线程拖到 25~200ms 一拍（实机表现就是
        # “走一下、停一下”），甚至把最后一串点挤在一起补发造成突跳。
        # 这里把反馈订阅放到独立节点 + SingleThreadedExecutor 线程，只更新共享缓存；
        # 主节点的 MultiThreadedExecutor 只负责动作服务和取消，不参与 200Hz 回调。
        self._fb_node = _FeedbackCache(self)
        self._fb_executor = SingleThreadedExecutor()
        self._fb_executor.add_node(self._fb_node)
        self._fb_thread = None

        # 实时控制流：用 best-effort + depth=1，只保留最新目标，避免 DDS
        # reliable 队列积压后成串补发（那会让机械臂突发加速/抖动）。
        control_qos = QoSProfile(
            depth=1,
            history=HistoryPolicy.KEEP_LAST,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.pub = self.create_publisher(
            JointState, str(g('control_topic')), control_qos)

        self.server = ActionServer(
            self,
            FollowJointTrajectory,
            str(g('action_ns')),
            execute_callback=self._execute,
            goal_callback=self._goal,
            cancel_callback=self._cancel,
            callback_group=self._cb_group,
        )
        self.get_logger().info(
            f'MoveIt 执行桥接就绪: {g("action_ns")} -> {g("control_topic")} '
            f'(MoveJ 流 {float(g("ctrl_rate")):.0f}Hz，Hermite 重采样'
            + (f' + SG平滑{float(g("smooth_window_s")) * 1000:.0f}ms'
               if bool(g('smooth_enabled')) else '')
            + ')')

    def start_feedback(self):
        """启动独立的反馈采集线程（SingleThreadedExecutor 不会忙轮询抢 GIL）。"""
        if self._fb_thread is None:
            self._fb_thread = threading.Thread(
                target=self._fb_executor.spin,
                name='moveit_feedback_spin', daemon=True)
            self._fb_thread.start()

    def shutdown_feedback(self):
        """停止反馈线程并销毁独立反馈节点。"""
        try:
            self._fb_executor.shutdown()
        except Exception:
            pass
        if self._fb_thread is not None:
            self._fb_thread.join(timeout=1.0)
            self._fb_thread = None
        try:
            self._fb_node.destroy_node()
        except Exception:
            pass

    def _cb_feedback(self, msg: JointState):
        """解析并缓存最新 6 关节反馈（校验关节名与有限值）。"""
        if len(msg.position) >= len(ARM_JOINTS) and msg.name[:len(ARM_JOINTS)] == ARM_JOINTS:
            q = np.fromiter(msg.position[:len(ARM_JOINTS)], dtype=float,
                            count=len(ARM_JOINTS))
        else:
            if not all(n in msg.name for n in ARM_JOINTS):
                return
            q = np.array([msg.position[msg.name.index(n)] for n in ARM_JOINTS], float)
        if not np.all(np.isfinite(q)):
            return
        with self._cur_lock:
            self._cur = q
            self._cur_mono = time.monotonic()

    def _goal(self, _request):
        """FollowJointTrajectory 目标准入：同一时刻只允许一条轨迹执行。"""
        with self._exec_lock:
            if self._executing:
                self.get_logger().warn('已有轨迹在执行，拒绝新的 FollowJointTrajectory 目标')
                return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def _cancel(self, _goal_handle):
        """置停止标志，让发布线程在下一拍退出。"""
        self._stop.set()
        return CancelResponse.ACCEPT

    def _pick(self, msg: JointState):
        """从轨迹消息提取 (t,q,v) 序列；校验关节名与时间戳单调性。"""
        try:
            idx = [msg.joint_names.index(n) for n in ARM_JOINTS]
        except ValueError:
            self.get_logger().error(f'轨迹关节名不匹配: {msg.joint_names}')
            return None
        pts = []
        last_t = -1.0
        for jp in msg.points:
            if len(jp.positions) <= max(idx):
                self.get_logger().error('轨迹点缺少关节位置')
                return None
            q = np.array([jp.positions[k] for k in idx], float)
            t = jp.time_from_start.sec + jp.time_from_start.nanosec * 1e-9
            if not math.isfinite(t) or t < last_t - 1e-9:
                self.get_logger().error(f'轨迹时间戳非单调: {t:.6f} < {last_t:.6f}')
                return None
            v = None
            if bool(self.g('use_velocity')) and len(jp.velocities) > max(idx):
                vv = np.array([jp.velocities[k] for k in idx], float)
                if np.all(np.isfinite(vv)):
                    v = vv
            pts.append((t, q, v))
            last_t = t
        return pts

    @staticmethod
    def _estimate_velocities(pts):
        """无速度字段时的有限差分兜底；端点取零，避免首尾过冲。"""
        ts = [p[0] for p in pts]
        qs = np.array([p[1] for p in pts])
        vs = np.zeros_like(qs)
        for i in range(1, len(pts) - 1):
            dt = ts[i + 1] - ts[i - 1]
            if dt > 1e-9:
                vs[i] = (qs[i + 1] - qs[i - 1]) / dt
        return [(ts[i], qs[i], vs[i]) for i in range(len(pts))]

    def _prepare_start(self, pts, q_cur):
        """对齐轨迹首点与当前反馈，避免第一个 20ms 周期内发生阶跃。"""
        if not pts:
            return []
        # 去掉重复时间戳（保留后一个点）
        clean = []
        for p in pts:
            if clean and abs(p[0] - clean[-1][0]) < 1e-9:
                clean[-1] = p
            else:
                clean.append(p)
        pts = clean

        have_all_v = all(p[2] is not None for p in pts)
        if not have_all_v:
            pts = self._estimate_velocities(pts)

        if q_cur is None:
            return pts

        t0, q0, v0 = pts[0]
        q0 = np.asarray(q0, float)
        v0 = np.asarray(v0, float)
        offset = float(np.max(np.abs(q0 - q_cur)))
        limit = math.radians(float(self.g('start_tolerance_deg')))
        if offset > limit:
            raise ValueError(
                f'轨迹起点与当前反馈相差 {math.degrees(offset):.2f}° '
                f'超过 {math.degrees(limit):.2f}°')
        if offset < 1e-6:
            # 首点已与实际反馈一致；若轨迹带起始等待时间则补 t=0 反馈点，
            # 否则保留轨迹原有的首点速度，避免改变 TOTG 的加减速曲线。
            if t0 > 1e-6:
                pts = [(0.0, q_cur.copy(), np.zeros(6))] + pts
            else:
                pts = [(0.0, q_cur.copy(), v0)] + pts[1:]
            return pts

        blend_min = math.radians(float(self.g('start_blend_min_deg')))
        blend_s = max(0.02, float(self.g('start_blend_s')))
        if t0 > 1e-6 and t0 >= blend_s:
            # 轨迹本身有起始等待时间：把当前反馈放到 t=0，由 Hermite 平滑接上。
            pts = [(0.0, q_cur.copy(), np.zeros(6))] + pts
            return pts

        if offset <= blend_min:
            # 误差很小，保留原首点速度，后续 Hermite 自然吸收小修正。
            pts = [(0.0, q_cur.copy(), v0)] + pts[1:]
            return pts

        # 先做一段平滑起步：当前反馈零速度 -> 轨迹首个位置（末速度保持 v0）。
        pts = [(0.0, q_cur.copy(), np.zeros(6))] + [
            (p[0] + blend_s, p[1], p[2]) for p in pts
        ]
        return pts

    @staticmethod
    def _sample(pts, times):
        """按给定时刻对分段三次 Hermite 轨迹采样 6 关节位置。"""
        ts = [p[0] for p in pts]
        out = []
        for t in times:
            if t <= ts[0]:
                out.append(pts[0][1].copy())
                continue
            if t >= ts[-1]:
                out.append(pts[-1][1].copy())
                continue
            i = bisect.bisect_right(ts, t) - 1
            i = max(0, min(i, len(pts) - 2))
            t0, q0, v0 = pts[i]
            t1, q1, v1 = pts[i + 1]
            dt = t1 - t0
            if dt <= 1e-9:
                out.append(q1.copy())
                continue
            s = min(1.0, max(0.0, (t - t0) / dt))
            out.append(_hermite(q0, v0, q1, v1, dt, s))
        return out

    def _resample(self, traj, q_cur):
        """把 MoveIt 轨迹重采样到 ctrl_rate，按需平滑并做最大步长时间缩放。"""
        pts = self._pick(traj)
        if pts is None:
            return None, None
        if not pts:
            return [], None
        start_off = (0.0 if q_cur is None
                     else float(np.max(np.abs(pts[0][1] - q_cur))))
        pts = self._prepare_start(pts, q_cur)
        dt = 1.0 / float(self.g('ctrl_rate'))
        t_end = float(pts[-1][0])
        if t_end <= 1e-9:
            seq = [(0.0, np.clip(pts[-1][1], LO, HI))]
            return seq, {'duration': 0.0, 'points': len(pts), 'scale': 1.0,
                         'peak_deg_s': 0.0, 'start_offset_deg': 0.0}

        def make_times(duration):
            """生成 0..duration 的均匀采样时刻（含末端点）。"""
            n = int(math.floor(duration / dt + 1e-9))
            ts = [i * dt for i in range(n + 1)]
            if ts[-1] < duration - 1e-6:
                ts.append(duration)
            return ts

        def sample_and_smooth(sample_times):
            """采样轨迹并按配置做零相位 Savitzky-Golay 平滑。"""
            q = np.asarray(self._sample(pts, sample_times), dtype=np.float64)
            dev = 0.0
            if bool(self.g('smooth_enabled')) and len(q) >= 8:
                win = int(round(max(0.02, float(self.g('smooth_window_s'))) / dt))
                q, dev = _savgol_smooth(
                    q, win, int(self.g('smooth_polyorder')),
                    math.radians(float(self.g('smooth_max_dev_deg'))))
            return q, dev

        times = make_times(t_end)
        qs, smooth_dev = sample_and_smooth(times)
        max_step = math.radians(float(self.g('max_step_deg')))
        scaled = 1.0
        if len(qs) > 1:
            step_max = float(np.max(np.abs(np.diff(qs, axis=0))))
            if step_max > max_step:
                scaled = step_max / max_step
                max_scale = max(1.0, float(self.g('max_time_scale')))
                if scaled > max_scale:
                    raise ValueError(
                        f'轨迹单拍跳变需时间缩放 {scaled:.2f}x，超过上限 {max_scale:.2f}x')
                times = make_times(t_end * scaled)
                qs, smooth_dev = sample_and_smooth([t / scaled for t in times])

        seq = [(times[i], np.clip(qs[i], LO, HI)) for i in range(len(qs))]
        ts_raw = [p[0] for p in pts]
        qs_raw = np.asarray([p[1] for p in pts])
        peak = 0.0
        for i in range(len(pts) - 1):
            dt_raw = max(1e-9, ts_raw[i + 1] - ts_raw[i])
            peak = max(peak, float(np.max(np.abs(qs_raw[i + 1] - qs_raw[i]))) / dt_raw)
        meta = {
            'duration': t_end * scaled,
            'points': len(pts),
            'scale': scaled,
            'peak_deg_s': math.degrees(peak) / max(1e-9, scaled),
            'start_offset_deg': math.degrees(start_off),
            'raw_duration': t_end,
            'smooth_dev_deg': math.degrees(smooth_dev),
        }
        return seq, meta

    def _publish(self, q):
        """发布一帧 control/move_j 六关节目标。"""
        m = JointState()
        m.header.stamp = self.get_clock().now().to_msg()
        m.name = list(ARM_JOINTS)
        m.position = [float(v) for v in q]
        self.pub.publish(m)

    def _play_sequence(self, seq, goal_handle, timeout):
        """在独立线程按固定节拍逐拍下发。

        以前“睡过头就跳到当前时刻对应的那一拍”，被调度拖晚时会一下子跨过若干点，
        在机械臂上表现为一次位置突跳。现在改为：某拍被拖晚就把后续时刻整体顺延
        （schedule_shift）；顺延到上限时也保持相邻拍最小间隔，宁可整体放慢，
        绝不跳拍或把剩余拍挤在一起补发。
        """
        t_start = time.monotonic()
        dt = 1.0 / max(1.0, float(self.g('ctrl_rate')))
        shift = 0.0
        # 拖晚顺延要有上限：否则每次 sleep 抖动几毫秒都会累加，整条轨迹越播越慢
        # （实测 20ms 拍到 28ms），最后撞上 timeout 被判“执行超时”。
        max_shift = max(0.15, 0.25 * float(seq[-1][0]))
        pub_times = []
        max_sleep_over_ms = 0.0
        max_pub_call_ms = 0.0
        cancelled = False
        timed_out = False
        prev_pub = None

        for idx in range(len(seq)):
            if self._stop.is_set() or goal_handle.is_cancel_requested:
                cancelled = True
                break
            t_nom = float(seq[idx][0])
            due = t_start + shift + t_nom
            # 已经落后（例如 shift 到达上限）时，宁可把剩余段整体放慢，也绝不把
            # 多拍挤在一起补发；否则波形会突然加速，实机上就是一下顿挫/突跳。
            if prev_pub is not None and idx > 0:
                nominal_gap = max(1e-6, t_nom - float(seq[idx - 1][0]))
                due = max(due, prev_pub + 0.9 * min(dt, nominal_gap))
            now = time.monotonic()
            if now < due:
                time.sleep(due - now)
                now = time.monotonic()
            lag = now - due
            if lag > 0.5 * dt and shift < max_shift:
                # 被拖晚：顺延后续时刻（不跳拍），但顺延量封顶
                add = min(lag, max_shift - shift)
                shift += add
                max_sleep_over_ms = max(max_sleep_over_ms, lag * 1000.0)
            if self._stop.is_set() or goal_handle.is_cancel_requested:
                cancelled = True
                break
            pub_t0 = time.monotonic()
            self._publish(seq[idx][1])
            pub_t1 = time.monotonic()
            max_pub_call_ms = max(max_pub_call_ms, (pub_t1 - pub_t0) * 1000.0)
            pub_times.append(pub_t1)
            prev_pub = pub_t1
            # 超时判定把已顺延的时间算进去，不再把“慢了一点点”误判成超时
            if time.monotonic() - t_start > timeout + shift:
                timed_out = True
                break

        return {
            't_start': t_start,
            'pub_times': pub_times,
            'max_sleep_over_ms': max_sleep_over_ms,
            'max_pub_call_ms': max_pub_call_ms,
            'cancelled': cancelled,
            'timed_out': timed_out,
        }

    def _execute(self, goal_handle):
        """执行 FollowJointTrajectory 目标：重采样、定频下发并等待收敛/取消。"""
        res = FollowJointTrajectory.Result()
        with self._exec_lock:
            self._executing = True
        try:
            with self._cur_lock:
                cur = None if self._cur is None else self._cur.copy()
                cur_age = time.monotonic() - self._cur_mono
            max_age = float(self.g('feedback_max_age_s'))
            if cur is None or cur_age > max_age:
                msg = (f'缺少新鲜关节反馈，无法平滑执行轨迹 '
                       f'(age={cur_age:.2f}s, max={max_age:.2f}s)')
                self.get_logger().error(msg)
                res.error_code = FollowJointTrajectory.Result.INVALID_GOAL
                goal_handle.abort()
                return res

            seq, meta = self._resample(goal_handle.request.trajectory, cur)
            if seq is None:
                res.error_code = FollowJointTrajectory.Result.INVALID_JOINTS
                goal_handle.abort()
                return res
            if not seq:
                res.error_code = FollowJointTrajectory.Result.SUCCESSFUL
                goal_handle.succeed()
                return res

            if meta is not None:
                self.get_logger().info(
                    f'轨迹开始: 规划点={meta["points"]} 时长={meta["duration"]:.2f}s '
                    f'输出={len(seq)}拍@{float(self.g("ctrl_rate")):.0f}Hz '
                    f'峰值={meta["peak_deg_s"]:.1f}°/s '
                    f'起始修正={meta["start_offset_deg"]:.2f}°'
                    + (f' 平滑偏差={meta.get("smooth_dev_deg", 0.0):.2f}°'
                       if bool(self.g('smooth_enabled')) else '')
                    + (f' 时间缩放={meta["scale"]:.2f}x' if meta['scale'] > 1.0001 else ''))

            tol = math.radians(float(self.g('pos_tol_deg')))
            stable_s = float(self.g('stable_s'))
            settle_timeout = float(self.g('settle_timeout_s'))
            timeout = seq[-1][0] * float(self.g('timeout_scale')) + 3.0
            self._stop.clear()

            # 用独立的普通线程做定频定时发布；rclpy executor 线程只等待事件，
            # 避免 executor/GIL 调度把 20ms sleep 拖成几百 ms 后整段补帧。
            play_done = threading.Event()
            play_box = {}

            def _runner():
                """独立发布线程入口，捕获异常并通知主线程结束。"""
                try:
                    play_box['data'] = self._play_sequence(seq, goal_handle, timeout)
                except BaseException as exc:  # noqa: BLE001
                    play_box['error'] = exc
                finally:
                    play_done.set()

            pub_thread = threading.Thread(
                target=_runner, name='moveit_traj_pub', daemon=True)
            pub_thread.start()
            # join() 在 C 层等待并释放 GIL；取消请求会由另一个执行线程置 _stop，
            # 播放线程下一拍即可退出，不会被这里阻塞。
            pub_thread.join()
            if 'error' in play_box:
                raise play_box['error']
            play = play_box['data']

            if play['timed_out']:
                self.get_logger().error('轨迹执行超时 -> abort')
                res.error_code = FollowJointTrajectory.Result.GOAL_TOLERANCE_VIOLATED
                goal_handle.abort()
                return res
            if play['cancelled']:
                res.error_code = FollowJointTrajectory.Result.SUCCESSFUL
                goal_handle.canceled()
                self.get_logger().info('MoveIt 轨迹执行已取消')
                return res

            if not bool(self.g('wait_for_convergence')):
                # 轨迹命令已完整下发；最终关节收敛由 arm_node 的 settle 阶段闭环检查。
                # 这里只留很短的排空时间，避免 bridge + arm_node 双重稳定等待造成停顿。
                time.sleep(max(0.0, float(self.g('completion_drain_s'))))
                res.error_code = FollowJointTrajectory.Result.SUCCESSFUL
                goal_handle.succeed()
                pub_times = play['pub_times']
                gaps_ms = (np.diff(pub_times) * 1000.0) if len(pub_times) > 1 else np.array([0.0])
                self.get_logger().info(
                    f'MoveIt 轨迹已下发（{time.monotonic() - play["t_start"]:.2f}s，'
                    f'帧间隔均值={gaps_ms.mean():.1f}ms 最小={gaps_ms.min():.1f}ms '
                    f'最大={gaps_ms.max():.1f}ms '
                    f'sleep超时最大={play["max_sleep_over_ms"]:.1f}ms '
                    f'publish耗时最大={play["max_pub_call_ms"]:.1f}ms）')
                return res

            q_goal = seq[-1][1]
            t0 = time.monotonic()
            stable_since = None
            converged = False
            while time.monotonic() - t0 < settle_timeout:
                if self._stop.is_set() or goal_handle.is_cancel_requested:
                    res.error_code = FollowJointTrajectory.Result.SUCCESSFUL
                    goal_handle.canceled()
                    return res
                with self._cur_lock:
                    q_fb = None if self._cur is None else self._cur.copy()
                if q_fb is not None and float(np.max(np.abs(q_fb - q_goal))) <= tol:
                    if stable_since is None:
                        stable_since = time.monotonic()
                    elif time.monotonic() - stable_since >= stable_s:
                        converged = True
                        break
                else:
                    stable_since = None
                time.sleep(0.02)

            if converged:
                res.error_code = FollowJointTrajectory.Result.SUCCESSFUL
                goal_handle.succeed()
                self.get_logger().info(
                    f'MoveIt 轨迹执行完成（{time.monotonic() - play["t_start"]:.2f}s）')
            else:
                res.error_code = FollowJointTrajectory.Result.GOAL_TOLERANCE_VIOLATED
                goal_handle.abort()
                self.get_logger().error(
                    f'轨迹已下发，但 {settle_timeout:.0f}s 内未收敛到目标关节角 '
                    f'(阈值 {float(self.g("pos_tol_deg")):.1f}°) -> abort')
            return res
        except ValueError as exc:
            self.get_logger().error(f'轨迹参数无效: {exc}')
            res.error_code = FollowJointTrajectory.Result.INVALID_GOAL
            try:
                goal_handle.abort()
            except Exception:
                pass
            return res
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error(f'轨迹执行异常: {exc!r}')
            res.error_code = -6
            try:
                goal_handle.abort()
            except Exception:
                pass
            return res
        finally:
            with self._exec_lock:
                self._executing = False


def main(args=None):
    """初始化 ROS 2，启动反馈线程并运行 MoveItBridge。"""
    rclpy.init(args=args)
    node = MoveItBridge()
    node.start_feedback()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown_feedback()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
