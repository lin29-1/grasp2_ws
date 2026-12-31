#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Piper AGX 夹爪流式控制节点（固件换向死区适配）。

背景
====
部分 Piper 夹爪固件（实测 S-V1.9-1）存在约 13~19mm 的换向死区，
官方 agx_arm_ctrl 的单条 0x159 位置命令可能被忽略，表现为：
执行流程正常走完，但夹爪反馈开度冻结，最终夹不住物体。

本节点订阅执行节点的夹爪命令，并以 200Hz 向同一个 SocketCAN 接口发送
0x159 帧：
    struct.pack('>iHBB', 开度_um, 力矩_mN, status=1, zero=0)
同时让虚拟目标单调推进并做力斜坡，从而跨过死区。

话题（相对节点命名空间 /grasp2）
  sub: control/joint_states     name 含 'gripper' 的命令
  sub: feedback/joint_states    官方臂驱动发布的夹爪反馈
  pub: gripper_ctrl_state       std_msgs/String（便于观察/排障）

注意：夹爪首上电若未回零，部分固体会忽略位置命令。先运行
``python3 scripts/gripper_zero.py --can can0`` 并观察实际开合是否跟随；
不同固件版本的 homing 标志可能有差异。
"""
import struct
import time

import can
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import String


class GripperNode(Node):
    """Piper AGX 夹爪流式控制节点，用单调虚拟目标跨过固件换向死区。"""
    def __init__(self):
        """声明夹爪速度/力参数，打开 SocketCAN 并创建命令/反馈订阅与 200Hz 定时器。"""
        super().__init__('gripper_node')
        p = self.declare_parameter
        p('can_port', 'can0')
        p('close_speed_mm_s', 60.0)
        p('open_speed_mm_s', 80.0)
        p('close_force_n', 1.5)
        p('hold_force_n', 0.8)
        p('open_force_n', 2.0)
        p('force_ramp_s', 0.3)
        p('rate_hz', 200.0)
        g = lambda name: self.get_parameter(name).value
        self.g = g

        try:
            self.bus = can.interface.Bus(channel=str(g('can_port')), interface='socketcan')
        except Exception as e:
            self.get_logger().error(f'无法打开 CAN {g("can_port")}: {e}')
            raise

        self.mode = 'IDLE'
        self.goal_um = None
        self.virtual_um = None
        self.last_sent_um = None
        self.force_n = 0.0
        self.t_mode = 0.0
        self.fb_um = None
        self._open_warned = False

        self.create_subscription(JointState, 'control/joint_states', self.cb_cmd, 10)
        self.create_subscription(JointState, 'feedback/joint_states', self.cb_fb, 10)
        self.pub_state = self.create_publisher(String, 'gripper_ctrl_state', 10)
        self.create_timer(1.0 / float(g('rate_hz')), self.tick)
        self._check_homing()
        self.get_logger().info('夹爪流式控制就绪（200Hz 0x159，单调目标+力斜坡）')

    def _check_homing(self):
        """读取 0x2A8 反馈的 bit7，提示夹爪是否已回零。"""
        t0 = time.monotonic()
        while time.monotonic() - t0 < 1.5:
            m = self.bus.recv(timeout=0.2)
            if m and m.arbitration_id == 0x2A8:
                if not ((m.data[6] >> 7) & 1):
                    self.get_logger().warn(
                        '夹爪反馈 homing(0x2A8 bit7)=0。部分固件仍可正常开合，'
                        '请先观察实际开合；若完全不动，再运行 '
                        'scripts/gripper_zero.py 并排查手腕航插/驱动板。')
                return
        self.get_logger().warn('1.5s 内未收到夹爪反馈 0x2A8（夹爪可能未上电）')

    def cb_fb(self, msg: JointState):
        """缓存夹爪反馈开度（米 → 微米）。"""
        if 'gripper' in msg.name:
            idx = msg.name.index('gripper')
            if idx < len(msg.position):
                self.fb_um = float(msg.position[idx]) * 1e6

    def cb_cmd(self, msg: JointState):
        """接收新目标开度并选择开/闭方向，忽略小于 0.5mm 的重复命令。"""
        if 'gripper' not in msg.name:
            return
        idx = msg.name.index('gripper')
        width = float(msg.position[idx]) if idx < len(msg.position) else 0.0
        goal = max(0.0, min(width, 0.1)) * 1e6
        if self.goal_um is not None and abs(goal - self.goal_um) < 500:
            return
        self.goal_um = goal
        cur = self.last_sent_um if self.last_sent_um is not None else (
            self.fb_um if self.fb_um is not None else goal)
        self.virtual_um = cur
        self.mode = 'CLOSING' if goal < cur else 'OPENING'
        self.t_mode = time.monotonic()
        self.force_n = 0.3
        self._open_warned = False
        self.get_logger().info(f'夹爪命令 {width:.3f}m → {self.mode}')

    def tick(self):
        """以固定频率推进夹爪状态机并发送 0x159 控制帧、发布状态。"""
        if self.mode == 'IDLE' or self.goal_um is None:
            return
        now = time.monotonic()
        dt = 1.0 / float(self.g('rate_hz'))
        ramp = min(1.0, (now - self.t_mode) / max(1e-3, float(self.g('force_ramp_s'))))

        if self.mode == 'CLOSING':
            self.virtual_um = max(
                self.goal_um,
                self.virtual_um - float(self.g('close_speed_mm_s')) * 1000.0 * dt)
            self.force_n = 0.3 + (float(self.g('close_force_n')) - 0.3) * ramp
            reached = self.fb_um is not None and self.fb_um <= self.goal_um + 3000.0
            near = self.fb_um is not None and self.fb_um <= self.goal_um + 10000.0
            stalled = self.virtual_um <= self.goal_um + 1.0
            if reached or stalled:
                self.mode = 'HOLDING'
                self.t_mode = now
                if reached or near:
                    self.get_logger().info('夹爪闭合到位 → 低力保持')
                else:
                    fbmm = self.fb_um / 1000.0 if self.fb_um is not None else -1.0
                    # 闭合目标为 0 且带力限：如果两指间有物体，反馈停在物体宽度
                    # 是正确的“夹到即停”。空夹时若完全不动，再检查回零/堵转。
                    self.get_logger().info(
                        f'闭合力限触发：反馈停在 {fbmm:.1f}mm '
                        '（指间有物体属正常；空夹仍不动请检查回零/堵转）')
        elif self.mode == 'HOLDING':
            self.virtual_um = self.goal_um
            self.force_n = float(self.g('hold_force_n'))
        elif self.mode == 'OPENING':
            self.virtual_um = min(
                self.goal_um,
                self.virtual_um + float(self.g('open_speed_mm_s')) * 1000.0 * dt)
            self.force_n = 0.3 + (float(self.g('open_force_n')) - 0.3) * ramp
            if self.fb_um is not None and self.fb_um >= self.goal_um - 3000.0:
                self.mode = 'SETTLE'
                self.t_mode = now
            elif self.virtual_um >= self.goal_um - 1.0 and now - self.t_mode > 3.0 \
                    and not self._open_warned:
                self._open_warned = True
                if self.fb_um is not None and self.fb_um >= self.goal_um - 10000.0:
                    self.mode = 'SETTLE'
                    self.t_mode = now
                else:
                    fbmm = self.fb_um / 1000.0 if self.fb_um is not None else -1.0
                    self.get_logger().warn(
                        f'张开未跟随（反馈 {fbmm:.1f}mm）：检查回零/CAN/堵转')
        elif self.mode == 'SETTLE':
            self.virtual_um = self.goal_um
            self.force_n = 1.0
            if now - self.t_mode > 0.5:
                self.mode = 'IDLE'
                self.pub_state.publish(String(data='IDLE'))
                self.get_logger().info('夹爪张开到位 → 停流')
                return

        um = int(round(self.virtual_um))
        mn = int(round(self.force_n * 1000.0))
        self.bus.send(can.Message(
            arbitration_id=0x159,
            data=struct.pack('>iHBB', um, mn, 1, 0),
            is_extended_id=False))
        self.last_sent_um = um
        self.pub_state.publish(String(data=f'{self.mode} fb={self.fb_um/1000.0 if self.fb_um is not None else -1:.1f}mm'))

    def destroy_node(self):
        """关闭 SocketCAN 总线并销毁 ROS 节点。"""
        try:
            self.bus.shutdown()
        except Exception:
            pass
        super().destroy_node()


def main(args=None):
    """初始化 ROS 2 并运行 GripperNode。"""
    rclpy.init(args=args)
    node = GripperNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
