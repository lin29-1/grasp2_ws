#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
Piper 夹爪零点标定（每次夹爪/机械臂断电重启后必跑一次）
=============================================================================
【为什么】夹爪固件的位置指令以"零点"为基准。多数固件在未回零时会忽略开度指令，
表现为执行流程照常走完、gripper_node 日志看似正常，但手指不动、反馈冻结。

注意：不同固件版本的 0x2A8 bit7 行为不完全一致。判断是否可用请同时看：
  1) 发 set_zero 后是否收到 0x476 byte0=0x75/byte1=1；
  2) 实际持续开合命令后反馈开度是否跟随。
只要开合跟随，即使 bit7 仍为 0 也可继续使用。

【流程】（piper_sdk calibrate_gripper 官方步骤，只动夹爪不动臂）
  ① 失能夹爪(0x159 status=0) → 手指可自由推动
  ② 用手把两指捏拢到底（贴紧，即机械零位）
  ③ 发 set_zero=0xAE → 固件把当前位置记为零点（bit7 置 1）
  ④ 自动开合测试：张开 60mm → 闭合 0mm，核对反馈跟随
用法: python3 scripts/gripper_zero.py          # 交互全流程
      python3 scripts/gripper_zero.py --check  # 只读状态，不发任何指令
=============================================================================
"""
import argparse
import struct
import sys
import time

import can

ID_CTRL, ID_FB = 0x159, 0x2A8


def send(bus, um=0, mn=0, status=0, zero=0):
    """发送一帧 0x159 夹爪控制帧；开度/力矩单位为 μm / mN。"""
    bus.send(can.Message(arbitration_id=ID_CTRL,
                         data=struct.pack('>iHBB', um, mn, status, zero),
                         is_extended_id=False))


def read_fb(bus, timeout=1.0):
    """读取 0x2A8 夹爪反馈，返回 (开度 mm, 力 N, 状态字节)；超时返回 None。"""
    t0 = time.time()
    while time.time() - t0 < timeout:
        m = bus.recv(timeout=0.2)
        if m and m.arbitration_id == ID_FB:
            um, mn, st, _ = struct.unpack('>ihBB', m.data)
            return um / 1000.0, mn / 1000.0, st   # mm, N, status
    return None


def stream(bus, target_mm, force_n, secs):
    """在指定秒数内以 200Hz 连续下发固定开度/力矩命令。"""
    t0 = time.time()
    while time.time() - t0 < secs:
        send(bus, int(target_mm * 1000), int(force_n * 1000), 1, 0)
        time.sleep(0.005)


def wait_width(bus, pred, timeout, target_mm, force_n):
    """边流式下发边等反馈到位。"""
    t0 = time.time()
    while time.time() - t0 < timeout:
        send(bus, int(target_mm * 1000), int(force_n * 1000), 1, 0)
        fb = read_fb(bus, 0.05)
        if fb and pred(fb[0]):
            return fb
        time.sleep(0.005)
    return None


def main():
    """交互式夹爪零点标定与开合自检流程（支持 --check 只读模式）。"""
    ap = argparse.ArgumentParser()
    ap.add_argument('--can', default='can0')
    ap.add_argument('--check', action='store_true', help='只读状态')
    args = ap.parse_args()
    bus = can.interface.Bus(channel=args.can, interface='socketcan')
    fb = read_fb(bus)
    if fb is None:
        print('收不到 0x2A8 夹爪反馈：检查 CAN/上电'); sys.exit(1)
    w, f, st = fb
    print(f'当前: 开度 {w:.2f}mm  力 {f:.2f}N  使能={(st>>6)&1}  已回零={(st>>7)&1}')
    if args.check:
        if not (st >> 7) & 1:
            print('→ homing=0：请跑全流程并做开合自测；以实际开合是否跟随为准')
        bus.shutdown(); return
    if (st >> 7) & 1:
        print('零点已存在。仍要重标？(y/N) ', end='')
        if input().strip().lower() != 'y':
            bus.shutdown(); return

    print('① 失能夹爪…')
    for _ in range(20):
        send(bus, status=0); time.sleep(0.01)
    input('② 请用手把夹爪两指捏拢到底（贴紧），完成后回车 > ')
    print('③ 写入零点 set_zero=0xAE …')
    ack_476 = False
    homing_2a8 = False
    for _ in range(10):
        send(bus, zero=0xAE)
        t_end = time.monotonic() + 0.35
        while time.monotonic() < t_end:
            m = bus.recv(timeout=0.03)
            if not m:
                continue
            if m.arbitration_id == 0x476 and len(m.data) >= 2:
                # 0x476 byte0=0x75, byte1=0x01 表示固件接受零点命令。
                ack_476 = (m.data[0] == 0x75 and m.data[1] == 0x01)
            elif m.arbitration_id == 0x2A8:
                _, _, st, _ = struct.unpack('>ihBB', m.data)
                homing_2a8 = bool((st >> 7) & 1)
        if ack_476 or homing_2a8:
            break
        time.sleep(0.08)

    if not ack_476 and not homing_2a8:
        print('✗ 未收到零点命令应答(0x476=7501)，请检查 CAN 通信/固件')
        bus.shutdown(); sys.exit(1)
    if not homing_2a8:
        print('⚠ 固件已应答 0x476=7501，但 0x2A8 的 homing 位仍为 0。')
        print('  继续做开合跟随测试；若开度完全不变，按 README 排查手腕航插/驱动板/编码器。')
    else:
        print('✓ 零点已写入 (homing=1)')

    print('④ 开合测试：先张开 60mm（请松手）…')
    fb = wait_width(bus, lambda w: w >= 58.0, 5.0, 60.0, 2.0)
    if fb is None:
        print('✗ 张开未跟随：反馈开度不变、电机无力。')
        print('  这通常不是软件问题，请断电后检查/重插手腕处航空插头，')
        print('  并用官方示教器单动夹爪；仍无效请联系 AgileX 售后（机械臂本体不受影响）。')
        bus.shutdown(); sys.exit(2)
    print(f'✓ 张开到位 {fb[0]:.1f}mm；闭合 0mm …')
    fb = wait_width(bus, lambda w: w <= 2.0, 5.0, 0.0, 1.5)
    if fb is None:
        print('✗ 闭合未跟随'); bus.shutdown(); sys.exit(1)
    print(f'✓ 闭合到位 {fb[0]:.1f}mm')
    print('收尾：张开到 80mm 待命…')
    wait_width(bus, lambda w: w >= 78.0, 5.0, 80.0, 2.0)
    bus.shutdown()
    print('=== 夹爪零点标定完成，可以正常抓取 ===')


if __name__ == '__main__':
    main()
