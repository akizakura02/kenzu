"""STS3215（Waveshare バスサーボドライバ経由）の ID 設定と中心出し。

  pip install feetech-servo-sdk pyserial
  python servo_setup.py scan                      # つながっているサーボを探す（ID と現在位置）
  python servo_setup.py setid 1 5                 # ID 1 のサーボを ID 5 に変える（1 個だけつないで行う）
  python servo_setup.py center 5                  # ID 5 を中心（2048）へ動かして保持する
  python servo_setup.py center all                # 見つかったサーボを全部中心へ
  python servo_setup.py setmid all                # 組み上げたあと、いまの姿勢を全関節の 0 点（2048）として書き込む
  python servo_setup.py read                      # 全サーボの現在位置を読み続ける（Ctrl+C で終了）
  python servo_setup.py free all                  # 力を抜く（手で動かせるようにする）

  --port でポートを指定（既定: Linux /dev/ttyACM0、Windows は COM3 など）

ID の割り当て（URDF の関節の順）:
  左前 FL: 外転 1・股 2・ひざ 3 / 右前 FR: 4・5・6 / 左後 RL: 7・8・9 / 右後 RR: 10・11・12
"""
import argparse
import sys
import time

from scservo_sdk import COMM_SUCCESS, PacketHandler, PortHandler

# STS3215 のメモリ表
ADDR_ID = 5
ADDR_TORQUE = 40
ADDR_ACC = 41
ADDR_GOAL = 42
ADDR_SPEED = 46
ADDR_LOCK = 55
ADDR_POS = 56
CENTER = 2048
NAMES = {1: "FL 外転", 2: "FL 股", 3: "FL ひざ", 4: "FR 外転", 5: "FR 股", 6: "FR ひざ",
         7: "RL 外転", 8: "RL 股", 9: "RL ひざ", 10: "RR 外転", 11: "RR 股", 12: "RR ひざ"}


def open_bus(port_name, baud):
    port = PortHandler(port_name)
    if not port.openPort():
        sys.exit(f"{port_name} を開けません（ポート名・USB ケーブル・ドライバの切り替えジャンパーを確認）")
    port.setBaudRate(baud)
    return port, PacketHandler(0)


def check(pk, res, err, what):
    if res != COMM_SUCCESS:
        raise RuntimeError(f"{what}: {pk.getTxRxResult(res)}")
    if err:
        print(f"  注意 {what}: {pk.getRxPacketError(err)}")


def scan(port, pk, ids=range(0, 21)):
    found = []
    for i in ids:
        _, res, _ = pk.ping(port, i)
        if res == COMM_SUCCESS:
            pos, res, _ = pk.read2ByteTxRx(port, i, ADDR_POS)
            found.append(i)
            print(f"  ID {i:2d} {NAMES.get(i, ''):8s} 位置 {pos if res == COMM_SUCCESS else '?'}")
    if not found:
        print("  サーボが見つかりません（12V の電源・配線・ボーレート 1Mbps を確認）")
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["scan", "setid", "center", "setmid", "read", "free"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--port", default="COM3" if sys.platform.startswith("win") else "/dev/ttyACM0")
    ap.add_argument("--baud", type=int, default=1_000_000)
    a = ap.parse_args()
    port, pk = open_bus(a.port, a.baud)
    try:
        if a.cmd == "scan":
            scan(port, pk)
        elif a.cmd == "setid":
            old, new = int(a.args[0]), int(a.args[1])
            found = scan(port, pk)
            if len(found) != 1:
                sys.exit("ID を変えるときは、サーボを 1 個だけつないでください")
            check(pk, *pk.write1ByteTxRx(port, old, ADDR_LOCK, 0), "書き込み許可")
            check(pk, *pk.write1ByteTxRx(port, old, ADDR_ID, new), "ID の書き込み")
            time.sleep(0.05)
            check(pk, *pk.write1ByteTxRx(port, new, ADDR_LOCK, 1), "書き込み禁止に戻す")
            print(f"ID {old} → {new}（{NAMES.get(new, '')}）。サーボに ID を書いたテープを貼っておきましょう")
            scan(port, pk)
        elif a.cmd in ("center", "free"):
            ids = scan(port, pk) if a.args == ["all"] else [int(x) for x in a.args]
            for i in ids:
                if a.cmd == "free":
                    check(pk, *pk.write1ByteTxRx(port, i, ADDR_TORQUE, 0), f"ID {i} 脱力")
                    continue
                check(pk, *pk.write1ByteTxRx(port, i, ADDR_ACC, 20), f"ID {i} 加速度")
                check(pk, *pk.write2ByteTxRx(port, i, ADDR_SPEED, 600), f"ID {i} 速さ")
                check(pk, *pk.write1ByteTxRx(port, i, ADDR_TORQUE, 1), f"ID {i} 力を入れる")
                check(pk, *pk.write2ByteTxRx(port, i, ADDR_GOAL, CENTER), f"ID {i} 中心へ")
            if a.cmd == "center":
                time.sleep(1.5)
                print("中心（2048）で保持中:")
                scan(port, pk)
        elif a.cmd == "setmid":
            # アドレス 40 に 128 を書くと、その時点の位置が 2048 になる（サーボ本体に保存される）
            ids = scan(port, pk) if a.args == ["all"] else [int(x) for x in a.args]
            print("いまの姿勢を 0 点にします。脚をまっすぐ下へ伸ばし（外転 0°・股 0°・ひざ 0°）、動かないように支えてください")
            if not ids or input("よければ y を入力: ").strip().lower() != "y":
                sys.exit("中止しました")
            for i in ids:
                check(pk, *pk.write1ByteTxRx(port, i, ADDR_TORQUE, 0), f"ID {i} 脱力")
                check(pk, *pk.write1ByteTxRx(port, i, ADDR_TORQUE, 128), f"ID {i} 0 点の書き込み")
                time.sleep(0.1)
            print("書き込みました。全部が 2048 前後になっていれば成功です:")
            scan(port, pk)
        elif a.cmd == "read":
            ids = scan(port, pk)
            print("現在位置（Ctrl+C で終了）")
            while True:
                vals = []
                for i in ids:
                    pos, res, _ = pk.read2ByteTxRx(port, i, ADDR_POS)
                    vals.append(f"{i}:{pos if res == COMM_SUCCESS else '?':>4}")
                print("  ".join(vals), end="\r")
                time.sleep(0.1)
    except KeyboardInterrupt:
        print()
    finally:
        port.closePort()


if __name__ == "__main__":
    main()
