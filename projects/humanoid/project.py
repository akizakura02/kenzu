"""1.6m ヒューマノイド。部品は hum/ の中に分けて書いてある。

  python -m kenzu build  projects/humanoid/project.py
  python -m kenzu urdf   projects/humanoid/project.py

hum/base.py   プロジェクトの設定と形の小道具        hum/hw.py    市販品の寸法と外形
hum/kit.py    関節の共通の作り（受け板・U・軸受）    hum/leg.py   骨盤・脚      hum/torso.py 胴体・電装・外装
hum/arm.py    腕・グリッパ                          hum/head.py  首・頭        hum/screws.py ねじ・ピン
hum/body.py   全身の配置・姿勢・逆運動学              hum/checks.py 設計計算の検査  hum/robotspec.py URDF / MJCF
hum/notes.py  仮定・注意と組立図                  tools/       シミュレーション・FEM・購入表・図
"""
from hum.base import project              # noqa: F401
from hum import hw, kit, leg, torso, arm, head, screws, body, checks, robotspec, notes, fem     # noqa: F401
