"""テスト用の小さなプロジェクト（複数のモジュールに分けた例）

台の板 plate の上にモーター motor を置き、その上で腕 arm が y 軸まわりに回る。
左右の金具 bracket_L / bracket_R（反転）、強度を見るための片持ちばり beam。
"""
from mini.base import project          # noqa: F401
from mini import parts, layout, fem    # noqa: F401
