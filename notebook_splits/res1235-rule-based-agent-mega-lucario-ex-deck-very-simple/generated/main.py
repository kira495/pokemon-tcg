"""
Kaggle submission entrypoint.

実際の戦略ロジックは agent.py に置く。
Kaggle / cabt 側は main.py から agent 関数を読むので、
ここでは agent.py の agent を再 export するだけ。
"""

from agent import agent

__all__ = ["agent"]