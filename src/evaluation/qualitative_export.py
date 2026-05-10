"""从 evaluation 输出中导出定性分析样例。

本模块只创建轻量 JSON 导出，便于后续人工查看成功、失败、边界和拒答案例。
本模块不运行模型，也不计算定量指标。
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

from src.utils.io import write_json


def export_qualitative_cases(prediction_records: Sequence[dict], output_path: Path, limit: int = 20) -> Path:
    """导出少量 prediction records，用于人工定性分析。

    参数：
        prediction_records: evaluation runner 生成的 prediction 记录。
        output_path: JSON 输出路径。
        limit: 最多导出的记录数量。

    返回：
        输出路径，便于调用方继续引用。
    """
    selected_records = list(prediction_records)[:limit]
    write_json(output_path, selected_records)
    return output_path
