"""从公开 GitHub 仓库下载中国气象站点逐日观测原始 CSV。

数据源：Youcout/weather_prediction -> datasets/weather.csv
原始记录：2013-01-01 至 2017-12-31，北京/上海/重庆 58 个站点逐日观测。
使用 GitHub Contents API（避免 raw.githubusercontent.com 在部分网络下 TLS 握手失败）。

用法：
    python scripts/download_dataset.py
"""
import argparse
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "raw" / "weather_raw.csv"
API = "https://api.github.com/repos/Youcout/weather_prediction/contents/datasets/weather.csv?ref=master"

SOURCE = {
    "repository": "https://github.com/Youcout/weather_prediction",
    "file": "datasets/weather.csv",
    "raw_api": API,
    "description": "2013-2017 北京/上海/重庆 58 个站点逐日地面气象观测",
    "license_note": "公开 GitHub 数据集；本项目仅用于学习与实验演示，引用请标注原仓库",
}


def download(out_path=RAW_PATH):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(API, headers={
        "Accept": "application/vnd.github.raw+json",
        "User-Agent": "weather-kg-agent/1.0",
    })
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    # 防御：确认拿到的是 CSV 而不是 GitHub 错误 JSON
    if not data.startswith(b"date,station,"):
        raise RuntimeError(f"下载内容异常，前 120 字节：{data[:120]!r}")
    out_path.write_bytes(data)
    return {"path": str(out_path), "bytes": len(data), "source": SOURCE}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(RAW_PATH))
    args = parser.parse_args()
    print(json.dumps(download(Path(args.out)), ensure_ascii=False, indent=2))
