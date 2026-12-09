# -*- coding: utf-8 -*-
"""下载 LendingClub 2007–2011 原始数据（LoanStats3a.csv，约 42MB）。

数据来源：LendingClub 官方公开的贷款级数据集，此处使用 GitHub 公开镜像以便直接复现。
文件首行为免责声明、末尾两行为统计脚注，data.py 读取时会自动跳过。
"""
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C

URLS = [
    "https://raw.githubusercontent.com/MakaravaPy/LoanStats3a.csv/master/LoanStats3a.csv",
]
MIN_BYTES = 30 * 1024 * 1024


def main():
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    if C.RAW.exists() and C.RAW.stat().st_size > MIN_BYTES:
        print(f"已存在：{C.RAW}（{C.RAW.stat().st_size/1e6:.1f} MB），跳过下载")
        return

    for url in URLS:
        try:
            print(f"下载中：{url}")
            with urllib.request.urlopen(url, timeout=120) as r, open(C.RAW, "wb") as f:
                f.write(r.read())
            size = C.RAW.stat().st_size
            if size < MIN_BYTES:
                raise RuntimeError(f"文件过小（{size/1e6:.1f} MB），可能下载不完整")
            print(f"完成：{C.RAW}（{size/1e6:.1f} MB）")
            return
        except Exception as e:
            print(f"  失败：{e}")
    raise SystemExit("所有镜像均下载失败。请手动下载 LoanStats3a.csv 并放到 data/ 目录下。")


if __name__ == "__main__":
    main()
