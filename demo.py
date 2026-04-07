import argparse
import json
from typing import List

from router_service import DualChannelSemanticRouter


DEFAULT_QUERIES: List[str] = [
    "鋁窗安裝全程要測哪些項目？用什么工具",
    "鋁窗框邊唧膠起後泡的直接原因是什么？",
    "晉海會所籃球場實木地板穀起的時間線",
    "帮我润色这段文字",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="双通道语义路由 demo")
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="单条输入文本；不传则跑内置样例",
    )
    args = parser.parse_args()

    service = DualChannelSemanticRouter()
    queries = [args.text] if args.text else DEFAULT_QUERIES
    results = service.batch_predict(queries)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
