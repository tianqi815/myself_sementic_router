import argparse
from pathlib import Path


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    default_out_dir = base_dir / "local_model" / "all-MiniLM-L6-v2"
    parser = argparse.ArgumentParser(description="离线下载 HuggingFace 模型到本地目录")
    parser.add_argument(
        "--repo-id",
        type=str,
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="HuggingFace 仓库 ID",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(default_out_dir),
        help="本地输出目录（默认在 local_model 下）",
    )
    args = parser.parse_args()

    try:
        from huggingface_hub import snapshot_download
    except Exception as exc:
        raise SystemExit(
            "缺少 huggingface_hub，请先安装：pip install huggingface_hub"
        ) from exc

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # local_dir_use_symlinks=False: Windows 下更稳，直接落盘
    snapshot_download(
        repo_id=args.repo_id,
        local_dir=str(out_dir),
        local_dir_use_symlinks=False,
    )

    print(f"download_ok: repo_id={args.repo_id} -> {out_dir.resolve()}")


if __name__ == "__main__":
    main()
