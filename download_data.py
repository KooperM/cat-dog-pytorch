import subprocess
from pathlib import Path

URL = "https://github.com/laxmimerit/dog-cat-full-dataset.git"
DEST = Path(__file__).resolve().parent / "dog-cat-full-dataset"


def main():
    if not DEST.exists():
        subprocess.run(["git", "clone", "--depth", "1", URL, str(DEST)], check=True)
    for split in ("train", "test"):
        folder = DEST / "data" / split
        if not folder.is_dir():
            raise SystemExit(f"Missing {folder}. Check your local dataset folder.")
    print(f"Dataset ready in {DEST / 'data'}")


if __name__ == "__main__":
    main()
