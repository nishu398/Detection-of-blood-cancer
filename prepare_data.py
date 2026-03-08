import os, shutil, argparse, random
from pathlib import Path

def split_data(raw_dir, out_dir, val_ratio=0.15, test_ratio=0.15):
    raw_dir = Path(raw_dir)
    out_dir = Path(out_dir)

    classes = [d.name for d in raw_dir.iterdir() if d.is_dir()]
    assert set(classes) == {"cancer","normal"}, "Expected raw_dir to contain 'cancer' and 'normal' subfolders."

    for split in ["train","val","test"]:
        for cls in classes:
            (out_dir / split / cls).mkdir(parents=True, exist_ok=True)

    for cls in classes:
        files = [p for p in (raw_dir/cls).glob("*") if p.is_file()]
        random.shuffle(files)
        n = len(files)
        n_val = int(n * val_ratio)
        n_test = int(n * test_ratio)
        n_train = n - n_val - n_test
        train_files = files[:n_train]
        val_files   = files[n_train:n_train+n_val]
        test_files  = files[n_train+n_val:]

        for src, split in [(train_files,"train"), (val_files,"val"), (test_files,"test")]:
            for p in src:
                shutil.copy2(p, out_dir / split / cls / p.name)

    print("Done splitting. Dataset structure created at", out_dir)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True, help="dataset/raw with cancer/ and normal/")
    ap.add_argument("--out_dir", required=True, help="dataset target dir")
    ap.add_argument("--val_ratio", type=float, default=0.15)
    ap.add_argument("--test_ratio", type=float, default=0.15)
    args = ap.parse_args()

    split_data(args.raw_dir, args.out_dir, args.val_ratio, args.test_ratio)

if __name__ == "__main__":
    main()
