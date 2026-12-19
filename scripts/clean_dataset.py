import argparse
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIR = PROJECT_ROOT / "data" / "trie_episode"
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def get_md5(filepath: Path) -> str:
  hasher = hashlib.md5()
  with open(filepath, "rb") as f:
    for chunk in iter(lambda: f.read(8192), b""):
      hasher.update(chunk)
  return hasher.hexdigest()


def compute_dhash(image_path: Path) -> int:
  with Image.open(image_path) as img:
    gray = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    pixels = np.asarray(gray, dtype=np.int16)

  diff = pixels[:, :-1] < pixels[:, 1:]
  hash_int = 0
  for bit in diff.flatten():
    hash_int = (hash_int << 1) | int(bit)
  return hash_int


def hamming_distance(h1: int, h2: int) -> int:
  return (h1 ^ h2).bit_count()


def deduplicate_folder(folder: Path, window_size: int, max_distance: int) -> None:
  files = sorted([
      f
      for f in folder.iterdir()
      if f.is_file() and f.suffix.lower() in VALID_EXTENSIONS
  ])
  if not files:
    print(f"[{folder.name}] Aucune image.")
    return

  seen_md5: set[str] = set()
  unique_files: list[Path] = []
  exact_dups = 0

  for f in files:
    digest = get_md5(f)
    if digest in seen_md5:
      f.unlink()
      exact_dups += 1
    else:
      seen_md5.add(digest)
      unique_files.append(f)

  hashes = [compute_dhash(f) for f in unique_files]
  kept_indices: list[int] = []
  near_dups = 0

  for idx, (filepath, h_curr) in enumerate(zip(unique_files, hashes)):
    is_dup = False
    for prev_idx in reversed(kept_indices):
      if idx - prev_idx > window_size:
        break
      if hamming_distance(h_curr, hashes[prev_idx]) <= max_distance:
        filepath.unlink()
        near_dups += 1
        is_dup = True
        break
    if not is_dup:
      kept_indices.append(idx)

  print(
      f"[{folder.name}] Départ: {len(files)} | MD5: -{exact_dups} |"
      f" dHash: -{near_dups} -> Conservées: {len(kept_indices)}"
  )


def main() -> None:
  parser = argparse.ArgumentParser(
      description="Supprime les doublons exacts et quasi-doublons."
  )
  parser.add_argument(
      "target",
      nargs="?",
      type=Path,
      default=DEFAULT_DIR,
      help="Dossier à nettoyer (défaut: data/trie_episode)",
  )
  parser.add_argument("--window", type=int, default=5)
  parser.add_argument("--max-distance", type=int, default=4)
  args = parser.parse_args()

  target = (
      args.target if args.target.is_absolute() else PROJECT_ROOT / args.target
  )
  if not target.exists():
    print(f"Dossier introuvable : {target}")
    return

  subdirs = sorted(p for p in target.iterdir() if p.is_dir())
  if subdirs:
    for subdir in subdirs:
      deduplicate_folder(subdir, args.window, args.max_distance)
  else:
    deduplicate_folder(target, args.window, args.max_distance)


if __name__ == "__main__":
  main()