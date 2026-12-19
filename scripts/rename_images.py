from pathlib import Path
import re

DATASET_DIR = Path(__file__).resolve().parent.parent / "data" / "datasetPonyCNN"
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

def get_next_index(folder: Path, prefix: str) -> int:
  pattern = re.compile(rf"^{re.escape(prefix)}_(\d+)$")
  max_num = 0
  for f in folder.iterdir():
    if f.is_file() and f.suffix.lower() in VALID_EXTENSIONS:
      m = pattern.match(f.stem)
      if m:
        max_num = max(max_num, int(m.group(1)))
  return max_num + 1

def rename_class_folder(class_dir: Path) -> None:
  prefix = class_dir.name.lower().replace(" ", "_")
  already_named = re.compile(rf"^{re.escape(prefix)}_\d+$")

  files = sorted([
      f
      for f in class_dir.iterdir()
      if f.is_file()
      and f.suffix.lower() in VALID_EXTENSIONS
      and not already_named.match(f.stem)
  ])
  if not files:
    print(f"[{class_dir.name}] Rien à renommer.")
    return

  start = get_next_index(class_dir, prefix)

  # Passe 1 : noms temporaires pour éviter tout conflit
  temp_files: list[Path] = []
  for i, f in enumerate(files):
    tmp_path = class_dir / f"__tmp_{i:05d}{f.suffix.lower()}"
    f.rename(tmp_path)
    temp_files.append(tmp_path)

  # Passe 2 : numérotation incrémentale
  for i, tmp_f in enumerate(temp_files, start=start):
    ext = ".jpg" if tmp_f.suffix == ".jpeg" else tmp_f.suffix
    final_path = class_dir / f"{prefix}_{i:04d}{ext}"
    tmp_f.rename(final_path)

  print(
      f"[{class_dir.name}] +{len(files)} renommées"
      f" ({prefix}_{start:04d}..{prefix}_{start + len(files) - 1:04d})"
  )

def main() -> None:
  if not DATASET_DIR.exists():
    print(f"Dossier introuvable : {DATASET_DIR}")
    return

  for class_dir in sorted(p for p in DATASET_DIR.iterdir() if p.is_dir()):
    rename_class_folder(class_dir)

if __name__ == "__main__":
  main()