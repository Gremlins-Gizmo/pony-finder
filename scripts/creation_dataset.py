import glob
import os
from pathlib import Path
import shutil
import subprocess

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"

video_path = Path(
    r"D:\Youtube\Chaine youtube\Stock Episode\My Little Pony Saison 1 Episode 4 La pomme au panier.mkv"
)
output_dir = Path(r"D:\Codage & IA\Pony finder\data\trie_episode")


def load_local_env(env_path: Path) -> None:
  if not env_path.is_file():
    return
  try:
    from dotenv import load_dotenv

    load_dotenv(env_path, override=False)
    return
  except ImportError:
    pass

  for raw_line in env_path.read_text(encoding="utf-8").splitlines():
    line = raw_line.strip()
    if not line or line.startswith("#") or "=" not in line:
      continue
    key, value = line.split("=", 1)
    key = key.strip()
    value = value.strip().strip('"').strip("'")
    if key and key not in os.environ:
      os.environ[key] = value


def resolve_ffmpeg() -> str:
  configured = os.environ.get("FFMPEG_PATH", "").strip()
  candidate = configured if configured else "ffmpeg"
  resolved = shutil.which(candidate)
  if resolved is not None:
    return resolved
  path_obj = Path(candidate)
  if path_obj.is_file():
    return str(path_obj.resolve())
  raise FileNotFoundError(
      f"FFmpeg introuvable ({candidate}). Vérifie FFMPEG_PATH dans .env ou"
      " ajoute ffmpeg au PATH."
  )


load_local_env(ENV_FILE)

if not video_path.exists():
  raise FileNotFoundError(f"Vidéo introuvable : {video_path}")

ffmpeg_exe = resolve_ffmpeg()

if output_dir.exists():
  shutil.rmtree(output_dir)
  print(f"Ancien dossier '{output_dir}' supprimé.")

output_dir.mkdir(parents=True, exist_ok=True)
print(f"Dossier de sortie créé : {output_dir}")

print("Début de l'extraction des images à 3 fps...")
subprocess.run(
    [
        ffmpeg_exe,
        "-i",
        str(video_path),
        "-r",
        "3",
        "-q:v",
        "2",
        str(output_dir / "frame_%05d.jpg"),
    ],
    check=True,
)

images = sorted(glob.glob(str(output_dir / "*.jpg")))
print(f"Extraction terminée : {len(images)} images dans {output_dir}")