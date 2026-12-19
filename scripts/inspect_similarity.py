from pathlib import Path
import numpy as np
from PIL import Image

# --- CONFIGURATION ---
TARGET_DIR = Path("data/trie_episode")
WINDOW_SIZE = 5  # Nombre d'images conservées précédentes vérifiées
MAX_DISTANCE = 4  # Seuil de distance de Hamming (0 à 64)
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def compute_dhash(image_path: Path) -> int:
    """Calcule un dHash 64 bits à partir d'une image."""
    with Image.open(image_path) as img:
        gray = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
        pixels = np.asarray(gray, dtype=np.int16)

    diff = pixels[:, :-1] < pixels[:, 1:]
    bits = diff.flatten()
    hash_int = 0
    for bit in bits:
        hash_int = (hash_int << 1) | int(bit)
    return hash_int


def hamming_distance(h1: int, h2: int) -> int:
    """Retourne le nombre de bits différents entre deux hashes 64 bits."""
    return (h1 ^ h2).bit_count()


def main() -> None:
    if not TARGET_DIR.exists():
        print(f"Dossier introuvable : {TARGET_DIR.resolve()}")
        return

    files = sorted(
        [f for f in TARGET_DIR.iterdir() if f.is_file() and f.suffix.lower() in VALID_EXTENSIONS]
    )
    if not files:
        print("Aucune image trouvée.")
        return

    hashes = [(f, compute_dhash(f)) for f in files]

    kept_indices: list[int] = []
    rejected_pairs: list[tuple[int, float, str, str]] = []

    for idx, (file_curr, hash_curr) in enumerate(hashes):
        is_near_duplicate = False

        # Compare uniquement aux images déjà conservées dans la fenêtre récente
        for prev_idx in reversed(kept_indices):
            if idx - prev_idx > WINDOW_SIZE:
                break
            _, hash_prev = hashes[prev_idx]
            dist = hamming_distance(hash_curr, hash_prev)
            if dist <= MAX_DISTANCE:
                similarity = (64 - dist) / 64 * 100
                rejected_pairs.append((dist, similarity, files[prev_idx].name, file_curr.name))
                is_near_duplicate = True
                break

        if not is_near_duplicate:
            kept_indices.append(idx)

    total = len(hashes)
    kept_count = len(kept_indices)
    rejected_count = total - kept_count
    kept_pct = (kept_count / total) * 100
    rejected_pct = (rejected_count / total) * 100

    rejected_pairs.sort(key=lambda item: item[0])

    print(f"Dossier : {TARGET_DIR}")
    print(f"Paramètres : WINDOW_SIZE={WINDOW_SIZE}, MAX_DISTANCE={MAX_DISTANCE}")
    print("-" * 55)
    print(f"Images analysées            : {total}")
    print(f"Images conservées (diff.)   : {kept_count} ({kept_pct:.1f}%)")
    print(f"Images écartées (similaires): {rejected_count} ({rejected_pct:.1f}%)")
    print("-" * 55)

    for dist, similarity, kept_name, rej_name in rejected_pairs[:20]:
        print(f"dist={dist:2d} (~{similarity:5.1f}%) | gardée: {kept_name}  -> écartée: {rej_name}")


if __name__ == "__main__":
    main()