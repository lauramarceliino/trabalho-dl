
import numpy as np
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold

# ==================================================
# CAMINHOS
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "data_dr24" / "dataset.npz"
OUTPUT_DIR = ROOT / "data" / "splits"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==================================================
# CARREGAMENTO
# ==================================================

data = np.load(DATA_PATH)

g = data["g"]
l = data["l"]
y = data["y"]
kepid = data["kepid"]

# ==================================================
# VALIDAÇÃO
# ==================================================

assert len(g) == len(l) == len(y) == len(kepid)
assert np.isfinite(g).all()
assert np.isfinite(l).all()
assert np.isin(y, [0, 1]).all()

print("Amostras:", len(y))
print("Estrelas únicas:", len(np.unique(kepid)))

# ==================================================
# DIVISÃO TREINO / VALIDAÇÃO / TESTE
# ==================================================

# 80% desenvolvimento e 20% teste
splitter_test = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_val_idx, test_idx = next(
    splitter_test.split(g, y, groups=kepid)
)

# Dos 80% restantes:
# 75% treinamento e 25% validação
splitter_val = StratifiedGroupKFold(
    n_splits=4,
    shuffle=True,
    random_state=42
)

train_rel, val_rel = next(
    splitter_val.split(
        g[train_val_idx],
        y[train_val_idx],
        groups=kepid[train_val_idx]
    )
)

train_idx = train_val_idx[train_rel]
val_idx = train_val_idx[val_rel]

# ==================================================
# VERIFICAÇÃO DE VAZAMENTO
# ==================================================

train_stars = set(kepid[train_idx])
val_stars = set(kepid[val_idx])
test_stars = set(kepid[test_idx])

assert train_stars.isdisjoint(val_stars)
assert train_stars.isdisjoint(test_stars)
assert val_stars.isdisjoint(test_stars)

# ==================================================
# VERIFICAÇÃO DAS CLASSES
# ==================================================

for name, idx in [
    ("Treinamento", train_idx),
    ("Validação", val_idx),
    ("Teste", test_idx)
]:
    classes = np.unique(y[idx])

    if len(classes) != 2:
        raise ValueError(
            f"{name} não contém as duas classes."
        )

# ==================================================
# SALVAMENTO
# ==================================================

np.savez_compressed(
    OUTPUT_DIR / "splits.npz",
    train_idx=train_idx,
    val_idx=val_idx,
    test_idx=test_idx
)

# ==================================================
# RELATÓRIO
# ==================================================

print("\nDIVISÃO CONCLUÍDA")

for name, idx in [
    ("Treinamento", train_idx),
    ("Validação", val_idx),
    ("Teste", test_idx)
]:
    print(f"\n{name}")
    print("Amostras:", len(idx))
    print("PC:", np.sum(y[idx] == 1))
    print("AFP/NTP:", np.sum(y[idx] == 0))
    print("Estrelas:", len(np.unique(kepid[idx])))

print("\nVerificação de vazamento: OK")
print("Arquivo:", OUTPUT_DIR / "splits.npz")