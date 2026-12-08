"""Treino da v0 (porte das células 02, 05, 07, 09 e 11 do notebook original)."""

from pathlib import Path

import keras
import numpy as np
from sklearn.model_selection import train_test_split

from segdoc.augment import augment_interleaved, build_transform
from segdoc.data import load_set
from segdoc.evaluate import confusion_matrix, global_metrics
from segdoc.losses import build_metrics, weighted_dice_loss
from segdoc.model import build_unet


def _names(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.glob("*.jpg"))


def load_v0_data(cfg: dict, dataset_dir, seed: int) -> dict:
    """Treino, validação e teste exatamente como no original."""
    base = Path(dataset_dir) / f"{cfg['num_classes']}classes"
    n, size = cfg["num_classes"], cfg["image_size"]

    train_dir, test_dir = base / "Training", base / "Test"
    X, Y = load_set(train_dir / "images", train_dir / "masks", _names(train_dir / "images"), n, size)
    if cfg["augmentation"]:
        X, Y = augment_interleaved(X, Y, build_transform(seed))
    X = X.astype("float32")

    idx_train, idx_val = train_test_split(
        np.arange(len(X)), test_size=cfg["val_fraction"], random_state=seed
    )
    X_test, Y_test = load_set(test_dir / "images", test_dir / "masks", _names(test_dir / "images"), n, size)

    return {
        "X_train": X[idx_train], "Y_train": Y[idx_train],
        "X_val": X[idx_val], "Y_val": Y[idx_val],
        "X_test": X_test, "Y_test": Y_test,
    }


def build_model(cfg: dict) -> keras.Model:
    size = cfg["image_size"]
    model = build_unet(cfg["num_classes"], (size, size, 1), init_seed=cfg["init_seed"])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=cfg["learning_rate"]),
        loss=weighted_dice_loss(cfg["class_weights"]),
        metrics=build_metrics(cfg["num_classes"]),
    )
    return model


def build_callbacks(cfg: dict, weights_path: Path, history_path: Path) -> list:
    plateau = cfg["lr_plateau"]
    return [
        keras.callbacks.ModelCheckpoint(
            str(weights_path), monitor="val_loss", mode="min",
            save_best_only=True, save_weights_only=True,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=cfg["early_stopping_patience"], restore_best_weights=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=plateau["factor"],
            patience=plateau["patience"], min_lr=plateau["min_lr"],
        ),
        keras.callbacks.CSVLogger(str(history_path)),
    ]


def _test(model: keras.Model, data: dict, cfg: dict) -> dict:
    probs = model.predict(data["X_test"], batch_size=cfg["batch_size"], verbose=0)
    metrics = global_metrics(data["Y_test"], probs, cfg["class_weights"])
    metrics["confusion_matrix"] = confusion_matrix(
        data["Y_test"], probs.argmax(axis=-1), cfg["num_classes"]
    ).tolist()
    return metrics


def run_experiment(cfg: dict, dataset_dir, seed: int, run_dir, verbose: int = 2) -> dict:
    """Treina uma execução e devolve os resultados. Grava pesos e histórico em run_dir."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    keras.utils.set_random_seed(seed)

    data = load_v0_data(cfg, dataset_dir, seed)
    model = build_model(cfg)
    weights_path = run_dir / "best.weights.h5"

    history = model.fit(
        data["X_train"], data["Y_train"],
        batch_size=cfg["batch_size"], epochs=cfg["epochs"],
        validation_data=(data["X_val"], data["Y_val"]),
        callbacks=build_callbacks(cfg, weights_path, run_dir / "history.csv"),
        shuffle=True, verbose=verbose,
    ).history

    best = int(np.argmin(history["val_loss"]))
    results = {
        "config": cfg["name"],
        "seed": seed,
        "epochs_run": len(history["loss"]),
        "best_epoch": best + 1,
        "val": {
            k.removeprefix("val_").replace("dice_coef", "dice"): float(v[best])
            for k, v in history.items() if k.startswith("val_")
        },
        "test_final_model": _test(model, data, cfg),
    }
    model.load_weights(weights_path)
    results["test_best_checkpoint"] = _test(model, data, cfg)
    return results