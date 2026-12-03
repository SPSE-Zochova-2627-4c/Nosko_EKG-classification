"""Porovnanie architektúr Modelu B: 1D ResNet vs. InceptionTime (issue #24).

Experiment PO záverečnom teste (#22) – porovnáva sa IBA na validation, test množina sa
nepoužíva a finálny Model B (clf_v1) sa nemení, nech porovnanie dopadne akokoľvek.

Férovosť:
    rovnaké splity, preprocessing, pos_weight, optimalizátor, scheduler, early stopping a max.
    počet epoch (configs/classifier.yaml vs. configs/classifier_inception.yaml – líši sa iba
    model), rovnaká hlava siete, 3 seedy pre každú architektúru (42, 1, 2).
Metriky na validation (tá istá množina slúžila aj na early stopping – obe architektúry rovnako):
    AUROC, AUPRC po labeloch a macro (bez prahu),
    F1 pri prahu max-F1 zvolenom na validation (optimistické, ako #17),
    F1 z krížovej validácie prahu po pacientoch (#17 – prah sa volí na 4/5, meria na 1/5),
    počet parametrov, čas inferencie na CPU (1 vlákno, dávka 1 – ako pipeline #19).

Spustenie:  uv run ekg-compare-arch
Výstupy:    docs/vysledky/architektury/
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ekg import contract, paths

LABELS = list(contract.LABELS)
RUNS = {
    "1D ResNet": ("clf_v1", "clf_v1_s1", "clf_v1_s2"),
    "InceptionTime": ("clf_inception", "clf_inception_s1", "clf_inception_s2"),
}
TIMING_RECORDS = 200


def results_dir() -> Path:
    return paths.PROJECT_ROOT / "docs" / "vysledky" / "architektury"


def load_classifier(path: Path):
    """Načíta klasifikátor podľa typu v checkpointe (ResNet alebo InceptionTime)."""
    import torch

    from ekg.models.classifier import MODEL_TYPE as RESNET
    from ekg.models.classifier import ResNet1dClassifier
    from ekg.models.inception import MODEL_TYPE as INCEPTION
    from ekg.models.inception import InceptionTime1d

    kind = torch.load(Path(path), map_location="cpu", weights_only=True)["model_type"]
    classes = {RESNET: ResNet1dClassifier, INCEPTION: InceptionTime1d}
    if kind not in classes:
        raise ValueError(f"Neznámy typ klasifikátora {kind!r}")
    return classes[kind].load(path)


def run_metrics(targets: np.ndarray, probs: np.ndarray, groups: np.ndarray) -> dict:
    """Všetky metriky jedného behu na validation."""
    from ekg import label_thresholds as lt
    from ekg.training.train_classifier import classification_metrics

    m = classification_metrics(targets, probs)
    cal = lt.calibrate(targets, probs, n_bootstrap=0)
    cv = lt.cross_validated_f1(targets, probs, groups)
    out = {"macro AUROC": m["val_macro_auroc"], "macro AUPRC": m["val_macro_auprc"]}
    for name in LABELS:
        out[f"AUROC {name}"] = m[f"auroc_{name}"]
        out[f"AUPRC {name}"] = m[f"auprc_{name}"]
        out[f"F1 {name}"] = cal[name]["validation_metrics"]["F1"]
        out[f"F1cv {name}"] = cv[name]["f1_cv"]
    out["macro F1"] = float(np.mean([out[f"F1 {n}"] for n in LABELS]))
    out["macro F1cv"] = float(np.mean([out[f"F1cv {n}"] for n in LABELS]))
    return out


def cpu_ms_per_record(model, signals: np.ndarray) -> float:
    """Medián času jedného záznamu na CPU v 1 vlákne (ako Pipeline.scores)."""
    import torch

    model = model.cpu().eval()
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        times = []
        with torch.no_grad():
            model(torch.from_numpy(signals[:1]))  # zahriatie
            for x in signals:
                t0 = time.perf_counter()
                model(torch.from_numpy(x[None]))
                times.append(time.perf_counter() - t0)
    finally:
        torch.set_num_threads(threads)
    return float(np.median(times) * 1000)


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    """Priemer ± SD cez seedy pre každú architektúru a rozdiel Inception − ResNet."""
    numeric = runs.drop(columns=["beh", "seed", "najlepšia epocha"]).groupby("architektúra")
    mean, sd = numeric.mean().T, numeric.std(ddof=1).T
    table = pd.DataFrame(
        {
            "1D ResNet": mean["1D ResNet"],
            "1D ResNet SD": sd["1D ResNet"],
            "InceptionTime": mean["InceptionTime"],
            "InceptionTime SD": sd["InceptionTime"],
        }
    )
    table["rozdiel (Inc − Res)"] = table["InceptionTime"] - table["1D ResNet"]
    table.index.name = "metrika"
    return table


def main(argv: list[str] | None = None) -> int:
    """Príkazový riadok ekg-compare-arch: porovná architektúry na validation."""
    import json as _json

    from ekg.data.dataset import make_loader
    from ekg.training.common import pick_device
    from ekg.training.train_classifier import predict

    parser = argparse.ArgumentParser(description="1D ResNet vs. InceptionTime na validation.")
    parser.parse_args(argv)
    missing = [r for runs in RUNS.values() for r in runs
               if not (paths.CHECKPOINT_DIR / r / "best.pt").exists()]  # fmt: skip
    if missing:
        print(f"Chýbajú checkpointy: {missing} – natrénuj ich (docs/architektury.md).")
        return 1

    device = pick_device()
    loader = make_loader("val", "classifier", batch_size=256)  # iba validation
    groups = loader.dataset.patient_ids
    timing = np.stack([loader.dataset[i]["signal"].numpy() for i in range(TIMING_RECORDS)])
    rows = []
    for arch, runs in RUNS.items():
        for run in runs:
            model, ckpt = load_classifier(paths.CHECKPOINT_DIR / run / "best.pt")
            model.to(device)
            probs, targets = predict(model, loader, device, amp=False)
            report = _json.loads((paths.OUTPUT_DIR / run / "report.json").read_text("utf-8"))
            rows.append(
                {
                    "architektúra": arch,
                    "beh": run,
                    "seed": ckpt["extra"].get("seed"),
                    "najlepšia epocha": ckpt["extra"].get("epoch"),
                    "parametre": model.n_parameters(),
                    "tréning (min)": report.get("train_minutes_this_session"),
                    "epoch spolu": report.get("epochs_run"),
                    "CPU ms / záznam": cpu_ms_per_record(model, timing),
                    **run_metrics(targets, probs, groups),
                }
            )
            print(f"{run}: macro AUROC {rows[-1]['macro AUROC']:.4f}, "
                  f"macro F1cv {rows[-1]['macro F1cv']:.4f}")  # fmt: skip

    runs = pd.DataFrame(rows)
    table = summarize(runs)
    out = results_dir()
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / "behy.csv", index=False, float_format="%.4f")
    table.to_csv(out / "suhrn.csv", float_format="%.4f")
    (out / "report.json").write_text(
        json.dumps(
            {
                "split": "val/classifier",
                "n_records": int(len(groups)),
                "runs": {k: list(v) for k, v in RUNS.items()},
                "note": "Experiment po teste (#22): iba validation, finálny Model B sa nemení.",
                "timing": f"CPU, 1 vlákno, dávka 1, medián z {TIMING_RECORDS} záznamov",
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(table.round(4).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
