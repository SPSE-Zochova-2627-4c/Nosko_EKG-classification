"""Testy InceptionTime a porovnania architektúr (issue #24)."""

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from ekg import contract, paths
from ekg.evaluation import architectures as arch
from ekg.models.classifier import ResNet1dClassifier
from ekg.models.inception import InceptionConfig, InceptionTime1d
from ekg.training.train_classifier import build_model

CONFIGS = paths.PROJECT_ROOT / "configs"


def test_shapes_and_interface():
    torch.manual_seed(0)
    model = InceptionTime1d().eval()
    x = torch.randn(3, contract.N_LEADS, contract.N_SAMPLES)
    assert model.features(x).shape == (3, 128, contract.N_SAMPLES)  # plné rozlíšenie
    logits = model(x)
    assert logits.shape == (3, contract.N_LABELS)
    p = model.predict_proba(x)
    assert torch.allclose(p, torch.sigmoid(logits)) and model.training is False
    assert 400_000 < model.n_parameters() < 550_000


def test_config_validation():
    with pytest.raises(ValueError, match="nepárne"):
        InceptionConfig(kernel_sizes=(40, 20, 10))
    with pytest.raises(ValueError, match="násobkom"):
        InceptionConfig(depth=5)
    assert InceptionConfig(n_filters=16).out_channels == 64


def test_save_load_roundtrip(tmp_path):
    torch.manual_seed(1)
    model = InceptionTime1d(InceptionConfig(depth=3)).eval()
    model.save(tmp_path / "m.pt", epoch=4, seed=1)
    loaded, ckpt = InceptionTime1d.load(tmp_path / "m.pt")
    x = torch.randn(2, 12, 1000)
    assert torch.equal(model(x), loaded(x)) and ckpt["extra"]["epoch"] == 4
    with pytest.raises(ValueError, match="resnet1d_classifier"):
        ResNet1dClassifier.load(tmp_path / "m.pt")
    again, _ = arch.load_classifier(tmp_path / "m.pt")  # podľa typu v checkpointe
    assert isinstance(again, InceptionTime1d)


def test_build_model_default_is_unchanged_resnet():
    cfg = yaml.safe_load((CONFIGS / "classifier.yaml").read_text("utf-8"))
    assert "architecture" not in cfg  # finálny Model B: konfigurácia z #16 bez zmeny
    model = build_model(cfg)
    assert isinstance(model, ResNet1dClassifier) and model.n_parameters() == 2_181_253


def test_inception_config_differs_only_in_model():
    base = yaml.safe_load((CONFIGS / "classifier.yaml").read_text("utf-8"))
    inc = yaml.safe_load((CONFIGS / "classifier_inception.yaml").read_text("utf-8"))
    assert isinstance(build_model(inc), InceptionTime1d)
    for key in ("seed", "data", "imbalance", "optimizer", "scheduler", "training"):
        assert inc[key] == base[key], key
    assert inc["data"]["val"].startswith("val") and inc["data"]["train"].startswith("train")
    with pytest.raises(ValueError, match="Neznáma architektúra"):
        build_model({**inc, "architecture": "lstm"})


def test_run_metrics_and_summary():
    rng = np.random.default_rng(0)
    targets = (rng.random((600, 5)) < 0.3).astype(float)
    probs = np.clip(targets * 0.4 + rng.random((600, 5)) * 0.6, 0, 1)
    groups = np.arange(600) // 2
    m = arch.run_metrics(targets, probs, groups)
    assert 0.5 < m["macro AUROC"] <= 1 and 0 < m["macro F1cv"] <= m["macro F1"] + 0.05
    assert m["macro F1"] == pytest.approx(np.mean([m[f"F1 {n}"] for n in contract.LABELS]))
    rows = []
    for a, base in (("1D ResNet", 0.9), ("InceptionTime", 0.8)):
        for s in range(3):
            rows.append({"architektúra": a, "beh": f"{a}{s}", "seed": s, "najlepšia epocha": 5,
                         "macro AUROC": base + s * 0.01})  # fmt: skip
    table = arch.summarize(pd.DataFrame(rows))
    assert table.loc["macro AUROC", "1D ResNet"] == pytest.approx(0.91)
    assert table.loc["macro AUROC", "rozdiel (Inc − Res)"] == pytest.approx(-0.1)
    assert table.loc["macro AUROC", "InceptionTime SD"] == pytest.approx(0.01)


def test_comparison_uses_only_validation():
    import inspect

    source = inspect.getsource(arch)
    assert 'make_loader("val"' in source and "allow_test" not in source and '"test"' not in source
