"""InceptionTime pre multi-label klasifikáciu EKG – porovnávacia architektúra (issue #24).

Fawaz et al. (2020), „InceptionTime: Finding AlexNet for Time Series Classification“.
Experiment PO záverečnom teste (#22): porovnáva sa iba na validation, finálny Model B
(1D ResNet, clf_v1) sa nemení.

Vstup (B, 12, 1000) po preprocessingu v1.0, výstup (B, 5) LOGITY v poradí contract.LABELS –
rovnaké rozhranie ako ResNet1dClassifier (features, forward, predict_proba, save, load).

Inception modul (bez zmenšovania dĺžky – sieť vidí celý signál v plnom rozlíšení):

    x ─ Conv 1×1 (bottleneck, 32) ─┬─ Conv k=39 (32)   390 ms – vlny P/T, ST úsek
                                   ├─ Conv k=19 (32)   190 ms – QRS
                                   └─ Conv k=9  (32)    90 ms – ostré hrany
      └ MaxPool 3 ─ Conv 1×1 (32) ─────────────────────  ↓
                       spojenie → 128 kanálov → BN → ReLU

Hĺbka 6 modulov, reziduálna skratka každé 3 moduly (ako v pôvodnom článku).
Hlava je ZÁMERNE rovnaká ako pri ResNete ([priemer ‖ maximum] cez čas → Dropout → Linear),
aby sa porovnanie líšilo iba v tele siete. Pôvodný článok má iba priemer (GAP).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn

from ekg import contract
from ekg.models import checkpoint

MODEL_TYPE = "inceptiontime_classifier"


@dataclass
class InceptionConfig:
    in_channels: int = contract.N_LEADS
    n_labels: int = contract.N_LABELS
    n_filters: int = 32  # na vetvu; výstup modulu = 4 × n_filters
    bottleneck: int = 32
    kernel_sizes: tuple[int, ...] = (39, 19, 9)
    depth: int = 6
    residual_every: int = 3
    dropout: float = 0.3

    def __post_init__(self):
        self.kernel_sizes = tuple(self.kernel_sizes)
        if any(k % 2 == 0 for k in self.kernel_sizes):
            raise ValueError("Veľkosti kernelov musia byť nepárne (zachová sa dĺžka signálu).")
        if self.depth % self.residual_every:
            raise ValueError("depth musí byť násobkom residual_every.")
        if self.n_labels != contract.N_LABELS:
            raise ValueError(f"Kontrakt má {contract.N_LABELS} labelov.")

    @property
    def out_channels(self) -> int:
        return self.n_filters * (len(self.kernel_sizes) + 1)


class InceptionModule(nn.Module):
    def __init__(self, c_in: int, cfg: InceptionConfig):
        super().__init__()
        use_bottleneck = c_in > 1 and cfg.bottleneck > 0
        self.bottleneck = (
            nn.Conv1d(c_in, cfg.bottleneck, 1, bias=False) if use_bottleneck else nn.Identity()
        )
        c_mid = cfg.bottleneck if use_bottleneck else c_in
        self.branches = nn.ModuleList(
            nn.Conv1d(c_mid, cfg.n_filters, k, padding=k // 2, bias=False) for k in cfg.kernel_sizes
        )
        self.pool_branch = nn.Sequential(
            nn.MaxPool1d(3, stride=1, padding=1), nn.Conv1d(c_in, cfg.n_filters, 1, bias=False)
        )
        self.bn = nn.BatchNorm1d(cfg.out_channels)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.bottleneck(x)
        out = torch.cat([b(z) for b in self.branches] + [self.pool_branch(x)], dim=1)
        return self.relu(self.bn(out))


class InceptionTime1d(nn.Module):
    def __init__(self, config: InceptionConfig | None = None):
        super().__init__()
        self.config = c = config or InceptionConfig()
        self.modules_ = nn.ModuleList()
        self.shortcuts = nn.ModuleList()
        prev, block_in = c.in_channels, c.in_channels
        for i in range(c.depth):
            self.modules_.append(InceptionModule(prev, c))
            prev = c.out_channels
            if (i + 1) % c.residual_every == 0:
                self.shortcuts.append(
                    nn.Sequential(nn.Conv1d(block_in, prev, 1, bias=False), nn.BatchNorm1d(prev))
                )
                block_in = prev
        self.relu = nn.ReLU()
        self.head = nn.Sequential(nn.Dropout(c.dropout), nn.Linear(2 * prev, c.n_labels))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Mapa čŕt pred hlavou (B, 128, 1000) – plné časové rozlíšenie."""
        residual = x
        for i, module in enumerate(self.modules_):
            x = module(x)
            if (i + 1) % self.config.residual_every == 0:
                x = self.relu(x + self.shortcuts[i // self.config.residual_every](residual))
                residual = x
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.features(x)
        pooled = torch.cat([f.mean(dim=2), f.amax(dim=2)], dim=1)
        return self.head(pooled)  # logity (B, 5)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        was_training = self.training
        self.eval()
        try:
            return torch.sigmoid(self(x))
        finally:
            self.train(was_training)

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def save(self, path, **extra) -> None:
        checkpoint.save(path, MODEL_TYPE, asdict(self.config), self, **extra)

    @classmethod
    def load(cls, path) -> tuple[InceptionTime1d, dict]:
        ckpt = checkpoint.load(path, MODEL_TYPE)
        model = cls(InceptionConfig(**ckpt["config"]))
        model.load_state_dict(ckpt["state_dict"])
        return model.eval(), ckpt
