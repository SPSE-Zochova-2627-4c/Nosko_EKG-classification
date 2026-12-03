# Mapa kódu

Kde čo v `src/ekg/` nájdeš a v akom poradí sa to používa. Každý príkazový riadok (`uv run ekg-…`)
je funkcia `main` v module, ktorý je v tabuľkách uvedený.

## Tok dát a modelov

```
PTB-XL súbory ─► data/ (načítanie, labely, splity, cache)
              ─► preprocessing.py (filter + normalizácia)  ─► quality.py (kontrola kvality)
              ─► models/ (autoencoder = Model A, klasifikátor = Model B)
              ─► training/ (tréning)  ─► anomaly_threshold.py, label_thresholds.py (prahy na validation)
              ─► inference.py (oba modely na jednom zázname)
              ─► export.py, visualization.py, streamlit_app.py (výstup)
              ─► evaluation/ (vyhodnotenie, test, podskupiny, externá validácia)
```

## Dáta a predspracovanie

| Modul | Úloha | Príkaz |
|---|---|---|
| `paths.py` | cesty k dátam, checkpointom a výstupom (premenné `EKG_*_DIR`) | |
| `contract.py` | tvar vstupu a výstupu (12 zvodov × 1000 vzoriek), `PredictionResult`, kontrola signálu | |
| `data/download.py` | stiahnutie a rozbalenie PTB-XL so SHA256 | `ekg-download` |
| `data/ptbxl.py` | načítanie metadát a overenie úplnosti datasetu | `ekg-verify-data` |
| `data/labels.py` | mapovanie SCP kódov na päť skupín porúch a prísny NORM | `ekg-labels` |
| `data/splits.py` | manifest rozdelenia train / val / test podľa pacientov | `ekg-splits` |
| `data/cache.py` | rýchla cache signálov v pamäti a na disku | |
| `data/dataset.py` | PyTorch `Dataset` a loader pre zvolenú množinu | |
| `data/explore.py` | prieskum dát: počty, demografia, tabuľky a grafy | `ekg-explore` |
| `data/check_pipeline.py` | kontrola celého dátového reťazca | `ekg-check-data` |
| `preprocessing.py` | hornopriepustný filter 0,5 Hz a z-score podľa trénovacej množiny | `ekg-preprocess` |
| `quality.py` | upozornenia na plochý zvod, extrémnu amplitúdu, orezanie | `ekg-quality` |

## Modely a tréning

| Modul | Úloha | Príkaz |
|---|---|---|
| `models/autoencoder.py` | Model A: 1D konvolučný autoencoder | `ekg-ae-info` |
| `models/classifier.py` | Model B: 1D ResNet s piatimi výstupmi | `ekg-clf-info` |
| `models/inception.py` | InceptionTime, iba na porovnanie architektúr | |
| `models/recon_error.py` | chyba rekonštrukcie celkovo, po zvodoch a v čase | |
| `models/checkpoint.py` | uloženie a načítanie modelu s metadátami | |
| `training/common.py` | spoločné veci tréningov: seed, zastavenie, CSV log | |
| `training/train_autoencoder.py` | tréning autoenkódera na prísnom NORM | `ekg-train-ae` |
| `training/train_classifier.py` | tréning klasifikátora, porovnanie behov | `ekg-train-clf`, `ekg-clf-compare` |
| `training/report_autoencoder.py` | správa o autoenkóderi na validation | `ekg-ae-report` |
| `anomaly_threshold.py` | voľba prahu anomálie na validation | `ekg-calibrate-ae` |
| `label_thresholds.py` | voľba prahu pre každú poruchu na validation | `ekg-calibrate-clf` |

## Použitie modelov

| Modul | Úloha | Príkaz |
|---|---|---|
| `inference.py` | `Pipeline`: kontrola, predspracovanie, oba modely, prahy | `ekg-predict` |
| `export.py` | výsledky do CSV a JSON a späť | |
| `visualization.py` | obrázok EKG, rekonštrukcie a výsledkov | `ekg-show` |
| `explain.py` | mapy dôležitosti (Integrated Gradients, Grad-CAM) | `ekg-explain` |
| `app_support.py` | pomocné funkcie webovej aplikácie | |
| `../../streamlit_app.py` | webová aplikácia | `uv run streamlit run streamlit_app.py` |

## Vyhodnotenie

| Modul | Úloha | Príkaz |
|---|---|---|
| `evaluation/ae_analysis.py` | podrobná analýza autoenkódera na validation | `ekg-ae-analysis` |
| `evaluation/clf_report.py` | podrobné vyhodnotenie klasifikátora na validation | `ekg-clf-report` |
| `evaluation/final_evaluation.py` | zmrazenie a jediné vyhodnotenie na test množine | `ekg-final-eval` |
| `evaluation/subgroups.py` | výsledky podľa veku, pohlavia a kvality | `ekg-subgroups` |
| `evaluation/external.py` | externá validácia na datasete Georgia | `ekg-external` |
| `evaluation/architectures.py` | ResNet vs. InceptionTime na validation | `ekg-compare-arch` |

## Prostredie

| Modul | Úloha | Príkaz |
|---|---|---|
| `check_env.py` | kontrola knižníc, adresárov a kroku tréningu | `ekg-check` |
| `gpu_benchmark.py` | rýchlosť tréningu na CPU a GPU | `ekg-gpu-bench` |

## Zásady, ktorými sa kód píše

- Každý modul začína docstringom, čo robí, a každá verejná funkcia má aspoň jednovetný docstring.
- Dlhé príkazy (`main`, `train`, `run`) sú poskladané z malých pomenovaných krokov, ktoré začínajú
  podčiarkovníkom, ak sa nepoužívajú inde.
- Čísla a reťazce, na ktorých závisí výsledok (prahy, verzie, počty), sú konštanty na začiatku modulu.
- Testovacia množina je zamknutá: načíta sa iba cez `allow_test=True` (záverečné vyhodnotenie,
  analýza podskupín a technická kontrola tvarov), nikdy pri tréningu ani voľbe prahov.
- Po záverečnom teste sa kód mení iba s dôvodom zapísaným v `docs/vysledky/test/zmeny_po_teste.json`.
