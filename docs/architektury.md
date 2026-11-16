# Porovnanie architektúr Modelu B: 1D ResNet vs. InceptionTime (issue #24)

> **Experiment po záverečnom teste (#22).** Porovnáva sa **iba na validation**, test množina sa
> nepoužila a **finálny Model B ostáva 1D ResNet `clf_v1`**, nech porovnanie dopadne akokoľvek.
> Výmena modelu by potrebovala novú, ešte nepoužitú testovaciu množinu – inak by výsledky
> z #22 už neplatili pre systém, ktorý sa odovzdáva.

```bash
uv run ekg-train-clf --config configs/classifier_inception.yaml                              # seed 42
uv run ekg-train-clf --config configs/classifier_inception.yaml --seed 1 --run-name clf_inception_s1
uv run ekg-train-clf --config configs/classifier_inception.yaml --seed 2 --run-name clf_inception_s2
uv run ekg-compare-arch                                                                      # pár minút
```

## InceptionTime

Fawaz et al. (2020), „InceptionTime: Finding AlexNet for Time Series Classification“.
Kód: [`src/ekg/models/inception.py`](../src/ekg/models/inception.py).

- **Inception modul:** bottleneck 1×1 (32 kanálov), potom paralelne konvolúcie s kernelmi 39, 19
  a 9 vzoriek (390 / 190 / 90 ms) a vetva MaxPool + 1×1. Výstupy sa spoja na 128 kanálov a nasleduje
  BN a ReLU.
- **6 modulov, reziduálna skratka každé 3** (ako v článku). Sieť **nezmenšuje dĺžku signálu** – každá
  vrstva vidí 1000 vzoriek. ResNet zmenšuje na 63.
- **Hlava je zámerne rovnaká ako pri ResNete** ([priemer ‖ maximum] cez čas → Dropout 0,3 → Linear),
  aby sa porovnanie líšilo iba v tele siete. Článok má iba priemer.
- Párne kernely z článku (40, 20, 10) som zmenil na nepárne, aby padding zachoval dĺžku.

## Férové podmienky

| | 1D ResNet (`configs/classifier.yaml`) | InceptionTime (`configs/classifier_inception.yaml`) |
|---|---|---|
| dáta | train / val podmnožina classifier, rovnaký preprocessing v1.0 | rovnako |
| loss | BCE s `pos_weight = neg/pos` z train | rovnako |
| optimalizácia | Adam lr 0,001, weight decay 1e-4, ReduceLROnPlateau, bf16 | rovnako |
| early stopping | val macro AUROC, trpezlivosť 10, max. 60 epoch | rovnako |
| seedy | 42, 1, 2 (behy z #16) | 42, 1, 2 |

Test `test_inception_config_differs_only_in_model` overuje, že sa konfigurácie líšia iba v modeli.
Validation slúžila obom architektúram rovnako na early stopping aj na prahy, takže optimizmus je
pre obe rovnaký. Pre F1 sa preto uvádza aj **krížová validácia prahu po pacientoch** (#17): prah sa
zvolí na 4/5 validation a F1 sa meria na zvyšnej 1/5.

## Výsledky (validation, 2 150 záznamov, priemer ± SD cez 3 seedy)

Celá tabuľka: [`suhrn.csv`](vysledky/architektury/suhrn.csv), jednotlivé behy:
[`behy.csv`](vysledky/architektury/behy.csv).

| | 1D ResNet | InceptionTime | rozdiel |
|---|---|---|---|
| **macro AUROC** | 0,9386 ± 0,0011 | **0,9442 ± 0,0008** | +0,0055 |
| macro AUPRC | 0,8190 ± 0,0047 | 0,8198 ± 0,0035 | +0,0009 |
| macro F1 (prah na val) | 0,763 ± 0,007 | 0,771 ± 0,002 | +0,008 |
| **macro F1 (krížová validácia prahu)** | 0,752 ± 0,011 | **0,761 ± 0,003** | +0,009 |
| parametre | 2 181 253 | **474 629** (4,6× menej) | |
| inferencia CPU, 1 vlákno, 1 záznam | **3,5 ms** | 15,0 ms (4,2× pomalšie) | |
| tréning na GPU (RX 9070 XT) | **2,2 min** | 6,2 min | |
| epoch (najlepšia) | 28 (16 – 20) | 27 (16 – 20) | |

Po labeloch (AUROC / F1 s krížovou validáciou prahu):

| label | 1D ResNet | InceptionTime | rozdiel AUROC |
|---|---|---|---|
| MI | 0,926 / 0,739 | 0,934 / 0,755 | +0,008 |
| STTC | 0,933 / 0,760 | 0,936 / 0,761 | +0,003 |
| CD | 0,930 / 0,772 | 0,942 / 0,778 | **+0,012** |
| HYP | 0,911 / 0,602 | 0,918 / 0,630 | +0,007 |
| AFIB | 0,993 / 0,885 | 0,990 / 0,880 | −0,003 (AUPRC −0,035) |

## Čo z toho vyplýva

- **InceptionTime je na validation o niečo lepšia v AUROC** – pri každom seede. Najhorší beh
  InceptionTime (0,9433) je nad najlepším ResNetom (0,9399) a rozdiel (+0,0055) je asi 5× väčší
  ako rozptyl medzi seedmi. Najviac pri **CD (+0,012)** a **MI (+0,008)** – poruchách, ktoré sa
  prejavujú tvarom a šírkou QRS. Možné vysvetlenie: sieť nezmenšuje dĺžku signálu, takže zachová
  jemné časové detaily; nie je to overené.
- **Pri F1 je rozdiel menší ako rozptyl:** ResNet so seedom 1 (0,763) je lepší ako InceptionTime
  so seedom 42 (0,757). O prahovaných rozhodnutiach sa preto nedá povedať, že je jedna architektúra
  jasne lepšia.
- **AFIB:** ResNet je o niečo lepší (AUPRC 0,939 vs. 0,904).
- **Cena:** InceptionTime má 4,6× menej parametrov, ale je 4,2× pomalšia na CPU (15 ms na záznam
  namiesto 3,5 ms) a trénuje sa 2,8× dlhšie – pretože celý výpočet beží na 1000 vzorkách.
- Rozdiel +0,0055 macro AUROC je **malý** v porovnaní s poklesom na inom datasete (−0,068 na Georgia, #31)
  alebo s rozdielom medzi vekovými skupinami (#26).

**Rozhodnutie:** finálny Model B ostáva **1D ResNet `clf_v1`** – bol vybraný pred testom a iba preňho
platia výsledky z #22. InceptionTime by bola rozumná voľba pre ďalšiu verziu systému (v2),
ale overiť by sa musela na nových dátach, ktoré ešte nikto nevidel (napr. na externom datasete
podobne ako v #31 alebo na nových záznamoch).

## Kód a overenie

- `src/ekg/models/inception.py` – InceptionTime s rovnakým rozhraním ako ResNet (nový súbor).
- `src/ekg/training/train_classifier.py` – `build_model` podľa `architecture` v konfigurácii;
  bez tohto kľúča je to ResNet presne ako v #16 (test overuje počet parametrov 2 181 253).
  Do reportu behu pribudla architektúra a počet parametrov.
- `src/ekg/evaluation/architectures.py` – porovnanie, CLI `ekg-compare-arch`; číta iba validation.
- Všetky tri súbory sú zapísané v [`zmeny_po_teste.json`](vysledky/test/zmeny_po_teste.json) –
  finálne modely, prahy ani výsledky sa nemenia.
- `tests/test_inception.py` (7 testov): tvary a rozhranie, validácia konfigurácie, uloženie
  a načítanie podľa typu checkpointu, predvolený model je nezmenený ResNet, konfigurácie sa líšia
  iba v modeli, metriky a súhrn, porovnanie číta iba validation.
- Checkpointy `clf_inception*` nie sú v gite ani v Release (nie sú súčasťou systému).
