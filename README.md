# Instant Pure Python 3 ROF v6 — Multigrid, Bitpacking (SWAR) & 2D DP

Høyoptimalisert, krasjsikker og ren **Python 3 + NumPy**-implementasjon av **Rudin–Osher–Fatemi (ROF)** med 3-nivås multigrid, `uint64` bitpacking (SWAR), 2D dynamisk programmering (`cumsum` integralbilde), KLT-fargedekorrelasjon og parallell kjøring på 8 støytyper.

## Hva som gjør v6 ekstra rask i ren Python 3
1. **3-nivås Multigrid (`4× → 2× → 1×`) + Batched `(C, H, W)` FISTA:** Kjører alle 3 fargekanalene samtidig i én sammenhengende `(3, H, W)`-array (3× mindre Python-overhead) og forhåndsdiffunderer lavfrekvente flater på `1/16` og `1/4` av pikslene.
2. **`uint64` Bitpacking (SWAR) for Salt & Pepper:** Pakker 64 piksler per `uint64`-ord med `np.packbits` og hopper over hele 64-pikslers blokker der `word == 0`, før sparsom $3\times 3 \to 5\times 5$ ikke-mettet median kun kjøres på aktive piksler.
3. **2D DP (`cumsum` integralbilde) $O(1)$ Guided Filter:** Konstant tid per piksel for krominans-polering og FFT-spektralbakgrunn.
4. **Automatisk BLAS-trådkontroll & full krasjsikring:** Håndterer `NaN`/`Inf`, 16-bit PNG/TIFF, RGBA, CMYK, EXIF-rotasjon, bittesmå bilder (`1×1`) og ensfargede bilder uten krasj.

## Filer
- `rof_instant.py` — Enkel frittstående modul og rask 640×360 RGB benchmark (`python rof_instant.py`).
- `rof_denoise.py` — Batched `(C, H, W)` peker-byttet FISTA + 3-nivås multigrid + auto-tuning.
- `rof_improved.py` — Batched Multigrid KLT-Bregman, `uint64` bitpacked impulsfilter, `rfft2` notch, Homomorfisk Log-ROF, Anscombe VST, $\mathrm{TGV}^2$, TV-$L^1$ og blind regime-detektor.
- `noise_models.py` — 8 støytyper med `NaN`/`Inf`-sikring.
- `parallel_runner.py` — Parallell motor (`ThreadPoolExecutor` / `ProcessPoolExecutor`) og krasjsikker bildelaster.
- `benchmark_levels.py` — 4-nivås benchmark (`0.05, 0.12, 0.22, 0.32`).
- `app_gui.py` — 3-faners GUI (*Bilder | Grafer | Fler-nivå*) med bildeopplasting.
- `test_rof_v6.py` — **43 enhetstester** (matematikk, krasjsikring, bitpacking, multigrid og fler-nivå).

## Kjøring
```bash
# Rask benchmark (640x360 RGB):
python rof_instant.py

# Start GUI med bildeopplasting og 3 faner:
python app_gui.py

# Kjør alle 43 enhetstester:
python -m unittest test_rof_v6.py -v
```


## Eksempler (Low noise / High noise)

### Low noise
<img width="959" height="527" alt="image" src="https://github.com/user-attachments/assets/5f5cadfe-07d4-460c-9760-31df6e8ba1e3" />
<img width="959" height="506" alt="image" src="https://github.com/user-attachments/assets/1202b3c3-8464-47cf-9642-2b388c501ade" />
<img width="953" height="531" alt="image" src="https://github.com/user-attachments/assets/bdf8ed95-3aa8-4c3c-96a9-4062d7c8e76d" />

<img width="959" height="540" alt="image" src="https://github.com/user-attachments/assets/bcb756be-5f0f-4101-9158-12e62097ec9c" />
<img width="956" height="539" alt="image" src="https://github.com/user-attachments/assets/98722815-9c9c-420d-a2f4-0455835d6dfe" />
<img width="959" height="533" alt="image" src="https://github.com/user-attachments/assets/55753527-840e-42d4-a15a-aeb2018c6c46" />

### High noise
<img width="959" height="499" alt="image" src="https://github.com/user-attachments/assets/79b898c7-eed7-4000-8fc6-f0c992ee5a19" />
<img width="959" height="489" alt="image" src="https://github.com/user-attachments/assets/06548820-cfc0-4830-8dab-da7a9a30f878" />
<img width="955" height="543" alt="image" src="https://github.com/user-attachments/assets/f0ae7799-4561-4dea-8770-7080cbdad042" />

<img width="956" height="518" alt="image" src="https://github.com/user-attachments/assets/f54970af-1358-45b0-8352-260d39dfc164" />
<img width="957" height="536" alt="image" src="https://github.com/user-attachments/assets/f129c5f3-1a49-4aff-8f01-7ed024581921" />
<img width="959" height="536" alt="image" src="https://github.com/user-attachments/assets/adeff770-a620-41a6-89b5-663d2d49b0ce" />
