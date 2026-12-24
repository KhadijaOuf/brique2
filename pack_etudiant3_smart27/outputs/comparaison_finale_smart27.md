# Comparaison Finale Fusionnée — GPTQ `smart27`

- Modèle : `Qwen/Qwen2.5-Coder-7B-Instruct` | Seed : `42` | Alertes intégrité : `0`
- Configurations : **`27/27` terminées** | Temps GPU cumulé : **`435.4 min` (7.26 h)**
- Baseline FP16 : **`7.5585`** (pic VRAM `19.841 Go`)

## Gagnants internes

| Exp | Config ID | `da` | `sym` | Calib | `gs` | PPL Val | Δ PPL (%) | Disque (Go) | Score | Marlin |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **E4** | `gptq_b4_da1_sym0_c192_gs32` | `True` | `False` | 192 | `32` | **7.6277** | +0.92% | 5.958 | `2.357` | `False` |
| **E3** | `gptq_b4_da0_sym0_c192_gs64` | `False` | `False` | 192 | `64` | **7.6759** | +1.55% | 5.703 | `2.6045` | `False` |
| **E2** | `gptq_b4_da1_sym1_c192_gs32` | `True` | `True` | 192 | `32` | **7.6502** | +1.21% | 5.958 | `2.647` | `False` |
| **E1** | `gptq_b4_da0_sym1_c192_gs32` | `False` | `True` | 192 | `32` | **7.6573** | +1.31% | 5.958 | `2.747` | `True` |
