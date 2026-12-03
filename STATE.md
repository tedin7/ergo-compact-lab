# STATE.md — Stato Vivo del Progetto (`ergo-compact-lab`)

- **Ultimo aggiornamento:** 2026-12-03 02:09 CET
- **Fase corrente:** FASE 4 — IN CORSO (Candidato G + D013 SPARE/Rarity/EWU su A100-40GB)
- **Stato globale:** FASE 4 IN CORSO — Pipeline 64 layer Candidato G (`207.55 GB` / `193.29 GiB`) con D013 (SPARE entropy gap, Token Rarity Weighting, test locale EWU) su `NVIDIA A100-SXM4-40GB` in `--ssd-streaming` + prefetch asincrono SP-MoE
- **Target dimensionale:** <= 195 GB (Colab G4/H100 + Mac/Linux 256 GB)
- **Branch runtime `ds4`:** `exp/ergo-compact-support` (`7b98e6c` da `origin/ergo` `7d40ef8`, isolato da `feat/ergo-dspark`)

## Checklist Fasi
- [x] **FASE 0** — Audit hardware Colab, audit `ds4` (`origin/ergo`), budget byte `Amazon-FMR/Ergo-bf16`
- [x] **FASE 1** — Creazione e validazione `qa/eval_suite.py` (Livello 1 + Livello 2)
- [x] **FASE 2** — Tournament sui 6 layer reali su Colab A100-SXM4-40GB (REAP vs REAM sequenziale + non-routed `Q8_0`/`Q4_K` + parity `quants.c`) -> **STOP DI CONTROLLO**
- [x] **FASE 3** — Patch runtime `ds4` (`exp/ergo-compact-support`, commit `7b98e6c`) + QA/benchmark su Mini-Ergo (A100 `sm_80`: `35/35` `test_ergo_gpu`, `0` errori memcheck su 5 suite, `--oracle` `min_cos=0.99993205`, `+25.4%` prefill / `+26.9%` decode prefetch)
- [ ] **FASE 4** — Assemblaggio streaming 64 layer con checkpointing + Feedback Loop QA Livello 2
- [ ] **FASE 5** — `REPORT_FINALE.md` e separazione rilasci (HF community vs micro-PR `antirez/ds4`)

## Risorse e Ultimo Check
- Hardware: Colab `NVIDIA A100-SXM4-40GB` (`40 GiB` VRAM, `CUDA 13.0`, `12` vCPU, `83 GiB` RAM / `80 GiB` RAM avail, PyTorch `2.14.1+cu130`; fallback dopo G4 `3x` HTTP 503 e H100 `2x` HTTP 503) + controller VPS (`16` vCPU AVX2+FMA, `31 GiB` RAM, no GPU)
- Spazio `/tmp`: Colab A100 `235 GiB` `/tmp` free (`0` shard residui in `/tmp/ergo-shard-cache`, `0` fixture residue; `12 GB` tmpfs free su controller VPS)
- `HF_TOKEN`: verificato (presente in file `0600` fuori repo)
- `OPENROUTER_API_KEY`: verificato (presente in file `0600` fuori repo)
- Ultimo errore risolto: fix `CUBLAS_COMPUTE_32F_PEDANTIC` su A100 `sm_80` in `ergo_bf16_matmul_cuda` (`test_ergo_gpu` `35/35 PASS`) e chiave `ergo.expert_preload_order` in `assembler/build_compact_gguf.py`

## NEXT_STEP
Eseguire la Fase 4 su `NVIDIA A100-SXM4-40GB` (Candidato G `207.55 GB` / `193.29 GiB` + D013): calibrazione `0.2:0.25:0.55` (`>= 4.096-8.192` token) con Token Rarity Weighting, allocazione SPARE `k_l in [112, 224]` (somma `8.470`), test rapido EWU locale su 1-2 layer centrali, assemblaggio streaming 64 layer con checkpointing e QA Livello 2 in `--ssd-streaming` + prefetch asincrono SP-MoE.
