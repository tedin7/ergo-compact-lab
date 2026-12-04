# STATE.md — Stato Vivo del Progetto (`ergo-compact-lab`)

- **Ultimo aggiornamento:** 2026-12-04 04:14 UTC
- **Fase corrente:** FASE 4 — IN CORSO (QA Livello 2 52/52 su Colab G4 Blackwell con Patch `0002` / D015)
- **Stato globale:** FASE 4 IN CORSO — Runtime `ds4` ottimizzato per CUDA discreta (D015, Patch `0002` `06bb5f1`): prefill `8.10–10.58 tok/s` (`48x–62x`), decode `1.89–2.17 tok/s` (`15x–23x`), host RAM `0.41 GiB`, suite QA Livello 2 `52/52` in esecuzione su `ergo-fast-g4` (`phase4_g4_full52_qa.json`)
- **Target dimensionale:** <= 195 GB (Colab G4/H100 + Mac/Linux 256 GB)
- **Branch runtime `ds4`:** `exp/ergo-compact-support` (`06bb5f1` da `origin/ergo` `7d40ef8`, isolato da `feat/ergo-dspark`, zero push su `antirez/ds4`)

## Checklist Fasi
- [x] **FASE 0** — Audit hardware Colab, audit `ds4` (`origin/ergo`), budget byte `Amazon-FMR/Ergo-bf16`
- [x] **FASE 1** — Creazione e validazione `qa/eval_suite.py` (Livello 1 + Livello 2)
- [x] **FASE 2** — Tournament sui 6 layer reali su Colab A100-SXM4-40GB (REAP vs REAM sequenziale + non-routed `Q8_0`/`Q4_K` + parity `quants.c`) -> **STOP DI CONTROLLO**
- [x] **FASE 3** — Patch runtime `ds4` (`exp/ergo-compact-support`, commit `7b98e6c`) + QA/benchmark su Mini-Ergo (A100 `sm_80`: `35/35` `test_ergo_gpu`, `0` errori memcheck su 5 suite, `--oracle` `min_cos=0.99993205`, `+25.4%` prefill / `+26.9%` decode prefetch)
- [ ] **FASE 4** — Assemblaggio streaming 64 layer con checkpointing + Feedback Loop QA Livello 2
- [ ] **FASE 5** — `REPORT_FINALE.md` e separazione rilasci (HF community vs micro-PR `antirez/ds4`)

## Risorse e Ultimo Check
- Hardware: Colab G4 (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `sm_120`, `CUDA 13.0`, `95.6 GiB` VRAM, `176 GiB` RAM; `ergo-fast-g4`) + controller VPS (`16` vCPU AVX2+FMA, `31 GiB` RAM, no GPU)
- Memoria G4 (dopo D015 / Patch `0002`): `ds4-server` `VmHWM`/`VmRSS` `0.41 GiB` (`173 GiB` OS page cache disponibile, `+17.8 GiB` margine sui `155.23 GiB` di esperti non pinnati), VRAM `93,299 / 97,887 MiB` (`4.5 GiB` headroom; `3,850` coppie = `70.50 GiB`, di cui `1,024` coppie / `18.75 GiB` pinnate su `L1..L4`)
- `HF_TOKEN`: verificato (presente in file `0600` fuori repo)
- `OPENROUTER_API_KEY`: verificato (presente in file `0600` fuori repo)
- Ultimo errore risolto: D015 / Patch `0002` (`06bb5f1`) — eliminato doppio consumo RAM `cudaMallocManaged` (`93 GiB -> 0.41 GiB`), frammentazione VMM `2 MiB` (`~12.5 GiB`), bypass `O_DIRECT` e thrashing disco; `make test-ergo-gpu` `35/35 PASS`, prefill `48x–62x`, decode `15x–23x`

## NEXT_STEP
Completare la suite QA Livello 2 `52/52` (`--think-mode default --max-tokens 2048`) su `ergo-fast-g4` (`phase4_g4_full52_qa.json`), analizzare i risultati rispetto alla baseline OpenRouter (`47/52 = 90.4%`) e procedere con la Fase 5 (`REPORT_FINALE.md` e separazione rilasci).
