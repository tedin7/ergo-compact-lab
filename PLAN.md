# PLAN.md — Roadmap Scientifica e Gate QA (`ergo-compact-lab`)

## Obiettivo
1. **Compressione <= 195 GB senza degrado:** ridurre Amazon Ergo 1.1T (`Amazon-FMR/Ergo-bf16`, 368 GB nel GGUF attuale) sotto i **195 GB** cosi da entrare nel disco temporaneo di Google Colab G4/H100 (e girare in memoria su Colab G4 272 GB combinati o Mac/Linux 256 GB senza SSD streaming), verificato da un feedback loop QA oggettivo.
2. **Ottimizzazioni runtime generali su `ds4`:** testare e isolare modifiche lossless/generali (pesi non-routed compatti, SWA 3:1 ring-buffer, prefetch speculativo SP-MoE, reuse-gating opt-in S2-MoE) utili a tutti gli utenti di `antirez/ds4`.

---

## Scelte scientifiche bloccate a monte
- **Confronto diretto REAP vs REAM sequenziale:**
  - **REAP:** pruning guidato da `valore_router * norma_attivazione`, applicato in modo non uniforme (taglio leggero su layer 1..4 e 60..63, taglio piu aggressivo fino al 45-50% sui layer centrali ridondanti).
  - **REAM sequenziale:** merging basato su similarita aggregata (gate-logit + output modulato dal gate) e raggruppamento pseudo-pruning con ricalcolo sequenziale delle attivazioni dopo ogni layer per evitare statistiche stantie.
- **Mix di calibrazione controllato (trade-off MC vs GEN):**
  - Default mirato a preservare coding/ragionamento: `C4 : Math : Code = 0.0 : 0.3 : 0.7` (confrontato con `0.2 : 0.25 : 0.55` se serve proteggere testo generale/italiano), verificato sempre su un set hold-out separato.
- **SLBF escluso dal run 64-layer su Colab:** l'ottimizzazione iterativa per coppia `(layer, proiezione)` richiede troppo tempo GPU per 126 coppie dentro il timeout Colab e l'interazione con quantizzazione a 2-bit non e validata.
- **Pesi non-routed protetti:** testare `Q8_0` e `Q4_K` su embedding, `lm_head`, attention, layer 0 denso e shared experts; lasciare **SEMPRE** in `FP32`/`BF16` router, sandwich norms, per-expert RMSNorm e residual blend.

---

## FASE 0 — Audit Hardware, Runtime `ds4` e Budget Byte
- Verifica hardware (`nvidia-smi`, `nvcc --version`, `lscpu`, `free -h`, `df -h /tmp`) e presenza `HF_TOKEN` / `OPENROUTER_API_KEY`.
- Audit `/tmp/ds4-runtime` (`origin/ergo`):
  1. `num_experts` e dinamico o hardcoded a 256 in `ds4_ergo_graph.inc` / `ds4_ergo_gpu_impl.h`?
  2. Quali qtype sono gia supportati in `gguf-tools/quants.c` (`q8_0`, `q4_K`, `q2_K`, `iq2_xxs`) e in `metal/ergo.metal`?
  3. I 48 layer sliding-window (finestra 512) usano gia un ring-buffer fisso nella KV cache a qualsiasi `--ctx`?
- Scarica solo `config.json` e `model.safetensors.index.json` da `Amazon-FMR/Ergo-bf16` e calcola il budget esatto in GB per componente + matrice dei candidati `<= 195 GB`.

## FASE 1 — Costruzione Suite QA Multi-Livello (`qa/eval_suite.py`)
### Livello 1 — Gate numerico per-layer (su shard reali BF16)
- Metriche su set di calibrazione + hold-out:
  - Cosine similarity output del blocco: **>= 0.995** su non-routed, **>= 0.985** su blocchi MoE compressi.
  - Relative L2 error e SQNR (dB).
  - Stabilita outlier su `ReLU^2` (`down_proj`) e preservazione top-8 del router.

### Livello 2 — Gate comportamentale end-to-end (su GGUF caricato in `ds4`)
- **Coding eseguibile:** 20 task Python/C con unit test eseguiti in sandbox (`--temp 0`, soglia **>= 80%**).
- **Matematica & Ragionamento:** 15 problemi con verifica esatta risposta + chiusura pulita `<think>` (soglia **>= 80%**).
- **Istruzioni & Multilingua:** 10 test JSON/schema rigorosi (**100%**) + 5 prompt in italiano.
- **Contesto lungo > 512 token:** needle-in-a-haystack a 1.024 e 2.048 token (verifica SWA 3:1).
- **Anti-collasso:** 0 NaN/Inf, 0 loop n-gram ripetitivi.
- **Baseline reale:** se `OPENROUTER_API_KEY` e disponibile, confronta gli stessi prompt su `amazon/ergo-1.0` (`--temp 0`); tolleranza max **-5 punti percentuali**.

## FASE 2 — Tournament sui 6 Layer Reali (Punto di controllo obbligatorio)
Scarica e cancella 1 layer alla volta da `Amazon-FMR/Ergo-bf16` su:
`Embedding + LM head`, `Layer 0` (denso ReLU^2), `Layer 1` (primo MoE), `Layer 20`, `Layer 40` (MoE centrali), `Layer 63` (ultimo MoE).
- **Asse 1 (Non-routed):** BF16 vs `Q8_0` vs `Q4_K` (+ verifica se isolare 1% outlier rows su `lm_head` / `down_proj` porta beneficio netto).
- **Asse 2 (Routed MoE):** REAP non uniforme vs REAM sequenziale (a tagli 20%, 30%, 40%, 45%, 50%) e `down` in `Q2_K` vs `IQ2_XXS` sui layer centrali.
- Misura anche la sparsita intra-esperto reale dopo `ReLU^2` (frazione di zeri esatti).
- **STOP DI CONTROLLO:** a fine Fase 2 salva tabella completa in `metrics.json`, registra scelta in `DECISIONS.md`, aggiorna `STATE.md`, sincronizza su Drive e fermati per conferma prima di lanciare Fasi 3-4.

## FASE 3 — Supporto Runtime e Ottimizzazioni su `ds4` (`exp/ergo-compact-support`)
- Supporto `num_experts` dinamico/ridotto e qtype compatti (`Q8_0`/`Q4_K` sui non-routed) in `ds4`.
- Verifica/fix ring-buffer stretto da 512 token sui 48 layer SWA 3:1.
- Ottimizzazioni runtime lossless/generali per tutti:
  - **SP-MoE:** prefetch asincrono degli esperti su `--ssd-streaming` con cutoff-layer policy + tier Pinned Host RAM (VRAM -> Pinned RAM -> SSD).
  - **S2-MoE (solo opt-in `--reuse-gating <alpha>`, spento di default e disabilitato a `--temp 0`):** soft routing bias per promuovere riuso esperti nel batch speculativo.
  - **Intra-expert zero-skipping ReLU^2:** solo se dalla Fase 2 la sparsita esatta giustifica lo speedup a batch 1-9.
- QA runtime su Mini-Ergo: 0 errori `compute-sanitizer --tool memcheck`, 0 regressioni, identita `--temp 0` sulle path lossless, benchmark 3-run Prima vs Dopo.

## FASE 4 — Assemblaggio Streaming 64 Layer + Feedback Loop QA End-to-End
- Solo se Fase 2 ha confermato una ricetta `<= 195 GB` verde ai gate di Livello 1.
- Conversione streaming 1 layer alla volta con **checkpointing riprendibile per layer** (se la VM si interrompe riparte esattamente dal layer corrente).
- Caricamento `/tmp/ergo-compact.gguf` in `./ds4` su Colab G4/H100 + esecuzione suite QA Livello 2.
- **Feedback loop (max 2 iterazioni correttive):** se un gate Livello 2 fallisce, rialloca budget esperti dai layer centrali ai layer con errore L2 piu alto o alza precisione su `lm_head`/shared. Se `<= 195 GB` non supera i gate, certifica la soglia minima sana in GB.

## FASE 5 — Report Finale e Piano di Rilascio
- Genera `REPORT_FINALE.md` con metriche complete, verdetto onesto e separazione netta tra:
  1. Eventuale checkpoint community Hugging Face (con model card trasparente su pruning e limiti).
  2. Eventuali micro-PR pulite e generiche per `antirez/ds4`.
