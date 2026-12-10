# Loop + batch: карта реализации (собрана по коду форка, 10.12.2026)

## Где живёт Loop в окне (не-batch)

`engine/src/core/verify.cpp`:
- 1788: `const auto& la = strata::kernels::loop_adapter();`
- 1854: `const bool loop_on = loop_adapter().loaded() && !bypass_loaded_;`
- 2375-2377: на слой и проход — `la.has_gdn_lora(pass, l)`, `has_lora(pass, l, kGdnA/kGdnB)`
- 2672-2675: QSA LoRA на проход и слой
- 1429: выделение `lo_`/`rs_` буферов при загруженном адаптере
- 3998/4033: `hc_mean_streams` (4-stream норм), 4113-4182: `output_hc_*` (выходная голова)
- 2211: `pgate = lo_ + tb * g.hc_lr` (гейт микшера)

То есть цикл проходов (T) вшит в слой-цикл окна: `pass` — параметр, LoRA/микшеры
выбираются по `(pass, layer)`.

## Где батч

`verify.cpp`:
- 6149 `init_slots()` — выделяет общие буферы, затем по слотам: `slots_`, `slot_sp_`,
  `slot_bias_dev_`, `slot_tail_`; guard: `if (cyclic()) { err = "batch windows do not run
  on a cyclic layer split"; return false; }`
- 6235 `capture_batch()`, 6559 `batch_launch_rows()`, 6583 `batch_commit_rows()`,
  7359 `batch_launch()` — окна на S строк.
- 2032: `const bool cyc = cyclic() && !bypass_loaded_ && !batch_rec_;`

## Что отсутствует

1. `init_slots` не выделяет per-slot loop-состояния: `(T-1)*12` GDN + `(T-1)*4` QSA
   на каждый слот (сейчас — один набор от `ss_`).
2. Батч-ядра не исполняют T проходов: `pass`-зависимые `has_lora/has_gdn_lora` и
   `hc_mean_streams` есть только в одиночном окне (`run()`).
3. Циклический сплит: `cyc_hops` и hand-off буферы — на верификатор, не на слот.

## План правок (по возрастанию риска)

### Фаза 1 (одна GPU, без циклического сплита)
1. `SessionState` (`engine/include/strata/core/session.hpp`): массив per-pass состояний
   (`gdn_ord0`/`qsa_ord0` + размеры), вырезание в `init` рядом с существующими.
2. `init_slots`: для каждого слота — свой `lo_/rs_/xn_` и per-pass состояния.
3. `batch_launch_rows`/`capture_batch`: цикл `pass = 1..T-1` вокруг строкного окна
   (или батч-ядро с `pass`), с выбором LoRA по `(pass, layer)`.
4. Тест: ответ 2/4 слотов == одиночный режим (bit-exact по токенам, тот же seed).

### Фаза 2 (циклический сплит, 3 GPU)
5. `cyc_hops` — per-slot (`std::vector` по слотам).
6. Hand-off буферы — per-slot и per-hop.
7. Планировщик: слоты одного окна не должны одновременно занимать стадию.
8. Тест: 4 потока × 3 GPU, сверка с одиночным, замер скорости.

## Оценка

Фаза 1: 2–3 дня (ядро CUDA + верификатор). Фаза 2: ещё 3–5 дней.

## Точки внедрения Loop в одиночном окне (verify.cpp)

- 1788: `const auto& la = strata::kernels::loop_adapter();`
- 1854: `const bool loop_on = loop_adapter().loaded() && !bypass_loaded_;`
- 2375: `const bool has_gdn_l = loop_on && loop_adapter().has_gdn_lora(pass, l);`
- 2376: `const bool has_ab_l = loop_on && (loop_adapter().has_lora(pass, l, LoopTarget::kGdnA) ||`
- 2377: `loop_adapter().has_lora(pass, l, LoopTarget::kGdnB));`
- 2672: `const bool has_qsa_l = loop_on && (loop_adapter().has_lora(pass, l, LoopTarget::kQsaQ) ||`
- 2673: `loop_adapter().has_lora(pass, l, LoopTarget::kQsaK) ||`
- 2674: `loop_adapter().has_lora(pass, l, LoopTarget::kQsaV) ||`
- 2675: `loop_adapter().has_lora(pass, l, LoopTarget::kQsaO));`
- 3390: `if (loop_on && loop_adapter().dual_coda)   // strata_dual_coda_loop_v1: attn LoRA on the block's HC-mixed input, added t`
- 3456: `const bool has_gate_l = loop_on && loop_adapter().has_lora(pass, l, LoopTarget::kMoeGate);`
- 3979: `if (loop_on && loop_adapter().dual_coda)   // strata_dual_coda_loop_v1: mlp LoRA on the MoE's HC-mixed input, added to i`
- 3988: `const bool cd_here = loop_on && stp.save_mprev_after && pass == loop_adapter().num_passes - 1;`
- 3990: `loop_tap_pass(stp, loop_adapter(), bypass_loaded_);`
- 3998: `hc_mean_streams(Rt(t), tap_dev_ + ((size_t) t * nt + (size_t) tap_slot_[(size_t) l]) * N, N, (int) HC, cs);`
- 4033: `hc_mean_streams(tap_scratch_, tap_dev_ + ((size_t) t * nt + (size_t) tap_slot_[(size_t) l]) * N, N, (int) HC, cs);`
- 4113: `const WeightRef *hn = wt.find("output_hc_norm.weight"), *hd = wt.find("output_hc_down.weight"),`
- 4114: `*hu = wt.find("output_hc_up.weight");`
- 4115: `if (!hn || !hd || !hu) { err = "verify: an output_hc_* weight is missing"; return false; }`
- 4173: `err = "verify: the output_hc_* weights have the wrong engine forms";`
