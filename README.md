# Image or Report: side words and image evidence in chest X-ray grounding

Code for the ICAART 2027 short paper *Image or Report: Side Words and Image Evidence in Chest X-Ray Grounding with a Medical
Vision-Language Model*. It contains the probe-query builders, the counterfactual training-row builder, the training and
evaluation kernels and the scripts that read their outputs into the paper's numbers.

No data, model weights, cached features or predictions are included. PadChest-GR report sentences are never redistributed:
the probe on PadChest-GR is rebuilt from the official release by the code below.

## Layout

| Folder | Contents |
|---|---|
| `kaggle/<step>/` | One self-contained script per step, written to run as a Kaggle notebook (2×T4, 12 h). Each writes `run_summary.json` with its status and gates, and refuses to continue if a gate fails. |
| `scripts/` | Readers that turn the kernel outputs into the paper's tables and contrasts (paired bootstrap CIs). They import `scripts/v05_fail_analysis.py`, which reads the `cache` folder written by `v01a_extract` from `output/kaggle/v01a/v2/cache` or from the path in `V01A_CACHE`. |
| `data/chestxdet10_unused_800.csv` | The 800 unilateral queries from the ChestX-Det10 training split used to evaluate the fine-tuned models; none of the models trained here saw them (`sample`, `image_id`, `finding`, `image_half` of the boxes; image left is the patient's right). Boxes come from the official `train.json`. |

Paths at the top of each kernel (`*_GLOB`, `*_ROOTS`) point at Kaggle inputs; replace `your-kaggle-user` and the dataset
names with your own copies. Kernels that load MedGemma read an `HF_TOKEN` Kaggle secret with the HAI-DEF terms accepted.

## Paper section → code

| Paper | Steps (in order) | Reader |
|---|---|---|
| §3.1, §4.1 Frozen-attention decoder and input ablation, official test split | `v01a_extract` (attention cache) → `v03_zero_shot_maps` (CoNNS reference) → `v01b_heads` | `run_summary.json` of `v01b_heads` |
| §4.1 held-out patients | `v04s_stage_images` → `v04a_extract` → `v04c_zero_shot_maps` → `v04b_heads` (same file as `v01b_heads`); contextual-embedding control: `v15a_text_embed` → `v15b_heads` | `scripts/attention_side_split.py` (side-word strata) |
| §3.3 unseen-finding counts | `scripts/padchest_gr_full_counts.py` | |
| §3.2, §4.2 CURE and the side-swap probe | `v05a_cure_ground` (CURE reproduction), `v05d_side_swap` (probe on CURE; `side_jobs` selects the 353 PadChest-GR sentences and the 593 ChestX-Det10 queries), `v07b_forced_box` | `scripts/v07_forced_box.py` |
| §4.2 decoder and CoNNS on the probe | `v06a_extract` → `v06c_conns_maps` → `v06b_heads_boxes`; forced arg-max half and control: `v14b_probe_control` | `scripts/v06_compare.py`, `scripts/v06_convention.py`, `scripts/v14_read.py` |
| §4.2 MAIRA-2 | `v13_maira2_side_swap` | `scripts/v13_read.py` |
| §3.4, §4.3 counterfactual fine-tuning | `v08s_build` (training rows) → `v08p_pilot` (merges CURE into MedGemma and checks the merge) → `v08t_train` → `v08e_eval`; seeds 1 and 2: `v11t_c1_seeds` → `v11e_c1_seeds`; training mixes: `v11t_train`, `v11t_seeds` → `v11e_eval`, `v11e_seeds` | `scripts/v08_read.py`, `scripts/v11_read.py` |
| §5 CURE at 896 pixels | `v12_cure896` | `scripts/v12_read.py` |
| §5 combining CURE and the decoder | `v10a_extract` → `v10b_heads_boxes` | `scripts/v10_read.py`, `scripts/v10_selection.py` |

## Settings

**Frozen-attention decoder.** MedGemma-4B (`google/medgemma-4b-it`), `transformers==4.53.2`, eager attention, fp32. Attention
of all 34 × 8 heads from the sentence tokens to the 256 image tokens, averaged over the sentence (in template queries, over the
finding phrase) and renormalised over the image (Eq. 1). Decoder: 1×1 projections to 64 channels, bounded FiLM from the mean
input embedding of the same tokens (dropout 0.2), two 3×3 convolutions, 64×64 output; 947,842 parameters.
AdamW, learning rate 1e-3 with one-cycle schedule, weight decay 1e-4, batch 64, 15 epochs, seeds 0, 1, 2 with maps averaged; 10% of training images held out for a fit readout only, no model
selection. Loss: binary cross-entropy on the map (present findings) and on presence. Map to boxes: cells ≥ 0.5, one box per
connected region. The control is the same network with the attention set to zero.

**CoNNS.** Zero-shot, checkpoint `conns.pth` (SHA-256 `ca20da58…b7bb4c`); boxes from min–max-scaled cells ≥ 0.6.

**CURE.** `pamessina/medgemma-4b-it-cure` on MedGemma-4B, `transformers==4.55.4`, `peft==0.17.1`; prompt
`Ground the phrase: {phrase}`, CLAHE (clip 3.0, tile 8×8), cubic resize to 448, greedy decoding, 200 new tokens.

**MAIRA-2.** `microsoft/maira-2`, revision `795a2b1cd4a310624b4e3d14b5a23e41fd273deb`, `transformers==4.51.3`, 4-bit weights,
its phrase-grounding call, greedy.

**Counterfactual fine-tuning.** CURE's adapter merged into MedGemma-4B, loaded in NF4 with fp32 compute; a new LoRA (rank 16,
alpha 32, dropout 0.05) on the language model's `q,k,v,o,gate,up,down` projections; vision encoder frozen. AdamW, learning
rate 2e-5, batch 1, gradient clipping 0.3, 5,000 steps, CURE's loss, no checkpoint selection. Row mixes:

| Model | Original | Original, side-naming | Swapped side + flag | Side words removed | Seeds |
|---|---|---|---|---|---|
| Control | 1.0 | | | | 0 |
| Counterfactual | 0.5 | | 0.25 | 0.25 | 0, 1, 2 |
| One wrong side in four | 0.5 | 0.3 | 0.1 | 0.1 | 0, 1, 2 |
| One wrong side in ten | 0.5 | 0.36 | 0.04 | 0.1 | 0 |

**Statistics.** 95% percentile intervals from 2,000 paired bootstrap resamples of patients (PadChest-GR) or images
(ChestX-Det10).

## Data

All datasets are obtained from their providers under their own terms:
- VinDr-CXR / VinBigData (Kaggle competition `vinbigdata-chest-xray-abnormalities-detection`);
- ChestX-Det10 (`train.json`, `test.json` and images from its public release);
- PadChest-GR (BIMCV, under its research use agreement), file `grounded_reports_20240819.json` and the images.

## License

MIT for the code in this repository (see `LICENSE`). Models and datasets keep their own licences and terms.
