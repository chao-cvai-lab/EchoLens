# EchoLens

Code for preprocessing, post-processing (confidence-weighted view assignment) and evaluation of **EchoLens**, a detector
of 21 cardiac structures across 11 B-mode views and 11 spectral Doppler signal classes, including the comparison with
vision-language and open-vocabulary models and the external validation on CAMUS and MIMIC-IV-ECHO.

No patient data, images, annotations or model weights are distributed with this repository.
The internal results therefore cannot be reproduced from this repository alone: they need the internal data and weights.

## Install

Python 3.9 or later and pip 21.3 or later.

```bash
pip install -e .              # preprocessing, post-processing, evaluation
pip install -e ".[vlm]"       # + comparison models (torch, transformers)
pip install -e ".[external]"  # + MIMIC-IV-ECHO index and subgroup inputs
```

Data locations are read from one file:

```bash
echolens init-config --out configs/paths.yaml   # then edit, or set ECHOLENS_PATHS=/path/to/paths.yaml
```

## Layout

```
configs/                 paths.example.yaml (data locations), preprocess.yaml (DICOM preprocessing)
run_all.sh               every evaluation stage in dependency order
echolens/
  ontology.yaml          views, 54 B-mode / 12 Doppler classes, structure and TDI merge maps
  preprocessing/         DICOM -> RGB, sector mask, text/ECG handling, Doppler crop, 640 x 640 letterbox
  postprocessing/        operating points, NMS within structure, confidence-weighted view assignment
  evaluation/            internal test set: query sets, AP, centre-hit/skill, operating points, view analyses
  vlm_comparison/        Qwen2.5-VL-72B, MedGemma-4B-it, Grounding DINO: frozen prompts, runs, scoring
  external_validation/   CAMUS (manual boxes) and MIMIC-IV-ECHO (physician review)
```

## Inputs

The evaluation starts from:

- COCO files of the internal B-mode and Doppler datasets (`bmode_coco`, `doppler_coco`) and the annotation table
  (`annotation_csv`, used to select the originally annotated frame of each clip);
- the raw EchoLens predictions on each evaluated image set, one YOLO file per frame (`class cx cy w h score`), with
  no confidence threshold (0.0). DEIMv2 returns the 300 highest-scoring box-class predictions per frame, over all
  classes together (54 B-mode, 12 Doppler), so one box can appear under several classes. Inference uses the public
  [DEIMv2](https://github.com/Intellindust-AI-Lab/DEIMv2) code (version of
  23 March 2026) with the trained checkpoints.

## Usage

### Preprocessing

```bash
echolens preprocess --config configs/preprocess.yaml
```

### Post-processing and view assignment

```bash
echolens postprocess -i <raw_predictions> -o <output> -m bmode --operating-point --view-assignment
echolens postprocess -i <raw_predictions> -o <output> -m doppler --operating-point --view-assignment
```
- **B-mode operating point:** score >= 0.50, then NMS at IoU 0.7 within each structure (predictions of one structure
  from every view label pooled).
- **Doppler operating point:** the top-ranked signal class is the frame's signal type; its detections scoring >= 0.36
  are kept.
- **View assignment** (`echolens/postprocessing/view_assignment.py`, rule `max_per_structure`): the highest-confidence
  prediction of each anatomical structure is kept irrespective of its view label, the confidences of the kept
  predictions are summed by view, and the view with the highest total is assigned. It uses the raw detections, so it
  does not depend on the operating point.

Writes `labels/` (post-processed YOLO files), `detections.csv`, `views.csv` (assigned view, vote shares, runner-up,
margin) and `run.json`.

### Evaluation

```bash
bash run_all.sh work                    # all stages
bash run_all.sh work frames internal    # selected stages
```

| Stage | What it computes | Code |
|---|---|---|
| `frames` | evaluation frames (originally annotated, one per clip) and query sets | `evaluation/select_original_frames.py`, `evaluation/build_query_set.py` |
| `internal` | structure, structure-view and Doppler AP50/AP75/AP50:95/AR@100 with study-bootstrap CIs; priors; centre-hit and skill; top-ranked recall and mean IoU | `evaluation/per_structure_ap_ci.py`, `evaluation/emit_degenerate_preds.py`, `evaluation/centre_hit_by_structure.py`, `evaluation/internal_operating_point_ci.py` |
| `baselines` [GPU] | comparison models on the internal test set: coordinate checks, runs, recall/mean IoU, paired differences, pooled AP50, image responsiveness | `vlm_comparison/*` |
| `doppler_baselines` [GPU] | comparison models and EchoLens on Doppler validation frames | `vlm_comparison/run_*.py`, `score_doppler.py`, `doppler_permutation_control.py` |
| `camus` | the internal protocol on CAMUS against the manual boxes, patient bootstrap | same evaluation scripts |
| `operating` | B-mode 0.50 and Doppler 0.36 operating points and their selection uncertainty | `evaluation/conf_operating_point.py`, `doppler_operating_point.py`, `threshold_selection_*.py`, `internal_fp_decomp.py`, `unscoreable_taxonomy.py` |
| `views` | detection by view assignment, internal and CAMUS | `evaluation/view_call_both_rules.py`, `evaluation/view_call_strata.py`, `external_validation/camus/view_split_ap50.py` |
| `subgroup` | pooled AP50 by sex and LVEF; needs `ECHOLENS_DEMOGRAPHICS` | `evaluation/subgroup_ap50.py` |
| `mimic` | MIMIC-IV-ECHO sampling, preprocessing, review pages and scoring | `external_validation/mimic/*` |

Statistics: nonparametric cluster bootstrap (1,000 iterations, seed 0) over studies (internal B-mode), patients (CAMUS)
or frames (internal Doppler, MIMIC-IV-ECHO precision), with paired resampling between models; the subgroup comparison
uses a stratified study bootstrap with 2,000 iterations.

### External validation

**CAMUS.** Letterbox the 200 test frames, run EchoLens on them, and build the COCO file of the manual reference boxes
(drawn with the internal annotation protocol; the CAMUS segmentation masks are not used):

```bash
echolens camus-letterbox --images <camus_png_frames> --out-images <letterbox640>
python -m echolens.external_validation.camus.build_camus_box_coco_gt <manual_yolo_label_folder> <camus_box_coco_640.json>
```

Set `camus_images`, `camus_pred` and `camus_GT_boxes` in `configs/paths.yaml`, then `bash run_all.sh work camus views`.

**MIMIC-IV-ECHO** (credentialed PhysioNet access; frames and row-level outputs must stay in the approved environment):

```bash
MIMIC_STEP=prepare bash run_all.sh work mimic   # sample the frame pools (B-mode: by view; Doppler: 200 stills) and preprocess
# run EchoLens (threshold 0.0) on work/mimic_bmode/frames640 and work/mimic_doppler/frames640 -> .../echolens_result
MIMIC_STEP=review  bash run_all.sh work mimic   # review set (B-mode 4 per view, Doppler 40; seed 0), top five detections per frame
MIMIC_STEP=score   bash run_all.sh work mimic   # after review: precision per reader, Cohen's kappa, Doppler consensus
```

## Comparison models

Open weights from Hugging Face: `Qwen/Qwen2.5-VL-72B-Instruct` (`Qwen2.5-VL-7B-Instruct` for the coordinate check),
`google/medgemma-4b-it` (gated: accept its licence on Hugging Face first) and Grounding DINO base (`gdino_weights`).
The frozen prompts are in `echolens/vlm_comparison/prompts/`.

## Acknowledgement

The preprocessing code used in the study included helper functions from
[EchoPrime](https://github.com/echonet/EchoPrime) (Vukadinovic, M. et al. Comprehensive echocardiogram evaluation with
view primed vision language AI. *Nature* 650, 970–977, 2026), created by Milos Vukadinovic, Bryan He, and David Ouyang of
Cedars-Sinai Medical Center. This repository uses its own implementation and does not redistribute EchoPrime code.

## License

The code in this repository is released under the [Apache License 2.0](LICENSE). It does not cover DEIMv2, the comparison
models, CAMUS or MIMIC-IV-ECHO, which have their own licenses and terms.
