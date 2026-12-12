#!/usr/bin/env bash
# Run every evaluation, in dependency order, from the raw EchoLens predictions (YOLO txt, threshold 0.0).
#
#   bash run_all.sh WORK_DIR [STAGE ...]        (or: echolens run-all WORK_DIR [STAGE ...])
#
# WORK_DIR (default ./work) receives logs/, raw/, metrics/ and sanity/. Data locations come from configs/paths.yaml
# (template: `echolens init-config`) or $ECHOLENS_PATHS. STAGE selects stages (default: all, in this order):
#   frames internal baselines doppler_baselines camus operating views subgroup mimic
# Steps that need a GPU (comparison-model inference) are marked [GPU]. README.md describes every stage.
set -euo pipefail

WORK="$(mkdir -p "${1:-work}" && cd "${1:-work}" && pwd)"; shift || true
STAGES="${*:-frames internal baselines doppler_baselines camus operating views subgroup mimic}"
export ECHOLENS_PATHS="${ECHOLENS_PATHS:-$PWD/configs/paths.yaml}"
cd "$WORK"; mkdir -p logs raw metrics

py() { echo "+ $*"; python -m "$@"; }
p() { python -c "from echolens.paths import PATHS; print(PATHS.$1)"; }
want() { [[ " $STAGES " == *" $1 "* ]]; }

BM=$(p bmode_coco); DP=$(p doppler_coco)
BMT=$(p bmode_test_pred); DPT=$(p doppler_test_pred)
QI=logs/queryset_internal_test.jsonl; QV=logs/queryset_internal_val.jsonl
QC=logs/queryset_camus_box.jsonl; QD=logs/queryset_doppler_test.jsonl

# ---------------------------------------------------------------- evaluation frames and query sets
if want frames; then
  py echolens.evaluation.select_original_frames                     # one originally annotated frame per clip (lowest index)
  # query sets: one builder for every dataset (echolens/evaluation/build_query_set.py)
  for s in test val; do
    py echolens.evaluation.build_query_set --gt "$BM/instances_$s.json" --images "$BM/images/$s" \
       --frame-list logs/internal_${s}_original_1perclip.csv --probes all --definitions bmode --out logs/queryset_internal_$s.jsonl
    py echolens.evaluation.build_query_set --gt "$DP/instances_$s.json" --images "$DP/images/$s" \
       --probes all --definitions doppler --out logs/queryset_doppler_$s.jsonl
  done
fi

# ---------------------------------------------------------------- internal detection
if want internal; then
  py echolens.evaluation.per_structure_ap_ci --level structure      --gt "$BM/instances_test.json" --pred-dir "$BMT" --queryset $QI --tag internal_test
  py echolens.evaluation.per_structure_ap_ci --level structure_view --gt "$BM/instances_test.json" --pred-dir "$BMT" --queryset $QI --tag internal_test
  py echolens.evaluation.per_structure_ap_ci --level doppler        --gt "$DP/instances_test.json" --pred-dir "$DPT" --queryset $QD --tag internal_test
  py echolens.evaluation.convert_echolens_dets $QI test raw/echolens_internal_test_dets.jsonl
  py echolens.evaluation.emit_degenerate_preds --fit $QV --eval $QI --predictor class_prior  --out raw/control_classprior_internal_test.jsonl
  py echolens.evaluation.emit_degenerate_preds --fit $QI --eval $QI --predictor class_prior  --out raw/control_priororacle_internal_test.jsonl
  py echolens.evaluation.emit_degenerate_preds --fit $QV --eval $QI --predictor image_center --out raw/control_center_internal_test.jsonl
  py echolens.evaluation.centre_hit_by_structure                  # centre-hit, prior and skill by structure
  py echolens.evaluation.internal_operating_point_ci                        # top-1 recall and mean IoU with study-cluster CIs
fi

# ---------------------------------------------------------------- comparison models [GPU]
if want baselines; then
  py echolens.vlm_comparison.make_synthetic
  py echolens.vlm_comparison.qwen_coord_check --model Qwen/Qwen2.5-VL-72B-Instruct --tag qwen25vl-72b
  py echolens.vlm_comparison.qwen_coord_check          # Qwen2.5-VL-7B
  py echolens.vlm_comparison.medgemma_coord_check --model google/medgemma-4b-it
  py echolens.vlm_comparison.gdino_coord_check
  py echolens.vlm_comparison.run_vlm --model Qwen/Qwen2.5-VL-72B-Instruct --tag qwen25vl-72b --queryset $QI --dataset internal_test
  py echolens.vlm_comparison.run_vlm_medgemma --model google/medgemma-4b-it --tag medgemma-4b-it --queryset $QI --dataset internal_test --coord-convention abs640
  py echolens.vlm_comparison.run_gdino --queryset $QI --out raw/gdino_internal_test.jsonl
  for arm in "echolens_internal_test --gdino raw/echolens_internal_test_dets.jsonl" "gdino_internal_test --gdino raw/gdino_internal_test.jsonl" \
             "qwen72b_internal_test --vlm raw/qwen25vl-72b_zeroshot_view_internal_test.jsonl" \
             "medgemma4b_internal_test --vlm raw/medgemma-4b-it_zeroshot_view_internal_test.jsonl" \
             "ctrl_classprior_internal_test --vlm raw/control_classprior_internal_test.jsonl" \
             "ctrl_priororacle_internal_test --vlm raw/control_priororacle_internal_test.jsonl" \
             "ctrl_center_internal_test --vlm raw/control_center_internal_test.jsonl"; do
    set -- $arm; py echolens.vlm_comparison.score_top_box --queryset $QI "$2" "$3" --tag "$1"
  done
  ARMS_B="--model echolens=raw/echolens_internal_test_dets.jsonl:det --model gdino=raw/gdino_internal_test.jsonl:det
          --model qwen72b=raw/qwen25vl-72b_zeroshot_view_internal_test.jsonl:vlm --model medgemma4b=raw/medgemma-4b-it_zeroshot_view_internal_test.jsonl:vlm"
  py echolens.vlm_comparison.bootstrap_top_box --queryset $QI --dataset internal $ARMS_B \
     --model ctrl_classprior=raw/control_classprior_internal_test.jsonl:vlm --model ctrl_priororacle=raw/control_priororacle_internal_test.jsonl:vlm \
     --model ctrl_center=raw/control_center_internal_test.jsonl:vlm --iters 1000 --seed 0 --reference echolens --tag internal_test
  py echolens.vlm_comparison.pooled_ap50 --queryset $QI --gt "$BM/instances_test.json" --model echolens="$BMT":yolo \
     --model gdino=raw/gdino_internal_test.jsonl:jsonl --tag internal_test
  py echolens.vlm_comparison.skill_vs_prior --queryset $QI $ARMS_B --tag internal_test          # image responsiveness
  py echolens.vlm_comparison.responsiveness_ci                                                       # image responsiveness CIs
  py echolens.vlm_comparison.prompts_table                                                        # prompts, coordinate checks, parsing
fi

# ---------------------------------------------------------------- Doppler comparison models, validation only [GPU]
if want doppler_baselines; then
  QDV=logs/queryset_doppler_val.jsonl
  py echolens.vlm_comparison.run_vlm --model Qwen/Qwen2.5-VL-72B-Instruct --tag qwen25vl-72b --queryset $QDV --dataset doppler_val
  py echolens.vlm_comparison.run_vlm_medgemma --model google/medgemma-4b-it --tag medgemma-4b-it --queryset $QDV --dataset doppler_val --coord-convention abs640
  py echolens.vlm_comparison.run_gdino --queryset $QDV --out raw/gdino_doppler_val.jsonl
  py echolens.vlm_comparison.score_doppler --queryset $QDV --gt "$DP/instances_val.json" --tag val --model echolens="$(p doppler_val_pred)":yolo \
     --model qwen72b=raw/qwen25vl-72b_zeroshot_view_doppler_val.jsonl:vlm --model medgemma4b=raw/medgemma-4b-it_zeroshot_view_doppler_val.jsonl:vlm \
     --model gdino=raw/gdino_doppler_val.jsonl:gdino
  py echolens.vlm_comparison.doppler_permutation_control --queryset $QDV --pred raw/qwen25vl-72b_zeroshot_view_doppler_val.jsonl
fi

# ---------------------------------------------------------------- CAMUS
if want camus; then
  # CAMUS against the manual reference boxes. No segmentation mask is used.
  # Same evaluation code as the internal test set; only the inputs differ. The reference boxes are a prepared COCO file
  # (paths: camus_GT_boxes). Only annotated classes are queried (--probes annotated): an unannotated structure may
  # still be visible, so it is not used as a false-positive probe.
  CG=$(p camus_GT_boxes); CP=$(p camus_pred)
  py echolens.evaluation.build_query_set --gt "$CG" --images "$(p camus_images)" --probes annotated --definitions bmode --out $QC
  py echolens.evaluation.convert_echolens_dets $QC "$CG" raw/echolens_camus_box_dets.jsonl "$CP"
  # image-independent priors: fitted on internal validation, fitted on CAMUS itself (oracle), image centre
  py echolens.evaluation.emit_degenerate_preds --fit $QV --eval $QC --predictor class_prior  --out raw/control_classprior_camus_box.jsonl
  py echolens.evaluation.emit_degenerate_preds --fit $QC --eval $QC --predictor class_prior  --out raw/control_priororacle_camus_box.jsonl
  py echolens.evaluation.emit_degenerate_preds --fit $QV --eval $QC --predictor image_center --out raw/control_center_camus_box.jsonl
  # comparison models on CAMUS [GPU]
  py echolens.vlm_comparison.run_vlm --model Qwen/Qwen2.5-VL-72B-Instruct --tag qwen25vl-72b --queryset $QC --dataset camus_box   # [GPU]
  py echolens.vlm_comparison.run_vlm_medgemma --model google/medgemma-4b-it --tag medgemma-4b-it --queryset $QC --dataset camus_box --coord-convention abs640
  py echolens.vlm_comparison.run_gdino --queryset $QC --out raw/gdino_camus_box.jsonl
  # CAMUS against the reference boxes
  py echolens.evaluation.per_structure_ap_ci --level structure --gt "$CG" --pred-dir "$CP" --queryset $QC --tag camus_box --cluster patient
  for arm in "echolens_camus_box --gdino raw/echolens_camus_box_dets.jsonl" "gdino_camus_box --gdino raw/gdino_camus_box.jsonl" \
             "ctrl_center_camus_box --vlm raw/control_center_camus_box.jsonl" "ctrl_classprior_camus_box --vlm raw/control_classprior_camus_box.jsonl" \
             "ctrl_priororacle_camus_box --vlm raw/control_priororacle_camus_box.jsonl" \
             "medgemma4b_camus_box --vlm raw/medgemma-4b-it_zeroshot_view_camus_box.jsonl" "qwen72b_camus_box --vlm raw/qwen25vl-72b_zeroshot_view_camus_box.jsonl"; do
    set -- $arm; py echolens.vlm_comparison.score_top_box --queryset $QC "$2" "$3" --tag "$1"
  done
  ARMS_C="--model echolens=raw/echolens_camus_box_dets.jsonl:det --model gdino=raw/gdino_camus_box.jsonl:det
          --model qwen72b=raw/qwen25vl-72b_zeroshot_view_camus_box.jsonl:vlm --model medgemma4b=raw/medgemma-4b-it_zeroshot_view_camus_box.jsonl:vlm"
  py echolens.vlm_comparison.bootstrap_top_box --queryset $QC --dataset camus $ARMS_C \
     --model ctrl_classprior=raw/control_classprior_camus_box.jsonl:vlm --model ctrl_priororacle=raw/control_priororacle_camus_box.jsonl:vlm \
     --model ctrl_center=raw/control_center_camus_box.jsonl:vlm --iters 1000 --seed 0 --reference echolens --tag camus_box
  py echolens.vlm_comparison.pooled_ap50 --queryset $QC --gt "$CG" --model echolens="$CP":yolo --model gdino=raw/gdino_camus_box.jsonl:jsonl --tag camus_box
  py echolens.vlm_comparison.skill_vs_prior --queryset $QC $ARMS_C --tag camus_box
  py echolens.vlm_comparison.comparison_by_structure        # comparison models by structure
  py echolens.evaluation.unscoreable_taxonomy --queryset $QC --gt "$CG" --pred-dir "$CP" --label camus_box  # frames that cannot be scored
  # precision and recall of all boxes scoring >= 0.50 (as internally), and centre-hit and skill by structure
  py echolens.evaluation.internal_operating_point_ci --gt "$CG" --pred-dir "$CP" --queryset $QC --dataset camus --out metrics/camus_operating_point_ci.csv
  py echolens.evaluation.centre_hit_by_structure --queryset $QC --echolens raw/echolens_camus_box_dets.jsonl \
     --prior raw/control_classprior_camus_box.jsonl --dataset camus -B 1000 --out metrics/camus_centrehit_skill_by_structure.csv
  py echolens.evaluation.centre_hit_by_structure --queryset $QC --echolens raw/echolens_camus_box_dets.jsonl \
     --prior raw/control_priororacle_camus_box.jsonl --dataset camus -B 1000 --out metrics/camus_centrehit_skill_by_structure_oracle.csv
fi

# ---------------------------------------------------------------- operating points
if want operating; then
  # B-mode 0.50 / Doppler 0.36 thresholds and their selection uncertainty.
  # conf_operating_point also reports the chosen threshold once on CAMUS, so it needs the query set of stage camus
  for f in $QC; do
    [[ -f $f ]] || { echo "stage operating needs $f: run stage camus first" >&2; exit 1; }
  done
  py echolens.evaluation.conf_operating_point                     # B-mode 0.50 selected on validation
  py echolens.evaluation.doppler_operating_point                  # Doppler 0.36, top-ranked signal class
  py echolens.evaluation.threshold_selection_bmode                      # operating-point choice interval, B-mode
  py echolens.evaluation.threshold_selection_ci                 # operating-point choice interval, Doppler
  py echolens.evaluation.internal_fp_decomp                       # false positives of the top five boxes per frame
  py echolens.evaluation.unscoreable_taxonomy --queryset $QI --gt "$BM/instances_test.json" --pred-dir "$BMT" --label internal_test  # frames that cannot be scored
fi

# ---------------------------------------------------------------- view assignment
if want views; then
  py echolens.evaluation.view_call_both_rules                     # internal and CAMUS (after stage camus)
  py echolens.external_validation.camus.view_split_ap50                   # CAMUS AP50 by assigned view
  py echolens.evaluation.view_call_strata                             # share of correct localizations with another view label
fi

# ---------------------------------------------------------------- subgroups
if want subgroup; then
  if [[ -n "${ECHOLENS_DEMOGRAPHICS:-}" ]]; then
    py echolens.evaluation.subgroup_ap50 --demo-root "$ECHOLENS_DEMOGRAPHICS" --iters 2000 --seed 0
  else
    echo "subgroup not run: set ECHOLENS_DEMOGRAPHICS to the folder with the anonymized cohort table"
  fi
fi

# ---------------------------------------------------------------- MIMIC-IV-ECHO
if want mimic; then
  # 1) sample + preprocess, 2) run EchoLens (DEIMv2, --thrh 0.0) on mimic_*/frames640 -> mimic_*/echolens_result,
  # 3) review pages; 4) after the physicians' review, score. Set MIMIC_STEP to run one step at a time.
  case "${MIMIC_STEP:-prepare}" in
    prepare) py echolens.cli mimic -m bmode   --stages sample preprocess --workdir .
             py echolens.cli mimic -m doppler --stages sample preprocess --workdir .
             echo "now run EchoLens on mimic_bmode/frames640 and mimic_doppler/frames640, then MIMIC_STEP=review" ;;
    review)  py echolens.cli mimic -m bmode   --stages review --workdir .
             py echolens.cli mimic -m doppler --stages review --workdir . ;;
    score)
             py echolens.cli mimic -m bmode   --stages score --workdir .      # review exports set in configs/paths.yaml
             py echolens.cli mimic -m doppler --stages score --workdir . ;;
  esac
fi

echo "done: outputs in $WORK"
