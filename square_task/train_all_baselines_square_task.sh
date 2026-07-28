#!/bin/bash

set -e  # Exit on error

GPU=0
while [[ $# -gt 0 ]]; do
    case $1 in
        --gpu)
            GPU="$2"
            shift 2
            ;;
        *)
            echo "Unknown argument: $1"
            exit 1
            ;;
    esac
done

SEEDS=(2)
NUM_SEEDS=${#SEEDS[@]}
METHODS=("mc_baseline" "value_iteration_baseline" "mc_dist_baseline")
WANDB_ENTITY="null"  # change to your own wandb entity (user or team)
WANDB_PROJECT="policy_eval_project"
WANDB_GROUP="policy_eval_release"
EPOCH=5000
MODEL_INPUT_DIM=3090

TRAIN_DATASET="datasets/train_processed.pth"
EVAL_DATASET="datasets/train_processed.pth"
TEST_DATASET="datasets/test_processed.pth"

echo "=========================================="
echo "Training ${#METHODS[@]} baselines for $NUM_SEEDS seeds"
echo "=========================================="

for SEED in "${SEEDS[@]}"
do
    for METHOD_NAME in "${METHODS[@]}"
    do
        echo ""
        echo "=========================================="
        echo "$METHOD_NAME (seed $SEED): Starting Training"
        echo "=========================================="

        # Map method name to short abbreviation
        case $METHOD_NAME in
            basic_classification_baseline)    SHORT="cls" ;;
            mc_baseline)                SHORT="mc" ;;
            value_iteration_baseline)   SHORT="vib" ;;
            mc_dist_baseline)           SHORT="mcd" ;;
        esac
        EXP_NAME="st_${SHORT}_seed_${SEED}"
        EXP_NOTE="full state rep, PER w/ alpha=0.6, beta anneals from 0.4 to 1. seed = ${SEED}"

        python driver.py --method-name "$METHOD_NAME" --gpu "$GPU" \
            --experiment-configs.seed $SEED \
            --experiment-configs.experiment-name "$EXP_NAME" \
            --experiment-configs.wandb-entity "${WANDB_ENTITY}" \
            --experiment-configs.wandb-project "${WANDB_PROJECT}" \
            --experiment-configs.wandb-group "${WANDB_GROUP}" \
            --experiment-configs.wandb-experiment-note "${EXP_NOTE}" \
            --dataset-configs.train-dataset-path-list "$TRAIN_DATASET" \
            --dataset-configs.eval-dataset-path-list "$EVAL_DATASET" \
            --dataset-configs.test-dataset-path-list "$TEST_DATASET" \
            --model-configs.input-dim $MODEL_INPUT_DIM \
            --train-configs.epoch ${EPOCH}

        RESULT_DIR=$(ls -td ${METHOD_NAME}/results/${EXP_NAME}/2* | head -1)

        if [ -z "$RESULT_DIR" ]; then
            echo "Error: Could not find training results for $METHOD_NAME (seed $SEED)"
            exit 1
        fi

        echo ""
        echo "=========================================="
        echo "$METHOD_NAME (seed $SEED): Training Complete!"
        echo "=========================================="
        echo "Results saved in: $RESULT_DIR"
        echo ""
    done
done

echo ""
echo "=========================================="
echo "All Baselines Training Complete!"
echo "=========================================="
echo "Trained ${#METHODS[@]} baselines x $NUM_SEEDS seeds successfully"
echo "=========================================="