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

DATASET_YAML="our_method/configs/dataset_configs.yaml"

TRAIN_DATASET="datasets/train_processed.pth"
EVAL_DATASET="datasets/train_processed.pth"
TEST_DATASET="datasets/test_processed.pth"

cleanup() {
    echo "Restoring dataset config YAML to defaults..."
    sed -i "s|lx_label_network_path: [^ ]*|lx_label_network_path: null|" "$DATASET_YAML"
    sed -i "s|lx_label_mode: [^ ]*|lx_label_mode: null|" "$DATASET_YAML"
}
trap cleanup EXIT

WANDB_ENTITY="null"  # change to your own wandb entity (user or team)
WANDB_PROJECT="policy_eval_project"
WANDB_GROUP="policy_eval_release"
EPOCHS=5000
MODEL_INPUT_DIM=3090

echo "=========================================="
echo "Training our_method for $NUM_SEEDS seeds"
echo "=========================================="

for SEED in "${SEEDS[@]}"
do
    echo ""
    echo "=========================================="
    echo "Seed $SEED: Starting Phase 1 Training"
    echo "=========================================="

    BASE_EXP_NAME="st_om_phase_1_seed_${SEED}"
    BASE_NOTE="full state rep, PER w/ alpha=0.6, beta anneals from 0.4 to 1. seed = ${SEED}"

    PHASE1_EXP_NAME="${BASE_EXP_NAME}"

    # Train Phase 1 (no lx_label_network_path, no lx_label_mode, use Discounted_Reach_Bellman_Loss)
    python driver.py --method-name our_method --gpu "$GPU" \
        --experiment-configs.seed $SEED \
        --experiment-configs.experiment-name "$PHASE1_EXP_NAME" \
        --experiment-configs.wandb-experiment-note "${BASE_NOTE}, phase 1" \
        --experiment-configs.wandb-entity "$WANDB_ENTITY" \
        --experiment-configs.wandb-project "$WANDB_PROJECT" \
        --experiment-configs.wandb-group "$WANDB_GROUP"\
        --train-configs.epoch $EPOCHS \
        --dataset-configs.train-dataset-path-list "$TRAIN_DATASET" \
        --dataset-configs.eval-dataset-path-list "$EVAL_DATASET" \
        --dataset-configs.test-dataset-path-list "$TEST_DATASET" \
        --model-configs.input-dim $MODEL_INPUT_DIM \
        --loss-fn-configs.train-loss-fns.Discounted_Reach_Bellman_Loss.loss-type "Discounted_Reach_Bellman_Loss"

    # Get the most recent phase 1 result directory for this experiment
    PHASE1_DIR=$(ls -td our_method/results/${PHASE1_EXP_NAME}/2* | head -1)

    if [ -z "$PHASE1_DIR" ]; then
        echo "Error: Could not find Phase 1 training results for seed $SEED"
        exit 1
    fi

    echo ""
    echo "Phase 1 training completed. Results saved in: $PHASE1_DIR"
    echo ""

    # Get the final checkpoint from Phase 1
    PHASE1_CKPT="$PHASE1_DIR/ckpt/model_ckpt_final.pth"

    if [ ! -f "$PHASE1_CKPT" ]; then
        echo "Error: Could not find Phase 1 final checkpoint at $PHASE1_CKPT"
        exit 1
    fi

    echo "Found Phase 1 checkpoint: $PHASE1_CKPT"
    echo ""

    echo "=========================================="
    echo "Seed $SEED: Starting Phase 2 Training"
    echo "=========================================="

    PHASE2_EXP_NAME="${BASE_EXP_NAME/phase_1/phase_2}"

    # Set phase 2 params in dataset config YAML (tyro can't set dict keys via CLI)
    sed -i "s|lx_label_network_path: null|lx_label_network_path: ${PHASE1_CKPT}|" "$DATASET_YAML"
    sed -i "s|lx_label_mode: null|lx_label_mode: vx_pass_through|" "$DATASET_YAML"

    # Train Phase 2, loading from Phase 1 checkpoint and using it as lx_label_network, use Discounted_Reach_Bellman_Pass_Through_Loss
    python driver.py --method-name our_method --gpu "$GPU" \
        --experiment-configs.seed $SEED \
        --experiment-configs.experiment-name "$PHASE2_EXP_NAME" \
        --experiment-configs.wandb-experiment-note "${BASE_NOTE}, phase 2" \
        --experiment-configs.wandb-entity "$WANDB_ENTITY" \
        --experiment-configs.wandb-project "$WANDB_PROJECT" \
        --experiment-configs.wandb-group "$WANDB_GROUP"\
        --train-configs.epoch $EPOCHS \
        --dataset-configs.train-dataset-path-list "$TRAIN_DATASET" \
        --dataset-configs.eval-dataset-path-list "$EVAL_DATASET" \
        --dataset-configs.test-dataset-path-list "$TEST_DATASET" \
        --model-configs.input-dim $MODEL_INPUT_DIM \
        --loss-fn-configs.train-loss-fns.Discounted_Reach_Bellman_Loss.loss-type "Discounted_Reach_Bellman_Pass_Through_Loss"

    # Restore dataset config YAML to defaults for next iteration
    cleanup

    # Get the most recent phase 2 result directory for this experiment
    PHASE2_DIR=$(ls -td our_method/results/${PHASE2_EXP_NAME}/2* | head -1)

    echo ""
    echo "=========================================="
    echo "Seed $SEED: Training Complete!"
    echo "=========================================="
    echo "Phase 1 results: $PHASE1_DIR"
    echo "Phase 2 results: $PHASE2_DIR"
    echo ""
done

echo ""
echo "=========================================="
echo "All Seeds Training Complete!"
echo "=========================================="
echo "Trained $NUM_SEEDS seeds successfully"
echo "=========================================="
