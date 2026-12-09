_base_ = ["./new_objects_12_author30k_old20_balancedval_scratch40e_bs32.py"]

# Numerically stable scratch variant. The original authors' 8e-4 recipe
# produced a non-finite rotation point-matching loss on this custom corpus in
# both AMP and FP32. Keep FP32, halve the learning rate and clip the full-model
# gradient norm before Ranger updates the parameters.
OUTPUT_DIR = (
    "/media/diogo_martins/gdrnpp_data/archive_outputs/gdrn/ycbvNewPbr/"
    "convnext_AugCosyAAEGray_DMask_amodalClipBox_classAware_ycbv_new/"
    "new_objects_12_author30k_old20_balancedval_scratch40e_bs32_stable"
)

SOLVER = dict(
    CHECKPOINT_PERIOD=1,
    CHECKPOINT_BY_EPOCH=True,
    MAX_TO_KEEP=5,
    OPTIMIZER_CFG=dict(_delete_=True, type="Ranger", lr=4e-4, weight_decay=0.01),
    CLIP_GRADIENTS=dict(
        ENABLED=True,
        CLIP_TYPE="full_model",
        CLIP_VALUE=1.0,
        NORM_TYPE=2.0,
    ),
    SET_NAN_GRAD_TO_ZERO=True,
    AMP=dict(ENABLED=False),
)
