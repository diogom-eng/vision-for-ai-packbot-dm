_base_ = ["./new_objects_12_hybrid_overfit_gate.py"]

# Long memorization gate. This is intentionally separate from the short gate so
# its checkpoints and metrics cannot be confused with a production experiment.
OUTPUT_DIR = (
    "output/gdrn/ycbvNewPbr/"
    "convnext_AugCosyAAEGray_DMask_amodalClipBox_classAware_ycbv_new/"
    "new_objects_12_hybrid_overfit_gate_long"
)

SOLVER = dict(
    TOTAL_EPOCHS=500,
    CHECKPOINT_PERIOD=100,
    CHECKPOINT_BY_EPOCH=True,
    MAX_TO_KEEP=6,
)

TEST = dict(
    EVAL_PERIOD=100,
)
