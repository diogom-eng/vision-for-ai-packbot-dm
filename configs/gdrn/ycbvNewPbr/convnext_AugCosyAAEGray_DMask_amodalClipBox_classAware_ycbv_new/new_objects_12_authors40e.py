_base_ = ["./new_objects_12.py"]

# Final class-aware recipe for the 12 added objects (BOP IDs 22-33).
# It follows the released GDRNPP YCB-V class-aware configuration. Offline XYZ
# supervision is retained because EGL online rendering is unreliable on the
# training server.
OUTPUT_DIR = (
    "output/gdrn/ycbvNewPbr/"
    "convnext_AugCosyAAEGray_DMask_amodalClipBox_classAware_ycbv_new/"
    "new_objects_12_authors40e"
)

INPUT = dict(
    CHANGE_BG_PROB=0.5,
)

DATALOADER = dict(
    NUM_WORKERS=4,
)

SOLVER = dict(
    IMS_PER_BATCH=32,
    REFERENCE_BS=32,
    TOTAL_EPOCHS=40,
    CHECKPOINT_PERIOD=5,
    CHECKPOINT_BY_EPOCH=True,
    MAX_TO_KEEP=5,
)

MODEL = dict(
    POSE_NET=dict(
        NUM_CLASSES=12,
        XYZ_ONLINE=False,
    ),
)
