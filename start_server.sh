python scripts/serve_policy.py model=fastwam \
      data=fold_dishcloth_0515 \
      SERVING.checkpoint_path=runs/fold_dishcloth_0515/2026-05-23_08-27-27/checkpoints/weights/step_017500.pt \
      SERVING.port=8000