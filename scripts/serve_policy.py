import logging
import socket
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig

from fastwam.serving.fastwam_policy import FastWAMPolicy
from fastwam.serving.websocket_policy_server import WebsocketPolicyServer
from fastwam.utils.config_resolvers import register_default_resolvers

register_default_resolvers()
logger = logging.getLogger(__name__)


def _mixed_precision_to_dtype(mixed_precision: str) -> torch.dtype:
    key = str(mixed_precision).strip().lower()
    if key == "fp16":
        return torch.float16
    if key == "bf16":
        return torch.bfloat16
    return torch.float32


@hydra.main(config_path="../configs", config_name="serve", version_base="1.3")
def main(cfg: DictConfig):
    serving = cfg.SERVING

    device = str(serving.get("device", "cuda"))
    if device.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("CUDA unavailable, falling back to cpu.")
        device = "cpu"

    model_dtype = _mixed_precision_to_dtype(serving.get("mixed_precision", "bf16"))

    action_horizon = serving.get("action_horizon")
    if action_horizon is None:
        action_horizon = int(cfg.data.train.num_frames) - 1

    num_video_frames = serving.get("num_video_frames")
    if num_video_frames is None:
        num_video_frames = (int(cfg.data.train.num_frames) - 1) // int(cfg.data.train.action_video_freq_ratio) + 1

    checkpoint_path = Path(str(serving.checkpoint_path))
    dataset_stats_path = serving.get("dataset_stats_path")
    if dataset_stats_path is None or str(dataset_stats_path).lower() in ("", "none", "null"):
        # Auto-derive: checkpoint is at <run_dir>/checkpoints/weights/step_XXXXX.pt
        run_dir = checkpoint_path.parent.parent.parent
        dataset_stats_path = run_dir / "dataset_stats.json"
        if not dataset_stats_path.exists():
            raise FileNotFoundError(
                f"Could not find dataset_stats.json at {dataset_stats_path}. "
                "Please specify SERVING.dataset_stats_path explicitly."
            )
    else:
        dataset_stats_path = Path(str(dataset_stats_path))

    policy = FastWAMPolicy(
        model_cfg=cfg.model,
        processor_cfg=cfg.data.train.processor,
        checkpoint_path=str(checkpoint_path),
        dataset_stats_path=str(dataset_stats_path),
        device=device,
        model_dtype=model_dtype,
        action_horizon=int(action_horizon),
        num_inference_steps=int(serving.get("num_inference_steps", 10)),
        sigma_shift=serving.get("sigma_shift"),
        seed=serving.get("seed"),
        text_cfg_scale=float(serving.get("text_cfg_scale", 1.0)),
        negative_prompt=str(serving.get("negative_prompt", "")),
        rand_device=str(serving.get("rand_device", "cpu")),
        tiled=bool(serving.get("tiled", False)),
        default_instruction=str(serving.get("default_instruction", "")),
        num_video_frames=int(num_video_frames),
        concat_multi_camera=str(cfg.data.train.get("concat_multi_camera", "robotwin")),
        video_size=tuple(cfg.data.train.get("video_size", [384, 320])),
        text_embedding_cache_dir=serving.get("text_embed_cache"),
        context_len=int(cfg.data.train.get("context_len", 128)),
        use_torch_compile=bool(serving.get("use_torch_compile", False)),
    )

    host = str(serving.get("host", "0.0.0.0"))
    port = int(serving.get("port", 8000))

    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logger.info("Starting WebSocket policy server on %s:%d (host=%s, ip=%s)", host, port, hostname, local_ip)

    metadata = {
        "action_horizon": policy.action_horizon,
        "camera_keys": policy.camera_keys,
    }

    server = WebsocketPolicyServer(
        policy=policy,
        host=host,
        port=port,
        metadata=metadata,
    )
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s: %(message)s")
    main()
