import hashlib
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from PIL import Image

from fastwam.datasets.lerobot.processors.fastwam_processor import FastWAMProcessor
from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from openpi_client.base_policy import BasePolicy

logger = logging.getLogger(__name__)


class FastWAMPolicy(BasePolicy):
    """Wraps a FastWAM model as a BasePolicy for WebSocket serving.

    Observation wire format (client sends msgpack dict):
        "images/<camera_key>": [H, W, 3] uint8 numpy array (one per camera)
        "state": [D] float32 numpy array
        "instruction": str (optional)

    Response:
        "actions": [T, D] float32 numpy array
    """

    def __init__(
        self,
        model_cfg: DictConfig,
        processor_cfg: DictConfig,
        checkpoint_path: str,
        dataset_stats_path: str,
        device: str = "cuda",
        model_dtype: torch.dtype = torch.bfloat16,
        action_horizon: int = 32,
        num_inference_steps: int = 10,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        text_cfg_scale: float = 1.0,
        negative_prompt: str = "",
        rand_device: str = "cpu",
        tiled: bool = False,
        default_instruction: str = "",
        num_video_frames: Optional[int] = None,
        concat_multi_camera: str = "robotwin",
        video_size: tuple[int, int] = (384, 320),
        text_embedding_cache_dir: Optional[str] = None,
        context_len: int = 128,
        use_torch_compile: bool = False,
    ) -> None:
        model_cfg_copy = OmegaConf.create(OmegaConf.to_container(model_cfg, resolve=True))
        load_text_encoder = text_embedding_cache_dir is None
        model_cfg_copy.load_text_encoder = load_text_encoder

        self.model = instantiate(model_cfg_copy, model_dtype=model_dtype, device=device)
        self.model.load_checkpoint(checkpoint_path)
        self.model = self.model.to(device).eval()

        if use_torch_compile:
            self.model._predict_action_noise_with_cache = torch.compile(
                self.model._predict_action_noise_with_cache,
                mode="reduce-overhead",
            )

        self.processor: FastWAMProcessor = instantiate(processor_cfg).eval()
        dataset_stats = load_dataset_stats_from_json(dataset_stats_path)
        self.processor.set_normalizer_from_stats(dataset_stats)

        self.shape_meta = self.processor.shape_meta
        self.camera_keys = [m["key"] for m in self.shape_meta["images"]]

        self.action_horizon = action_horizon
        self.num_inference_steps = num_inference_steps
        self.sigma_shift = sigma_shift
        self.seed = seed
        self.text_cfg_scale = text_cfg_scale
        self.negative_prompt = negative_prompt
        self.rand_device = rand_device
        self.tiled = tiled
        self.default_instruction = default_instruction
        self.num_video_frames = num_video_frames
        self.concat_multi_camera = concat_multi_camera
        self.video_size = video_size
        self.text_embedding_cache_dir = text_embedding_cache_dir
        self.context_len = context_len
        self._text_cache: Dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        logger.info(
            "FastWAMPolicy ready | cameras=%s | action_horizon=%d | text_encoder=%s | compile=%s",
            self.camera_keys, self.action_horizon, "live" if load_text_encoder else f"cached({text_embedding_cache_dir})",
            use_torch_compile,
        )
        if use_torch_compile:
            self._warmup()

    def _warmup(self) -> None:
        """Run dummy inference to trigger torch.compile warmup and CUDA graph capture."""
        logger.info("Warming up torch.compile (this may take 30-60s on first run)...")
        h, w = self.video_size
        dummy_image = torch.randn(1, 3, h, w, device=self.model.device, dtype=self.model.torch_dtype)
        # Use context_len + 1 to match real calls where proprio appends a token
        ctx_len = self.context_len + (1 if self.model.proprio_dim is not None else 0)
        dummy_context = torch.randn(1, ctx_len, 4096, device=self.model.device, dtype=self.model.torch_dtype)
        dummy_mask = torch.ones(1, ctx_len, dtype=torch.bool, device=self.model.device)
        with torch.no_grad():
            # Multiple iterations to ensure CUDA graph capture completes
            for _ in range(3):
                self.model.infer_action(
                    prompt=None,
                    input_image=dummy_image,
                    action_horizon=self.action_horizon,
                    context=dummy_context,
                    context_mask=dummy_mask,
                    num_inference_steps=self.num_inference_steps,
                    sigma_shift=self.sigma_shift,
                    seed=0,
                    rand_device=self.rand_device,
                    tiled=self.tiled,
                )
        torch.cuda.synchronize()
        logger.info("Warmup complete.")

    def _normalize_state(self, state: np.ndarray) -> torch.Tensor:
        state_meta = self.shape_meta["state"]
        if len(state_meta) != 1:
            raise ValueError("Expected exactly one merged state key in shape_meta['state'].")
        state_key = state_meta[0]["key"]

        state_batch = {"state": {state_key: torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)}}
        state_batch = self.processor.action_state_transform(state_batch)
        state_batch = self.processor.normalizer.forward(state_batch)
        return state_batch["state"][state_key]

    def _denormalize_action(self, action: torch.Tensor) -> np.ndarray:
        if action.ndim == 2:
            action = action.unsqueeze(0)

        action_meta = self.shape_meta["action"]
        if len(action_meta) != 1:
            raise ValueError("Expected exactly one merged action key in shape_meta['action'].")

        action_key = action_meta[0]["key"]
        normalizer = self.processor.normalizer.normalizers["action"][action_key]
        denorm = normalizer.backward(action.to(dtype=torch.float32, device="cpu"))
        return denorm.numpy()

    def _build_image_tensor(self, obs: Dict[str, Any]) -> torch.Tensor:
        images = []
        for key in self.camera_keys:
            if f"images/{key}" in obs:
                rgb = obs[f"images/{key}"]
            else:
                rgb = obs["images"][key]
            if rgb.ndim == 3 and rgb.shape[0] in (1, 3):
                rgb = rgb.transpose(1, 2, 0)
            images.append(rgb)

        if self.concat_multi_camera == "robotwin" and len(images) == 3:
            cam_top = self._resize_rgb(images[0], (320, 256))
            cam_left = self._resize_rgb(images[1], (160, 128))
            cam_right = self._resize_rgb(images[2], (160, 128))
            bottom = np.concatenate([cam_left, cam_right], axis=1)
            image = np.concatenate([cam_top, bottom], axis=0)  # [384, 320, 3]
        elif self.concat_multi_camera == "horizontal":
            resized = [self._resize_rgb(img, (self.video_size[1], self.video_size[0])) for img in images]
            image = np.concatenate(resized, axis=1)
        elif self.concat_multi_camera == "vertical":
            resized = [self._resize_rgb(img, (self.video_size[1], self.video_size[0])) for img in images]
            image = np.concatenate(resized, axis=0)
        else:
            image = self._resize_rgb(images[0], (self.video_size[1], self.video_size[0]))

        image_tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).to(
            device=self.model.device,
            dtype=self.model.torch_dtype,
        )
        image_tensor = image_tensor * (2.0 / 255.0) - 1.0
        return image_tensor

    @staticmethod
    def _resize_rgb(image: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
        pil_image = Image.fromarray(image.astype(np.uint8), mode="RGB")
        resized = pil_image.resize(size_wh, resample=Image.BILINEAR)
        return np.asarray(resized, dtype=np.uint8)

    def _load_text_embedding(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        if prompt in self._text_cache:
            return self._text_cache[prompt]
        hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        cache_path = Path(self.text_embedding_cache_dir) / f"{hashed}.t5_len{self.context_len}.wan22ti2v5b.pt"
        if not cache_path.exists():
            raise FileNotFoundError(
                f"Missing text embedding cache for prompt: {cache_path}. "
                "Run scripts/precompute_text_embeds.py first."
            )
        payload = torch.load(cache_path, map_location="cpu")
        context = payload["context"].unsqueeze(0)
        context_mask = payload["mask"].bool().unsqueeze(0)
        self._text_cache[prompt] = (context, context_mask)
        logger.info("Loaded cached text embedding from %s", cache_path)
        return context, context_mask

    def _infer_action_chunk(self, obs: Dict[str, Any], instruction: str) -> np.ndarray:
        image_tensor = self._build_image_tensor(obs)
        state_vector = np.asarray(obs["state"], dtype=np.float32)
        proprio = self._normalize_state(state_vector)

        prompt = DEFAULT_PROMPT.format(task=instruction)
        infer_kwargs: dict[str, Any] = {
            "input_image": image_tensor,
            "action_horizon": self.action_horizon,
            "proprio": proprio,
            "negative_prompt": self.negative_prompt,
            "text_cfg_scale": self.text_cfg_scale,
            "num_inference_steps": self.num_inference_steps,
            "sigma_shift": self.sigma_shift,
            "seed": self.seed,
            "rand_device": self.rand_device,
            "tiled": self.tiled,
        }

        if self.text_embedding_cache_dir is not None:
            context, context_mask = self._load_text_embedding(prompt)
            infer_kwargs["prompt"] = None
            infer_kwargs["context"] = context
            infer_kwargs["context_mask"] = context_mask
        else:
            infer_kwargs["prompt"] = prompt

        with torch.no_grad():
            pred = self.model.infer_action(**infer_kwargs)

        action_tensor = pred["action"]  # [T, D]
        action_chunk = self._denormalize_action(action_tensor)[0]  # [T, D]
        return action_chunk

    def infer(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        instruction = obs.get("prompt", self.default_instruction)
        action_chunk = self._infer_action_chunk(obs, instruction)
        return {"actions": action_chunk.astype(np.float32)}

    def reset(self) -> None:
        pass
