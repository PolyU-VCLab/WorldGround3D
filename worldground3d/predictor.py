# Copyright (c) WorldGround3D contributors. Licensed under Apache-2.0.
"""High-level WorldGround3D inference with a reusable image-prefix cache.

The Qwen3.5 prompt is laid out as::

    <|im_start|>user\\n<|vision_start|>[image tokens]<|vision_end|>{prompt}<|im_end|>\\n<|im_start|>assistant\\n...

Everything up to ``<|vision_end|>`` is independent of the prompt, and the
backbone is causal, so the image prefix (vision encoder, KV cache of the
full-attention layers, and recurrent/conv state of the Gated DeltaNet layers)
is computed once per image. Each category, referring expression, or
visual-prompt list then only runs its short text suffix on a copy of that
cache, and all suffixes of a chunk are decoded as one batch.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from PIL import Image

from .boxes import corners_from_lwh
from .data.inputs import (
    prepare_qwen35_processor_inputs,
    validate_qwen35_image_grid_matches_raster,
)
from .data.prompts import format_category_prompt, prepare_visual_prompts
from .data.transforms import (
    ResizeCropPadTransform,
    worldground3d_resize_crop_pad_rgb_and_intrinsics,
)
from .model.inference import (
    load_worldground3d_for_inference,
    serialize_worldground3d_predictions,
)
from .model.qwen_adapter import FrozenQwen35Output, _extract_hidden_tensor

DEFAULT_MODEL_ID = "VCLab-PolyU/WorldGround3D-2B"
DEFAULT_SCORE_THRESHOLD = 0.35
CANVAS_SIZE_WH = (1024, 1024)
MAX_SURFACE_GRID = 32
# A surface point counts as on the object when it lies within the cuboid grown by 10% per axis.
SURFACE_BOX_MARGIN = 1.1
_VISION_END_TOKEN = "<|vision_end|>"
_PROBE_PROMPT = "probe"


@dataclass
class _QuerySpec:
    kind: str  # "category" | "referring" | "visual"
    label: str
    prompt_text: str
    visual_prompts: list[dict[str, Any]] | None = None
    anchors: np.ndarray | None = None


@dataclass
class ImageContext:
    """Prompt-independent state of one image, reusable across any number of queries."""

    source_size_wh: tuple[int, int]
    transform: ResizeCropPadTransform
    canvas: Image.Image
    canvas_intrinsics: torch.Tensor
    intrinsics_provided: bool
    prefix_input_ids: torch.Tensor
    prefix_mm_token_type_ids: torch.Tensor
    image_grid_thw: torch.Tensor
    prefix_hidden_states: tuple[torch.Tensor, ...]
    prefix_cache: Any
    suffix_position_start: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def prefix_length(self) -> int:
        return int(self.prefix_input_ids.shape[1])


class WorldGround3DPredictor:
    """Load WorldGround3D-2B once and serve category, referring, and visual-prompt queries.

    Example::

        predictor = WorldGround3DPredictor.from_pretrained("VCLab-PolyU/WorldGround3D-2B")
        context = predictor.encode_image(image, intrinsics=K)      # image prefix runs once
        results = predictor.detect(context, ["chair", "table"])    # reuses the image cache
    """

    def __init__(
        self,
        model: Any,
        *,
        device: torch.device | str,
        cross_attention_backend: str = "auto",
    ) -> None:
        self.model = model.eval()
        self.device = torch.device(device)
        self.processor = model.qwen.processor
        if self.processor is None:
            raise RuntimeError("WorldGround3D backbone was loaded without its processor")
        self.tokenizer = self.processor.tokenizer
        self._backbone = model.qwen._forward_model_ref
        self._layers = model.qwen._layers
        self._layer_ids = tuple(model.qwen.layer_ids)
        self._vision_end_id = int(self.tokenizer.convert_tokens_to_ids(_VISION_END_TOKEN))
        pad_id = self.tokenizer.pad_token_id
        self._pad_id = int(pad_id) if pad_id is not None else 0
        self._suffix_ids: dict[str, list[int]] = {}
        self.cross_attention_backend = _configure_cross_attention(model, cross_attention_backend)

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path = DEFAULT_MODEL_ID,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.bfloat16,
        cross_attention_backend: str = "auto",
        revision: str | None = None,
        token: str | bool | None = None,
    ) -> "WorldGround3DPredictor":
        """Load from a local model directory or a Hugging Face Hub repo id."""

        path = Path(model_path)
        if not path.is_dir():
            from huggingface_hub import snapshot_download

            path = Path(
                snapshot_download(
                    str(model_path),
                    revision=revision,
                    token=token,
                    ignore_patterns=["assets/*", "examples/*"],
                )
            )
        resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = load_worldground3d_for_inference(path, torch_dtype=dtype, device=resolved_device)
        return cls(model, device=resolved_device, cross_attention_backend=cross_attention_backend)

    # ------------------------------------------------------------------
    # Image prefix
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def encode_image(
        self,
        image: Image.Image | str | Path,
        intrinsics: Any | None = None,
    ) -> ImageContext:
        """Run the vision encoder and the image prefix of the backbone once.

        ``intrinsics`` is a 3x3 pinhole K in source-image pixels (list, array,
        tensor, or a JSON file with a ``"K"`` entry). Without it, the built-in
        camera head predicts K, which is then used for metric decoding.
        """

        image = _as_rgb_image(image)
        width, height = image.size
        provided = intrinsics is not None
        source_k = _as_intrinsics(intrinsics) if provided else _placeholder_intrinsics(width, height)
        canvas, canvas_k, transform = worldground3d_resize_crop_pad_rgb_and_intrinsics(
            image, source_k, output_size_wh=CANVAS_SIZE_WH, resize_scale=1.0
        )

        qwen_inputs = self._processor_inputs(canvas, _PROBE_PROMPT)
        input_ids = qwen_inputs["input_ids"]
        hits = (input_ids[0] == self._vision_end_id).nonzero(as_tuple=False).flatten()
        if int(hits.numel()) != 1:
            raise RuntimeError("expected exactly one <|vision_end|> token in the WorldGround3D prompt")
        prefix_length = int(hits[0]) + 1
        if input_ids[0, prefix_length:].tolist() != self._suffix_token_ids(_PROBE_PROMPT):
            raise RuntimeError(
                "prompt suffix tokenization differs from the processor; image-prefix reuse is unsafe"
            )

        device = self.device
        input_ids = input_ids.to(device)
        attention_mask = qwen_inputs["attention_mask"].to(device)
        mm_token_type_ids = qwen_inputs["mm_token_type_ids"].to(device)
        image_grid_thw = qwen_inputs["image_grid_thw"].to(device)

        mrope, _ = self._backbone.get_rope_index(
            input_ids,
            mm_token_type_ids=mm_token_type_ids,
            image_grid_thw=image_grid_thw,
            attention_mask=attention_mask,
        )
        suffix_mrope = mrope[:, 0, prefix_length:]
        suffix_start = int(suffix_mrope[0, 0])
        expected = suffix_start + torch.arange(suffix_mrope.shape[-1], device=device)
        if not bool((suffix_mrope == expected).all()):
            raise RuntimeError("unexpected M-RoPE layout after the image prefix")
        text_positions = torch.arange(prefix_length, device=device).view(1, 1, -1)
        position_ids = torch.cat((text_positions, mrope[:, :, :prefix_length]), dim=0)

        prefix_hidden, outputs = self._run_backbone(
            input_ids=input_ids[:, :prefix_length],
            attention_mask=attention_mask[:, :prefix_length],
            position_ids=position_ids,
            pixel_values=qwen_inputs["pixel_values"].to(device),
            image_grid_thw=image_grid_thw,
            mm_token_type_ids=mm_token_type_ids[:, :prefix_length],
            past_key_values=None,
        )
        return ImageContext(
            source_size_wh=(width, height),
            transform=transform,
            canvas=canvas,
            canvas_intrinsics=torch.as_tensor(canvas_k, dtype=torch.float32),
            intrinsics_provided=provided,
            prefix_input_ids=input_ids[:, :prefix_length],
            prefix_mm_token_type_ids=mm_token_type_ids[:, :prefix_length],
            image_grid_thw=image_grid_thw,
            prefix_hidden_states=prefix_hidden,
            prefix_cache=outputs.past_key_values,
            suffix_position_start=suffix_start,
        )

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def predict(
        self,
        image_or_context: ImageContext | Image.Image | str | Path,
        queries: Sequence[str | Mapping[str, Any]],
        *,
        intrinsics: Any | None = None,
        score_threshold: float = DEFAULT_SCORE_THRESHOLD,
        top_k: int | None = None,
        batch_size: int = 16,
        use_prefix_cache: bool = True,
        return_raw: bool = False,
        surface_grid: int = 0,
    ) -> list[dict[str, Any]]:
        """Answer several queries on one image; one result dict per query, in order.

        A query is one of:

        * ``"chair"`` or ``{"category": "chair"}``: all instances of a category.
        * ``{"referring": "the mug left of the laptop"}``: free-form expression,
          passed verbatim (appearance, spatial relations, intent, composition).
        * ``{"visual_prompts": [{"type": "bbox", "coordinates": [x1, y1, x2, y2]},
          {"type": "point", "coordinates": [x, y]}], "units": "norm1000"}``:
          one 3D box per prompt, in prompt order. ``units`` is ``"norm1000"``
          (0-1000 relative to the source image, default) or ``"pixel"``.

        ``use_prefix_cache=False`` runs every query through the full backbone;
        it is the reference path for checking cache reuse.

        ``surface_grid=N`` (N > 0) also decodes the surface head on an N x N pixel
        grid inside each detection's 2D box, adding ``surface_points_cam``
        (metric camera-frame points), ``surface_pixels_xy`` (source pixels) and
        ``surface_in_box`` (point lies inside the predicted cuboid) to every detection.
        """

        context = (
            image_or_context
            if isinstance(image_or_context, ImageContext)
            else self.encode_image(image_or_context, intrinsics=intrinsics)
        )
        if isinstance(queries, (str, Mapping)):
            raise TypeError("queries must be a sequence; wrap a single query in a list")
        specs = [self._build_query(context, query) for query in queries]
        if not specs:
            return []
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if not 0 <= int(surface_grid) <= MAX_SURFACE_GRID:
            raise ValueError(f"surface_grid must be in [0, {MAX_SURFACE_GRID}]")
        if surface_grid and self.model.query_surface_xyz is None:
            raise RuntimeError("this checkpoint has no surface head")
        results: list[dict[str, Any]] = []
        step = batch_size if use_prefix_cache else 1
        for start in range(0, len(specs), step):
            chunk = specs[start:start + step]
            outputs = (
                self._forward_cached(context, chunk)
                if use_prefix_cache
                else self._forward_uncached(context, chunk[0])
            )
            results.extend(
                self._postprocess(
                    context, chunk, outputs, score_threshold, top_k, return_raw, int(surface_grid)
                )
            )
        return results

    def detect(
        self,
        image_or_context: ImageContext | Image.Image | str | Path,
        categories: Sequence[str],
        **kwargs: Any,
    ) -> dict[str, list[dict[str, Any]]]:
        """Multi-category 3D detection sharing one image cache; returns ``{category: detections}``."""

        if isinstance(categories, str):
            categories = [categories]
        results = self.predict(image_or_context, [{"category": c} for c in categories], **kwargs)
        return {result["query"]: result["detections"] for result in results}

    def ground(
        self,
        image_or_context: ImageContext | Image.Image | str | Path,
        expression: str,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """3D grounding of a free-form expression; returns zero, one, or many detections."""

        return self.predict(image_or_context, [{"referring": expression}], **kwargs)[0]["detections"]

    def visual_prompt(
        self,
        image_or_context: ImageContext | Image.Image | str | Path,
        prompts: Sequence[Mapping[str, Any]],
        *,
        units: str = "norm1000",
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Lift 2D point/box prompts to 3D boxes; returns one detection per prompt, in order."""

        query = {"visual_prompts": list(prompts), "units": units}
        return self.predict(image_or_context, [query], **kwargs)[0]["detections"]

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _build_query(self, context: ImageContext, query: str | Mapping[str, Any]) -> _QuerySpec:
        if isinstance(query, str):
            query = {"category": query}
        if not isinstance(query, Mapping):
            raise TypeError(f"unsupported query type: {type(query).__name__}")
        kinds = [key for key in ("category", "referring", "visual_prompts") if key in query]
        if len(kinds) != 1:
            raise ValueError("a query needs exactly one of 'category', 'referring', or 'visual_prompts'")
        kind = kinds[0]
        if kind == "category":
            label = str(query["category"]).strip()
            return _QuerySpec("category", label, format_category_prompt(label))
        if kind == "referring":
            text = str(query["referring"]).strip()
            if not text:
                raise ValueError("referring expression must be non-empty")
            return _QuerySpec("referring", text, text)

        prompts = list(query["visual_prompts"])
        prompt_text, anchors = prepare_visual_prompts(
            prompts, context.transform, units=str(query.get("units", "norm1000"))
        )
        label = str(query.get("label", "visual_prompt"))
        return _QuerySpec(
            "visual",
            label,
            prompt_text,
            visual_prompts=prompts,
            anchors=anchors,
        )

    def _processor_inputs(self, canvas: Image.Image, prompt_text: str) -> dict[str, Any]:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": canvas},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        qwen_inputs = prepare_qwen35_processor_inputs(
            self.processor, messages, image_count=1, do_resize=False
        )
        validate_qwen35_image_grid_matches_raster(qwen_inputs, canvas.size)
        return qwen_inputs

    def _suffix_token_ids(self, prompt_text: str) -> list[int]:
        cached = self._suffix_ids.get(prompt_text)
        if cached is not None:
            return cached
        messages = [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_text}]}
        ]
        rendered = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        if rendered.count(_VISION_END_TOKEN) != 1:
            raise RuntimeError("chat template must contain exactly one image")
        tail = rendered.split(_VISION_END_TOKEN, 1)[1]
        ids = list(self.tokenizer(tail, add_special_tokens=False)["input_ids"])
        self._suffix_ids[prompt_text] = ids
        return ids

    def _run_backbone(self, **inputs: Any) -> tuple[tuple[torch.Tensor, ...], Any]:
        captured: dict[int, torch.Tensor] = {}
        handles = []
        for layer_id in self._layer_ids:

            def capture(_module: Any, _inputs: Any, output: Any, *, index: int = layer_id) -> None:
                captured[index] = _extract_hidden_tensor(output, name=f"Qwen3.5 layer {index} output")

            handles.append(self._layers[layer_id].register_forward_hook(capture))
        try:
            outputs = self._backbone(use_cache=True, return_dict=True, **inputs)
        finally:
            for handle in handles:
                handle.remove()
        return tuple(captured[layer_id] for layer_id in self._layer_ids), outputs

    def _forward_cached(self, context: ImageContext, specs: Sequence[_QuerySpec]) -> dict[str, Any]:
        device = self.device
        batch = len(specs)
        prefix_length = context.prefix_length
        suffixes = [self._suffix_token_ids(spec.prompt_text) for spec in specs]
        suffix_length = max(len(ids) for ids in suffixes)
        suffix_ids = torch.full((batch, suffix_length), self._pad_id, dtype=torch.long, device=device)
        suffix_mask = torch.zeros((batch, suffix_length), dtype=torch.long, device=device)
        for row, ids in enumerate(suffixes):
            suffix_ids[row, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            suffix_mask[row, :len(ids)] = 1
        attention_mask = torch.cat(
            (torch.ones((batch, prefix_length), dtype=torch.long, device=device), suffix_mask), dim=1
        )
        offsets = torch.arange(suffix_length, device=device)
        position_ids = torch.cat(
            (
                (prefix_length + offsets).view(1, 1, -1).expand(1, batch, -1),
                (context.suffix_position_start + offsets).view(1, 1, -1).expand(3, batch, -1),
            ),
            dim=0,
        )
        # Right padding keeps every valid suffix token ahead of the padding in
        # both the KV cache and the recurrent state, so padded rows stay exact.
        cache = copy.deepcopy(context.prefix_cache)
        cache.reorder_cache(torch.zeros(batch, dtype=torch.long, device=device))
        suffix_hidden, _ = self._run_backbone(
            input_ids=suffix_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=cache,
        )
        del cache
        hidden_states = tuple(
            torch.cat((prefix.expand(batch, -1, -1), suffix), dim=1)
            for prefix, suffix in zip(context.prefix_hidden_states, suffix_hidden)
        )
        qwen_output = FrozenQwen35Output(
            selected_hidden_states=hidden_states,
            attention_mask=attention_mask.bool(),
            last_hidden_state=None,
            layer_ids=self._layer_ids,
        )
        qwen_inputs: dict[str, Any] = {
            "input_ids": torch.cat((context.prefix_input_ids.expand(batch, -1), suffix_ids), dim=1),
            "attention_mask": attention_mask,
            "mm_token_type_ids": torch.cat(
                (context.prefix_mm_token_type_ids.expand(batch, -1), torch.zeros_like(suffix_ids)), dim=1
            ),
            "image_grid_thw": context.image_grid_thw.expand(batch, -1),
            "image_counts": torch.ones(batch, dtype=torch.long, device=device),
        }
        qwen_inputs.update(self._visual_prompt_inputs(specs))
        return self.model.forward_from_qwen_output(
            qwen_output,
            qwen_inputs=qwen_inputs,
            category_text=[spec.label for spec in specs],
            camera_intrinsics=context.canvas_intrinsics.to(device).expand(batch, 3, 3),
            image_size=torch.tensor([CANVAS_SIZE_WH] * batch, device=device),
            input_camera_intrinsics_mask=torch.full(
                (batch,), context.intrinsics_provided, dtype=torch.bool, device=device
            ),
        )

    def _forward_uncached(self, context: ImageContext, spec: _QuerySpec) -> dict[str, Any]:
        device = self.device
        qwen_inputs = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in self._processor_inputs(context.canvas, spec.prompt_text).items()
        }
        qwen_inputs.update(self._visual_prompt_inputs([spec]))
        return self.model.forward_components(
            qwen_inputs=qwen_inputs,
            category_text=[spec.label],
            camera_intrinsics=context.canvas_intrinsics.to(device)[None],
            image_size=torch.tensor([CANVAS_SIZE_WH], device=device),
            targets=None,
            geometry_loss_valid_mask=None,
            input_camera_intrinsics_mask=torch.tensor([context.intrinsics_provided], device=device),
        )

    def _visual_prompt_inputs(self, specs: Sequence[_QuerySpec]) -> dict[str, torch.Tensor]:
        if not any(spec.kind == "visual" for spec in specs):
            return {}
        count = max(len(spec.anchors) if spec.anchors is not None else 0 for spec in specs)
        points = torch.zeros((len(specs), count, 2), dtype=torch.float32, device=self.device)
        mask = torch.zeros((len(specs), count), dtype=torch.bool, device=self.device)
        for row, spec in enumerate(specs):
            if spec.anchors is None:
                continue
            points[row, :len(spec.anchors)] = torch.from_numpy(spec.anchors).to(self.device)
            mask[row, :len(spec.anchors)] = True
        return {"visual_prompt_points": points, "visual_prompt_mask": mask}

    def _postprocess(
        self,
        context: ImageContext,
        specs: Sequence[_QuerySpec],
        outputs: Mapping[str, Any],
        score_threshold: float,
        top_k: int | None,
        return_raw: bool,
        surface_grid: int = 0,
    ) -> list[dict[str, Any]]:
        records = serialize_worldground3d_predictions(outputs, [spec.label for spec in specs])
        decode_k = torch.as_tensor(outputs["decode_intrinsics"]).detach().float().cpu().numpy()
        t = context.transform
        canvas_to_source = np.linalg.inv(
            np.array([[t.scale_x, 0.0, t.translate_x], [0.0, t.scale_y, t.translate_y], [0.0, 0.0, 1.0]])
        )
        results = []
        for row, (spec, record) in enumerate(zip(specs, records)):
            detections, query_indices = [], []
            for item in record["geometry_predictions"]:
                is_visual = spec.kind == "visual"
                if not is_visual and (item["score"] < score_threshold):
                    continue
                detection = _format_detection(item, t)
                if is_visual:
                    detection["prompt_index"] = int(item["query_index"])
                    detection["prompt"] = spec.visual_prompts[int(item["query_index"])]
                elif detection.get("center_cam") is None:
                    continue
                detections.append(detection)
                query_indices.append(int(item["query_index"]))
            if top_k is not None and spec.kind != "visual":
                detections, query_indices = detections[:top_k], query_indices[:top_k]
            if surface_grid:
                self._decode_surface(context, outputs, row, detections, query_indices, surface_grid)
            result = {
                "query": spec.label,
                "type": spec.kind,
                "detections": detections,
                "intrinsics": (canvas_to_source @ decode_k[row]).tolist(),
                "intrinsics_source": "input" if context.intrinsics_provided else "predicted",
            }
            if return_raw:
                result["prompt_text"] = spec.prompt_text
                result["raw"] = record
            results.append(result)
        return results

    def _decode_surface(
        self,
        context: ImageContext,
        outputs: Mapping[str, Any],
        row: int,
        detections: list[dict[str, Any]],
        query_indices: Sequence[int],
        grid: int,
    ) -> None:
        """Read the surface head out on a grid x grid pixel lattice inside every 2D box."""

        kept = [(d, q) for d, q in zip(detections, query_indices) if d.get("box2d_xyxy") and d.get("center_cam")]
        if not kept:
            return
        t = context.transform
        device = self.device
        width, height = context.source_size_wh
        steps = (np.arange(grid) + 0.5) / grid
        source_pixels = []
        for detection, _ in kept:
            x1, y1, x2, y2 = np.clip(detection["box2d_xyxy"], 0.0, [width, height, width, height])
            gx, gy = np.meshgrid(x1 + steps * (x2 - x1), y1 + steps * (y2 - y1), indexing="xy")
            source_pixels.append(np.stack((gx, gy), -1).reshape(-1, 2))
        source_pixels = np.stack(source_pixels)
        canvas_pixels = source_pixels * (t.scale_x, t.scale_y) + (t.translate_x, t.translate_y)

        states = outputs["bridge_output"].object_states[row, 0]
        first = int(outputs["detr_queries"].num_denoising_queries)
        rows = torch.tensor([first + q for _, q in kept], device=states.device)
        k = torch.as_tensor(outputs["decode_intrinsics"][row]).float()
        virtual_scale = self.model.box_coder.config.virtual_focal / torch.sqrt(k[0, 0] * k[1, 1])
        points = self.model.query_surface_xyz.decode(
            states.index_select(0, rows),
            torch.as_tensor(canvas_pixels, dtype=torch.float32, device=device),
            CANVAS_SIZE_WH,
            torch.tensor([d["center_cam"] for d, _ in kept], dtype=torch.float32, device=device),
            virtual_scale.to(device).expand(len(kept)),
        ).cpu().numpy()

        for (detection, _), xyz, pixels in zip(kept, points, source_pixels):
            center = np.asarray(detection["center_cam"])
            rotation = np.asarray(detection["rotation_cam"])
            half = np.asarray(detection["dimensions_lwh"]) / 2.0
            local = (xyz - center) @ rotation
            detection["surface_points_cam"] = xyz.tolist()
            detection["surface_pixels_xy"] = pixels.tolist()
            detection["surface_in_box"] = (np.abs(local) <= half * SURFACE_BOX_MARGIN).all(-1).tolist()


def _format_detection(item: Mapping[str, Any], t: ResizeCropPadTransform) -> dict[str, Any]:
    detection: dict[str, Any] = {"score": float(item["score"])}
    box = item.get("box2d_xyxy_pixel")
    if box is not None:
        detection["box2d_xyxy"] = [
            (box[0] - t.translate_x) / t.scale_x,
            (box[1] - t.translate_y) / t.scale_y,
            (box[2] - t.translate_x) / t.scale_x,
            (box[3] - t.translate_y) / t.scale_y,
        ]
    lwh = item.get("box_lwh")
    if lwh is None:
        detection.update(center_cam=None, dimensions_lwh=None, rotation_cam=None)
        return detection
    center = lwh["center_cam_m"]
    dimensions = lwh["dimensions_lwh_m"]
    rotation = lwh["rotation_cam"]
    detection.update(
        center_cam=center,
        dimensions_lwh=dimensions,
        rotation_cam=rotation,
        rotation_rpy=lwh["rotation_rpy_rad"],
        corners_cam=corners_from_lwh(center, dimensions, rotation).tolist(),
    )
    return detection


def _configure_cross_attention(model: Any, backend: str) -> str:
    if backend == "auto":
        try:
            import flash_attn  # noqa: F401

            backend = "flash_attn_varlen"
        except ImportError:
            backend = "sdpa"
    if backend not in {"flash_attn_varlen", "sdpa", "sdpa_math", "sdpa_efficient"}:
        raise ValueError(f"unsupported cross_attention_backend: {backend!r}")
    for module in model.modules():
        if hasattr(module, "cross_attention_backend"):
            module.cross_attention_backend = backend
    return backend


def _as_rgb_image(image: Image.Image | str | Path) -> Image.Image:
    if isinstance(image, (str, Path)):
        image = Image.open(image)
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a PIL image or a path")
    return image.convert("RGB")


def _as_intrinsics(value: Any) -> torch.Tensor:
    if isinstance(value, (str, Path)):
        raw: Any = json.loads(Path(value).read_text(encoding="utf-8"))
        if isinstance(raw, Mapping):
            raw = raw.get("K", raw.get("camera_intrinsics"))
        value = raw
    matrix = torch.as_tensor(np.asarray(value, dtype=np.float64), dtype=torch.float32)
    if matrix.numel() == 9:
        matrix = matrix.reshape(3, 3)
    if tuple(matrix.shape) != (3, 3) or not bool(torch.isfinite(matrix).all()):
        raise ValueError("intrinsics must be a finite 3x3 matrix")
    if float(matrix[0, 0]) <= 0 or float(matrix[1, 1]) <= 0:
        raise ValueError("intrinsics focal lengths must be positive")
    return matrix


def _placeholder_intrinsics(width: int, height: int) -> torch.Tensor:
    """Only carries the canvas transform; decoding uses the predicted K instead."""

    focal = float(max(width, height))
    return torch.tensor(
        [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
    )


__all__ = ["DEFAULT_MODEL_ID", "ImageContext", "WorldGround3DPredictor"]
