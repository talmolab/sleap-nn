"""CLI entry points for export workflows."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple, Union
import json
import math
import shutil

import click
from loguru import logger

CONTEXT_SETTINGS = {"help_option_names": ["-h", "--help"]}


@click.command(context_settings=CONTEXT_SETTINGS)
@click.argument(
    "model_paths",
    nargs=-1,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
)
@click.option(
    "--output",
    "-o",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Output directory for exported model files.",
)
@click.option(
    "--format",
    "-f",
    "fmt",
    type=click.Choice(
        ["onnx", "tensorrt", "both", "safetensors"], case_sensitive=False
    ),
    default="onnx",
    show_default=True,
    help="Export format. 'safetensors' writes a stripped, pickle-free weights-only "
    "model directory (model.safetensors + scrubbed training_config.yaml + "
    "backbone_config.json + training_log.csv + metrics.*.json).",
)
@click.option("--opset-version", type=int, default=17, show_default=True)
@click.option(
    "--input-dtype",
    type=click.Choice(["auto", "uint8", "float32"]),
    default="auto",
    show_default=True,
    help="Dtype of the graph's image input, for box detectors and --network-only "
    "exports (the host prepares their inputs). 'float32' receives the checkpoint "
    "path's own frame / crop, so exported and checkpoint predictions match up to "
    "the runtime's numerics; 'uint8' receives it rounded (a resized frame then "
    "differs by up to one grey level, which can move a bbox_detr's boxes slightly). "
    "'auto': float32 for bbox_detr, uint8 for every other model type.",
)
@click.option(
    "--network-only",
    is_flag=True,
    default=False,
    help="centered_instance only: export the network alone (crop in, raw "
    "confidence maps out; no peak finding baked in). `sleap-nn predict` then "
    "loads the directory in place of the checkpoint (e.g. `-m <detector export> "
    "-m <this>`, or `--part_model <this>`), with the checkpoint path's own crops "
    "(fixed or box-scaled) and peak finding. Box detectors always export this way.",
)
@click.option("--max-instances", type=int, default=20, show_default=True)
@click.option("--max-batch-size", type=int, default=8, show_default=True)
@click.option(
    "--opt-batch-size",
    type=int,
    default=None,
    help="TensorRT: the batch size the engine's kernels are tuned for (its "
    "optimization profile's 'opt' shape; at most --max-batch-size). Default: 1, as "
    "before. A throughput engine (large batches) runs faster tuned for its batch.",
)
@click.option("--input-scale", type=float, default=None)
@click.option("--input-height", type=int, default=None)
@click.option("--input-width", type=int, default=None)
@click.option("--crop-size", type=int, default=None)
@click.option("--max-peaks-per-node", type=int, default=20, show_default=True)
@click.option("--n-line-points", type=int, default=10, show_default=True)
@click.option("--max-edge-length-ratio", type=float, default=0.25, show_default=True)
@click.option("--dist-penalty-weight", type=float, default=1.0, show_default=True)
@click.option("--device", type=str, default="cpu", show_default=True)
@click.option(
    "--precision",
    type=click.Choice(
        ["fp32", "fp16", "tf32", "bf16", "mxfp8", "nvfp4"], case_sensitive=False
    ),
    default="fp16",
    show_default=True,
    help="TensorRT precision mode. 'fp16' keeps a plain-ViT backbone's attention "
    "logits in fp32 by default (see --fp32-attention-logits). 'bf16' needs a GPU with "
    "compute capability >= 8.0 and keeps fp32's range where fp16 overflows; in graphs "
    "that compute coordinates (box detectors, peaks found in the graph) every layer "
    "outside the backbone is kept in fp32. TensorRT 11 builds fp16 / bf16 strongly "
    "typed (Cast nodes in the graph; see --strongly-typed). Experimental 'mxfp8' / "
    "'nvfp4' (TensorRT >= 11, Blackwell GPU: compute capability >= 10.0): the fp16 "
    "engine with the plain-ViT encoder's linear layers (or --quant-targets) as "
    "block-scaled FP8 / FP4 GEMMs; nvfp4 needs activation ranges (--calibration, "
    "--act-amax, or a QAT model's nvfp4_act_amax.json). Reduced precision still "
    "moves outputs: check accuracy on your data against fp32.",
)
@click.option(
    "--calibration",
    "calibration",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    multiple=True,
    default=(),
    help="--precision nvfp4: labels (.slp, repeatable) whose frames calibrate each "
    "quantized layer's activation range at this export's input size (box "
    "detectors). Use held-out (validation) labels. Max-merged with a QAT model's "
    "saved ranges.",
)
@click.option(
    "--calibration-frames",
    type=int,
    default=16,
    show_default=True,
    help="--calibration: how many frames, evenly spaced over the files.",
)
@click.option(
    "--act-amax",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="--precision nvfp4: JSON of per-layer activation ranges (amax), e.g. the "
    "nvfp4_act_amax.json written by quantization-aware training. Default: the "
    "model's own (its checkpoint's nvfp4_act_amax entry, else nvfp4_act_amax.json "
    "beside it), if any.",
)
@click.option(
    "--quant-targets",
    type=str,
    multiple=True,
    default=(),
    help="--precision mxfp8 / nvfp4: glob(s) on module names of the linear layers "
    "to quantize (repeatable), e.g. 'backbone.enc.*.mlp.fc*'. Default: every linear "
    "layer of the plain-ViT encoder.",
)
@click.option(
    "--strongly-typed",
    is_flag=True,
    default=False,
    help="Experimental (as is the TensorRT 11 path it mirrors; may change without a "
    "deprecation period). "
    "TensorRT 10: build a strongly typed engine, with fp16 / bf16 carried by "
    "Cast nodes in the graph instead of builder flags. TensorRT 11 builds this way "
    "always (it removed the flags); the option lets TensorRT 10 build the same "
    "engines. Default off.",
)
@click.option(
    "--force-precision",
    is_flag=True,
    default=False,
    help="Build fp16 / bf16 even for a model family whose reduced-precision engines do "
    "not reproduce its fp32 graph (multi-class bottom-up). Without it such a family is "
    "built fp32 with a warning (TensorRT 10 and 11).",
)
@click.option(
    "--fp32-attention-logits/--no-fp32-attention-logits",
    default=None,
    help="Experimental (may change or be removed without a deprecation period). "
    "With --precision fp16: keep each attention block's logits product (Q.K^T, "
    "found by structure) in fp32, so TensorRT accumulates it in fp32; everything else "
    "is the usual fp16 rewrite (in graphs with coordinates, fp16 only inside the "
    "backbone). The build is strongly typed (on TensorRT 10 as with --strongly-typed). "
    "Default: on for models with a plain-ViT backbone (whose plain fp16 engines are "
    "wrong), except below TensorRT 10.13 or on a GPU without fast fp16; off otherwise. "
    "--no-fp32-attention-logits builds plain fp16.",
)
@click.option(
    "--peak-threshold",
    type=float,
    default=0.2,
    show_default=True,
    help="Minimum confidence for a peak. Pose and centroid models: baked into the "
    "exported graph (--network-only graphs find no peaks: the host's peak finding "
    "uses its own threshold). Box detectors (bbox_*): the score threshold, stored in "
    "export_metadata.json and applied on the host when the export is run.",
)
@click.option(
    "--workspace-size-gb",
    type=float,
    default=None,
    help="TensorRT builder workspace size in GB. Uses exporter default if unset.",
)
@click.option("--verify/--no-verify", default=True, show_default=True)
@click.option(
    "--peak-refinement",
    type=click.Choice(["none", "window_soft_argmax"]),
    default="none",
    show_default=True,
    help="Experimental, centered_instance (not --network-only): 'window_soft_argmax' "
    "exports a float32 graph that finds every node's peak and refines it in the "
    "graph (outputs peaks_px, peak_vals, plus probpose / probpose_eoks with a "
    "ProbPose head; a prompt_maps input with spatial prompts). No threshold is "
    "applied in that graph. 'none' keeps the standard graph.",
)
@click.option(
    "--soft-argmax-window",
    type=int,
    default=5,
    show_default=True,
    help="--peak-refinement window_soft_argmax: odd window side.",
)
@click.option(
    "--soft-argmax-beta",
    type=float,
    default=8.0,
    show_default=True,
    help="--peak-refinement window_soft_argmax: inverse temperature.",
)
@click.option(
    "--fuse-bn/--no-fuse-bn",
    default=True,
    show_default=True,
    help="Fold Conv2d/ConvTranspose2d + BatchNorm2d pairs before ONNX tracing "
    "so exported graphs contain zero BatchNormalization nodes.",
)
@click.option(
    "--export-confmaps",
    is_flag=True,
    default=False,
    help="With --peak-refinement window_soft_argmax: also emit raw confidence "
    "maps ('confmaps') for external scorers.",
)
@click.option(
    "--export-query-features",
    is_flag=True,
    default=False,
    help="bbox_detr only: also emit final decoder query embeddings "
    "('pred_query_features', shape (batch, num_queries, hidden_dim)) for "
    "external scorers.",
)
@click.option(
    "--nodes",
    "nodes",
    type=str,
    multiple=True,
    default=(),
    help=(
        "Export only these confmap nodes (single_instance / centered_instance): "
        "repeat or comma-separate. The head is sliced to their channels."
    ),
)
@click.option(
    "--node-prefix",
    "--node_prefix",
    "node_prefix",
    type=str,
    multiple=True,
    default=(),
    help=(
        "Export only the nodes whose name starts with this prefix. Repeat or "
        "comma-separate to export several groups (the union, in model order); "
        "with --nodes, the union too."
    ),
)
@click.option(
    "--strip-prefix/--no-strip-prefix",
    "--strip_prefix",
    "strip_prefix",
    default=False,
    show_default=True,
    help=(
        "Write the --node-prefix nodes under their names without the prefix "
        "(refused when two nodes would get the same name)."
    ),
)
@click.option(
    "--scrub-paths/--no-scrub-paths",
    default=True,
    show_default=True,
    help="With --format safetensors: clear local filesystem paths and private W&B "
    "run metadata from the exported training_config.yaml.",
)
@click.option(
    "--overwrite",
    is_flag=True,
    default=False,
    help="With --format safetensors: overwrite an existing model.safetensors in "
    "the output directory.",
)
def export(
    model_paths: tuple[Path, ...],
    output: Optional[Path],
    fmt: str,
    opset_version: int,
    input_dtype: str,
    network_only: bool,
    max_instances: int,
    max_batch_size: int,
    opt_batch_size: Optional[int],
    input_scale: Optional[float],
    input_height: Optional[int],
    input_width: Optional[int],
    crop_size: Optional[int],
    max_peaks_per_node: int,
    n_line_points: int,
    max_edge_length_ratio: float,
    dist_penalty_weight: float,
    device: str,
    precision: str,
    calibration: tuple,
    calibration_frames: int,
    act_amax: Optional[Path],
    quant_targets: tuple,
    strongly_typed: bool,
    force_precision: bool,
    fp32_attention_logits: Optional[bool],
    peak_threshold: float,
    workspace_size_gb: Optional[float],
    verify: bool,
    peak_refinement: str = "none",
    soft_argmax_window: int = 5,
    soft_argmax_beta: float = 8.0,
    fuse_bn: bool = True,
    export_confmaps: bool = False,
    export_query_features: bool = False,
    nodes: tuple = (),
    node_prefix: Union[str, Tuple[str, ...], None] = (),
    strip_prefix: bool = False,
    scrub_paths: bool = True,
    overwrite: bool = False,
) -> None:
    """Export trained models to ONNX, TensorRT, or weights-only safetensors."""
    fmt = fmt.lower()
    if not model_paths:
        raise click.ClickException("Provide at least one model path to export.")

    if fmt == "safetensors":
        from sleap_nn.checkpoints import export_safetensors

        if nodes or node_prefix:
            raise click.ClickException(
                "--nodes / --node-prefix are only supported for ONNX/TensorRT exports."
            )
        paths = list(model_paths)
        for model_path in paths:
            if output is not None:
                dest_dir = output if len(paths) == 1 else (output / model_path.name)
            else:
                dest_dir = model_path / "exported_safetensors"
            try:
                out_path = export_safetensors(
                    model_path,
                    dest_dir,
                    scrub_paths=scrub_paths,
                    overwrite=overwrite,
                )
            except (FileNotFoundError, FileExistsError, ValueError) as e:
                raise click.ClickException(str(e)) from e
            click.echo(f"Exported safetensors model to: {out_path}")
        return

    import torch

    from sleap_nn.checkpoints import resolve_weights_file

    from sleap_nn.export.exporters import export_to_onnx, export_to_tensorrt
    from sleap_nn.export.exporters.tensorrt_exporter import (
        BACKBONE_SCOPE,
        POSE_HEAD_FP16_SCOPES,
        POSE_HEAD_FP32_EXCLUDE_SCOPES,
    )
    from sleap_nn.export.exporters.onnx_exporter import has_rope
    from sleap_nn.export.metadata import (
        build_base_metadata,
        embed_metadata_in_onnx,
        hash_file,
    )
    from sleap_nn.export.utils import (
        load_training_config,
        warn_on_tiled_export,
        resolve_anchor_part,
        resolve_backbone_source,
        resolve_centroid_method,
        resolve_backbone_type,
        resolve_background_fill,
        resolve_burn_in,
        resolve_class_maps_output_stride,
        resolve_class_names,
        resolve_crop_centering,
        resolve_crop_size,
        resolve_edge_inds,
        resolve_embedding_dim,
        resolve_embedding_input_channels,
        resolve_input_channels,
        resolve_input_scale,
        resolve_input_shape,
        resolve_max_hw,
        resolve_model_type,
        resolve_n_classes,
        resolve_node_names,
        resolve_normalize,
        resolve_output_stride,
        resolve_pafs_output_stride,
    )
    from sleap_nn.export.wrappers import (
        BBoxONNXWrapper,
        BottomUpMultiClassONNXWrapper,
        BottomUpONNXWrapper,
        CenteredInstanceONNXWrapper,
        CentroidONNXWrapper,
        EmbeddingONNXWrapper,
        SingleInstanceONNXWrapper,
        TopDownMultiClassCombinedONNXWrapper,
        TopDownMultiClassONNXWrapper,
        TopDownONNXWrapper,
    )

    if opt_batch_size is not None and fmt == "onnx":
        click.echo(
            "Note: --opt-batch-size only shapes TensorRT engines; it is ignored for "
            "--format onnx (recorded in the export metadata)."
        )
    if opt_batch_size is not None and not 1 <= opt_batch_size <= max_batch_size:
        raise click.ClickException(
            f"--opt-batch-size {opt_batch_size} must be between 1 and "
            f"--max-batch-size ({max_batch_size})."
        )

    quantized = _check_quantization_options(
        fmt,
        precision,
        calibration,
        calibration_frames,
        act_amax,
        quant_targets,
        n_models=len(model_paths),
        device=device,
    )
    if fp32_attention_logits:
        if fmt not in ("tensorrt", "both"):
            raise click.ClickException(
                "--fp32-attention-logits shapes TensorRT engines: use --format "
                "tensorrt or both."
            )
        if precision.lower() != "fp16" and not quantized:
            raise click.ClickException(
                f"--fp32-attention-logits applies to --precision fp16 (and mxfp8 / "
                f"nvfp4, built on fp16), not {precision}: bf16 already accumulates in "
                "fp32, and fp32 / tf32 keep everything in fp32."
            )
        try:
            import tensorrt as _trt
        except ImportError as e:
            raise click.ClickException(
                f"--fp32-attention-logits builds TensorRT engines: TensorRT is not "
                f"installed ({e})."
            )
        del _trt  # TensorRT 10 builds the recipe strongly typed (see the exporter)
    # None (not given): the exporter applies the recipe to plain-ViT backbones.
    fp32_islands = {True: "attention_logits", False: None, None: "auto"}[
        fp32_attention_logits
    ]
    # Unless plain fp16 is asked for, the fp16 warnings below wait for the build: they
    # are dropped only if the rewrite kept logits products and left no softmax
    # unmatched.
    defer_fp16_warnings = fp32_attention_logits is not False and fmt in (
        "tensorrt",
        "both",
    )
    deferred: list = []

    trt_workspace_kwargs = (
        {"workspace_size": int(workspace_size_gb * (1 << 30))}
        if workspace_size_gb is not None
        else {}
    )

    if not model_paths:
        raise click.ClickException("Provide at least one model path to export.")

    model_paths = list(model_paths)
    cfgs = [load_training_config(path) for path in model_paths]
    for cfg in cfgs:
        warn_on_tiled_export(cfg)
    model_types = [resolve_model_type(cfg) for cfg in cfgs]
    backbone_types = [resolve_backbone_type(cfg) for cfg in cfgs]
    # Checkpoints load with their own (unfiltered) configs; `cfgs` describe the
    # exported network, i.e. after the node filter.
    load_cfgs = list(cfgs)
    node_idx = _resolve_export_node_filter(
        cfgs, model_types, nodes, node_prefix, strip_prefix
    )

    # A standalone centroid model is exported from a SINGLE directory; passing two
    # centroid dirs is almost always a mistake (the user likely meant centroid +
    # centered_instance for a top-down bundle). Catch it with a clear message
    # rather than letting it fall through to the generic combination error.
    if len(model_paths) == 2 and all(mt == "centroid" for mt in model_types):
        raise click.ClickException(
            "Received two centroid model directories. A standalone centroid model "
            "is exported from a single directory; a top-down bundle pairs a centroid "
            "directory with a centered_instance (or multi_class_topdown) directory. "
            "Pass one centroid directory for a standalone centroid export."
        )

    if len(model_paths) >= 2 and {"bbox_centernet", "bbox_ssd", "bbox_detr"} & set(
        model_types
    ):
        raise click.ClickException(
            "A bounding-box detector + top-down model pair cannot be exported as one "
            "bundle yet. Export each directory on its own (the detector exports its "
            "network; the centered-instance model exports a network that takes "
            "crops), or run the pair from its checkpoints with `sleap-nn predict "
            "--model_paths <bbox_dir> --model_paths <centered_instance_dir>`."
        )
    from sleap_nn.data.instance_cropping import BBoxCropSpec

    box_scaled = [p for p, c in zip(model_paths, cfgs) if BBoxCropSpec.from_config(c)]
    if box_scaled and len(model_paths) >= 2:
        raise click.ClickException(
            f"{box_scaled[0]} crops each instance's bounding box "
            "(preprocessing.crop_mode='bbox'); combined top-down bundles cut fixed "
            "windows around centroids, so it cannot be exported in one. Export it "
            "alone (the network takes crops) or run it with a box detector via "
            "`sleap-nn predict`."
        )
    if box_scaled:
        logger.warning(
            f"{box_scaled[0]} is a box-scaled centered-instance model "
            "(preprocessing.crop_mode='bbox'): the exported network takes crops "
            "cut by its crop rule, which is recorded in the exported "
            "training_config (data_config.preprocessing.crop_*)."
        )

    if (input_dtype not in ("auto", "uint8") or network_only) and len(model_paths) > 1:
        raise click.ClickException(
            "--input-dtype float32 and --network-only export one model directory "
            "at a time (run `sleap-nn predict` with one -m per exported stage)."
        )

    for c, mt, bt in zip(cfgs, model_types, backbone_types):  # bundles too
        if defer_fp16_warnings:
            deferred.append(
                lambda c=c, mt=mt, bt=bt: _warn_fp16_vit_pose(c, mt, bt, fmt, precision)
            )
        else:
            _warn_fp16_vit_pose(c, mt, bt, fmt, precision)

    refined_peaks = peak_refinement == "window_soft_argmax"
    if refined_peaks and (len(model_paths) != 1 or network_only):
        raise click.ClickException(
            "--peak-refinement applies to a single centered_instance model exported "
            "without --network-only."
        )
    if export_confmaps and not refined_peaks:
        raise click.ClickException(
            "--export-confmaps applies to --peak-refinement window_soft_argmax "
            "exports only."
        )
    if export_query_features and (
        len(model_paths) != 1 or model_types[0] != "bbox_detr"
    ):
        raise click.ClickException(
            "--export-query-features applies to single bbox_detr model exports only."
        )
    if len(model_paths) == 1:
        model_path = model_paths[0]
        cfg = cfgs[0]
        model_type = model_types[0]
        backbone_type = backbone_types[0]
        if refined_peaks and model_type != "centered_instance":
            raise click.ClickException(
                "--peak-refinement applies to centered_instance models."
            )

        if model_type not in (
            "centroid",
            "centered_instance",
            "bottomup",
            "single_instance",
            "multi_class_topdown",
            "multi_class_bottomup",
            "embedding",
            "bbox_centernet",
            "bbox_ssd",
            "bbox_detr",
        ):
            raise click.ClickException(
                f"Model type '{model_type}' is not supported for export yet."
            )

        try:
            ckpt_path = resolve_weights_file(model_path)
        except FileNotFoundError as e:
            raise click.ClickException(str(e)) from e

        lightning_model = _load_lightning_model(
            model_type=model_type,
            backbone_type=backbone_type,
            cfg=load_cfgs[0],
            ckpt_path=ckpt_path,
            device=device,
        )
        _slice_export_head(lightning_model.model, model_type, node_idx.get(0))

        torch_model = lightning_model.model
        torch_model.eval()
        bn_layers_fused = 0
        if fuse_bn and hasattr(torch_model, "fuse_bn_for_export"):
            bn_layers_fused = int(torch_model.fuse_bn_for_export())
        torch_model.to(device)

        export_dir = output or (model_path / "exported")
        export_dir.mkdir(parents=True, exist_ok=True)

        resolved_scale = (
            input_scale if input_scale is not None else resolve_input_scale(cfg)
        )
        output_stride = resolve_output_stride(cfg, model_type)
        resolved_crop_size = (
            (crop_size, crop_size) if crop_size is not None else resolve_crop_size(cfg)
        )
        metadata_max_instances = None
        metadata_max_peaks = None
        metadata_n_classes = None
        metadata_class_names = None
        metadata_embedding_dim = None
        metadata_normalize = None
        metadata_backbone_source = None
        metadata_burn_in = None
        metadata_background_fill = None
        metadata_crop_centering = None
        metadata_max_hw = (None, None)
        metadata_normalization = "0_to_1"
        metadata_prompt_channels = None
        metadata_prompt_sigma = None
        metadata_prompt_vis_power = None
        metadata_prompt_symmetrize_pairs = None
        metadata_oriented_crop_zero_target_prompt_on_fallback = None
        metadata_chirality_flip_idx = None
        metadata_peak_graph = None
        metadata_prompt_space = None
        metadata_prompt_hw = None
        metadata_prompt_stride = None
        prompt_channels = 0
        onnx_dynamic_axes = None

        if model_type == "centered_instance":
            from omegaconf import OmegaConf

            from sleap_nn.architectures.prompt_adapter import PromptSpec
            from sleap_nn.data.oriented_crop import OrientedCropSpec

            ch_flip = getattr(torch_model, "chirality_flip_idx", None)
            if ch_flip is not None:
                metadata_chirality_flip_idx = [
                    int(i) for i in ch_flip.detach().cpu().tolist()
                ]
            _ci_nodes = resolve_node_names(cfg, model_type)
            _pre_cfg = OmegaConf.select(cfg, "data_config.preprocessing", default=None)
            _pspec = PromptSpec.from_preprocessing(_pre_cfg, _ci_nodes)
            if _pspec is not None and _pspec.symmetrize_pairs:
                metadata_prompt_symmetrize_pairs = [
                    (int(a), int(b)) for a, b in _pspec.symmetrize_pairs
                ]
            _ospec = OrientedCropSpec.from_config(cfg)
            if _ospec is not None:
                metadata_oriented_crop_zero_target_prompt_on_fallback = bool(
                    _ospec.zero_target_prompt_on_fallback
                )
            else:
                _zero_fb = OmegaConf.select(
                    cfg,
                    "data_config.preprocessing.oriented_crop_zero_target_prompt_on_fallback",
                    default=None,
                )
                if _zero_fb is not None:
                    metadata_oriented_crop_zero_target_prompt_on_fallback = bool(
                        _zero_fb
                    )

        if model_type == "centroid":
            wrapper = CentroidONNXWrapper(
                torch_model,
                max_instances=max_instances,
                output_stride=output_stride,
                input_scale=resolved_scale,
                peak_threshold=peak_threshold,
            )
            output_names = ["centroids", "centroid_vals", "instance_valid"]
            metadata_max_instances = max_instances
            node_names = resolve_node_names(cfg, model_type)
            edge_inds = resolve_edge_inds(cfg, node_names)
        elif model_type == "centered_instance" and network_only:
            from omegaconf import OmegaConf

            from sleap_nn.export.wrappers.network import (
                NetworkONNXWrapper,
                PromptedNetworkONNXWrapper,
            )

            backbone_mod = getattr(torch_model, "backbone", None)
            prompt_channels = int(getattr(backbone_mod, "prompt_channels", 0) or 0)
            # Auxiliary heads ride along so prediction with the exported network
            # gets ProbPose, ImCorrCoords, and ChiralityHead too.
            head_names = ["CenteredInstanceConfmapsHead"]
            if torch_model.probpose_head is not None:
                head_names.append("ProbPoseHead")
                if torch_model.probpose_head.predict_eoks:
                    head_names.append("ProbPoseEOKS")
            if getattr(torch_model, "imcorr_head", None) is not None:
                head_names.append("ImCorrCoords")
            if getattr(torch_model, "chirality_head", None) is not None:
                head_names.append("ChiralityHead")
            if prompt_channels > 0:
                wrapper = PromptedNetworkONNXWrapper(torch_model, head_names=head_names)
                metadata_prompt_channels = prompt_channels
                metadata_prompt_sigma = float(
                    getattr(backbone_mod, "prompt_sigma", 16.0) or 16.0
                )
                bb_vp = getattr(backbone_mod, "prompt_vis_power", None)
                pre_vp = OmegaConf.select(
                    cfg, "data_config.preprocessing.prompt_vis_power", default=None
                )
                if bb_vp is not None and float(bb_vp) != 1.0:
                    metadata_prompt_vis_power = float(bb_vp)
                elif pre_vp is not None:
                    metadata_prompt_vis_power = float(pre_vp)
                else:
                    metadata_prompt_vis_power = 1.0
            else:
                wrapper = NetworkONNXWrapper(torch_model, head_names=head_names)
            output_names = list(head_names)
            node_names = resolve_node_names(cfg, model_type)
            edge_inds = resolve_edge_inds(cfg, node_names)
        elif model_type == "centered_instance" and refined_peaks:
            from omegaconf import OmegaConf

            from sleap_nn.export.wrappers.refined_peaks import RefinedPeaksONNXWrapper

            backbone_mod = getattr(torch_model, "backbone", None)
            prompt_channels = int(getattr(backbone_mod, "prompt_channels", 0) or 0)
            node_names = resolve_node_names(cfg, model_type)
            edge_inds = resolve_edge_inds(cfg, node_names)
            wrapper = RefinedPeaksONNXWrapper(
                torch_model,
                n_nodes=len(node_names),
                output_stride=output_stride,
                input_scale=resolved_scale,
                window=soft_argmax_window,
                beta=soft_argmax_beta,
                prompt_channels=prompt_channels,
                export_confmaps=export_confmaps,
                fuse_bn=False,
            )
            wrapper.bn_layers_fused = bn_layers_fused
            output_names = wrapper.output_names
            onnx_dynamic_axes = {
                name: {0: "batch"} for name in wrapper.input_names + output_names
            }
            if prompt_channels > 0:
                metadata_prompt_channels = prompt_channels
                metadata_prompt_sigma = float(
                    getattr(backbone_mod, "prompt_sigma", 16.0) or 16.0
                )
                bb_vp = getattr(backbone_mod, "prompt_vis_power", None)
                pre_vp = OmegaConf.select(
                    cfg, "data_config.preprocessing.prompt_vis_power", default=None
                )
                if bb_vp is not None and float(bb_vp) != 1.0:
                    metadata_prompt_vis_power = float(bb_vp)
                elif pre_vp is not None:
                    metadata_prompt_vis_power = float(pre_vp)
                else:
                    metadata_prompt_vis_power = 1.0
            metadata_peak_graph = {
                "refinement": "window_soft_argmax",
                "window": wrapper.window,
                "beta": wrapper.beta,
                "output_stride": output_stride,
                "inputs": wrapper.input_names,
                "outputs": output_names,
                "peaks_px": "(batch, n_nodes, 2) x, y in crop pixels",
                "thresholds_applied": False,
                "has_imcorr": wrapper.has_imcorr,
                "has_probpose": wrapper.has_probpose,
                "has_eoks": wrapper.has_eoks,
                "has_chirality": wrapper.has_chirality,
                "chirality_view_factored": bool(
                    getattr(torch_model, "chirality_view_factored", False)
                ),
                "export_confmaps": wrapper.export_confmaps,
                "bn_layers_fused": bn_layers_fused,
            }
        elif model_type == "centered_instance":
            if (
                int(
                    getattr(
                        getattr(torch_model, "backbone", None), "prompt_channels", 0
                    )
                    or 0
                )
                > 0
            ):
                logger.warning(
                    "Exporting a spatially prompted centered_instance model without "
                    "--network-only produces a 1-input box-only graph (prompts omitted). "
                    "Pass --network-only to export the 2-input (image, prompt_maps) graph "
                    "for prompted Stage-1 -> Stage-2 inference."
                )
            wrapper = CenteredInstanceONNXWrapper(
                torch_model,
                output_stride=output_stride,
                input_scale=resolved_scale,
                peak_threshold=peak_threshold,
            )
            output_names = ["peaks", "peak_vals"]
            node_names = resolve_node_names(cfg, model_type)
            edge_inds = resolve_edge_inds(cfg, node_names)
        elif model_type == "bottomup":
            node_names = resolve_node_names(cfg, model_type)
            edge_inds = resolve_edge_inds(cfg, node_names)
            pafs_output_stride = resolve_pafs_output_stride(cfg)
            wrapper = BottomUpONNXWrapper(
                torch_model,
                skeleton_edges=edge_inds,
                n_nodes=len(node_names),
                max_peaks_per_node=max_peaks_per_node,
                n_line_points=n_line_points,
                cms_output_stride=output_stride,
                pafs_output_stride=pafs_output_stride,
                max_edge_length_ratio=max_edge_length_ratio,
                dist_penalty_weight=dist_penalty_weight,
                input_scale=resolved_scale,
                peak_threshold=peak_threshold,
            )
            output_names = [
                "peaks",
                "peak_vals",
                "peak_mask",
                "line_scores",
                "candidate_mask",
            ]
            metadata_max_peaks = max_peaks_per_node
        elif model_type == "single_instance":
            wrapper = SingleInstanceONNXWrapper(
                torch_model,
                output_stride=output_stride,
                input_scale=resolved_scale,
                peak_threshold=peak_threshold,
            )
            output_names = ["peaks", "peak_vals"]
            node_names = resolve_node_names(cfg, model_type)
            edge_inds = resolve_edge_inds(cfg, node_names)
        elif model_type == "multi_class_topdown":
            n_classes = resolve_n_classes(cfg, model_type)
            class_names = resolve_class_names(cfg, model_type)
            wrapper = TopDownMultiClassONNXWrapper(
                torch_model,
                output_stride=output_stride,
                input_scale=resolved_scale,
                n_classes=n_classes,
                peak_threshold=peak_threshold,
            )
            output_names = ["peaks", "peak_vals", "class_logits"]
            node_names = resolve_node_names(cfg, model_type)
            edge_inds = resolve_edge_inds(cfg, node_names)
            metadata_n_classes = n_classes
            metadata_class_names = class_names
        elif model_type == "multi_class_bottomup":
            node_names = resolve_node_names(cfg, model_type)
            edge_inds = resolve_edge_inds(cfg, node_names)
            n_classes = resolve_n_classes(cfg, model_type)
            class_names = resolve_class_names(cfg, model_type)
            class_maps_output_stride = resolve_class_maps_output_stride(cfg)
            wrapper = BottomUpMultiClassONNXWrapper(
                torch_model,
                n_nodes=len(node_names),
                n_classes=n_classes,
                max_peaks_per_node=max_peaks_per_node,
                cms_output_stride=output_stride,
                class_maps_output_stride=class_maps_output_stride,
                input_scale=resolved_scale,
                peak_threshold=peak_threshold,
            )
            output_names = ["peaks", "peak_vals", "peak_mask", "class_probs"]
            metadata_max_peaks = max_peaks_per_node
            metadata_n_classes = n_classes
            metadata_class_names = class_names
        elif model_type == "embedding":
            # Re-ID head: crop -> appearance vector. Simplest wrapper (single output,
            # no peak finding, no skeleton). Input is the grayscale crop the embedder
            # standardizes per-crop (the wrapper does not /255).
            wrapper = EmbeddingONNXWrapper(
                torch_model, normalize=resolve_normalize(cfg)
            )
            output_names = ["embedding"]
            # No skeleton semantics for an appearance model.
            node_names = []
            edge_inds = []
            metadata_embedding_dim = resolve_embedding_dim(cfg)
            metadata_normalize = resolve_normalize(cfg)
            metadata_backbone_source = resolve_backbone_source(cfg)
            metadata_burn_in = resolve_burn_in(cfg)
            metadata_background_fill = resolve_background_fill(cfg)
            metadata_crop_centering = resolve_crop_centering(cfg)
            metadata_max_hw = resolve_max_hw(cfg)
            metadata_normalization = "per_crop_standardize"
            trained_crop = resolve_crop_size(cfg)
            if crop_size is not None and trained_crop != (crop_size, crop_size):
                # Native inference always crops at the TRAINED size (it rejects
                # overriding it); an export at another size feeds the embedder
                # crops it was never fitted on.
                logger.warning(
                    f"--crop-size {crop_size} does not match the crop size this "
                    f"embedding model was trained on ({trained_crop}). The exported "
                    "graph will embed crops of a different size -- the animal "
                    "appears at a different scale than in training -- and its "
                    "vectors will not match native `sleap-nn predict` inference. "
                    "Omit --crop-size to export at the trained size."
                )
            if metadata_burn_in:
                # The single-input ONNX graph standardizes over the WHOLE crop; a
                # burn_in model's native inference standardizes over the foreground
                # (mask) only and fills the background. The exported embeddings will
                # therefore DIVERGE from native masked inference. Recorded in metadata.
                logger.warning(
                    "Exporting a mask-burn-in embedding model "
                    f"(background_fill='{metadata_background_fill}'): the ONNX graph "
                    "does a MASKLESS whole-crop standardize and cannot reproduce the "
                    "masked (foreground-only) standardize used at training/native "
                    "inference, so exported embeddings will diverge. Use the native "
                    "`sleap-nn predict ... --save_embeddings slp` path for exact "
                    "parity, or train/export a burn_in=False model for a faithful "
                    "single-input ONNX embedder."
                )
        elif model_type in ("bbox_centernet", "bbox_ssd", "bbox_detr"):
            # Detectors export the network only (decoder-ready head outputs);
            # `ExportedBBoxLayer` decodes with the same BBoxDecoder as the
            # checkpoint path, rebuilt from the copied training config.
            from sleap_nn.data.bboxes import bbox_head_categories

            # The graph takes model-input-sized frames; `ExportedBBoxLayer` applies
            # `input_scale` and the stride padding on the host (the metadata keeps
            # the scale for it).
            wrapper = BBoxONNXWrapper(
                torch_model,
                model_type=model_type,
                export_query_features=export_query_features,
            )
            output_names = wrapper.output_names
            node_names = []
            edge_inds = []
            metadata_class_names = bbox_head_categories(
                model_type, cfg.model_config.head_configs
            )
            metadata_n_classes = len(metadata_class_names)
            metadata_max_instances = max_instances
            metadata_max_hw = resolve_max_hw(cfg)
            if input_height is not None or input_width is not None:
                # The graph is traced at --input-height / --input-width (below):
                # the host must fit frames to that size, not the training size.
                metadata_max_hw = (
                    input_height if input_height is not None else metadata_max_hw[0],
                    input_width if input_width is not None else metadata_max_hw[1],
                )
        else:
            raise click.ClickException(
                f"Model type '{model_type}' is not supported for export yet."
            )

        wrapper.eval()
        wrapper.to(device)

        input_shape = resolve_input_shape(
            cfg, input_height=input_height, input_width=input_width
        )
        input_channels = resolve_input_channels(cfg)
        if model_type == "embedding":
            # The embedder consumes a fixed-size grayscale CROP, not a full frame:
            # size the export input from the crop size + the (grayscale) data
            # channels. A 3ch ImageNet backbone repeats gray->3ch internally.
            if resolved_crop_size is None:
                raise click.ClickException(
                    "Embedding export requires a crop size. Provide --crop-size or "
                    "set data_config.preprocessing.crop_size."
                )
            crop_h, crop_w = resolved_crop_size
            input_channels = resolve_embedding_input_channels(cfg)
            input_shape = (1, input_channels, crop_h, crop_w)
        elif (
            model_type in ("centered_instance", "multi_class_topdown")
            and resolved_crop_size is not None
            and input_height is None
            and input_width is None
        ):
            # These wrappers take crops: trace at the crop size, the only size the
            # model sees -- and the size a RoPE backbone's static-H/W export fixes.
            input_shape = (input_shape[0], input_shape[1], *resolved_crop_size)
        if model_type in ("bbox_centernet", "bbox_ssd", "bbox_detr"):
            # Trace on a model-input-sized frame (scaled, stride-padded). A
            # `bbox_detr` model's frames are letterboxed / squashed to
            # max_height x max_width on the host first, so that is the size here;
            # a RoPE encoder (DINOv3) exports at exactly that size (static H/W).
            max_stride = int(
                cfg.model_config.backbone_config[backbone_type]["max_stride"]
            )
            if model_type == "bbox_detr":
                token_stride = int(
                    getattr(getattr(torch_model, "backbone", None), "stride", 0)
                    or max_stride
                )
                if input_height is not None and (
                    input_height <= 0 or input_height % token_stride != 0
                ):
                    raise click.ClickException(
                        f"--input-height {input_height} must be a positive multiple "
                        f"of the detector token stride ({token_stride})."
                    )
                if input_width is not None and (
                    input_width <= 0 or input_width % token_stride != 0
                ):
                    raise click.ClickException(
                        f"--input-width {input_width} must be a positive multiple "
                        f"of the detector token stride ({token_stride})."
                    )
            _, c, h, w = input_shape
            h = math.ceil(h * resolved_scale / max_stride) * max_stride
            w = math.ceil(w * resolved_scale / max_stride) * max_stride
            input_shape = (1, c, h, w)
        model_out_path = export_dir / "model.onnx"
        is_detector = model_type in ("bbox_centernet", "bbox_ssd", "bbox_detr")
        if input_dtype == "auto":
            # A new export type, so its default may match checkpoint inference;
            # every other type keeps the uint8 input it always had.
            input_dtype = (
                "float32" if model_type == "bbox_detr" or refined_peaks else "uint8"
            )
        if refined_peaks and input_dtype != "float32":
            raise click.ClickException(
                "--peak-refinement window_soft_argmax graphs take float32 input."
            )
        if network_only and model_type != "centered_instance":
            raise click.ClickException(
                "--network-only applies to centered_instance models (box detectors "
                "always export their network only)."
            )
        if input_dtype != "uint8" and not (
            is_detector or network_only or refined_peaks
        ):
            raise click.ClickException(
                "--input-dtype float32 applies to box detectors and --network-only "
                "exports only (their inputs are prepared on the host); other models "
                "take uint8."
            )
        graph_dtype = torch.float32 if input_dtype == "float32" else torch.uint8
        if defer_fp16_warnings:
            deferred.append(lambda: _warn_fp16_detr(model_type, fmt, precision))
        else:
            _warn_fp16_detr(model_type, fmt, precision)
        if network_only:
            # The host scales each crop by preprocessing.scale and pads it to the
            # backbone's max_stride before the network: trace (and profile) at that
            # size, the only one the graph will see.
            if any(
                v is not None
                for v in (input_scale, crop_size, input_height, input_width)
            ):
                raise click.ClickException(
                    "--network-only exports the network at the size the checkpoint "
                    "pipeline feeds it (the trained crop size x the trained scale, "
                    "padded to the backbone's stride): --input-scale, --crop-size, "
                    "--input-height and --input-width do not apply."
                )
            if resolved_crop_size is None:
                raise click.ClickException(
                    "--network-only needs the model's crop size "
                    "(data_config.preprocessing.crop_size)."
                )
            ns = int(cfg.model_config.backbone_config[backbone_type]["max_stride"])
            nh, nw = _network_only_hw(resolved_crop_size, resolved_scale, ns)
            input_shape = (input_shape[0], input_shape[1], nh, nw)

        extra_inputs = None
        if (network_only or refined_peaks) and prompt_channels > 0:
            prompt_hw = tuple(input_shape[2:4])
            if refined_peaks:
                try:
                    prompt_hw = wrapper.prompt_hw(prompt_hw)
                except ValueError as e:
                    # Token-space adapters pool a full-resolution prompt in the graph.
                    logger.warning(f"{e} The graph takes the prompt at crop size.")
                    wrapper.prompt_space, wrapper.prompt_stride = "image", 1
            metadata_prompt_space = wrapper.prompt_space if refined_peaks else "image"
            metadata_prompt_stride = wrapper.prompt_stride if refined_peaks else 1
            metadata_prompt_hw = (int(prompt_hw[0]), int(prompt_hw[1]))
            extra_inputs = {
                "prompt_maps": (
                    (input_shape[0], prompt_channels, *metadata_prompt_hw),
                    torch.float32,
                )
            }

        export_to_onnx(
            wrapper,
            model_out_path,
            input_shape=input_shape,
            input_dtype=graph_dtype,
            opset_version=opset_version,
            output_names=output_names,
            # A bbox_detr graph's two-stage proposals and decoder grid are fixed at
            # trace time, and the host always fits frames to max_height x max_width:
            # a static height / width is the only correct graph.
            static_hw=True if model_type == "bbox_detr" or refined_peaks else None,
            dynamic_axes=onnx_dynamic_axes,
            verify=verify,
            extra_inputs=extra_inputs,
        )
        if refined_peaks:
            from sleap_nn.export.wrappers.refined_peaks import pin_output_dims

            pin_output_dims(model_out_path, wrapper.output_shapes)

        cfg_out = cfg if node_idx else None
        if is_detector and (input_height is not None or input_width is not None):
            # The predictors size frames from the copied training config: it must
            # carry the size the graph was traced at, as the metadata does.
            import copy

            cfg_out = copy.deepcopy(cfg)
            cfg_out.data_config.preprocessing.max_height = metadata_max_hw[0]
            cfg_out.data_config.preprocessing.max_width = metadata_max_hw[1]
        training_config_path = _copy_training_config(
            model_path, export_dir, None, cfg=cfg_out
        )
        if training_config_path is not None:
            training_config_hash = hash_file(training_config_path)
            training_config_text = training_config_path.read_text()
        else:
            training_config_hash = ""
            training_config_text = None

        # A refined-peaks graph applies no peak threshold: record none.
        metadata_peak_threshold = (
            None if metadata_peak_graph is not None else peak_threshold
        )
        metadata = build_base_metadata(
            export_format="onnx",
            model_type=model_type,
            model_name=model_path.name,
            checkpoint_path=str(ckpt_path),
            backbone=backbone_type,
            n_nodes=len(node_names),
            n_edges=len(edge_inds),
            node_names=node_names,
            edge_inds=edge_inds,
            input_scale=resolved_scale,
            input_channels=input_channels,
            output_stride=output_stride,
            crop_size=resolved_crop_size,
            max_instances=metadata_max_instances,
            max_peaks_per_node=metadata_max_peaks,
            max_batch_size=max_batch_size,
            precision="fp32",
            training_config_hash=training_config_hash,
            training_config_embedded=training_config_text is not None,
            input_dtype=input_dtype,
            normalization=metadata_normalization,
            n_classes=metadata_n_classes,
            class_names=metadata_class_names,
            peak_threshold=metadata_peak_threshold,
            anchor_part=resolve_anchor_part(cfg, model_type),
            embedding_dim=metadata_embedding_dim,
            normalize=metadata_normalize,
            backbone_source=metadata_backbone_source,
            burn_in=metadata_burn_in,
            background_fill=metadata_background_fill,
            centroid_method=resolve_centroid_method(cfg, model_type),
            crop_centering=metadata_crop_centering,
            max_height=metadata_max_hw[0],
            max_width=metadata_max_hw[1],
            prompt_channels=metadata_prompt_channels,
            prompt_sigma=metadata_prompt_sigma,
            prompt_vis_power=metadata_prompt_vis_power,
            prompt_symmetrize_pairs=metadata_prompt_symmetrize_pairs,
            oriented_crop_zero_target_prompt_on_fallback=(
                metadata_oriented_crop_zero_target_prompt_on_fallback
            ),
            prompt_space=metadata_prompt_space,
            prompt_hw=metadata_prompt_hw,
            prompt_stride=metadata_prompt_stride,
            chirality_flip_idx=metadata_chirality_flip_idx,
            peak_graph=metadata_peak_graph,
        )

        metadata.save(export_dir / "export_metadata.json")
        if network_only:
            _mark_network_only(export_dir / "export_metadata.json", output_names)
        if opt_batch_size is not None:
            _record_build(
                export_dir / "export_metadata.json",
                {
                    "opt_batch_size": opt_batch_size,
                    "opt_batch_size_applies_to": "tensorrt",
                },
            )

        if training_config_text is not None:
            try:
                embed_metadata_in_onnx(model_out_path, metadata, training_config_text)
            except ImportError:
                pass

        # Export to TensorRT if requested
        if fmt in ("tensorrt", "both"):
            trt_out_path = export_dir / "model.trt"
            B, C, H, W = input_shape

            # For centered_instance, single_instance, and embedding models, use the
            # crop size for TensorRT shape profiles since inference uses cropped inputs
            if network_only or refined_peaks or model_type == "bbox_detr":
                # Exactly the size the host sends (traced above).
                trt_input_shape = input_shape
                trt_min_shape = (1, C, H, W)
                trt_opt_shape = (opt_batch_size or 1, C, H, W)
                trt_max_shape = (max_batch_size, C, H, W)
            elif model_type in ("centered_instance", "single_instance", "embedding"):
                if resolved_crop_size is not None:
                    crop_h, crop_w = resolved_crop_size
                    trt_input_shape = (1, C, crop_h, crop_w)
                    # Use crop size for min/opt, allow flexibility for max
                    trt_min_shape = (1, C, crop_h, crop_w)
                    trt_opt_shape = (opt_batch_size or 1, C, crop_h, crop_w)
                    trt_max_shape = (max_batch_size, C, crop_h * 2, crop_w * 2)
                else:
                    trt_input_shape = input_shape
                    trt_min_shape = None
                    trt_opt_shape = None
                    trt_max_shape = (max_batch_size, C, H * 2, W * 2)
            else:
                trt_input_shape = input_shape
                trt_min_shape = None
                trt_opt_shape = None
                trt_max_shape = (max_batch_size, C, H * 2, W * 2)

            if opt_batch_size is not None and trt_opt_shape is None:
                trt_opt_shape = (opt_batch_size,) + tuple(trt_input_shape[1:])
            # Graphs that compute coordinates keep every layer outside the backbone
            # in fp32 under bf16; under fp16, centered-instance models with pose
            # heads (ProbPose / ImCorr / Chirality / CosineConv2d) use multi-scope
            # FP16-E with explicit fp32 exclusions for sensitive ops and heads.
            coords_in_graph = not network_only and model_type != "embedding"
            from sleap_nn.architectures.heads import CosineConv2d

            has_fp16_pose_head = model_type == "centered_instance" and (
                getattr(torch_model, "probpose_head", None) is not None
                or getattr(torch_model, "imcorr_head", None) is not None
                or getattr(torch_model, "chirality_head", None) is not None
                or any(
                    isinstance(m, CosineConv2d)
                    for hl in (getattr(torch_model, "head_layers", None) or ())
                    for m in hl.modules()
                )
            )
            # mxfp8 / nvfp4 quantize linear layers of this same FP16-E graph.
            if (
                (precision.lower() == "fp16" or quantized)
                and coords_in_graph
                and has_fp16_pose_head
            ):
                trt_scope = POSE_HEAD_FP16_SCOPES
                trt_fp16_exclude = POSE_HEAD_FP32_EXCLUDE_SCOPES
            else:
                trt_scope = BACKBONE_SCOPE if coords_in_graph else None
                trt_fp16_exclude = None
            quant_spec = None
            if quantized:
                quant_spec = _build_quantization_spec(
                    precision.lower(),
                    torch_model=torch_model,
                    wrapper=wrapper,
                    model_type=model_type,
                    model_path=model_path,
                    ckpt_path=ckpt_path,
                    onnx_path=model_out_path,
                    cfg=cfg,
                    backbone_type=backbone_type,
                    quant_targets=quant_targets,
                    act_amax=act_amax,
                    calibration=calibration,
                    calibration_frames=calibration_frames,
                    graph_shape=tuple(trt_input_shape),
                    input_scale=resolved_scale,
                    max_hw=metadata_max_hw,
                    input_dtype=input_dtype,
                    input_channels=input_channels,
                    device=device,
                )
            build_info = {}
            try:
                export_to_tensorrt(
                    wrapper,
                    trt_out_path,
                    input_shape=trt_input_shape,
                    input_dtype=graph_dtype,
                    precision=precision,
                    min_shape=trt_min_shape,
                    opt_shape=trt_opt_shape,
                    max_shape=trt_max_shape,
                    opt_batch_size=opt_batch_size,
                    **trt_workspace_kwargs,
                    verbose=True,
                    _bf16_fp32_outside=trt_scope,
                    _fp16_exclude_scopes=trt_fp16_exclude,
                    _build_info=build_info,
                    strongly_typed=strongly_typed,
                    force_precision=force_precision,
                    fp32_islands=fp32_islands,
                    extra_inputs=extra_inputs,
                    quantization=quant_spec,
                )
            except BaseException:
                # A failed build still prints the warnings held back above.
                _emit_deferred_warnings(deferred, {})
                raise
            # Update metadata for TensorRT
            trt_metadata = build_base_metadata(
                export_format="tensorrt",
                model_type=model_type,
                model_name=model_path.name,
                checkpoint_path=str(ckpt_path),
                backbone=backbone_type,
                n_nodes=len(node_names),
                n_edges=len(edge_inds),
                node_names=node_names,
                edge_inds=edge_inds,
                input_scale=resolved_scale,
                input_channels=input_channels,
                output_stride=output_stride,
                crop_size=resolved_crop_size,
                max_instances=metadata_max_instances,
                max_peaks_per_node=metadata_max_peaks,
                max_batch_size=max_batch_size,
                precision=precision,
                training_config_hash=training_config_hash,
                training_config_embedded=training_config_text is not None,
                input_dtype=input_dtype,
                normalization=metadata_normalization,
                n_classes=metadata_n_classes,
                class_names=metadata_class_names,
                peak_threshold=metadata_peak_threshold,
                anchor_part=resolve_anchor_part(cfg, model_type),
                embedding_dim=metadata_embedding_dim,
                normalize=metadata_normalize,
                backbone_source=metadata_backbone_source,
                burn_in=metadata_burn_in,
                background_fill=metadata_background_fill,
                centroid_method=resolve_centroid_method(cfg, model_type),
                crop_centering=metadata_crop_centering,
                max_height=metadata_max_hw[0],
                max_width=metadata_max_hw[1],
                prompt_channels=metadata_prompt_channels,
                prompt_sigma=metadata_prompt_sigma,
                prompt_vis_power=metadata_prompt_vis_power,
                prompt_symmetrize_pairs=metadata_prompt_symmetrize_pairs,
                oriented_crop_zero_target_prompt_on_fallback=(
                    metadata_oriented_crop_zero_target_prompt_on_fallback
                ),
                prompt_space=metadata_prompt_space,
                prompt_hw=metadata_prompt_hw,
                prompt_stride=metadata_prompt_stride,
                chirality_flip_idx=metadata_chirality_flip_idx,
                peak_graph=metadata_peak_graph,
            )
            trt_metadata.save(export_dir / "model.trt.metadata.json")
            if network_only:
                _mark_network_only(export_dir / "model.trt.metadata.json", output_names)
            _record_build(export_dir / "model.trt.metadata.json", build_info)
            _emit_deferred_warnings(deferred, build_info)
        return

    if len(model_paths) == 2 and set(model_types) == {
        "centroid",
        "centered_instance",
    }:
        centroid_idx = model_types.index("centroid")
        instance_idx = model_types.index("centered_instance")

        centroid_path = model_paths[centroid_idx]
        instance_path = model_paths[instance_idx]
        centroid_cfg = cfgs[centroid_idx]
        instance_cfg = cfgs[instance_idx]
        centroid_backbone = backbone_types[centroid_idx]
        instance_backbone = backbone_types[instance_idx]

        try:
            centroid_ckpt = resolve_weights_file(centroid_path)
            instance_ckpt = resolve_weights_file(instance_path)
        except FileNotFoundError as e:
            raise click.ClickException(str(e)) from e

        centroid_model = _load_lightning_model(
            model_type="centroid",
            backbone_type=centroid_backbone,
            cfg=centroid_cfg,
            ckpt_path=centroid_ckpt,
            device=device,
        ).model
        instance_model = _load_lightning_model(
            model_type="centered_instance",
            backbone_type=instance_backbone,
            cfg=load_cfgs[instance_idx],
            ckpt_path=instance_ckpt,
            device=device,
        ).model
        _slice_export_head(
            instance_model, "centered_instance", node_idx.get(instance_idx)
        )

        centroid_model.eval()
        instance_model.eval()
        if fuse_bn:
            if hasattr(centroid_model, "fuse_bn_for_export"):
                centroid_model.fuse_bn_for_export()
            if hasattr(instance_model, "fuse_bn_for_export"):
                instance_model.fuse_bn_for_export()
        centroid_model.to(device)
        instance_model.to(device)

        export_dir = output or (centroid_path / "exported_topdown")
        export_dir.mkdir(parents=True, exist_ok=True)

        centroid_scale = (
            input_scale
            if input_scale is not None
            else resolve_input_scale(centroid_cfg)
        )
        instance_scale = (
            input_scale
            if input_scale is not None
            else resolve_input_scale(instance_cfg)
        )
        centroid_stride = resolve_output_stride(centroid_cfg, "centroid")
        instance_stride = resolve_output_stride(instance_cfg, "centered_instance")

        resolved_crop = resolve_crop_size(instance_cfg)
        if crop_size is not None:
            resolved_crop = (crop_size, crop_size)
        if resolved_crop is None:
            raise click.ClickException(
                "Top-down export requires crop_size. Provide --crop-size or ensure "
                "data_config.preprocessing.crop_size is set."
            )

        node_names = resolve_node_names(instance_cfg, "centered_instance")
        edge_inds = resolve_edge_inds(instance_cfg, node_names)

        wrapper = TopDownONNXWrapper(
            centroid_model=centroid_model,
            instance_model=instance_model,
            max_instances=max_instances,
            crop_size=resolved_crop,
            centroid_output_stride=centroid_stride,
            instance_output_stride=instance_stride,
            centroid_input_scale=centroid_scale,
            instance_input_scale=instance_scale,
            n_nodes=len(node_names),
            centroid_peak_threshold=peak_threshold,
            instance_peak_threshold=peak_threshold,
        )
        wrapper.eval()
        wrapper.to(device)

        input_shape = resolve_input_shape(
            centroid_cfg, input_height=input_height, input_width=input_width
        )
        model_out_path = export_dir / "model.onnx"

        export_to_onnx(
            wrapper,
            model_out_path,
            input_shape=input_shape,
            input_dtype=torch.uint8,
            opset_version=opset_version,
            output_names=[
                "centroids",
                "centroid_vals",
                "peaks",
                "peak_vals",
                "instance_valid",
            ],
            verify=verify,
            # Only the centroid model sees the frame size; the instance model
            # always receives fixed-size crops, so its RoPE grid never changes.
            static_hw=has_rope(centroid_model),
        )

        centroid_cfg_path = _copy_training_config(centroid_path, export_dir, "centroid")
        instance_cfg_path = _copy_training_config(
            instance_path,
            export_dir,
            "centered_instance",
            cfg=instance_cfg if node_idx else None,
        )
        config_payload = {}
        config_hashes = []
        if centroid_cfg_path is not None:
            config_payload["centroid"] = centroid_cfg_path.read_text()
            config_hashes.append(f"centroid:{hash_file(centroid_cfg_path)}")
        if instance_cfg_path is not None:
            config_payload["centered_instance"] = instance_cfg_path.read_text()
            config_hashes.append(f"centered_instance:{hash_file(instance_cfg_path)}")

        training_config_hash = ";".join(config_hashes) if config_hashes else ""
        training_config_text = json.dumps(config_payload) if config_payload else None

        metadata = build_base_metadata(
            export_format="onnx",
            model_type="topdown",
            model_name=f"{centroid_path.name}+{instance_path.name}",
            checkpoint_path=(
                f"centroid:{centroid_ckpt};centered_instance:{instance_ckpt}"
            ),
            backbone=(
                f"centroid:{centroid_backbone};centered_instance:{instance_backbone}"
            ),
            n_nodes=len(node_names),
            n_edges=len(edge_inds),
            node_names=node_names,
            edge_inds=edge_inds,
            input_scale=centroid_scale,
            input_channels=resolve_input_channels(centroid_cfg),
            output_stride=instance_stride,
            crop_size=resolved_crop,
            max_instances=max_instances,
            max_batch_size=max_batch_size,
            precision="fp32",
            training_config_hash=training_config_hash,
            training_config_embedded=training_config_text is not None,
            input_dtype="uint8",
            normalization="0_to_1",
            peak_threshold=peak_threshold,
            anchor_part=resolve_anchor_part(centroid_cfg, "centroid"),
            centroid_method=resolve_centroid_method(centroid_cfg, "centroid"),
        )

        metadata.save(export_dir / "export_metadata.json")

        if training_config_text is not None:
            try:
                embed_metadata_in_onnx(model_out_path, metadata, training_config_text)
            except ImportError:
                pass

        # Export to TensorRT if requested
        if fmt in ("tensorrt", "both"):
            trt_out_path = export_dir / "model.trt"
            B, C, H, W = input_shape
            build_info = {}
            try:
                export_to_tensorrt(
                    wrapper,
                    trt_out_path,
                    input_shape=input_shape,
                    input_dtype=torch.uint8,
                    precision=precision,
                    max_shape=(max_batch_size, C, H * 2, W * 2),
                    opt_shape=(
                        (opt_batch_size, C, H, W)
                        if opt_batch_size is not None
                        else None
                    ),
                    opt_batch_size=opt_batch_size,
                    **trt_workspace_kwargs,
                    verbose=True,
                    # As for the ONNX graph: only the centroid model sees the frame.
                    static_hw=has_rope(centroid_model),
                    _bf16_fp32_outside=BACKBONE_SCOPE,
                    _build_info=build_info,
                    strongly_typed=strongly_typed,
                    force_precision=force_precision,
                    fp32_islands=fp32_islands,
                )
            except BaseException:
                # A failed build still prints the warnings held back above.
                _emit_deferred_warnings(deferred, {})
                raise
            # Update metadata for TensorRT
            trt_metadata = build_base_metadata(
                export_format="tensorrt",
                model_type="topdown",
                model_name=f"{centroid_path.name}+{instance_path.name}",
                checkpoint_path=(
                    f"centroid:{centroid_ckpt};centered_instance:{instance_ckpt}"
                ),
                backbone=(
                    f"centroid:{centroid_backbone};centered_instance:{instance_backbone}"
                ),
                n_nodes=len(node_names),
                n_edges=len(edge_inds),
                node_names=node_names,
                edge_inds=edge_inds,
                input_scale=centroid_scale,
                input_channels=resolve_input_channels(centroid_cfg),
                output_stride=instance_stride,
                crop_size=resolved_crop,
                max_instances=max_instances,
                max_batch_size=max_batch_size,
                precision=precision,
                training_config_hash=training_config_hash,
                training_config_embedded=training_config_text is not None,
                input_dtype="uint8",
                normalization="0_to_1",
                peak_threshold=peak_threshold,
                anchor_part=resolve_anchor_part(centroid_cfg, "centroid"),
                centroid_method=resolve_centroid_method(centroid_cfg, "centroid"),
            )
            trt_metadata.save(export_dir / "model.trt.metadata.json")
            _record_build(export_dir / "model.trt.metadata.json", build_info)
            _emit_deferred_warnings(deferred, build_info)
        return

    # Combined multiclass top-down export (centroid + multi_class_topdown)
    if len(model_paths) == 2 and set(model_types) == {
        "centroid",
        "multi_class_topdown",
    }:
        centroid_idx = model_types.index("centroid")
        instance_idx = model_types.index("multi_class_topdown")

        centroid_path = model_paths[centroid_idx]
        instance_path = model_paths[instance_idx]
        centroid_cfg = cfgs[centroid_idx]
        instance_cfg = cfgs[instance_idx]
        centroid_backbone = backbone_types[centroid_idx]
        instance_backbone = backbone_types[instance_idx]

        try:
            centroid_ckpt = resolve_weights_file(centroid_path)
            instance_ckpt = resolve_weights_file(instance_path)
        except FileNotFoundError as e:
            raise click.ClickException(str(e)) from e

        centroid_model = _load_lightning_model(
            model_type="centroid",
            backbone_type=centroid_backbone,
            cfg=centroid_cfg,
            ckpt_path=centroid_ckpt,
            device=device,
        ).model
        instance_model = _load_lightning_model(
            model_type="multi_class_topdown",
            backbone_type=instance_backbone,
            cfg=instance_cfg,
            ckpt_path=instance_ckpt,
            device=device,
        ).model

        centroid_model.eval()
        instance_model.eval()
        if fuse_bn:
            if hasattr(centroid_model, "fuse_bn_for_export"):
                centroid_model.fuse_bn_for_export()
            if hasattr(instance_model, "fuse_bn_for_export"):
                instance_model.fuse_bn_for_export()
        centroid_model.to(device)
        instance_model.to(device)

        export_dir = output or (centroid_path / "exported_multi_class_topdown")
        export_dir.mkdir(parents=True, exist_ok=True)

        centroid_scale = (
            input_scale
            if input_scale is not None
            else resolve_input_scale(centroid_cfg)
        )
        instance_scale = (
            input_scale
            if input_scale is not None
            else resolve_input_scale(instance_cfg)
        )
        centroid_stride = resolve_output_stride(centroid_cfg, "centroid")
        instance_stride = resolve_output_stride(instance_cfg, "multi_class_topdown")

        resolved_crop = resolve_crop_size(instance_cfg)
        if crop_size is not None:
            resolved_crop = (crop_size, crop_size)
        if resolved_crop is None:
            raise click.ClickException(
                "Multiclass top-down export requires crop_size. Provide --crop-size or "
                "ensure data_config.preprocessing.crop_size is set."
            )

        node_names = resolve_node_names(instance_cfg, "multi_class_topdown")
        edge_inds = resolve_edge_inds(instance_cfg, node_names)
        n_classes = resolve_n_classes(instance_cfg, "multi_class_topdown")
        class_names = resolve_class_names(instance_cfg, "multi_class_topdown")

        wrapper = TopDownMultiClassCombinedONNXWrapper(
            centroid_model=centroid_model,
            instance_model=instance_model,
            max_instances=max_instances,
            crop_size=resolved_crop,
            centroid_output_stride=centroid_stride,
            instance_output_stride=instance_stride,
            centroid_input_scale=centroid_scale,
            instance_input_scale=instance_scale,
            n_nodes=len(node_names),
            n_classes=n_classes,
            centroid_peak_threshold=peak_threshold,
            instance_peak_threshold=peak_threshold,
        )
        wrapper.eval()
        wrapper.to(device)

        input_shape = resolve_input_shape(
            centroid_cfg, input_height=input_height, input_width=input_width
        )
        model_out_path = export_dir / "model.onnx"

        export_to_onnx(
            wrapper,
            model_out_path,
            input_shape=input_shape,
            input_dtype=torch.uint8,
            opset_version=opset_version,
            output_names=[
                "centroids",
                "centroid_vals",
                "peaks",
                "peak_vals",
                "class_logits",
                "instance_valid",
            ],
            verify=verify,
            # As for top-down: only the centroid model sees the frame size.
            static_hw=has_rope(centroid_model),
        )

        centroid_cfg_path = _copy_training_config(centroid_path, export_dir, "centroid")
        instance_cfg_path = _copy_training_config(
            instance_path, export_dir, "multi_class_topdown"
        )
        config_payload = {}
        config_hashes = []
        if centroid_cfg_path is not None:
            config_payload["centroid"] = centroid_cfg_path.read_text()
            config_hashes.append(f"centroid:{hash_file(centroid_cfg_path)}")
        if instance_cfg_path is not None:
            config_payload["multi_class_topdown"] = instance_cfg_path.read_text()
            config_hashes.append(f"multi_class_topdown:{hash_file(instance_cfg_path)}")

        training_config_hash = ";".join(config_hashes) if config_hashes else ""
        training_config_text = json.dumps(config_payload) if config_payload else None

        metadata = build_base_metadata(
            export_format="onnx",
            model_type="multi_class_topdown_combined",
            model_name=f"{centroid_path.name}+{instance_path.name}",
            checkpoint_path=(
                f"centroid:{centroid_ckpt};multi_class_topdown:{instance_ckpt}"
            ),
            backbone=(
                f"centroid:{centroid_backbone};multi_class_topdown:{instance_backbone}"
            ),
            n_nodes=len(node_names),
            n_edges=len(edge_inds),
            node_names=node_names,
            edge_inds=edge_inds,
            input_scale=centroid_scale,
            input_channels=resolve_input_channels(centroid_cfg),
            output_stride=instance_stride,
            crop_size=resolved_crop,
            max_instances=max_instances,
            max_batch_size=max_batch_size,
            training_config_hash=training_config_hash,
            training_config_embedded=training_config_text is not None,
            input_dtype="uint8",
            normalization="0_to_1",
            n_classes=n_classes,
            class_names=class_names,
            peak_threshold=peak_threshold,
            anchor_part=resolve_anchor_part(centroid_cfg, "centroid"),
            centroid_method=resolve_centroid_method(centroid_cfg, "centroid"),
        )
        metadata.save(export_dir / "export_metadata.json")
        click.echo(f"ONNX model exported to: {model_out_path}")
        click.echo(f"Metadata saved to: {export_dir / 'export_metadata.json'}")

        # TensorRT export for combined multiclass top-down
        if fmt in ("tensorrt", "both"):
            trt_out_path = export_dir / "model.trt"
            B, C, H, W = input_shape
            build_info = {}
            try:
                export_to_tensorrt(
                    wrapper,
                    trt_out_path,
                    input_shape=input_shape,
                    input_dtype=torch.uint8,
                    precision=precision,
                    max_shape=(max_batch_size, C, H * 2, W * 2),
                    opt_shape=(
                        (opt_batch_size, C, H, W)
                        if opt_batch_size is not None
                        else None
                    ),
                    opt_batch_size=opt_batch_size,
                    **trt_workspace_kwargs,
                    verbose=True,
                    # As for the ONNX graph: only the centroid model sees the frame.
                    static_hw=has_rope(centroid_model),
                    _bf16_fp32_outside=BACKBONE_SCOPE,
                    _build_info=build_info,
                    strongly_typed=strongly_typed,
                    force_precision=force_precision,
                    fp32_islands=fp32_islands,
                )
            except BaseException:
                # A failed build still prints the warnings held back above.
                _emit_deferred_warnings(deferred, {})
                raise
            trt_metadata = build_base_metadata(
                export_format="tensorrt",
                model_type="multi_class_topdown_combined",
                model_name=f"{centroid_path.name}+{instance_path.name}",
                checkpoint_path=(
                    f"centroid:{centroid_ckpt};multi_class_topdown:{instance_ckpt}"
                ),
                backbone=(
                    f"centroid:{centroid_backbone};multi_class_topdown:{instance_backbone}"
                ),
                n_nodes=len(node_names),
                n_edges=len(edge_inds),
                node_names=node_names,
                edge_inds=edge_inds,
                input_scale=centroid_scale,
                input_channels=resolve_input_channels(centroid_cfg),
                output_stride=instance_stride,
                crop_size=resolved_crop,
                max_instances=max_instances,
                max_batch_size=max_batch_size,
                precision=precision,
                training_config_hash=training_config_hash,
                training_config_embedded=training_config_text is not None,
                input_dtype="uint8",
                normalization="0_to_1",
                n_classes=n_classes,
                class_names=class_names,
                peak_threshold=peak_threshold,
                anchor_part=resolve_anchor_part(centroid_cfg, "centroid"),
                centroid_method=resolve_centroid_method(centroid_cfg, "centroid"),
            )
            trt_metadata.save(export_dir / "model.trt.metadata.json")
            _record_build(export_dir / "model.trt.metadata.json", build_info)
            _emit_deferred_warnings(deferred, build_info)
        return

    raise click.ClickException(
        "Provide one model path for centroid/centered-instance/bottom-up export, "
        "or two paths (centroid + centered_instance or centroid + multi_class_topdown) "
        "for combined top-down export."
    )


#: TensorRT precisions built from the fp16 graph (mxfp8 / nvfp4 quantize linear layers
#: of that same graph).
_FP16_GRAPH_PRECISIONS = ("fp16", "mxfp8", "nvfp4")


def _emit_deferred_warnings(deferred: list, build_info: dict) -> None:
    """Print the fp16 warnings held back while fp32 attention logits may apply.

    They are dropped only when the rewrite kept logits products in fp32, left no
    softmax without one and found none inside control-flow bodies (``fp32_islands``
    in the build info); otherwise (a failed build included) they are printed as they
    would be without the option. They are dropped too when the engine was not built
    from the fp16 graph (a family built fp32, or no fast fp16).
    """
    built = build_info.get("precision_built")
    if built is not None and built not in _FP16_GRAPH_PRECISIONS:
        return
    rec = build_info.get("fp32_islands") or {}
    if (
        rec.get("applied")
        and not rec.get("softmax_unmatched")
        and not rec.get("softmax_in_subgraphs")
    ):
        return
    for warn in deferred:
        warn()


#: Model types whose graph input is a model-input-sized frame that `--calibration`
#: can prepare with the runtime's own preprocessing (ExportedBBoxLayer).
_CALIBRATION_MODEL_TYPES = ("bbox_centernet", "bbox_ssd", "bbox_detr")


def _check_quantization_options(
    fmt: str,
    precision: str,
    calibration: tuple,
    calibration_frames: int,
    act_amax: Optional[Path],
    quant_targets: tuple,
    n_models: int,
    device: str = "cpu",
) -> bool:
    """Validate the mxfp8 / nvfp4 options; return whether the export is quantized.

    Raises:
        click.ClickException: Quantization options without a quantized precision,
            a quantized precision without a TensorRT format, a bundle, a bad
            frame count, or an environment that cannot build the precision
            (:func:`_check_quantization_environment`).
    """
    quantized = precision.lower() in ("mxfp8", "nvfp4")
    given = [
        name
        for name, val in (
            ("--calibration", calibration),
            ("--act-amax", act_amax),
            ("--quant-targets", quant_targets),
        )
        if val
    ]
    if not quantized:
        if given:
            raise click.ClickException(
                f"{', '.join(given)} apply to --precision mxfp8 / nvfp4 only."
            )
        return False
    if fmt not in ("tensorrt", "both"):
        raise click.ClickException(
            f"--precision {precision} builds TensorRT engines: use --format tensorrt "
            "or both."
        )
    if n_models != 1:
        raise click.ClickException(
            f"--precision {precision} exports one model directory at a time (export "
            "each stage on its own and run them with `sleap-nn predict -m ... -m ...`)."
        )
    if calibration_frames < 1:
        raise click.ClickException("--calibration-frames must be at least 1.")
    if precision.lower() == "mxfp8" and (calibration or act_amax):
        click.echo(
            "Note: mxfp8 needs no activation ranges (TensorRT scales activations per "
            "32-value block at run time): --calibration / --act-amax are ignored."
        )
    _check_quantization_environment(precision.lower(), device)
    return True


def _check_quantization_environment(precision: str, device: str) -> None:
    """Refuse mxfp8 / nvfp4 where the engine cannot be built, before any other work.

    The checks of the engine build itself (TensorRT >= 11, a Blackwell GPU, onnx >=
    1.18), run before the model is loaded or calibrated.

    Args:
        precision: ``"mxfp8"`` or ``"nvfp4"``.
        device: The ``--device``; its GPU builds the engine (the current one for
            ``cpu``).

    Raises:
        click.ClickException: TensorRT, the GPU or onnx is missing or too old.
    """
    import torch

    from sleap_nn.export.exporters.tensorrt_exporter import check_precision_support
    from sleap_nn.export.quantization import require_onnx_for_quantization

    try:
        import tensorrt as trt
    except ImportError as e:
        raise click.ClickException(
            f"--precision {precision} builds TensorRT engines: TensorRT is not "
            f"installed ({e})."
        ) from e
    try:
        capability = None
        if torch.cuda.is_available():
            gpu = torch.device(device)
            capability = torch.cuda.get_device_capability(
                gpu if gpu.type == "cuda" else None
            )
        check_precision_support(precision, trt.__version__, capability)
        require_onnx_for_quantization()
    except ImportError as e:
        raise click.ClickException(
            f"--precision {precision} needs onnx >= 1.18 ({e})."
        ) from e
    except RuntimeError as e:
        raise click.ClickException(str(e)) from e


def _build_quantization_spec(
    fmt: str,
    *,
    torch_model,
    wrapper,
    model_type: str,
    model_path: Path,
    ckpt_path: Path,
    onnx_path: Path,
    cfg,
    backbone_type: str,
    quant_targets: tuple,
    act_amax: Optional[Path],
    calibration: tuple,
    calibration_frames: int,
    graph_shape: tuple,
    input_scale: float,
    max_hw: tuple,
    input_dtype: str,
    input_channels: int,
    device: str,
):
    """The layers (and NVFP4 activation ranges) of an mxfp8 / nvfp4 export.

    NVFP4 ranges: ``--act-amax``, else the model's saved QAT ranges
    (``nvfp4_act_amax.json`` / checkpoint), max-merged with ``--calibration`` run
    at this export's input size; an error when there are none, or when a selected
    layer that runs in the exported graph (``onnx_path``) has none.
    """
    from sleap_nn.export.quantization import QUANT_FORMATS, QuantizationSpec
    from sleap_nn.export.quantization import calibration as qcal
    from sleap_nn.export.quantization.targets import select_quant_targets

    try:
        modules = select_quant_targets(
            torch_model, list(quant_targets) or None, QUANT_FORMATS[fmt]
        )
    except ValueError as e:
        raise click.ClickException(str(e)) from e
    click.echo(f"{fmt}: quantizing {len(modules)} linear layers")
    spec = QuantizationSpec(
        format=fmt, modules=modules, patterns=list(quant_targets) or None
    )
    if fmt != "nvfp4":
        return spec

    names = list(modules)  # legacy "<block>:<sub>" keys resolve among these
    sources = {}
    try:
        if act_amax is not None:
            saved = qcal.load_act_amax(act_amax, names)
            sources["file"] = str(act_amax)
        else:
            saved, where = qcal.find_saved_amax(model_path, ckpt_path, names)
            if saved is not None:
                sources["qat"] = where
    except ValueError as e:
        raise click.ClickException(f"Activation amax: {e}") from e
    live = None
    if calibration:
        if model_type not in _CALIBRATION_MODEL_TYPES:
            raise click.ClickException(
                f"--calibration prepares frames for box detectors "
                f"({', '.join(_CALIBRATION_MODEL_TYPES)}), not {model_type}: pass "
                "--act-amax (e.g. the nvfp4_act_amax.json of quantization-aware "
                "training)."
            )
        live, spec.calibration = _calibrate_detector(
            wrapper,
            modules,
            calibration,
            calibration_frames,
            cfg=cfg,
            backbone_type=backbone_type,
            graph_shape=graph_shape,
            input_scale=input_scale,
            max_hw=max_hw,
            input_dtype=input_dtype,
            input_channels=input_channels,
            device=device,
        )
        sources["calibration"] = (
            f"{spec.calibration['n_frames']} frames at "
            f"{graph_shape[2]}x{graph_shape[3]}"
        )
    amax = qcal.merge_amax(saved, live)
    if not any(n in amax for n in modules):
        raise click.ClickException(
            "--precision nvfp4 needs each quantized layer's activation range (amax): "
            "calibrate on held-out labels (--calibration val.slp), or export a "
            "quantization-aware-trained model (its nvfp4_act_amax.json is picked up "
            "from the model directory, or pass --act-amax)."
        )
    _check_amax_covers(modules, amax, onnx_path)
    spec.act_amax = amax
    spec.amax_source = {
        "merge": "per-layer max" if len(sources) > 1 else "single source",
        **sources,
    }
    return spec


def _check_amax_covers(modules: dict, amax: dict, onnx_path: Path) -> None:
    """Refuse nvfp4 when a layer to quantize has no activation range.

    Args:
        modules: ``{module name: nn.Linear}`` selected for quantization.
        amax: ``{module name: activation amax}``.
        onnx_path: The exported graph; selected layers that are not in it never run
            and need no range.

    Raises:
        click.ClickException: A layer of the graph has no positive ``amax``.
    """
    uncovered = {n: m for n, m in modules.items() if not amax.get(n, 0.0) > 0}
    if not uncovered:
        return
    import onnx

    from sleap_nn.export.quantization.targets import map_linear_layers

    try:
        in_graph, _ = map_linear_layers(onnx.load(str(onnx_path)), uncovered)
    except ValueError as e:
        raise click.ClickException(str(e)) from e
    if in_graph:
        raise click.ClickException(
            f"--precision nvfp4 needs the activation range (amax) of every quantized "
            f"layer: {len(in_graph)} of the {len(modules)} selected layers have none "
            f"(e.g. {in_graph[0].module!r}). Calibrate (--calibration, box detectors), "
            "pass ranges that cover them (--act-amax), or select only layers that "
            "have one (--quant-targets)."
        )


def _calibrate_detector(
    wrapper,
    modules,
    labels_paths,
    n_frames: int,
    *,
    cfg,
    backbone_type: str,
    graph_shape: tuple,
    input_scale: float,
    max_hw: tuple,
    input_dtype: str,
    input_channels: int,
    device: str,
):
    """Full-tensor activation amax of ``modules`` on frames prepared as at run time.

    Frames go through the exported detector's own host preprocessing
    (:class:`~sleap_nn.inference.layers.bbox.ExportedBBoxLayer`: size matcher incl.
    the resize mode, input scale, stride padding) to exactly the graph's input,
    then through the export wrapper.
    """
    from sleap_nn.export.quantization import calibration as qcal
    from sleap_nn.inference.layers.backends.torch_backend import TorchBackend
    from sleap_nn.inference.layers.bbox import ExportedBBoxLayer
    from sleap_nn.inference.layers.configs import PreprocessConfig

    pre = cfg.data_config.preprocessing
    layer = ExportedBBoxLayer(
        backend=TorchBackend(wrapper, device=device),
        decoder=None,
        input_dtype=input_dtype,
        input_channels=input_channels,
        output_stride=1,
        max_stride=int(cfg.model_config.backbone_config[backbone_type]["max_stride"]),
        preprocess_config=PreprocessConfig(
            scale=float(input_scale),
            max_height=max_hw[0],
            max_width=max_hw[1],
            ensure_rgb=pre.get("ensure_rgb") or None,
            ensure_grayscale=pre.get("ensure_grayscale") or None,
            resize_mode=pre.get("resize_mode") or "letterbox",
        ),
    )
    try:
        frames, refs = qcal.calibration_frames(labels_paths, n_frames)
    except ValueError as e:
        raise click.ClickException(f"--calibration: {e}") from e

    def prepare(x):
        out, _ = layer.preprocess(x)
        if tuple(out.shape[1:]) != tuple(graph_shape[1:]):
            raise click.ClickException(
                f"--calibration: frames were prepared to {tuple(out.shape[1:])}, but "
                f"the graph takes {tuple(graph_shape[1:])}."
            )
        return out.float()

    def run():
        for batch in qcal.frame_batches(frames, prepare, batch_size=4, device=device):
            wrapper(batch)

    click.echo(
        f"nvfp4: calibrating activation ranges on {len(frames)} frames at "
        f"{graph_shape[2]}x{graph_shape[3]}"
    )
    amax = qcal.calibrate_act_amax(modules, run)
    files = [str(p) for p in labels_paths]
    record = {
        "n_frames": len(frames),
        "files": files,
        "file_hash": qcal.hash_files(files),
        "input_hw": [int(graph_shape[2]), int(graph_shape[3])],
    }
    return amax, record


def _record_build(path: Path, info: dict) -> None:
    """Write what the engine build actually did into its metadata file.

    ``precision_built`` replaces ``precision`` (an fp16 request on a GPU without fast
    fp16 builds fp32); other keys (``bf16_scope``, ``bf16_fp32_layers``,
    ``opt_batch_size`` ...) are added. Nothing is written for an empty ``info``.
    """
    import json

    if not info:
        return
    data = json.loads(path.read_text())
    info = dict(info)
    if "precision_built" in info:
        data["precision"] = info.pop("precision_built")
    data.update(info)
    path.write_text(json.dumps(data, indent=2, sort_keys=True))


def _mark_network_only(path: Path, output_names) -> None:
    """Record a ``--network-only`` export in its metadata file.

    The keys are added to the JSON only for such exports (not as
    ``ExportMetadata`` fields), so every other export's metadata is unchanged.
    """
    import json

    data = json.loads(path.read_text())
    data["network_only"] = True
    data["output_names"] = list(output_names)
    path.write_text(json.dumps(data, indent=2, sort_keys=True))


def _network_only_hw(crop_hw, scale: float, stride: int) -> tuple:
    """The crop size the host sends a network-only graph.

    The host resizes a crop to ``int(crop x scale)`` pixels per side
    (:func:`~sleap_nn.data.resizing.resize_image`) and pads that up to the
    backbone's stride (:func:`~sleap_nn.data.resizing.apply_pad_to_stride`).
    """
    return tuple(math.ceil(int(c * scale) / stride) * stride for c in crop_hw)


def _fp16_engine_name(precision: str) -> str:
    """How the fp16 warnings name an engine of :data:`_FP16_GRAPH_PRECISIONS`."""
    if precision == "fp16":
        return "fp16"
    return f"{precision} (an fp16 engine with quantized linear layers)"


def _warn_fp16_detr(model_type: str, fmt: str, precision: str) -> None:
    """Warn on a TensorRT export of a ``bbox_detr`` detector from the fp16 graph.

    Covers ``mxfp8`` / ``nvfp4`` too: only their linear layers are quantized, the rest
    runs in fp16 with the same overflow risk.
    """
    precision = str(precision).lower()
    if (
        model_type != "bbox_detr"
        or fmt not in ("tensorrt", "both")
        or precision not in _FP16_GRAPH_PRECISIONS
    ):
        return
    click.echo(
        f"Warning: a bbox_detr detector can lose boxes in "
        f"{_fp16_engine_name(precision)}: its activations can overflow fp16's range. "
        f"Export with --precision bf16 or fp32 unless {precision} is checked on your "
        "data."
    )


def _warn_fp16_vit_pose(cfg, model_type, backbone_type, fmt, precision) -> None:
    """Warn on a keypoint model with a ViT backbone exported from the fp16 graph.

    Covers ``mxfp8`` / ``nvfp4`` too: their attention products run in fp16 as well.
    Measured on two DINOv3 ViT-B keypoint models (21 and 4 points) only: 17-44% of their
    keypoints within 0.5 px of fp32 in plain fp16 engines on TensorRT 10 and 11; bf16
    kept ~96% / ~89% and fp32 100%. Other ViTs (DINOv2 ...) are not
    tested. By default the fp16 build keeps the attention logits in fp32, and the
    warning is held back and dropped when that worked (``_emit_deferred_warnings``).
    """
    precision = str(precision).lower()
    if fmt not in ("tensorrt", "both") or precision not in _FP16_GRAPH_PRECISIONS:
        return
    if model_type in ("bbox_centernet", "bbox_ssd", "bbox_detr"):
        return  # box detectors have their own note (TensorRT precision guide)
    try:
        bb = cfg.model_config.backbone_config[backbone_type]
        name = str(bb.get("model_name") or "") if backbone_type == "pretrained" else ""
    except (AttributeError, KeyError, TypeError):
        return
    if "vit" not in name.lower():
        return
    click.echo(
        f"Warning: {model_type} model with a ViT backbone ({name}), built in "
        f"{_fp16_engine_name(precision)} without fp32 attention logits: plain fp16 TensorRT engines of two DINOv3 "
        "ViT-B keypoint models kept only 17-44% of keypoints within 0.5 px of fp32 "
        "(TensorRT 10 and 11; other ViTs not tested). Export with fp32 attention logits (the fp16 "
        "default for plain-ViT backbones on TensorRT >= 10.13), --precision bf16 (a GPU "
        "with compute capability >= 8.0) or fp32, unless "
        f"{'plain fp16' if precision == 'fp16' else precision} is checked on your data."
    )


def _copy_training_config(
    model_path: Path, export_dir: Path, label: Optional[str], cfg=None
) -> Optional[Path]:
    """Copy a model's training config into the export dir.

    With ``cfg`` (a node-filtered config, :func:`_resolve_export_node_filter`),
    that config is written as YAML instead of copying the file.
    """
    training_config_path = _training_config_path(model_path)
    if training_config_path is None:
        return None

    suffix = ".yaml" if cfg is not None else training_config_path.suffix
    if label:
        dest_name = f"training_config_{label}{suffix}"
    else:
        dest_name = f"training_config{suffix}"

    dest_path = export_dir / dest_name
    from sleap_nn.config.model_config import config_to_save, scrub_config_secrets_text

    if cfg is not None:
        from omegaconf import OmegaConf

        OmegaConf.save(config_to_save(cfg), dest_path)
    else:
        raw_text = training_config_path.read_text()
        scrubbed_text = scrub_config_secrets_text(raw_text)
        if scrubbed_text != raw_text:
            dest_path.write_text(scrubbed_text)
        else:
            shutil.copy(training_config_path, dest_path)
    return dest_path


def _resolve_export_node_filter(
    cfgs: list, model_types: list, nodes: tuple, node_prefix, strip_prefix: bool
) -> dict:
    """Apply ``--nodes`` / ``--node-prefix`` to the configs being exported.

    Both flags repeat and take comma lists; together they select the union.

    Replaces the target model's entry of ``cfgs`` with its node-filtered config
    (:func:`~sleap_nn.inference.node_filter.filter_training_config`) and returns
    ``{model index: confmap channel indices}`` to slice its head with (empty
    without a filter). The target is a lone ``single_instance`` /
    ``centered_instance`` model or the centered-instance model of a
    centroid + centered_instance bundle.
    """
    from sleap_nn.inference.node_filter import (
        filter_training_config,
        make_node_filter,
    )

    def split(values) -> list:
        if isinstance(values, str):
            values = (values,)
        return [v.strip() for arg in values or () for v in arg.split(",") if v.strip()]

    prefixes = split(node_prefix)
    if strip_prefix and not prefixes:
        raise click.ClickException("--strip-prefix needs --node-prefix.")
    node_filter = make_node_filter(split(nodes), prefixes)
    if node_filter is None:
        return {}
    targets = [
        i
        for i, mt in enumerate(model_types)
        if mt in ("single_instance", "centered_instance")
    ]
    if len(targets) != 1:
        raise click.ClickException(
            "--nodes/--node-prefix apply to a single_instance or centered_instance "
            f"model (alone or with its centroid model); got {model_types}."
        )
    i = targets[0]
    try:
        cfgs[i], idx = filter_training_config(
            cfgs[i], model_types[i], node_filter, strip_prefix=strip_prefix or None
        )
    except ValueError as e:
        raise click.ClickException(str(e)) from None
    logger.info(f"Node filter: exporting {len(idx)} confmap channels.")
    return {i: idx}


def _slice_export_head(model, model_type: str, idx) -> None:
    """Slice a loaded model's confmap head (and ProbPose head) to the filter's nodes."""
    if idx is None:
        return
    from sleap_nn.inference.node_filter import slice_model_nodes

    slice_model_nodes(model, model_type, idx)


def _training_config_path(model_path: Path) -> Optional[Path]:
    yaml_path = model_path / "training_config.yaml"
    json_path = model_path / "training_config.json"
    if yaml_path.exists():
        return yaml_path
    if json_path.exists():
        return json_path
    return None


def _load_lightning_model(
    *,
    model_type: str,
    backbone_type: str,
    cfg,
    ckpt_path: Path,
    device: str,
):
    from sleap_nn.training.lightning_modules import (
        BBoxCenterNetLightningModule,
        BBoxDetrLightningModule,
        BBoxSSDLightningModule,
        BottomUpLightningModule,
        BottomUpMultiClassLightningModule,
        CentroidLightningModule,
        EmbeddingLightningModule,
        SingleInstanceLightningModule,
        TopDownCenteredInstanceLightningModule,
        TopDownCenteredInstanceMultiClassLightningModule,
    )

    lightning_cls = {
        "centroid": CentroidLightningModule,
        "centered_instance": TopDownCenteredInstanceLightningModule,
        "single_instance": SingleInstanceLightningModule,
        "bottomup": BottomUpLightningModule,
        "multi_class_topdown": TopDownCenteredInstanceMultiClassLightningModule,
        "multi_class_bottomup": BottomUpMultiClassLightningModule,
        "embedding": EmbeddingLightningModule,
        "bbox_centernet": BBoxCenterNetLightningModule,
        "bbox_ssd": BBoxSSDLightningModule,
        "bbox_detr": BBoxDetrLightningModule,
    }.get(model_type)

    if lightning_cls is None:
        raise click.ClickException(f"Unsupported model type: {model_type}")

    from sleap_nn.checkpoints import load_lightning_module_from_weights
    from sleap_nn.config.utils import backbone_config_for_checkpoint_load

    module = load_lightning_module_from_weights(
        lightning_cls,
        ckpt_path,
        model_type=model_type,
        backbone_type=backbone_type,
        backbone_config=backbone_config_for_checkpoint_load(
            cfg.model_config.backbone_config,
            backbone_type,
            ckpt_dir=ckpt_path.parent,
        ),
        head_configs=cfg.model_config.head_configs,
        # The checkpoint holds the trained weights: no initial weights to load
        # (as the inference loaders do).
        pretrained_backbone_weights=None,
        pretrained_head_weights=None,
        init_weights=cfg.model_config.init_weights,
        lr_scheduler=cfg.trainer_config.lr_scheduler,
        online_mining=cfg.trainer_config.online_hard_keypoint_mining.online_mining,
        hard_to_easy_ratio=cfg.trainer_config.online_hard_keypoint_mining.hard_to_easy_ratio,
        min_hard_keypoints=cfg.trainer_config.online_hard_keypoint_mining.min_hard_keypoints,
        max_hard_keypoints=cfg.trainer_config.online_hard_keypoint_mining.max_hard_keypoints,
        loss_scale=cfg.trainer_config.online_hard_keypoint_mining.loss_scale,
        optimizer=cfg.trainer_config.optimizer_name,
        learning_rate=cfg.trainer_config.optimizer.lr,
        amsgrad=cfg.trainer_config.optimizer.amsgrad,
        map_location=device,
    )
    if getattr(getattr(module, "model", None), "simcc_head", None) is not None:
        raise click.ClickException(
            "Exporting SimCC models (vit_decoder 'simcc_*') is not supported yet; "
            "predict with the checkpoint instead."
        )
    return module
