"""ONNX export utilities."""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

import torch
from loguru import logger

# ONNX ``Resize`` gained the ``antialias`` attribute in opset 18.
_ANTIALIAS_OPSET = 18


def _upsample_bicubic2d_aa_symbolic(g, input, output_size, align_corners, scales):
    """TorchScript-exporter symbolic for ``aten::_upsample_bicubic2d_aa``.

    Plain-ViT backbones (HF DINOv2-with-registers, timm abs-pos-embed ViTs)
    resample their positional embeddings to the token grid with an antialiased
    bicubic resize, which the TorchScript exporter has no symbolic for. PyTorch's
    antialiased bicubic is PIL's kernel -- ``a = -0.5`` with the weights
    renormalized over in-bounds taps -- i.e. ONNX ``Resize(mode="cubic",
    antialias=1, cubic_coeff_a=-0.5, exclude_outside=1)``. (The dynamo exporter's
    lowering keeps ONNX's ``-0.75`` / ``exclude_outside=0`` defaults instead.)
    """
    from torch.onnx import symbolic_helper

    if symbolic_helper._is_none(output_size):
        return symbolic_helper._unimplemented(
            "_upsample_bicubic2d_aa", "scale_factor (only size= is supported)", input
        )
    align = symbolic_helper._maybe_get_const(align_corners, "b")
    batch_channels = symbolic_helper._slice_helper(
        g, g.op("Shape", input), axes=[0], starts=[0], ends=[2]
    )
    sizes = g.op(
        "Concat",
        batch_channels,
        g.op("Cast", output_size, to_i=torch.onnx.TensorProtoDataType.INT64),
        axis_i=0,
    )
    return g.op(
        "Resize",
        input,
        symbolic_helper._optional_input_placeholder_tensor(g),
        symbolic_helper._optional_input_placeholder_tensor(g),
        sizes,
        mode_s="cubic",
        coordinate_transformation_mode_s=(
            "align_corners" if align else "pytorch_half_pixel"
        ),
        cubic_coeff_a_f=-0.5,
        exclude_outside_i=1,
        antialias_i=1,
    )


def has_rope(model: torch.nn.Module) -> bool:
    """Whether a model contains a rotary position embedding module.

    Rotary position embeddings (timm DINOv3 / EVA02 / PE) compute their grid from
    Python floats of the input size, which tracing freezes, so a traced graph is
    only correct at the size it was traced at.
    """
    return any(
        "rope" in name or "rotary" in name
        for name in (type(m).__name__.lower() for m in model.modules())
    )


@contextlib.contextmanager
def constant_rope_tables(model: torch.nn.Module) -> Iterator[int]:
    """Trace rotary position tables as constants instead of computing them in-graph.

    A timm RoPE module (one with ``get_embed(shape)``, e.g. DINOv3's) builds its
    sin/cos table from the token grid with float ops (the angles, ``Sin``, ``Cos``).
    A RoPE graph is exported at a static height and width (:func:`has_rope`), so
    the table is a constant of the graph anyway. Computed in the graph it costs
    ops and, where an fp16 rewrite reduces the backbone, precision: on a
    DINOv3 pose model, angles and sin/cos in fp16 made the 99th-percentile
    keypoint error of the FP16-E engine 2-4x larger. Inside this context each
    such module's ``get_embed`` computes its table eagerly, outside the trace, in
    the module's own precision (fp32), so the graph holds it as an initializer (a
    reduced graph casts that once). Eager calls are unchanged.

    Yields:
        The number of RoPE modules frozen.
    """
    patched = []
    for module in model.modules():
        kind = type(module).__name__.lower()
        get_embed = getattr(module, "get_embed", None)
        if ("rope" not in kind and "rotary" not in kind) or not callable(get_embed):
            continue

        def frozen(shape=None, _get_embed=get_embed):
            state = torch._C._get_tracing_state()
            if state is None:
                return _get_embed(shape)
            # Compute outside the trace: the tracer records the result as a constant.
            torch._C._set_tracing_state(None)
            try:
                grid = None if shape is None else [int(s) for s in shape]
                with torch.no_grad():
                    return _get_embed(grid).detach().clone()
            finally:
                torch._C._set_tracing_state(state)

        # Restored on exit: the instance attribute this shadows (an enclosing
        # context's), or none.
        patched.append((module, module.__dict__.get("get_embed")))
        module.get_embed = frozen
    try:
        yield len(patched)
    finally:
        for module, previous in reversed(patched):
            if previous is None:
                vars(module).pop("get_embed", None)
            else:
                module.get_embed = previous


def _without_spatial_axes(
    dynamic_axes: Dict[str, Dict[int, str]], input_name: str
) -> Dict[str, Dict[int, str]]:
    """Copy of ``dynamic_axes`` with the input's height/width (axes 2, 3) static."""
    axes = {name: dict(spec) for name, spec in dynamic_axes.items()}
    if input_name in axes:
        axes[input_name] = {
            k: v for k, v in axes[input_name].items() if k not in (2, 3)
        }
    return axes


def export_to_onnx(
    model: torch.nn.Module,
    save_path: str | Path,
    input_shape: Iterable[int] = (1, 1, 512, 512),
    input_dtype: torch.dtype = torch.uint8,
    opset_version: int = 17,
    dynamic_axes: Optional[Dict[str, Dict[int, str]]] = None,
    input_names: Optional[List[str]] = None,
    output_names: Optional[List[str]] = None,
    do_constant_folding: bool = True,
    verify: bool = True,
    numerical_check: bool = False,
    numerical_atol: float = 1e-3,
    numerical_rtol: float = 1e-3,
    static_hw: Optional[bool] = None,
    extra_inputs: Optional[Dict[str, Tuple[Iterable[int], torch.dtype]]] = None,
) -> Path:
    """Export a PyTorch model to ONNX.

    Args:
        model: The PyTorch module to export.
        save_path: Destination path for the ``.onnx`` file.
        input_shape: Shape of the dummy input used to trace the graph.
        input_dtype: Dtype of the dummy input (``uint8`` matches the inference
            wrappers, which normalize in-graph).
        opset_version: ONNX opset for the (default) TorchScript exporter.
        dynamic_axes: Dynamic-axis spec; defaults to batch/height/width dynamic on
            the ``image`` input.
        input_names: ONNX input names; defaults to ``["image"]``.
        output_names: ONNX output names; inferred from a reference forward if
            ``None``.
        do_constant_folding: Whether to constant-fold during export.
        verify: If ``True``, run the structural ``onnx.checker`` on the result.
        numerical_check: If ``True``, additionally run the exported graph through
            onnxruntime on the export dummy input and assert output parity against
            PyTorch (atol/rtol below). ``_verify_onnx`` alone is structural only
            (``onnx.checker``); a numerical check catches graphs that are valid but
            wrong — a known failure mode for transformer backbones (e.g. Swin) whose
            ops trace but disagree numerically. Requires onnxruntime (the ``export``
            extra); degrades to a warning if it is unavailable.
        numerical_atol: Absolute tolerance for the numerical parity check.
        numerical_rtol: Relative tolerance for the numerical parity check.
        static_hw: If ``True``, export the input's height and width as static
            (the traced ``input_shape``); only the batch stays dynamic. ``None``
            (default) does so when the model contains a rotary position embedding
            (`has_rope`), whose grid tracing freezes. Pass ``False`` when the RoPE
            module only ever sees a fixed size anyway -- e.g. the instance model
            inside a top-down wrapper, which receives fixed-size crops.
        extra_inputs: Optional mapping of secondary input tensor names to
            ``(shape, dtype)`` specs for multi-input graphs (e.g.
            ``{"prompt_maps": ((1, 5, 256, 256), torch.float32)}``).
    """
    save_path = Path(save_path)
    model.eval()

    if input_names is None:
        input_names = ["image"]
    else:
        input_names = list(input_names)
    if dynamic_axes is None:
        dynamic_axes = {input_names[0]: {0: "batch", 2: "height", 3: "width"}}
    else:
        dynamic_axes = {k: dict(v) for k, v in dynamic_axes.items()}
    if extra_inputs:
        for extra_name in extra_inputs:
            if extra_name not in input_names:
                input_names.append(extra_name)
            if extra_name not in dynamic_axes:
                dynamic_axes[extra_name] = {0: "batch", 2: "height", 3: "width"}
    rope = has_rope(model)
    if static_hw is None:
        static_hw = rope
    if static_hw:
        # A RoPE grid is only correct at the traced size. Export H/W static so
        # onnxruntime / TensorRT reject other sizes instead of returning silently
        # wrong outputs.
        for name in input_names:
            dynamic_axes = _without_spatial_axes(dynamic_axes, name)
        reason = (
            "The backbone uses rotary position embeddings, which trace to a fixed "
            "token grid"
            if rope
            else "static_hw=True"
        )
        logger.warning(
            f"{reason}: exporting with static height/width "
            f"{tuple(input_shape)[2:]}; feed the ONNX model inputs of that size."
        )

    device = None
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")

    if input_dtype.is_floating_point:
        dummy_input = torch.randn(*input_shape, device=device, dtype=input_dtype)
    else:
        dummy_input = torch.randint(
            0, 256, input_shape, device=device, dtype=input_dtype
        )

    dummy_extra: List[torch.Tensor] = []
    if extra_inputs:
        for _extra_name, (extra_shape, extra_dtype) in extra_inputs.items():
            if extra_dtype.is_floating_point:
                dummy_extra.append(
                    torch.rand(*extra_shape, device=device, dtype=extra_dtype)
                )
            else:
                dummy_extra.append(
                    torch.randint(
                        0, 256, tuple(extra_shape), device=device, dtype=extra_dtype
                    )
                )
    export_args = (dummy_input, *dummy_extra) if dummy_extra else dummy_input

    # A reference forward is needed to infer output names and/or for parity.
    test_out = None
    if output_names is None or numerical_check:
        from sleap_nn.architectures.model import padded_like_export

        # The graph pads the network input to the backbone's max stride; so does
        # the reference.
        with torch.no_grad(), padded_like_export():
            test_out = model(*export_args) if dummy_extra else model(dummy_input)
    if output_names is None:
        output_names = _infer_output_names(test_out)

    common = dict(
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
    )

    def _export_torchscript(opset: int) -> None:
        # Default to the legacy TorchScript exporter: it is fast and exports every
        # current wrapper (including the multi-stage top-down / multi-class ones that
        # the torch.export-based exporter cannot trace). A RoPE model's tables are
        # traced as constants of its (static) token grid.
        with constant_rope_tables(model) if rope else contextlib.nullcontext():
            torch.onnx.export(
                model,
                export_args,
                save_path.as_posix(),
                opset_version=opset,
                do_constant_folding=do_constant_folding,
                dynamo=False,
                **common,
            )

    torch.onnx.register_custom_op_symbolic(
        "aten::_upsample_bicubic2d_aa",
        _upsample_bicubic2d_aa_symbolic,
        _ANTIALIAS_OPSET,
    )
    try:
        _export_torchscript(opset_version)
    except torch.onnx.errors.UnsupportedOperatorError as err:
        try:
            if (
                opset_version >= _ANTIALIAS_OPSET
                or "_upsample_bicubic2d_aa" not in str(err)
            ):
                raise
            # A plain-ViT backbone's positional-embedding resample (antialiased
            # bicubic) lowers at opset 18 via the symbolic registered above. Stay on
            # the TorchScript exporter for it: it traces HF's shape arithmetic
            # dynamically, whereas torch.export pins the token grid (and, through
            # the [1, 3, 1, 1] mean/std broadcast, the batch) to the dummy input.
            _export_torchscript(_ANTIALIAS_OPSET)
        except torch.onnx.errors.UnsupportedOperatorError:
            # A few ops have no symbolic in the legacy exporter -- notably the
            # antialiased bilinear resize (``aten::_upsample_bilinear2d_aa``; the
            # single-instance wrapper builds its own from gathers instead, since
            # TensorRT parses no antialiased Resize). The torch.export-based
            # exporter supports them, so fall back to it for those models (it needs
            # opset >= 18 for the antialias Resize attribute).
            torch.onnx.export(
                model,
                export_args,
                save_path.as_posix(),
                opset_version=max(opset_version, _ANTIALIAS_OPSET),
                dynamo=True,
                **common,
            )

    if verify:
        _verify_onnx(save_path)

    if numerical_check:
        feed = (
            dict(zip(input_names, (dummy_input, *dummy_extra)))
            if dummy_extra
            else dummy_input
        )
        _verify_onnx_numerical(
            save_path,
            feed,
            test_out,
            input_names[0],
            output_names,
            atol=numerical_atol,
            rtol=numerical_rtol,
        )

    return save_path


def _infer_output_names(output) -> List[str]:
    if isinstance(output, dict):
        return list(output.keys())
    if isinstance(output, (list, tuple)):
        return [f"output_{idx}" for idx in range(len(output))]
    return ["output_0"]


def _verify_onnx(path: Path) -> None:
    import onnx

    model = onnx.load(path.as_posix())
    onnx.checker.check_model(model)


def _verify_onnx_numerical(
    path: Path,
    dummy_input: torch.Tensor,
    reference_output,
    input_name: str,
    output_names: List[str],
    atol: float = 1e-3,
    rtol: float = 1e-3,
) -> None:
    """Assert onnxruntime output parity against a PyTorch reference.

    Complements the structural ``_verify_onnx`` check for cases where a graph is
    valid but numerically wrong (a known transformer-backbone failure mode). Lazily
    imports onnxruntime (the ``export`` extra) and degrades to a warning if it is
    unavailable rather than failing the export.
    """
    try:
        import numpy as np
        import onnxruntime as ort
    except ImportError:  # pragma: no cover - onnxruntime is an optional extra
        logger.warning(
            "onnxruntime is not installed; skipping ONNX numerical-parity check. "
            "Install it with `pip install 'sleap-nn[export]'` to enable it."
        )
        return

    session = ort.InferenceSession(path.as_posix(), providers=["CPUExecutionProvider"])
    if isinstance(dummy_input, dict):
        feed_dict = {
            name: tensor.detach().cpu().numpy() for name, tensor in dummy_input.items()
        }
    else:
        feed_dict = {input_name: dummy_input.detach().cpu().numpy()}
    ort_outputs = session.run(None, feed_dict)

    if isinstance(reference_output, dict):
        ref_list = [reference_output[name] for name in output_names]
    elif isinstance(reference_output, (list, tuple)):
        ref_list = list(reference_output)
    else:
        ref_list = [reference_output]

    for name, ref, got in zip(output_names, ref_list, ort_outputs):
        ref_np = ref.detach().cpu().numpy()
        max_abs = float(np.abs(ref_np - got).max())
        if not np.allclose(ref_np, got, atol=atol, rtol=rtol):
            message = (
                f"ONNX numerical-parity check failed for output '{name}': max abs "
                f"diff {max_abs:.3g} exceeds atol={atol}, rtol={rtol}. The exported "
                f"graph is structurally valid but numerically disagrees with "
                f"PyTorch (common for transformer backbones)."
            )
            logger.error(message)
            raise AssertionError(message)
        logger.info(
            f"ONNX numerical-parity OK for '{name}' (max abs diff {max_abs:.3g})."
        )
