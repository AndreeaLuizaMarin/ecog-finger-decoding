"""Export of a decoder's single step to ONNX."""

from __future__ import annotations

from pathlib import Path

import torch


def export_onnx(
    step_module: torch.nn.Module,
    example_inputs: tuple[torch.Tensor, ...],
    input_names: list[str],
    output_names: list[str],
    path: str | Path,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        step_module.eval(),
        example_inputs,
        str(path),
        input_names=input_names,
        output_names=output_names,
        opset_version=17,
        dynamo=False,
    )
    return path


def onnx_session(path: str | Path, threads: int = 1):
    import onnxruntime as ort  # an optional dependency

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
