"""CP 10: Export truncated WideResNet-50-2 to FP32/INT8 ONNX & run PyTorch-free CPU inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort


class OnnxPatchExtractor:
    """PyTorch-free ONNX Runtime wrapper: (B, 3, 224, 224) -> (B, 784, 1536) float32."""

    def __init__(self, onnx_path: str | Path, intra_threads: int = 4) -> None:
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = intra_threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def __call__(self, batch_nchw: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(batch_nchw, dtype=np.float32)  # Shape: (B, 3, 224, 224)
        out = self.session.run([self.output_name], {self.input_name: x})[0]
        return np.ascontiguousarray(out, dtype=np.float32)  # Shape: (B, 784, 1536)


def export_extractor_fp32(output_path: str | Path, pretrained: bool = True) -> Path:
    """Export frozen PatchCoreExtractor to a standalone opset-17 FP32 ONNX graph."""
    import torch

    from sentinel.features.extractor import PatchCoreExtractor

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    model = PatchCoreExtractor(pretrained=pretrained).cpu().eval()
    dummy = torch.zeros((1, 3, 224, 224), dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy,
        str(out),
        opset_version=17,
        do_constant_folding=True,
        input_names=["input_rgb"],
        output_names=["patch_embeddings"],
        dynamic_axes={"input_rgb": {0: "batch"}, "patch_embeddings": {0: "batch"}},
    )
    return out


def quantize_extractor_int8(
    fp32_path: str | Path,
    int8_path: str | Path,
    calib_batches_nchw: list[np.ndarray],
) -> Path:
    """Calibrate static Conv INT8 QDQ ONNX graph strictly on fit_good normal images."""
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class _FitGoodReader(CalibrationDataReader):
        def __init__(self, batches: list[np.ndarray]) -> None:
            self._iter = iter(
                [{"input_rgb": np.ascontiguousarray(b, dtype=np.float32)} for b in batches]
            )

        def get_next(self) -> dict[str, np.ndarray] | None:
            return next(self._iter, None)

    out = Path(int8_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    prep_path = out.with_name(out.stem + "_prep.onnx")

    quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=True)
    quantize_static(
        model_input=str(prep_path),
        model_output=str(out),
        calibration_data_reader=_FitGoodReader(calib_batches_nchw),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["Conv"],
        per_channel=False,
    )
    prep_path.unlink(missing_ok=True)
    return out
