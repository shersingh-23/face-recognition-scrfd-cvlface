import onnxruntime as ort


class ProviderManager:
    """
    Simple provider manager for CVLFace ONNX
    """

    @staticmethod
    def create_optimized_providers(
        gpu_memory_limit_gb=2.0,
        enable_memory_limit=True
    ):
        """
        Returns available ONNX execution providers.
        """

        available = ort.get_available_providers()

        if "CUDAExecutionProvider" in available:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

        return ["CPUExecutionProvider"]