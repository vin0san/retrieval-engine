from huggingface_hub import snapshot_download
from optimum.onnxruntime import ORTModelForFeatureExtraction
from transformers import AutoTokenizer


def load_embedding_model(repo_id="vin0san/bge-small-onnx-quantized"):
    local_dir = snapshot_download(repo_id=repo_id)
    ort_model = ORTModelForFeatureExtraction.from_pretrained(local_dir)
    tokenizer = AutoTokenizer.from_pretrained(local_dir)
    return ort_model, tokenizer