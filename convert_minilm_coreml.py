import os
import sys
import numpy as np
import torch
import coremltools as ct
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MAX_LEN = 128
OUT_DIR = "/Users/mac/yellow_phoenix_mobile/YPPhone/Resources"

def _make_position_ids(max_len: int) -> torch.Tensor:
    return torch.arange(max_len, dtype=torch.int64).unsqueeze(0)  # [1, max_len]
os.environ.setdefault("HF_HOME", os.path.expanduser("~/.cache/huggingface"))

def main():
    print(f"Loading {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
    bert = AutoModel.from_pretrained(MODEL_NAME, local_files_only=True)
    bert.eval()

    class MiniLMPooler(torch.nn.Module):
        def __init__(self, base, max_len):
            super().__init__()
            self.bert = base
            self.register_buffer("position_ids", _make_position_ids(max_len))

        def forward(self, input_ids, attention_mask):
            out = self.bert(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=self.position_ids,
            )
            token_embeddings = out.last_hidden_state  # [1, seq_len, 384]
            mask = attention_mask.unsqueeze(-1).float()  # [1, seq_len, 1]
            sum_embeddings = (token_embeddings * mask).sum(dim=1)  # [1, 384]
            return sum_embeddings / mask.sum(dim=1).clamp_min(1e-9)

    pooler = MiniLMPooler(bert, MAX_LEN).eval()

    text = "neural network attention"
    os.environ.setdefault("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    encoded = tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=MAX_LEN,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]

    print("Tracing model...")
    with torch.no_grad():
        traced = torch.jit.trace(pooler, (input_ids, attention_mask))
        sample_out = traced(input_ids, attention_mask)
    print(f"Sample output shape: {sample_out.shape}, first 10: {sample_out[0, :10]}")

    print("Converting to CoreML...")
    inputs = [
        ct.TensorType(name="input_ids", shape=(1, MAX_LEN), dtype=np.int32),
        ct.TensorType(name="attention_mask", shape=(1, MAX_LEN), dtype=np.int32),
    ]
    outputs = [ct.TensorType(name="embedding", dtype=np.float32)]
    mlmodel = ct.convert(
        traced,
        inputs=inputs,
        outputs=outputs,
        compute_units=ct.ComputeUnit.ALL,
        minimum_deployment_target=ct.target.iOS17,
        compute_precision=ct.precision.FLOAT32,
    )

    out_path = os.path.join(OUT_DIR, "MiniLM.mlpackage")
    print(f"Saving to {out_path}")
    mlmodel.save(out_path)
    print("Done.")

    # Verify CoreML prediction
    print("Verifying CoreML prediction...")
    coreml_out = mlmodel.predict({
        "input_ids": input_ids.numpy().astype(np.int32),
        "attention_mask": attention_mask.numpy().astype(np.int32),
    })
    emb = coreml_out["embedding"]
    print(f"CoreML output shape: {emb.shape}, first 10: {emb[0, :10]}")
    norm = np.linalg.norm(emb)
    print(f"CoreML output norm: {norm:.6f}")

if __name__ == "__main__":
    main()
