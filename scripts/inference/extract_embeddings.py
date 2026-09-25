"""Extract protein representations from a trained RIBEX checkpoint into one HDF5 file.

Three representations, all produced by the LoRA-ADAPTED backbone (not stock ESM2):

  pooled       [N, H]  masked mean over tokens, after LayerNorm, BEFORE FiLM.
                       Sequence-only: what the model makes of the sequence alone.
  film         [N, H]  after conditioning on the STRING positional encoding.
                       This is the vector the classifier actually sees.
  per_residue  ragged  per-token states, [L_i, H] for protein i.

Why the split matters for storage: pooled and film are ~50 MB each for the human RIC
set, while per_residue is ~20 GB (18.6k proteins x ~434 residues x 1280 x 2 bytes).
Per-residue is therefore OPT-IN via --per-residue.

Note on precomputed embeddings generally: these are NOT interchangeable with the
files scripts/embeddings/generate.py writes. Those come from a frozen, un-adapted
backbone and exist to feed the non-LoRA baselines. A LoRA model changes its own
representations every training step, so nothing about it can be precomputed ahead of
training -- only extracted from it afterwards, which is what this script does.

Layout:
    /gene_ids               [N]        utf-8
    /scores                 [N]        float32, P(RBP)
    /labels                 [N]        int8, -1 when unknown
    /pooled                 [N, H]     float16
    /film                   [N, H]     float16
    /per_residue/data       [sum L, H] float16   (only with --per-residue)
    /per_residue/offsets    [N+1]      int64     protein i is data[off[i]:off[i+1]]
    /per_residue/lengths    [N]        int32

Residue alignment: row 0 of a protein's per-residue block is the BOS token, so
residue i of the sequence is at row i+1. The `lengths` dataset records the full
tokenised length including BOS/EOS, not the sequence length.

Usage:
    python3 scripts/inference/extract_embeddings.py \
        --checkpoint <dir> --output embeddings.h5 [--per-residue] [--limit 100]
"""

import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(".").absolute()))

import h5py
import numpy as np
import torch

from scripts.inference.load_lora_checkpoint import load_finetune_dataset, load_lora_checkpoint


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--split", default="all", choices=["all", "train", "val"],
                   help="which split to embed; 'all' ignores the split files")
    p.add_argument("--per-residue", action="store_true",
                   help="also store per-token states (~20 GB for the full human set)")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--limit", type=int, default=None, help="first N proteins, for smoke tests")
    p.add_argument("--gpu-name", default="RTX 5090",
                   help="substring of the GPU to use; resolved by NAME because torch's "
                        "device order is reversed vs nvidia-smi on this host")
    p.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    p.add_argument("--override-dataset", type=Path, default=None)
    return p.parse_args()


def select_device(name_substring):
    if not torch.cuda.is_available():
        print("[warn] no CUDA available, running on CPU")
        return torch.device("cpu")
    for i in range(torch.cuda.device_count()):
        if name_substring.lower() in torch.cuda.get_device_name(i).lower():
            print(f"[gpu] cuda:{i} -> {torch.cuda.get_device_name(i)}")
            return torch.device(f"cuda:{i}")
    raise SystemExit(
        f"No GPU matching {name_substring!r}. Available: "
        + ", ".join(torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count()))
    )


def _stack(items, key):
    """Stack one field across a batch.

    The dataset returns a mix of torch tensors and numpy arrays depending on the
    field, so torch.stack alone raises on the numpy ones.
    """
    return torch.stack([torch.as_tensor(it[key]) for it in items])


def main():
    args = parse_args()
    device = select_device(args.gpu_name)

    model, tokenizer, metadata = load_lora_checkpoint(args.checkpoint, device=device)
    model.eval()
    # Returns (dataset, splits); splits are the loaded index tensors, unused here
    # because we select by index ourselves.
    dataset, _splits = load_finetune_dataset(
        metadata, tokenizer,
        dataset_path_override=str(args.override_dataset) if args.override_dataset else None,
    )

    df = dataset.dataSet_df
    indices = np.arange(len(df))
    if args.split != "all":
        key = "ft_train" if args.split == "train" else "ft_val"
        import pandas as pd
        indices = pd.read_csv(metadata["splits"][key], sep="\t")["index"].to_numpy()
    if args.limit:
        indices = indices[: args.limit]
    print(f"[data] embedding {len(indices)} proteins (split={args.split})")

    store_dtype = np.float16 if args.dtype == "float16" else np.float32
    gene_ids = df.iloc[indices]["Gene_ID"].astype(str).tolist()
    labels = (df.iloc[indices]["positive"].astype(int).to_numpy()
              if "positive" in df.columns else np.full(len(indices), -1))

    pooled_all, film_all, scores = [], [], []
    residue_chunks, lengths = [], []

    with torch.no_grad():
        for start in range(0, len(indices), args.batch_size):
            batch_idx = indices[start : start + args.batch_size]
            items = [dataset[int(i)] for i in batch_idx]
            kwargs = {
                "input_ids": _stack(items, "input_ids").to(device),
                "attention_mask": _stack(items, "attention_mask").to(device),
            }
            if "positional_encoding" in items[0]:
                kwargs["positional_encoding"] = _stack(items, "positional_encoding").to(device)

            out, reps = model(**kwargs, return_representations=True)
            probs = torch.softmax(out.logits.float(), dim=-1)[:, 1]

            scores.append(probs.cpu().numpy())
            pooled_all.append(reps["pooled"].float().cpu().numpy().astype(store_dtype))
            film_all.append(reps["film"].float().cpu().numpy().astype(store_dtype))

            if args.per_residue:
                per_res = reps["per_residue"].float().cpu().numpy()
                # Trim padding per protein: keep only real tokens, so the ragged store
                # holds no padding at all.
                for row, mask in zip(per_res, kwargs["attention_mask"].cpu().numpy()):
                    n = int(mask.sum())
                    residue_chunks.append(row[:n].astype(store_dtype))
                    lengths.append(n)

            done = start + len(batch_idx)
            if done % (args.batch_size * 20) == 0 or done == len(indices):
                print(f"  {done}/{len(indices)}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.output, "w") as f:
        f.create_dataset("gene_ids", data=np.array(gene_ids, dtype=h5py.string_dtype()))
        f.create_dataset("scores", data=np.concatenate(scores).astype(np.float32))
        f.create_dataset("labels", data=labels.astype(np.int8))
        # gzip: these compress well and the read cost is negligible next to a
        # forward pass through a 650M model.
        f.create_dataset("pooled", data=np.concatenate(pooled_all),
                         compression="gzip", compression_opts=4)
        f.create_dataset("film", data=np.concatenate(film_all),
                         compression="gzip", compression_opts=4)

        if args.per_residue:
            offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
            np.cumsum(lengths, out=offsets[1:])
            grp = f.create_group("per_residue")
            grp.create_dataset("offsets", data=offsets)
            grp.create_dataset("lengths", data=np.array(lengths, dtype=np.int32))
            data = grp.create_dataset(
                "data", shape=(int(offsets[-1]), residue_chunks[0].shape[1]),
                dtype=store_dtype, compression="gzip", compression_opts=4,
                # Chunk along the row axis so reading one protein touches few chunks.
                chunks=(min(512, int(offsets[-1])), residue_chunks[0].shape[1]),
            )
            for i, chunk in enumerate(residue_chunks):
                data[offsets[i] : offsets[i + 1]] = chunk

        f.attrs["checkpoint"] = str(args.checkpoint)
        f.attrs["lm_repo"] = metadata.get("lm_repo", "")
        f.attrs["pe_dim"] = metadata.get("pe_dim", -1)
        f.attrs["uses_positional_encoding"] = bool(metadata.get("uses_positional_encoding", False))
        f.attrs["note"] = ("per_residue row 0 is BOS; residue i is at row i+1. "
                           "pooled is pre-FiLM (sequence-only), film is post-FiLM.")

    size_gb = args.output.stat().st_size / 1024**3
    print(f"\n[done] {args.output}  ({size_gb:.2f} GB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
