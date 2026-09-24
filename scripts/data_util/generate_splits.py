"""Generate the cluster-aware train/held-out split files that training consumes.

This file was referenced by eight launchers and by pipeline.sh, but was never
committed -- `scripts/data_util/` is absent from the public release and from every
commit in its history. Training hard-fails without it:

    RuntimeError: FT split files not found: ... Run pre-training to generate them.

It is reconstructed here from the original implementation, which still exists inline
in scripts/training/utils.py:587-672 (the pre-training branch of getDataset). That
block -- not the paper's prose -- is the authoritative reference, because the index
semantics below have to match what LoraDataset/DataSet_PE produce at training time.

Contract, all of it load-bearing:

  output   $REPOSITORY/data/splits/<prefix>__ft_train.tsv and __ft_val.tsv
  prefix   <dataset-without-.pkl>_<model_lowercase>_seed_<seed>_<lm_name>
           (note the DOUBLE underscore before ft_)
  columns  index, Gene_ID, __groups__      -- order matters, a doc greps `cut -f2`
  index    0-based POSITIONAL row index into the fine-tuning dataframe AFTER the
           embedding-availability filter. Getting this wrong silently misaligns
           every label; it is the single most dangerous detail here.
  groups   cluster_number from data_raw/<emb_name>.tsv, NaN -> its own singleton
           group "NA_<Gene_ID>", so unclustered proteins are never pooled together.
  split    GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=seed).
           NO label stratification -- class imbalance is handled downstream by the
           loss weight (utils.py:710). Adding it here would change the contract.

Only the 90/10 split is produced. The paper's "1/3 validation, 2/3 test" subdivision
of the held-out set is applied later, in memory, by
scripts/training/evaluate_random_search_nested_holdout.py:218-232.

Usage:
    python3 scripts/data_util/generate_splits.py \
        --dataset RIC_human_fine-tuning.pkl --model Lora \
        --seed 2023 --lm_name esm2_t33_650M_UR50D --emb_name RIC
"""

import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(".").absolute()))

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from scripts.initialize import DATA, DATA_RAW, DATA_SETS, EMBEDDINGS, initialize, log

TEST_SIZE = 0.1  # 90/10; no call site ever overrides --split for split generation


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True,
                   help="fine-tuning pickle basename, resolved under DATA_SETS")
    p.add_argument("--model", required=True, choices=["Lora", "FiLM_PE"],
                   help="selects the dataset class, and so the embedding filter")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--lm_name", required=True)
    p.add_argument("--emb_name", required=True,
                   help="embedding subfolder AND the data_raw/<name>.tsv holding cluster_number")
    p.add_argument("--forced_val_genes", default="",
                   help="comma-separated UniProt IDs to force into the held-out set")
    p.add_argument("--forced_val_genes_only", action="store_true",
                   help="held-out set contains ONLY the forced genes (and their clusters)")
    p.add_argument("--test_size", type=float, default=TEST_SIZE)
    p.add_argument("--overwrite", action="store_true",
                   help="regenerate even if both split files already exist")
    return p.parse_args()


def build_dataset(model_name, path, lm_name, emb_name):
    """Construct the same dataset object training will, so row indices agree.

    The embedding folder is what makes this subtle: both dataset classes drop rows
    whose Gene_ID has no embedding file on disk, and the surviving rows are then
    addressed positionally. A split generated against an unfiltered frame would
    point at different proteins than training sees.
    """
    from scripts.training.dataset import DataSet_PE, LoraDataset

    embeddingFolder = EMBEDDINGS.joinpath(lm_name).joinpath(emb_name)
    if not embeddingFolder.exists():
        log(f"\tembedding folder absent, no filtering applied: {embeddingFolder}")
        embeddingFolder = None

    if model_name == "FiLM_PE":
        return DataSet_PE(path, embeddingFolder)

    # Lora: needs a tokenizer, but only to build the object. max_length matches
    # utils.py:586 so the filtered frame is identical to the training one.
    from transformers import AutoTokenizer, T5Tokenizer

    from scripts.training.utils import resolve_lm_repo

    lm_repo = resolve_lm_repo({"LM_name": lm_name, "LM_path": None})
    if "prot_t5" in lm_repo.lower() or "prott5" in lm_name.lower():
        tokenizer = T5Tokenizer.from_pretrained(lm_repo, do_lower_case=False)
    else:
        tokenizer = AutoTokenizer.from_pretrained(lm_repo, trust_remote_code=False)
    return LoraDataset(path, tokenizer, embedding_folder=embeddingFolder, max_length=1500)


def attach_groups(dataset, emb_name):
    """Homology-cluster group key per row. Mirrors utils.py:546-559.

    Deliberately re-reads data_raw/<emb_name>.tsv rather than trusting a
    cluster_number column inside the pickle -- that is what the original does, and
    it is why --emb_name is required even though it looks redundant with --lm_name.
    """
    raw_path = DATA_RAW.joinpath(emb_name + ".tsv")
    if not raw_path.exists():
        raise FileNotFoundError(
            f"{raw_path} not found. Run scripts/data_raw/cluster_tsv_data.py first: "
            "it appends the cluster_number column the splits are grouped on."
        )
    raw_df = pd.read_csv(raw_path, sep="\t")
    if "cluster_number" not in raw_df.columns:
        raise RuntimeError(
            f"{raw_path} has no cluster_number column. Run cluster_tsv_data.py; "
            "without it the split would leak homologs between train and held-out."
        )
    raw_df["cluster_number"] = raw_df["cluster_number"].fillna(-1).astype(int)
    gmap = raw_df[["Gene_ID", "cluster_number"]].set_index("Gene_ID").to_dict()["cluster_number"]

    df = dataset.dataSet_df
    cluster = df["Gene_ID"].map(gmap).fillna(-1).astype(int)
    # -1 means "not in any cluster": give each such protein its own singleton group,
    # otherwise they would all share one group and land in the same partition.
    return np.where(cluster != -1, cluster.astype(str), "NA_" + df["Gene_ID"].astype(str))


def save_indices(out_path, idx_array, dataset, groups):
    df = dataset.dataSet_df.iloc[idx_array][["Gene_ID"]].copy()
    df.insert(0, "index", idx_array)
    df["__groups__"] = groups[idx_array]
    df.to_csv(out_path, sep="\t", index=False)
    log(f"\twrote {out_path}  ({len(df)} rows, {df['__groups__'].nunique()} groups)")


def main():
    args = parse_args()
    initialize(__file__)

    ft_name = args.dataset.replace("pre-training", "fine-tuning")
    ft_path = DATA_SETS.joinpath(ft_name)
    if not ft_path.exists():
        raise FileNotFoundError(f"fine-tuning dataset not found: {ft_path}")

    prefix = f"{ft_name[:-4]}_{args.model.lower()}_seed_{args.seed}_{args.lm_name}"
    split_dir = DATA.joinpath("splits")
    split_dir.mkdir(parents=True, exist_ok=True)
    ft_train_file = split_dir.joinpath(f"{prefix}__ft_train.tsv")
    ft_val_file = split_dir.joinpath(f"{prefix}__ft_val.tsv")

    if ft_train_file.exists() and ft_val_file.exists() and not args.overwrite:
        log(f"FT split files already exist, not overwriting: {ft_train_file}, {ft_val_file}")
        return 0

    log(f"Building splits for {ft_name} / {args.model} / seed {args.seed} / {args.lm_name}")
    dataset_ft = build_dataset(args.model, ft_path, args.lm_name, args.emb_name)
    ft_groups = attach_groups(dataset_ft, args.emb_name)
    ft_all_idx = np.arange(len(dataset_ft.dataSet_df))
    log(f"\tfine-tuning rows after filtering: {len(ft_all_idx)}")

    # Held-out groups must avoid anything the pre-training stage trained on. When no
    # pre-training pickle exists (several call sites pass datasets that have none),
    # the constraint is simply empty -- documented rather than silently assumed.
    pre_path = DATA_SETS.joinpath(ft_name.replace("fine-tuning", "pre-training"))
    pretrain_train_groups = set()
    # Existence is not enough: the pre-training set is "all species EXCEPT human", so
    # a human-only build writes a real but EMPTY pickle. Splitting that raises
    # "Found array with 0 sample(s)" inside GroupShuffleSplit.
    dataset_pre = None
    if pre_path.exists():
        dataset_pre = build_dataset(args.model, pre_path, args.lm_name, args.emb_name)
        if len(dataset_pre.dataSet_df) == 0:
            log(f"\tpre-training pickle at {pre_path} is empty; held-out drawn from all groups")
            dataset_pre = None
    if dataset_pre is not None:
        pre_groups = attach_groups(dataset_pre, args.emb_name)
        pre_idx = np.arange(len(dataset_pre.dataSet_df))
        gss = GroupShuffleSplit(n_splits=1, test_size=args.test_size, random_state=args.seed)
        pre_train_idx, pre_val_idx = next(gss.split(pre_idx, groups=pre_groups))
        assert not (set(pre_groups[pre_train_idx]) & set(pre_groups[pre_val_idx])), \
            "pre-training train/val group overlap"
        pretrain_train_groups = set(pre_groups[pre_train_idx])
        log(f"\tpre-training groups excluded from held-out: {len(pretrain_train_groups)}")
    else:
        log(f"\tno pre-training pickle at {pre_path}; held-out drawn from all groups")

    forced = [g.strip() for g in args.forced_val_genes.split(",") if g.strip()]
    if forced:
        present = set(dataset_ft.dataSet_df["Gene_ID"])
        missing = [g for g in forced if g not in present]
        if missing:
            log(f"\tWARNING: forced genes absent from the dataset, skipped: {missing}")
        forced = [g for g in forced if g in present]
        # Force whole CLUSTERS, not bare genes: pulling one member of a cluster into
        # the held-out set while its homologs stay in train would defeat the point of
        # a cluster-aware split and break the disjointness assertion below.
        forced_groups = set(ft_groups[np.isin(dataset_ft.dataSet_df["Gene_ID"].values, forced)])
        log(f"\tforced {len(forced)} gene(s) -> {len(forced_groups)} cluster(s)")
    else:
        forced_groups = set()

    if forced and args.forced_val_genes_only:
        # EXCLUSIVE: held-out is exactly the forced clusters. The 10% target does not
        # apply -- run_LoRA_forced_o75808.sh forces a single gene on purpose.
        ft_val_groups = forced_groups
    else:
        eligible = set(ft_groups) - pretrain_train_groups - forced_groups
        if not eligible:
            raise RuntimeError("No eligible held-out groups after exclusions.")
        candidate_idx = ft_all_idx[np.isin(ft_groups, list(eligible))]
        min_needed = max(1, int(np.ceil(args.test_size * len(candidate_idx))))
        if len(candidate_idx) < min_needed:
            # Degenerate case from utils.py:634-638: take every eligible group.
            ft_val_groups = set(ft_groups[candidate_idx])
        else:
            sub_groups = ft_groups[candidate_idx]
            gss = GroupShuffleSplit(n_splits=1, test_size=args.test_size,
                                    random_state=args.seed)
            _, val_sub = next(gss.split(np.arange(len(candidate_idx)), groups=sub_groups))
            ft_val_groups = set(ft_groups[candidate_idx[val_sub]])
        ft_val_groups |= forced_groups  # INCLUSIVE mode adds them on top

    val_mask = np.isin(ft_groups, list(ft_val_groups))
    ft_val_idx = ft_all_idx[val_mask]
    # Train is the complement over GROUPS, not the sklearn train half: that is what
    # utils.py:649 does, and it means a group may be in train even if pre-training
    # also trained on it. Only the held-out set carries that guarantee.
    ft_train_idx = ft_all_idx[~val_mask]

    assert not (set(ft_groups[ft_train_idx]) & set(ft_groups[ft_val_idx])), \
        "FT train/val group overlap"
    if pretrain_train_groups and not args.forced_val_genes_only:
        leaked = set(ft_groups[ft_val_idx]) & pretrain_train_groups - forced_groups
        assert not leaked, f"FT held-out intersects pre-training train groups: {leaked}"

    save_indices(ft_train_file, ft_train_idx, dataset_ft, ft_groups)
    save_indices(ft_val_file, ft_val_idx, dataset_ft, ft_groups)
    frac = len(ft_val_idx) / max(len(ft_all_idx), 1)
    log(f"\theld-out fraction: {frac:.3f} ({len(ft_val_idx)}/{len(ft_all_idx)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
