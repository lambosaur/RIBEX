import argparse
from dataclasses import dataclass
import logging
import sys
from pathlib import Path
from typing import Dict, Optional
sys.path.append(str(Path(".").absolute()))
from scripts.initialize import *  # noqa: F401, E402
import pickle
import numpy as np
import pandas as pd
import requests
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from functools import lru_cache

initialize(__file__)

logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

RANKS_FILE = DATA_SETS.joinpath("ranks_personalized_page_rank_0.5_v12_all.npy")
GENE_NAMES_FILE = DATA_SETS.joinpath("gene_names_0.5_v12_all.npy")

def load_ranks_and_genes(ranks_file=RANKS_FILE, gene_names_file=GENE_NAMES_FILE):
    ranks = np.load(ranks_file, mmap_mode="r")
    ranks = np.asarray(ranks).copy(order="C")
    d = ranks.diagonal().copy()
    np.fill_diagonal(ranks, np.maximum(0.0, d - 1.0))
    gene_names = np.load(gene_names_file, allow_pickle=True).astype(str).tolist()
    return ranks, gene_names

def _posenc_cache_dir():
    d = DATA_SETS.joinpath("posenc_cache")
    d.mkdir(parents=True, exist_ok=True)
    return d


def map_genes_to_string_ids(gene_list, use_cache=True):
    """Map gene IDs to STRING IDs, caching the result on disk.

    This used to POST to string-db.org on EVERY call -- every training run and every
    inference. That made a network round trip a hard dependency of loading a model,
    and made the mapping silently dependent on whatever STRING returns that day. The
    result is now cached under DATA_SETS/posenc_cache, keyed by a hash of the gene
    list, so the first call populates it and later calls are offline and identical.
    """
    import hashlib, json

    key = hashlib.sha256("\r".join(map(str, gene_list)).encode()).hexdigest()[:16]
    cachePath = _posenc_cache_dir().joinpath(f"string_ids_{key}.json")
    if use_cache and cachePath.exists():
        with open(cachePath) as fh:
            return json.load(fh)

    # Define the STRING API endpoint for mapping
    string_api_url = "https://string-db.org/api/json/get_string_ids"

    # Prepare your parameters
    params = {
        'identifiers': '\r'.join(gene_list),  # Join gene names with carriage return
        'species': 9606,  # Taxonomy ID for human
        #'caller_identity': 'your_email@example.com'  # Replace with your email or identifier
    }

    # Send a request to the STRING API
    response = requests.post(string_api_url, data=params)

    # Check if the request was successful
    if response.status_code == 200:
        mappings = response.json()
        result = {mapping['queryItem']: mapping['stringId'] for mapping in mappings}
        with open(cachePath, "w") as fh:
            json.dump(result, fh)
        logger.info("Cached %d STRING id mappings to %s", len(result), cachePath)
        return result
    else:
        # Used to fall off the end returning None, so the caller failed later with an
        # opaque TypeError instead of here with the actual HTTP status.
        raise RuntimeError(
            f"STRING get_string_ids failed: {response.status_code} {response.text[:200]}"
        )
        
def load_datafile_and_map_genes(datafile, ranks_file=RANKS_FILE, gene_names_file=GENE_NAMES_FILE): 
    
    with open(datafile, 'rb') as f:
        df = pickle.load(f)
    
    gene_names = df['Gene_ID'].values.tolist()
    # Map gene names to STRING IDs
    gene_id_map = map_genes_to_string_ids(gene_names)

    print(f"Percentage of unmapped genes: {len([gene for gene in gene_names if gene not in gene_id_map]) / len(gene_names) * 100:.2f}%")
    
    ranks, string_ids = load_ranks_and_genes(ranks_file, gene_names_file)
    print(f"Percentage of mapped genes present in the PPI network: {len([gene for gene in gene_id_map.values() if gene in string_ids])/len(gene_id_map)*100}%")
    # map string IDs to their indices in the ranks matrix
    string_ids_to_ranks_indices = {string_ids: index for index, string_ids in enumerate(string_ids)}
        
    return ranks, gene_id_map, string_ids_to_ranks_indices

# --- Fix field order + types so dataclass is valid and lightweight ----------
@dataclass
class PositionalEncodingData:
    gene_names_file: Path
    genes_ids_to_string_ids: Dict[str, str]
    string_ids_to_ranks_indices: Dict[str, int]
    ranks: Optional[np.ndarray] = None
    ranks_reduced: Optional[np.ndarray] = None
    pca_mean: Optional[np.ndarray] = None
    pca_components: Optional[np.ndarray] = None
    pca_n_components: Optional[int] = None
    scaler_mean: Optional[np.ndarray] = None
    scaler_scale: Optional[np.ndarray] = None
    

def create_positional_encoding_data(datafile, ranks_file=RANKS_FILE, gene_names_file=GENE_NAMES_FILE, pca_n_components: Optional[int] = None) -> PositionalEncodingData:
    """Build the reduced positional encodings, reusing a frozen PCA basis if one exists.

    The PCA basis is part of the model's input transform, not a derived convenience:
    the FiLM layer learns weights against whatever directions PCA produced during
    TRAINING. Refitting at inference therefore silently changes what each PE dimension
    means.

    That was the prior behaviour, and it was not benign. For 418 components over an
    18,959-square matrix sklearn auto-selects the RANDOMIZED SVD solver, which without
    a random_state differs run to run. Measured in this regime: component 0 matched
    across fits (|cosine| 0.999), but component 200 was 0.156 and component 417 was
    0.055 -- the later half of the basis is effectively re-randomised each load. It
    also makes the paper's PE-scan uninterpretable, since ablating "dimension j" names
    a different direction on every run.

    The fitted basis is now cached to disk on first use and reloaded thereafter, and
    the fit is seeded so that even a fresh one is reproducible.
    """
    import hashlib

    ranks, gene_id_map, string_ids_to_ranks_indices = load_datafile_and_map_genes(datafile, ranks_file, gene_names_file)

    key = hashlib.sha256(
        f"{Path(ranks_file).name}|{Path(gene_names_file).name}|{pca_n_components}|{ranks.shape}".encode()
    ).hexdigest()[:16]
    cachePath = _posenc_cache_dir().joinpath(f"pca_{key}.npz")

    if cachePath.exists():
        cached = np.load(cachePath)
        scaler_mean, scaler_scale = cached["scaler_mean"], cached["scaler_scale"]
        pca_mean, pca_components = cached["pca_mean"], cached["pca_components"]
        ranks = (ranks - scaler_mean) / scaler_scale
        ranks_reduced = (ranks - pca_mean) @ pca_components.T
        logger.info("Reusing frozen PCA basis from %s", cachePath)
    else:
        scaler = StandardScaler()
        ranks = scaler.fit_transform(ranks)
        scaler_mean = scaler.mean_
        scaler_scale = scaler.scale_
        # random_state fixes the randomized SVD solver; without it this fit is not
        # reproducible even on the same machine.
        pca = PCA(n_components=pca_n_components, random_state=0)
        ranks_reduced = pca.fit_transform(ranks)
        # Save the PCA components and mean
        pca_mean = pca.mean_
        pca_components = pca.components_
        np.savez_compressed(
            cachePath, scaler_mean=scaler_mean, scaler_scale=scaler_scale,
            pca_mean=pca_mean, pca_components=pca_components,
        )
        logger.info("Fitted and froze PCA basis to %s", cachePath)

    return PositionalEncodingData(
        gene_names_file=gene_names_file,
        genes_ids_to_string_ids=gene_id_map,
        string_ids_to_ranks_indices=string_ids_to_ranks_indices,
        ranks=ranks,
        ranks_reduced=ranks_reduced,
        pca_mean=pca_mean,
        pca_components=pca_components,
        pca_n_components=pca_n_components,
        scaler_mean=scaler_mean,
        scaler_scale=scaler_scale,
    )

@lru_cache(maxsize=8)
def get_posenc_pkg(datafile: str, pca_n_components: Optional[int]) -> PositionalEncodingData:
    """LRU-cached creator; args must be hashable (use strings/ints)."""
    return create_positional_encoding_data(
        datafile=Path(datafile),
        ranks_file=RANKS_FILE,
        gene_names_file=GENE_NAMES_FILE,
        pca_n_components=pca_n_components,
    )

def build_pe_matrix_for_dataset(dataset, pkg: PositionalEncodingData, use_pca: bool = True) -> np.ndarray:
    """Align PE table to ds.dataSet_df['Gene_ID'] order with mean fallback for unmapped genes."""
    table = pkg.ranks_reduced if (use_pca and pkg.ranks_reduced is not None) else pkg.ranks
    assert table is not None, "PositionalEncodingData has no ranks table."
    genes = dataset.dataSet_df["Gene_ID"].astype(str).values
    idxs = np.array([pkg.string_ids_to_ranks_indices.get(pkg.genes_ids_to_string_ids.get(g, ""), -1) for g in genes], dtype=int)
    valid = idxs >= 0

    X = np.empty((len(genes), table.shape[1]), dtype=np.float32)
    mean_vec = (table[idxs[valid]].mean(axis=0) if valid.any() else table.mean(axis=0)).astype(np.float32)
    X[:] = mean_vec
    if valid.any():
        X[valid] = table[idxs[valid]].astype(np.float32)
    return X





