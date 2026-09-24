# should mainly filter based on criteria relevant for us

# create pre-trainign set, fine-tuning set and experimental (RIC) set 


from generate_utils import *
initialize(__file__)

#from scripts.data_sets.generate_utils import *

import pickle 

# Parameters
import sys
from pathlib import Path
workingDir = Path(".")
repo_folder = workingDir.absolute()
sys.path.append(str(repo_folder))
from scripts.initialize import *


dataSetNames = { "bressin19", "RIC", "InterPro"}

# Every name above is loaded eagerly below, so building one benchmark still required
# the raw tables of all three -- each of which costs tens of thousands of per-protein
# API calls. RIBEX_DATASETS restricts the set, e.g. RIBEX_DATASETS=RIC.
_datasets_filter = os.getenv("RIBEX_DATASETS", "").strip()
if _datasets_filter:
    _wanted = {d.strip() for d in _datasets_filter.split(",") if d.strip()}
    unknown = _wanted - dataSetNames
    if unknown:
        raise RuntimeError(f"RIBEX_DATASETS: unknown dataset(s) {sorted(unknown)}; known: {sorted(dataSetNames)}")
    dataSetNames = _wanted
    log(f"[RIBEX_DATASETS] building only: {sorted(dataSetNames)}")

#Load datasets
dataSetsRaw = {}
for datasetName in dataSetNames:
    match datasetName:
        case "bressin19": # Bressin (original/baseline)
            path = DATA_RAW.joinpath("bressin19.tsv")
        case "RIC": # RIC (experimental/ best)
            path = DATA_RAW.joinpath("RIC.tsv")
        case "InterPro": # interPro (original approach but better/bigger)
            path = DATA_RAW.joinpath("InterPro.tsv")

    log(f"Loading raw {datasetName} data from {path}")
    dataSetsRaw[datasetName] = pd.read_csv(path, sep="\t")

#### PROTEIN FILTER CRITERIA ####

# apply basic filters to get baseDatasets
baseDataSets = {}
log(f"Filtering raw datasets by column consistency")
for datasetRawName in dataSetsRaw.keys():
    log(f"\t{datasetRawName}")
    datasetRaw = dataSetsRaw[datasetRawName]
    baseDataSets[datasetRawName] = filterProteins(datasetRaw)

### CHECK EMBEDDINGS ###

log(f"Filtering raw datasets by embedding existence")
relevantLMs = ["esm1b_t33_650M_UR50S"] #TODO, "esm2_t33_650M_UR50D", "esm2_t36_3B_UR50D", "esm2_t48_15B_UR50D"]

# This filter exists to keep model comparisons fair: every compared model must see
# the same genes, so a gene missing an embedding for ANY compared backbone is dropped
# from all of them. That makes it mandatory for the paper's ablations -- and pointless
# for training a single model, where it would only discard usable proteins.
#
# It was also hardcoded to ESM1b, which the LoRA configuration never uses, so a
# LoRA-only run had to generate ~20 GB of embeddings from an unused backbone purely
# to pass this gate.
#
# RIBEX_EMBEDDING_LMS overrides the list; setting it to "none" skips the filter.
# Skipping is only safe when split generation and training also skip it, so that the
# row indices in the split files address the same dataframe training sees. Both do:
# LoraDataset and DataSet_PE filter only when the embedding folder actually exists.
_lm_filter = os.getenv("RIBEX_EMBEDDING_LMS", "").strip()
if _lm_filter:
    if _lm_filter.lower() == "none":
        relevantLMs = []
        log("[RIBEX_EMBEDDING_LMS] skipping the embedding-existence filter entirely")
    else:
        relevantLMs = [lm.strip() for lm in _lm_filter.split(",") if lm.strip()]
        log(f"[RIBEX_EMBEDDING_LMS] filtering on: {relevantLMs}")

for datasetRawName in dataSetsRaw.keys():
    log(f"\t{datasetRawName}")
    required = set(list(baseDataSets[datasetRawName]["Gene_ID"]))
    print(f"\t\tReuqired: {len(required)}")
    missingIDs = set()

    for LM_name in relevantLMs:
        embeddingFolder = EMBEDDINGS.joinpath(LM_name).joinpath(datasetRawName)
        if embeddingFolder.exists() == False:
            raise RuntimeError(f"Embedding folder does not exists: {embeddingFolder}")
        
        existing = set([p.name for p in embeddingFolder.iterdir()])
        missing = required-existing
        print(f"\t\t\t{LM_name} misses { (len(missing)/(len(required))) * 100 :.02f}% ({len(missing)} entries)")

        missingIDs.update(missing)

    if not relevantLMs:
        log(f"\t\tno embedding filter applied; keeping all {len(required)} proteins")
        continue

    print(f"\t\tTotal missing: { (len(missingIDs)/(len(required))) * 100:.02f}% ({len(missingIDs)} entries)")

    # NOTE: uses `missing` (the last LM's set) rather than `missingIDs` (the union
    # over all LMs). With a single entry in relevantLMs these coincide, which is why
    # it has never mattered; with several it would silently keep proteins missing
    # from every backbone but the last.
    existing = required - missingIDs
    selector = [(ID in existing)  for ID in list(baseDataSets[datasetRawName]["Gene_ID"])]

    baseDataSets[datasetRawName] = baseDataSets[datasetRawName][selector]

#### DATASET GENERATION ####
# aggregate/filter proteins based on specific criteria
# creates multiple datasets potentially from the same proteins or multiple protein sources

# Make dataset:
# - filter taxon
# - filter sequence length
# - filter annotation type existence

## Generate specific datasets
dataSets = {}

## BRESSIN 19 ##

if("bressin19" in dataSetNames):
    # Bressin all
    # - all bressin species, used for statistics
    name = "bressin19"
    log(f"Generate {name}")
    dataSets[name] = generateDataset(
        baseDataset=baseDataSets["bressin19"],
        taxons=None,  # all
        #sequenceLength=(50, 6000),  # Bressin 2019 length criteria
        annotationTypes=None  # do not matter for pre training
    )
    with open(DATA_SETS.joinpath(f"{name}.pkl"), 'wb') as f:
        pickle.dump(dataSets[name], f)

    # Bressin pre-train
    # - all bressin species sets but human, used to pre-train a peng network
    name = "bressin19_human_pre-training"
    log(f"Generate {name}")
    dataSets[name] = generateDataset(
        baseDataset=baseDataSets["bressin19"],
        taxons=[9606], allBut=True,  # all but human
        sequenceLength=(50, 6000),  # Bressin 2019 length criteria
        annotationTypes=None  # do not matter for pre training
    )
    with open(DATA_SETS.joinpath(f"{name}.pkl"), 'wb') as f:
        pickle.dump(dataSets[name], f)

    # Bressin human fine tune
    # - used for fine tuning a human peng classifier
    name = "bressin19_human_fine-tuning"
    log(f"Generate {name}")
    dataSets[name]  = generateDataset(
        baseDataset=baseDataSets["bressin19"],
        taxons=[9606],  # only human
        sequenceLength=(50, 6000),  # Bressin 2019 length criteria
        annotationTypes=None  # do not matter for pre training
    )
    with open(DATA_SETS.joinpath(f"{name}.pkl"), 'wb') as f:
        pickle.dump(dataSets[name], f)

## RIC ##
if("RIC" in dataSetNames):
    # RIC all (thr1)
    # - all RIC species, used for statistics
    name = "RIC"
    log(f"Generate {name}")
    dataSets[name] = generateDataset(
        baseDataset=baseDataSets["RIC"],
        taxons=None,  # all
        #sequenceLength=(50, 6000),  # Bressin 2019 length criteria
        annotationTypes=None  # do not matter for pre training
    )
    dataSets[name].positive = dataSets[name].positiveCount >= 1
    with open(DATA_SETS.joinpath(f"{name}.pkl"), 'wb') as f:
        pickle.dump(dataSets[name], f)

    # RIC pre-train (thr1)
    # - all RIC species but human, usable for pre-training
    name = "RIC_human_pre-training"
    log(f"Generate {name}")
    dataSets[name] = generateDataset(
        baseDataset=baseDataSets["RIC"],
        taxons=[9606],  # all but human
        allBut= True,
        sequenceLength=(50, 6000),  # Bressin 2019 length criteria (why not use here too?)
        annotationTypes=None  # do not matter for pre training
    )
    dataSets[name].positive = dataSets[name].positiveCount >= 1
    with open(DATA_SETS.joinpath(f"{name}.pkl"), 'wb') as f:
        pickle.dump(dataSets[name], f)

    # RIC human fine-tuning (thr1)
    name = "RIC_human_fine-tuning"
    log(f"Generate {name}")
    dataSets[name] = generateDataset(
        baseDataset=baseDataSets["RIC"],
        taxons=[9606],  # human
        sequenceLength=(50, 6000),  # Bressin 2019 length criteria (why not use here too?)
        annotationTypes=None  # do not matter for pre training
    )
    dataSets[name].positive = dataSets[name].positiveCount >= 1
    with open(DATA_SETS.joinpath(f"{name}.pkl"), 'wb') as f:
        pickle.dump(dataSets[name], f)


## InterPro ##
if("InterPro" in dataSetNames):
    # InterPro all
    # - all InterPro species, used for statistics
    name = "InterPro"
    log(f"Generate {name}")
    dataSets[name] = generateDataset(
        baseDataset=baseDataSets["InterPro"],
        taxons=None,  # all
        #sequenceLength=(50, 6000),  # Bressin 2019 length criteria
        annotationTypes=None  # do not matter for pre training
    )
    with open(DATA_SETS.joinpath(f"{name}.pkl"), 'wb') as f:
        pickle.dump(dataSets[name], f)

    # InterPro human pre-training
    # - more current version of bressin human?
    name = "InterPro_human_pre-training"
    log(f"Generate {name}")
    dataSets[name] = generateDataset(
        baseDataset=baseDataSets["InterPro"],
        taxons=[9606],  # all but human
        allBut=True, 
        sequenceLength=(50, 6000),  # Bressin 2019 length criteria (why not use on inter pro too?)
        annotationTypes=None  # do not matter for pre training
    )
    with open(DATA_SETS.joinpath(f"{name}.pkl"), 'wb') as f:
        pickle.dump(dataSets[name], f)

    # InterPro Human Fine-Tuning
    # - more current version of bressin human?
    name = "InterPro_human_fine-tuning"
    log(f"Generate {name}")
    dataSets[name] = generateDataset(
        baseDataset=baseDataSets["InterPro"],
        taxons=[9606],  # only human
        sequenceLength=(50, 6000),  # Bressin 2019 length criteria (why not use on inter pro too?)
        annotationTypes=None  # do not matter for pre training
    )
    with open(DATA_SETS.joinpath(f"{name}.pkl"), 'wb') as f:
        pickle.dump(dataSets[name], f)


## FOR OVERLAP ANALYSIS
if("RIC" in dataSetNames):
    # RIC human
    name = "RIC_human"
    log(f"Generate {name}")
    dataSets[name] = generateDataset(
        baseDataset=baseDataSets["RIC"],
        taxons=[9606],  # human
        annotationTypes=None  # do not matter for pre training
    )
    with open(DATA_SETS.joinpath(f"{name}.pkl"), 'wb') as f:
        pickle.dump(dataSets[name], f)

    # RIC human thr1
    # - all human RIC with positivity threshold 1
    name = "RIC_human_thr1"
    log(f"Generate {name}")
    dataSets[name] = dataSets["RIC_human_fine-tuning"].copy()
    dataSets[name].positive = dataSets[name].positiveCount >= 1
    with open(DATA_SETS.joinpath(f"{name}.pkl"), 'wb') as f:
        pickle.dump(dataSets[name], f)

    # RIC human th2
    # - for overlap analysis
    name = "RIC_human_thr2"
    log(f"Generate {name}")
    dataSets[name] = dataSets["RIC_human_fine-tuning"].copy()
    dataSets[name].positive = dataSets[name].positiveCount >= 2
    with open(DATA_SETS.joinpath(f"{name}.pkl"), 'wb') as f:
        pickle.dump(dataSets[name], f)

    # RIC human th3
    # - for overlap analysis
    name = "RIC_human_thr3"
    log(f"Generate {name}")
    dataSets[name] = dataSets["RIC_human_fine-tuning"].copy()
    dataSets[name].positive = dataSets[name].positiveCount >= 3
    with open(DATA_SETS.joinpath(f"{name}.pkl"), 'wb') as f:
        pickle.dump(dataSets[name], f)

