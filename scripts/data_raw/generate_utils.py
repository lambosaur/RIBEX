import numpy as np
import torch
import os
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm
import json
import requests  # for UniProd web API
from pprint import pprint
import pickle  # to save some query that take long to execute
from multiprocessing import Pool, Lock  # for multithreading
import threading
import time
from Bio import SeqIO  # to read fasta file
from pathlib import Path
from filelock import FileLock
from scripts.initialize import *

# get bressin stuff
from bressin_negativePfamTerms import PfamTerms as BressinPfamTerms
from bressin_negativeSetGOterms import GOterms as BressinGOterms

nonNegative_GOterms = BressinGOterms.GO_term[BressinGOterms.GO_term.notnull()].unique()
nonNegative_IPRterms = BressinPfamTerms.IPR[BressinPfamTerms.IPR.notnull()].unique()


# Parameters
APIroot_InterPro = "https://www.ebi.ac.uk:443/interpro/api/"
APIroot_MobiDB = "https://mobidb.org/api/"


def get_json_with_retry(url, attempts=6, timeout=30, backoffSeconds=3):
    """GET a URL and decode JSON, retrying on transient failures.

    Under concurrency these APIs throttle by returning HTTP 200 with an empty or
    HTML body rather than a 4xx/5xx, so checking status_code alone is not enough --
    the decode itself has to be the thing that is retried. Same pattern as
    download_data_original.get_json_with_retry, which documents the behaviour for
    the bulk endpoints; the per-protein calls here need it just as much.

    Returns the decoded object, or the status code (int) when the server gives a
    definite non-200, which is what the callers already expect.
    """
    lastBody = None
    for attempt in range(attempts):
        try:
            ret = requests.get(url, timeout=timeout)
            if ret.status_code != 200:
                # 5xx and 429 are transient: the server is overloaded or throttling,
                # and the same request will usually succeed shortly. Only a 4xx is a
                # statement about the request itself and worth returning immediately.
                if ret.status_code >= 500 or ret.status_code == 429:
                    if attempt < attempts - 1:
                        time.sleep(backoffSeconds * (2 ** attempt))
                        continue
                return ret.status_code
            return json.loads(ret.text)
        except (requests.exceptions.RequestException, json.JSONDecodeError) as e:
            lastBody = locals().get("ret", None)
            lastBody = "" if lastBody is None else lastBody.text[:200]
            if attempt == attempts - 1:
                # Do NOT raise: this runs inside a multiprocessing Pool.map over tens
                # of thousands of proteins, and raising kills the entire job for one
                # bad accession. Callers already treat an int return as an error code
                # and skip that protein, so degrade to that.
                log(
                    f"get_json_with_retry: giving up after {attempts} attempts\n"
                    f"\turl:  {url}\n"
                    f"\terr:  {type(e).__name__}: {e}\n"
                    f"\tbody: {lastBody!r}"
                )
                return 599  # synthetic "unavailable"; not a real HTTP status
            # exponential backoff: a throttled server needs more than a fixed pause
            time.sleep(backoffSeconds * (2 ** attempt))


# represents a file that has request answers store
# trades network load against file system load (which is normally a speedup)
class Cache:
    def __init__(self, path) -> None:  # needs to be created outside of an thread
        self.folderPath = path
        self.content = {}
        self.existingKeys = set()

        # create folder if not existent
        if self.folderPath.exists() == False:
            self.folderPath.mkdir(parents=True)
        else:  # if folder existent read contents
            #self.existingKeys.extend(list(self.folderPath.iterdir()))
            self.existingKeys = {p.name for p in self.folderPath.iterdir()}

    # updates the cache on the hard drive
    def save_old(self):
        existingKeyFiles = [x.stem for x in self.folderPath.iterdir()]
        # log(f"Saving {self.path} with {len(self.content.keys())} keys to folder where {len(existingKeyFiles)} files are present")
        for key in self.content.keys():
            if not key in existingKeyFiles:  # not already in saved cache
                filePath = self.folderPath.joinpath(key)
                # log(f"Writing {filePath}")
                with filePath.open("w+") as f:
                    # pickle.dump({key:value},f)
                    d = {key: self.content[key]}
                    # log(f"Write {key}: {d}")
                    f.write(json.dumps(d, indent=4, sort_keys=True))

    # writes key/value to file
    def save(self, key, value):
        filePath = self.folderPath.joinpath(key)
        # log(f"Writing {filePath}")
        with filePath.open("w+") as f:
            # pickle.dump({key:value},f)
            d = {key: value}
            #f.write(json.dumps(d, indent=4, sort_keys=True))
            f.write(json.dumps({key: value}, indent=4, sort_keys=True))
        self.existingKeys.add(key)

    # updates value in cache
    # gets cach update file and writes to files
    def update(self, d):
        for key in d.keys():
            key_cleaned = key.replace("/", "_").replace("\\", "_")  # replace slashes with underscore
            if key_cleaned not in self.existingKeys:
                self.save(key_cleaned, d[key])
                

    # get value from cache
    def get(self, key):
        # NOTE: this method used to read the file, populate self.content, and then
        # fall off the end -- implicitly returning None on every hit. Callers treat
        # None as "not cached", so the cache was write-only and every run re-fetched
        # every protein from the API. Restoring the return is what makes a re-run
        # resume instead of starting over.
        key = key.replace("/", "_").replace("\\", "_")  # replace slashes with underscore
        if not key in self.existingKeys:  # not in cache
            return None
        if key in self.content:  # already read in this process
            return self.content[key]

        filePath = self.folderPath.joinpath(key)
        with filePath.open("r") as f:
            d = json.loads(f.read())

        if type(d) == dict:
            storedKey = list(d.keys())[0]
            value = d[storedKey]
            self.content[storedKey] = value
            return value

        # something went wrong; treat a malformed entry as a miss rather than
        # returning garbage, so the caller re-fetches and rewrites it
        log(f"{filePath} lines: {d}")
        return None


# get the UniProt name suffix for a given taxon ID
def getSuffix(taxonID):
    match taxonID:
        case 9606:
            return "_HUMAN"
        case 561:
            return "" #Escherichia, parent: e.g. "ECO24", "ECOL6"
        case 590:
            return "" #Salmonella, parent: e.g. "SALPA", "SALCH", "SALTY"
        case 3702:
            return "_ARATH" #Arabidopsis thaliana
        case 212608:
            return "" #Chrysis elegans, parent taxon to Chrysis elegans elegans
        case 7215:
            return "" #Drosophila, parent taxon (also 32280 Drosophila / 32341 Sophophora); no single suffix applies
        case 10090:
            return "_MOUSE" #mus musculus
        case 559292:
            return "_YEAST" #bakers yeast
        
        case other:
            raise RuntimeError(f"No suffix defined for taxon ID {taxonID}")


## InterPro-Annotations ##
IPR_Annotation_Cache = Cache(CACHE.joinpath("IPR_Annotations/"))


def getAnnotations_InterPro(IPR_Annotation_Accession, IPR_Annotation_Cache):
    global APIroot_InterPro
    APIroot = APIroot_InterPro

    # get specific domain name and Go annotation from InterPro
    output = IPR_Annotation_Cache.get(IPR_Annotation_Accession)
    if output == None:  # no entry found in cache
        url = APIroot + f"entry/interpro/{IPR_Annotation_Accession}"  # gets us the domain specific information
        IPR_info = get_json_with_retry(url)
        if isinstance(IPR_info, int):
            # Return the error code instead of falling through and indexing an int:
            # the caller's `type(output) == int` branch already means "skip this one".
            log(f"getAnnotations_InterPro({IPR_Annotation_Accession}): WARNING: HTTP ERROR: {IPR_info}")
            return IPR_info

        # get domain type (binding or not)
        go_terms = IPR_info["metadata"]["go_terms"]
        if go_terms != None:
            is_binding = "GO:0003723" in [terms["identifier"] for terms in go_terms]
            ty = 1 if is_binding else 0
        else:  # if there is not go annotation, the domains is not RNA binding
            ty = 0

        # get domain name
        sName = IPR_info["metadata"]["name"]["short"]

        # get familiy name
        familyAccession = IPR_info["metadata"]["hierarchy"]["accession"]
        url = APIroot + f"entry/interpro/{familyAccession}"  # gets us the family domain specific informations
        IPR_info_family = get_json_with_retry(url)
        if isinstance(IPR_info_family, int):
            # The family lookup is cosmetic (it only supplies a display name), so a
            # failure here should not discard the domain we already resolved.
            log(
                f"getAnnotations_InterPro({IPR_Annotation_Accession}): WARNING: Getting name for family {familyAccession}\t HTTP ERROR: {IPR_info_family}"
            )
            name, fam_ty = sName, ty
        else:
            name = IPR_info_family["metadata"]["name"]["short"]
            fam_ty = IPR_info_family["metadata"]["type"]
        if fam_ty != ty:
            RuntimeError(
                "For accession {IPR_Acession} ({sName}), ty is {ty}, but for family accession {familyAccession} ({name}), ty is {fam_ty}"
            )

        output = (ty, name, sName)
    elif type(output) == int:  # an error code
        return output
    return output


## InterPro-Protein ##
IPR_Protein_Cache = Cache(CACHE.joinpath("IPR_Proteins/"))
IPR_ProteinByName_Cache = Cache(CACHE.joinpath("IPR_ProteinsByName/"))

def getProtein_InterPro(ID, IPR_Annotation_Cache, IPR_Protein_Cache, IPR_ProteinByName_Cache, byName=False):
    global APIroot_InterPro
    APIroot = APIroot_InterPro

    IPR_Annotation_Cache_update = {}

    ## Get Protein data
    if(byName):
        output = IPR_ProteinByName_Cache.get(ID)
    else:
        output = IPR_Protein_Cache.get(ID)

    # Rebuild the 6-tuple this function contracts to return.
    #
    # The cache stores only FIVE fields, because the sixth is the cache key itself,
    # and the two caches drop a different one (see generate_RIC.py:249-265):
    #     IPR_Protein_Cache        key=uniprodID -> (RBP_Name, taxID, seq, annots, negOK)
    #     IPR_ProteinByName_Cache  key=RBP_Name  -> (uniprodID, taxID, seq, annots, negOK)
    # while a cache MISS falls through and builds a six-field tuple that the caller
    # unpacks as six. A hit would therefore have raised ValueError -- which is why
    # this never surfaced: Cache.get() used to return None unconditionally, so the
    # hit path was dead code and every protein was re-fetched from the API.
    if output is not None and not isinstance(output, int):
        # JSON has no tuple type, so a round-tripped annotation record comes back as
        # a list. The annotations field is serialised into the raw TSV with repr(),
        # so without this a cached protein would write "[[98, 316, ...]]" where a
        # freshly fetched one writes "[(98, 316, ...)]" -- same data, different bytes.
        output = list(output)
        for i, field in enumerate(output):
            if isinstance(field, list) and field and isinstance(field[0], list):
                output[i] = [tuple(rec) for rec in field]
        if len(output) == 5:
            if byName:
                uniprodID, taxID, seq, annotations, negOK = output
                output = (uniprodID, ID, taxID, seq, annotations, negOK)
            else:
                RBP_Name, taxID, seq, annotations, negOK = output
                output = (ID, RBP_Name, taxID, seq, annotations, negOK)
        return tuple(output), IPR_Annotation_Cache_update

    if output == None:  # not in cache
        # url = root+f"protein/reviewed/{accession}"
        url = APIroot + f"protein/uniprot/{ID}/entry/interpro" # gets us the domains and the sequence
        d = get_json_with_retry(url)
        if isinstance(d, int):
            return d
       
        # Get annotations via entries_url (InterPro now returns a summary + link)
        annotations = []
        accessions_seen = set()

        entries_url = d.get("entries_url")
        if not entries_url:
            # fallback: combined endpoint mentioned in docs
            entries_url = APIroot + f"entry/interpro/protein/uniprot/{ID}"

        # ensure reasonable page size; follow pagination via "next"
        if "page_size=" not in entries_url:
            sep = "&" if "?" in entries_url else "?"
            entries_url = f"{entries_url}{sep}page_size=200"

        next_url = entries_url
        while next_url:
            j = get_json_with_retry(next_url)
            if isinstance(j, int):
                # Do NOT raise: this runs inside a Pool.map over tens of thousands of
                # proteins, so one unavailable accession would discard the whole run.
                # Return the code; the caller's int branch means "skip this protein".
                log(f"getProtein_InterPro({ID}): entries fetch failed {j} -> skipping protein")
                return j
            for item in j.get("results", []):
                md = item.get("metadata", {})
                acc = md.get("accession")
                if md.get("type") != "domain" or not acc:
                    continue
                # keep your existing per-accession annotation typing
                ty, name, sName = getAnnotations_InterPro(acc, IPR_Annotation_Cache)
                IPR_Annotation_Cache_update[acc] = (ty, name, sName)
                proteins = item.get("proteins", [])
                if not proteins:
                    continue
                for loc in proteins[0].get("entry_protein_locations", []):
                    for frag in loc.get("fragments", []):
                        fr = frag.get("start"); to = frag.get("end")
                        if fr is not None and to is not None:
                            annotations.append((fr, to, ty, name, sName))
                accessions_seen.add(acc)
            next_url = j.get("next")
            if next_url is None:
                break

        # Check negatives using collected accessions + metadata.go_terms
        bressinPossibleNegative = True
        if accessions_seen.intersection(set(nonNegative_IPRterms)):
            bressinPossibleNegative = False
        go_terms = (d.get("metadata") or {}).get("go_terms") or []
        for gt in go_terms:
            if isinstance(gt, dict) and gt.get("identifier") in set(nonNegative_GOterms):
                bressinPossibleNegative = False
                break

        # extract other data
        # RBP_Name = d["metadata"]["gene"] #e.g. PUM2
        uniprodID = d["metadata"]["accession"]  # e.g. Q96RI9
        RBP_Name = d["metadata"]["gene"]  # e.g. PUM2
        seq = d["metadata"]["sequence"]  # AA sequence
        taxID = int(d["metadata"]["source_organism"]["taxId"])

        output = (uniprodID, RBP_Name, taxID, seq, annotations, bressinPossibleNegative)
    elif type(output) == int:  # an error code
        # log("loaded error code, no need to refresh")
        return output

    return output, IPR_Annotation_Cache_update


## MOBI-DB-Lite ##

MobiDB_Cache = Cache(CACHE.joinpath("MobiDB/"))


def getIDR_MobiDB(uniprodID, MobiDB_Cache,taxonID):
    global APIroot_MobiDB
    APIroot = APIroot_MobiDB

    output = MobiDB_Cache.get(uniprodID)
    if output == None:  # not found in cache
        url = APIroot + f"download?format=json&projection=prediction-disorder-mobidb_lite&acc={uniprodID}&ncbi_taxon_id={taxonID}"
        # The original loop only retried ConnectTimeout, and only checked status_code.
        # Under concurrency MobiDB also throttles by answering 200 with a non-JSON
        # body, which crashed the whole worker pool at the json.loads below. An EMPTY
        # body is different: it legitimately means "accession not in the database",
        # so only a non-empty body that fails to parse is worth retrying.
        ret = None
        attempts = 6
        for attempt in range(attempts):
            try:
                ret = requests.get(url, timeout=30)
            except requests.exceptions.RequestException:
                log(f"MobiDB_getIDR({uniprodID}): WARNING: API ERROR -> retrying.")
                ret = None
                time.sleep(5 * (2 ** attempt))
                continue
            if ret.status_code != 200 or ret.text == "":
                break
            try:
                json.loads(ret.text)
                break
            except json.JSONDecodeError:
                log(f"MobiDB_getIDR({uniprodID}): WARNING: non-JSON body -> retrying.")
                ret = None
                time.sleep(5 * (2 ** attempt))
        if ret is None:
            raise RuntimeError(
                f"MobiDB_getIDR({uniprodID}): no valid response after {attempts} attempts"
            )

        if ret.status_code == 200:
            if ret.text == "":
                # this means normally that MobiDB wants to say:
                # "ERROR: this UniProt accession is not available in the database!""
                # log(f"{uniprodID}: JSON DECODE ERROR ({e}) from ret.text: \"{ret.text}\"")
                output = ()
            else:
                d = json.loads(ret.text)

                keys = list(d.keys())
                if "prediction-disorder-mobidb_lite" in keys:
                    output = d["prediction-disorder-mobidb_lite"]["regions"]
                else:  # there are other disorder entries but non from mobidb-light itself
                    if keys != []:  # if there are other keys
                        log(f"MobiDB_getIDR({uniprodID}): WARNING: no 'prediction-disorder-mobidb_lite' entry found (only: {keys})")
                    else:
                        pass  # no entries at all.
                    output = ()

        else:
            return ret.status_code
    elif type(output) == int:  # an error code
        return output
    return output
