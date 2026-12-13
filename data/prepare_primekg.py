"""Prepare the official NeurIPS'24 KG-FIT PrimeKG benchmark for SynKGR & OpenKE.

Reads official splits from `data/PrimeKG/raw/` (`entities.dict`, `relations.dict`,
`train.txt`, `valid.txt`, `test.txt`) without modifying any split assignments, and
exports SynKGR (`data/PrimeKG/`) and OpenKE (`openke/PrimeKG/`) formatting files.
"""

import json
import os


RELATION_PHRASE_MAP = {
    "contraindication": "has contraindication with",
    "drug_drug": "has drug-drug interaction with",
    "indication": "is indicated for",
    "disease_protein": "is associated with protein",
    "off-label use": "has off-label use for",
    "disease_disease": "is related to disease",
    "disease_phenotype_positive": "presents positive phenotype",
    "drug_effect": "causes drug side effect",
    "drug_protein": "targets protein",
    "exposure_disease": "exposure linked to disease",
    "disease_phenotype_negative": "excludes negative phenotype",
}


def read_dict(path: str) -> list[tuple[int, str]]:
    items: list[tuple[int, str]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) == 2:
                items.append((int(parts[0]), parts[1]))
    items.sort(key=lambda x: x[0])
    return items


def read_triples(path: str) -> list[tuple[str, str, str]]:
    out: list[tuple[str, str, str]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) == 3:
                out.append((parts[0], parts[1], parts[2]))
    return out


def main() -> None:
    raw_dir = "data/PrimeKG/raw"
    out_dir = "data/PrimeKG"
    openke_dir = "openke/PrimeKG"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(openke_dir, exist_ok=True)

    entities = read_dict(os.path.join(raw_dir, "entities.dict"))
    relations = read_dict(os.path.join(raw_dir, "relations.dict"))
    ent2id = {name: idx for idx, name in entities}
    rel2id = {name: idx for idx, name in relations}

    train = read_triples(os.path.join(raw_dir, "train.txt"))
    valid = read_triples(os.path.join(raw_dir, "valid.txt"))
    test = read_triples(os.path.join(raw_dir, "test.txt"))

    # Copy exact official splits to data/PrimeKG/{train,valid,test}.txt
    for split_name, rows in (("train", train), ("valid", valid), ("test", test)):
        with open(os.path.join(out_dir, f"{split_name}.txt"), "w", encoding="utf-8") as f:
            f.writelines(f"{h}\t{r}\t{t}\n" for h, r, t in rows)

    with open(os.path.join(out_dir, "entity2id.txt"), "w", encoding="utf-8") as f:
        f.writelines(f"{name}\t{idx}\n" for idx, name in entities)
    with open(os.path.join(out_dir, "relation2id.txt"), "w", encoding="utf-8") as f:
        f.writelines(f"{name}\t{idx}\n" for idx, name in relations)
    with open(os.path.join(out_dir, "entity2name.txt"), "w", encoding="utf-8") as f:
        f.writelines(f"{name}\t{name}\n" for _, name in entities)
    with open(os.path.join(out_dir, "relation2name.txt"), "w", encoding="utf-8") as f:
        f.writelines(f"{name}\t{RELATION_PHRASE_MAP.get(name, name.replace('_', ' '))}\n" for _, name in relations)

    # Clean entity descriptions derived strictly from official entity name & type suffix + train relations
    from collections import Counter, defaultdict

    rel_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for h, r, t in train:
        rel_counts[h][r] += 1
        rel_counts[t][r] += 1
    with open(os.path.join(out_dir, "entity2des.txt"), "w", encoding="utf-8") as f:
        for _, name in entities:
            top_r = [RELATION_PHRASE_MAP.get(r, r.replace("_", " ")) for r, _ in rel_counts[name].most_common(3)]
            clause = f", participating in {', '.join(top_r)}" if top_r else ""
            f.write(f"{name}\t{name} is a biomedical entity in PrimeKG{clause}.\n")

    # Export OpenKE integer-ID format
    with open(os.path.join(openke_dir, "entity2id.txt"), "w", encoding="utf-8") as f:
        f.write(f"{len(entities)}\n")
        f.writelines(f"{name}\t{idx}\n" for idx, name in entities)
    with open(os.path.join(openke_dir, "relation2id.txt"), "w", encoding="utf-8") as f:
        f.write(f"{len(relations)}\n")
        f.writelines(f"{name}\t{idx}\n" for idx, name in relations)

    for split_name, rows in (("train2id", train), ("valid2id", valid), ("test2id", test)):
        mapped = [(ent2id[h], ent2id[t], rel2id[r]) for h, r, t in rows if h in ent2id and r in rel2id and t in ent2id]
        with open(os.path.join(openke_dir, f"{split_name}.txt"), "w", encoding="utf-8") as f:
            f.write(f"{len(mapped)}\n")
            f.writelines(f"{hi} {ti} {ri}\n" for hi, ti, ri in mapped)

    summary = {
        "dataset": "PrimeKG (KG-FIT NeurIPS 2024 official split)",
        "num_entities": len(entities),
        "num_relations": len(relations),
        "num_train": len(train),
        "num_valid": len(valid),
        "num_test": len(test),
    }
    with open(os.path.join(out_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
