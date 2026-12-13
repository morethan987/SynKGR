"""Fast length-sorted SentenceTransformer entity description encoder."""

import argparse
import os
import time

import torch
from sentence_transformers import SentenceTransformer


def main() -> None:
    parser = argparse.ArgumentParser(description="Encode entity descriptions with SentenceTransformer")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset directory containing entity2des.txt")
    parser.add_argument("--embedding_dir", type=str, required=True, help="SentenceTransformer model path")
    parser.add_argument("--batch_size", type=int, default=256, help="Encoding batch size")
    parser.add_argument("--output_path", type=str, default=None, help="Output .pth path (default: dataset/entity2embedding.pth)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    model = SentenceTransformer(args.embedding_dir, trust_remote_code=True, device=device)
    model.max_seq_length = 512

    entity_ids, descriptions = [], []
    with open(os.path.join(args.dataset, "entity2des.txt"), encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if "\t" in line:
                eid, desc = line.split("\t", 1)
                entity_ids.append(eid)
                descriptions.append(desc)

    embs = model.encode(
        descriptions,
        batch_size=args.batch_size,
        convert_to_tensor=True,
        normalize_embeddings=True,
        show_progress_bar=True,
        device=device,
    ).cpu()

    out_path = args.output_path or os.path.join(args.dataset, "entity2embedding.pth")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    torch.save({eid: embs[i] for i, eid in enumerate(entity_ids)}, out_path)
    print(f"Encoded {len(entity_ids)} entities (dim={embs.size(1)}) to {out_path} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
