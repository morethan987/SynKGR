"""CLI argument parser for SynKGR Stage-3 noise-robust KGE training and evaluation."""

import argparse


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SynKGR Stage-3 Noise-Robust CompGCN-ComplEx Runner")

    # Mode & paths
    p.add_argument("--name", default="synkgr_run", help="Run identifier")
    p.add_argument(
        "--mode",
        default="train",
        choices=[
            "train",
            "test",
            "test_relation_type",
            "test_relation_pattern",
            "test_entity_degree",
            "test_inference_time",
            "case_study",
        ],
    )
    p.add_argument("--data", dest="dataset", default="CoDEx-S", help="Dataset directory name under data/")
    p.add_argument("--save", dest="save_dir", default="loss_restraint_KGE_model/output/default")
    p.add_argument("--restore", action="store_true", help="Load checkpoint from save_dir/name.pth")
    p.add_argument("--gpu", default="0", help="CUDA device id or -1 for CPU")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=41504)

    # Model architecture (Residual CompGCN-ComplEx + single-end offline semantic fusion)
    p.add_argument("--opn", default="corr", choices=["corr", "sub", "mult"])
    p.add_argument("--embed_dim", type=int, default=400)
    p.add_argument("--gcn_layer", type=int, default=1)
    p.add_argument("--adapt_aggr", type=int, default=1, help=">0 uses relation-neighbor adaptive attention")
    p.add_argument("--gcn_act", default="gelu", choices=["tanh", "gelu", "relu", "none"])
    p.add_argument("--gcn_residual", type=float, default=0.5)
    p.add_argument("--bias", action="store_true")
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--hid_drop", type=float, default=0.4)
    p.add_argument("--semantic_init", action="store_true")
    p.add_argument("--semantic_init_path", default=None)
    p.add_argument("--semantic_gate_init", type=float, default=0.05)
    p.add_argument("--semantic_drop", type=float, default=0.5)

    # Auxiliary triples & adaptive loss truncation
    p.add_argument("--aux_triples", default=None, help="Path to filtered auxiliary triples TSV")
    p.add_argument("--aux_confidence", default=None, help="Path to auxiliary confidence JSON")
    p.add_argument("--aux_mode", default="both", choices=["both", "graph_only"])
    p.add_argument("--aux_loss_weight", type=float, default=0.25)
    p.add_argument("--n3_reg", type=float, default=0.02)
    p.add_argument("--loss_restraint_mode", default="adaptive", choices=["adaptive", "none"])
    p.add_argument("--adaptive_warmup_epochs", type=int, default=4)
    p.add_argument("--adaptive_sigma", type=float, default=1.0)
    p.add_argument("--dual_truncation", action="store_true", help="Unify adaptive truncation across both GNN message passing and loss supervision")
    p.add_argument("--graph_gate_mode", default="directed", choices=["directed", "both", "mean"], help="Auxiliary edge gating criterion for --dual_truncation")

    # Optimization & diagnostics
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--max_epochs", type=int, default=300)
    p.add_argument("--lr", type=float, default=7e-4)
    p.add_argument("--l2", type=float, default=1e-5)
    p.add_argument("--lbl_smooth", type=float, default=0.1)
    p.add_argument("--lr_scheduler", default="cosine", choices=["none", "cosine", "plateau"])
    p.add_argument("--amp", action="store_true", help="Use CUDA bfloat16 autocast")
    p.add_argument("--grad_clip", type=float, default=0.0)
    p.add_argument("--eval_every", type=int, default=3)
    p.add_argument("--patience", type=int, default=45)
    p.add_argument("--log_dynamics_path", default=None, help="Optional JSON path for per-epoch dynamics")
    p.add_argument("--case_queries", nargs="*", default=None)
    return p


def parse_args(argv=None) -> argparse.Namespace:
    return build_parser().parse_args(argv)
