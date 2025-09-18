import argparse
import datetime
import itertools
import logging
import os
import warnings
from typing import Dict, Any

from backbones.base import ModelManager
from configs.base import ParamManager
from data.base import DataManager
from methods import method_map
from utils.functions import save_results, set_output_path, set_torch_seed

warnings.filterwarnings("ignore")


def parse_arguments() -> argparse.Namespace:
    """Parse all user-defined hyper-parameters."""
    parser = argparse.ArgumentParser(description="PRD: Prototype-based & Response-guided Distillation")

    # -------------------- general --------------------
    parser.add_argument("--logger_name", type=str, default="mia", help="Logger identifier.")
    parser.add_argument("--dataset", type=str, default="MIntRec2", help="Dataset name.")
    parser.add_argument("--data_mode", type=str, default="multi-class", choices=["multi-class", "binary-class"])
    parser.add_argument("--method", type=str, default="PRD", help="Method to run.")
    parser.add_argument("--text_backbone", type=str, default="bert-base-uncased", help="Text encoder backbone.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for reproducibility.")
    parser.add_argument("--num_workers", type=int, default=0, help="Num workers for DataLoader.")
    parser.add_argument("--gpu_id", type=str, default="0", help="GPU index.")

    # -------------------- paths --------------------
    parser.add_argument("--data_path", type=str, default="MIA-datasets", help="Root data directory.")
    parser.add_argument("--cache_path", type=str, default="cache", help="Cache directory for pre-trained weights.")
    parser.add_argument("--log_path", type=str, default="logs", help="Log directory.")
    parser.add_argument("--output_path", type=str, default="outputs", help="Output directory for checkpoints.")
    parser.add_argument("--results_path", type=str, default="results", help="Directory to save final results.")
    parser.add_argument("--model_path", type=str, default="models", help="Directory to save trained models.")

    # -------------------- modality dropout flags --------------------
    parser.add_argument("--drop_text", action="store_true", help="Enable text modality masking during training.")
    parser.add_argument("--drop_audio", action="store_true", help="Enable audio modality masking during training.")
    parser.add_argument("--drop_video", action="store_true", help="Enable video modality masking during training.")

    # -------------------- task switches --------------------
    parser.add_argument("--train", action="store_true", default=True, help="Run training stage.")
    parser.add_argument("--tune", action="store_true", default=True, help="Enable hyper-parameter search.")
    parser.add_argument("--save_model", action="store_true", default=True, help="Save best checkpoint.")
    parser.add_argument("--save_results", action="store_true", default=True, help="Save final results.")

    # -------------------- file names --------------------
    parser.add_argument("--config_file_name", type=str, default="prd.py", help="Config file name.")
    parser.add_argument("--results_file_name", type=str, default="prd.csv", help="CSV file name for results.")

    return parser.parse_args()


def set_logger(args: argparse.Namespace) -> logging.Logger:
    """Configure console + file logger."""
    os.makedirs(args.log_path, exist_ok=True)

    time_str = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    logger_name = f"{args.method}_{args.dataset}_{args.data_mode}_{time_str}"
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.DEBUG)

    # file handler
    log_file = os.path.join(args.log_path, f"{logger_name}.log")
    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter("%(asctime)s - %(message)s"))
    logger.addHandler(fh)

    # console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(ch)

    return logger


def run(args: Dict[str, Any], tune_grid: Dict[str, list] = None) -> None:
    """Main pipeline: data → model → train → test → save."""
    logger = set_logger(args)
    args.pred_output_path, args.model_output_path = set_output_path(args)
    set_torch_seed(args.seed)

    # log hyper-parameters
    logger.info("=" * 30 + " Hyper-Parameters " + "=" * 30)
    for k, v in args.items():
        logger.info(f"{k}: {v}")
    logger.info("=" * 30 + " End Hyper-Parameters " + "=" * 30)

    # instantiate managers
    data_manager = DataManager(args)
    method_cls = method_map[args.method]

    if args.method == "text":
        method = method_cls(args, data_manager)
    else:
        model_manager = ModelManager(args)
        method = method_cls(args, data_manager, model_manager)

    # train
    if args.train:
        logger.info("Training starts.")
        method._train(args)
        logger.info("Training finished.")

    # test
    logger.info("Testing starts.")
    outputs = method._test(args)
    logger.info("Testing finished.")

    # save results
    if args.save_results:
        save_results(args, outputs, debug_args=tune_grid)
        logger.info("Results saved to %s", os.path.join(args.results_path, args.results_file_name))


def main() -> None:
    """Entry point."""
    args = parse_arguments()
    ParamManager(args)  # update args with config file

    if args.tune:
        # build grid search space
        grid = {k: v for k, v in vars(args).items() if isinstance(v, list)}
        keys, values = zip(*grid.items()) if grid else ([], [])

        for combo in itertools.product(*values):
            for k, v in zip(keys, combo):
                args[k] = v
            run(vars(args), tune_grid=grid)
    else:
        run(vars(args))


if __name__ == "__main__":
    main()