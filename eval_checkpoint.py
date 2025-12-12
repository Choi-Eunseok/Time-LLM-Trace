import argparse
import os
import math
import json
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt

from data_provider.data_factory import data_provider
from models import Autoformer, DLinear, TimeLLM
from utils.tools import load_content

# -----------------------------------------------------------------------------
# Evaluation script: load a trained checkpoint (.pth), run inference on test set
# and produce metrics (MSE, RMSE, MAE) and plots.
# -----------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description='Evaluate trained Time-LLM checkpoint')

    # Core dataset/model args (subset of training args)
    p.add_argument('--task_name', type=str, default='long_term_forecast')
    p.add_argument('--data', type=str, required=True, help='Dataset name e.g. Trace, ETTh1')
    p.add_argument('--root_path', type=str, default='./dataset')
    p.add_argument('--data_path', type=str, required=True, help='Data file relative to root_path')
    p.add_argument('--features', type=str, default='M')
    p.add_argument('--target', type=str, default='OT', help='Target column (non-Trace datasets)')
    p.add_argument('--seq_len', type=int, default=256)
    p.add_argument('--label_len', type=int, default=48)
    p.add_argument('--pred_len', type=int, default=12)
    p.add_argument('--enc_in', type=int, default=2)
    p.add_argument('--dec_in', type=int, default=2)
    p.add_argument('--c_out', type=int, default=2)
    p.add_argument('--d_model', type=int, default=16)
    p.add_argument('--n_heads', type=int, default=8)
    p.add_argument('--e_layers', type=int, default=2)
    p.add_argument('--d_layers', type=int, default=1)
    p.add_argument('--d_ff', type=int, default=64)
    p.add_argument('--factor', type=int, default=3)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--embed', type=str, default='timeF')
    p.add_argument('--activation', type=str, default='gelu')
    p.add_argument('--patch_len', type=int, default=16)
    p.add_argument('--stride', type=int, default=16)
    p.add_argument('--llm_model', type=str, default='GPT2')
    p.add_argument('--llm_layers', type=int, default=12)
    p.add_argument('--llm_dim', type=int, default=768)
    p.add_argument('--prompt_domain', type=int, default=0, help='Use dataset-specific prompt content if 1 else fallback description')
    p.add_argument('--percent', type=int, default=100)
    p.add_argument('--freq', type=str, default='h')
    p.add_argument('--seasonal_patterns', type=str, default='Monthly', help='For m4 dataset')
    p.add_argument('--seed', type=int, default=2021, help='Random seed for Trace split reproduction')

    # Multi-task / Trace specific
    p.add_argument('--multi_task', action='store_true')
    p.add_argument('--reg_col', type=str, default='avg_usage_memory')
    p.add_argument('--cls_col', type=str, default='fail_in_window')
    p.add_argument('--trace_test_ratio', type=float, default=0.1, help='Test split ratio for Trace instances')
    p.add_argument('--trace_val_ratio', type=float, default=0.1, help='Validation split ratio for Trace instances')
    p.add_argument('--trace_split_file', type=str, default=None, help='JSON file storing fixed instance splits')
    p.add_argument('--trace_use_covariates', type=lambda v: str(v).lower() in ['1','true','yes'], default=True, help='Include extra covariates beyond reg/cls targets')

    # File paths
    p.add_argument('--checkpoint', type=str, required=True, help='Path to model .pth file')
    p.add_argument('--output_dir', type=str, default='./eval_results', help='Directory to save metrics/plots')
    p.add_argument('--viz_k', type=int, default=5, help='Number of samples for detailed time series plots')

    # Loader settings
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--num_workers', type=int, default=10)

    # Others
    p.add_argument('--model', type=str, default='TimeLLM', help='Model class: TimeLLM | Autoformer | DLinear')
    p.add_argument('--device', type=str, default='auto', help='auto | cpu | cuda')

    return p.parse_args()


def select_device(arg):
    if arg == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        else:
            return torch.device('cpu')
    return torch.device(arg)


def build_model(args):
    if args.model == 'Autoformer':
        return Autoformer.Model(args).float()
    elif args.model == 'DLinear':
        return DLinear.Model(args).float()
    else:
        return TimeLLM.Model(args).float()


def run_inference(args, model, test_data, test_loader, device):
    model.eval()
    all_hist = []   # [N, T, C]
    all_true = []   # [N, H, C]
    all_pred = []   # [N, H, C]

    with torch.no_grad():
        for batch_x, batch_y, batch_x_mark, batch_y_mark in test_loader:
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float().to(device)
            batch_x_mark = batch_x_mark.float().to(device)
            batch_y_mark = batch_y_mark.float().to(device)

            dec_inp = torch.zeros_like(batch_y[:, -args.pred_len:, :])
            dec_inp = torch.cat([batch_y[:, :args.label_len, :], dec_inp], dim=1)

            outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
            f_dim = -1 if args.features == 'MS' else 0
            outputs = outputs[:, -args.pred_len:, f_dim:]
            target = batch_y[:, -args.pred_len:, f_dim:]

            all_hist.append(batch_x.cpu())
            all_true.append(target.cpu())
            all_pred.append(outputs.cpu())

    all_hist = torch.cat(all_hist, dim=0).numpy()
    all_true = torch.cat(all_true, dim=0).numpy()
    all_pred = torch.cat(all_pred, dim=0).numpy()

    # Inverse transform regression channel if available
    if hasattr(test_data, 'inverse_transform_reg') and args.multi_task and all_pred.shape[2] >= 1:
        all_pred[:, :, 0] = test_data.inverse_transform_reg(all_pred[:, :, 0])
        all_true[:, :, 0] = test_data.inverse_transform_reg(all_true[:, :, 0])
    elif hasattr(test_data, 'inverse_transform_reg') and not args.multi_task:
        all_pred = test_data.inverse_transform_reg(all_pred)
        all_true = test_data.inverse_transform_reg(all_true)

    return all_hist, all_true, all_pred


def compute_metrics(args, all_true, all_pred):
    metrics = {}
    # Regression channel index 0
    reg_pred = all_pred[:, :, 0] * 100
    reg_true = all_true[:, :, 0] * 100
    mse = float(np.mean((reg_pred - reg_true) ** 2))
    mae = float(np.mean(np.abs(reg_pred - reg_true)))
    rmse = float(math.sqrt(mse))
    metrics['regression_mse'] = mse
    metrics['regression_rmse'] = rmse
    metrics['regression_mae'] = mae

    if args.multi_task and all_pred.shape[2] >= 2:
        cls_logits = all_pred[:, :, 1]
        cls_prob = 1/(1+np.exp(-cls_logits))
        cls_true = all_true[:, :, 1]
        cls_pred_label = (cls_prob >= 0.5).astype(int)
        acc = float(np.mean(cls_pred_label == cls_true))
        metrics['classification_accuracy'] = acc
        # Optional additional metrics could be added here

    return metrics


def save_metrics(output_dir, metrics):
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)


def plot_samples(args, output_dir, all_hist, all_true, all_pred):
    os.makedirs(output_dir, exist_ok=True)
    K = min(args.viz_k, all_true.shape[0])
    H = all_true.shape[1]

    # Regression channel plots
    for i in range(K):
        hist = all_hist[i, :, 0]
        fut_true = all_true[i, :, 0]
        fut_pred = all_pred[i, :, 0]
        T = hist.shape[0]
        plt.figure(figsize=(10, 4))
        plt.plot(range(T), hist, label='History')
        plt.plot(range(T, T+H), fut_true, label='GT')
        plt.plot(range(T, T+H), fut_pred, '--', label='Pred')
        plt.axvline(T-0.5, color='gray', alpha=0.4)
        plt.title(f'Sample {i} Regression (T={T}, H={H})')
        plt.xlabel('step'); plt.ylabel('value'); plt.legend(); plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'sample_reg_{i:03d}.png'), dpi=140)
        plt.close()

    # Classification probability curves if multi-task
    if args.multi_task and all_pred.shape[2] >= 2:
        cls_logits = all_pred[:, :, 1]
        cls_prob = 1/(1+np.exp(-cls_logits))
        cls_true = all_true[:, :, 1]
        for i in range(K):
            plt.figure(figsize=(8,3))
            plt.plot(cls_prob[i], label='Pred Prob', color='tab:blue')
            plt.scatter(range(H), cls_true[i], label='True Label', color='tab:red', s=14)
            plt.axhline(0.5, linestyle='--', color='gray', linewidth=1)
            plt.ylim(-0.05, 1.05)
            plt.title(f'Sample {i} Classification')
            plt.xlabel('forecast step'); plt.ylabel('prob / label')
            plt.legend(); plt.tight_layout()
            plt.savefig(os.path.join(output_dir, f'sample_cls_{i:03d}.png'), dpi=140)
            plt.close()

    # Error distribution (regression)
    reg_pred = all_pred[:, :, 0].reshape(-1)
    reg_true = all_true[:, :, 0].reshape(-1)
    errors = reg_pred - reg_true
    plt.figure(figsize=(6,4))
    plt.hist(errors, bins=50, alpha=0.7, color='tab:purple')
    plt.title('Regression Error Distribution')
    plt.xlabel('pred - true'); plt.ylabel('count'); plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'reg_error_hist.png'), dpi=140)
    plt.close()

    # Scatter true vs pred (sample subset)
    sample_idx = np.random.choice(len(reg_true), size=min(2000, reg_true.shape[0]), replace=False)
    plt.figure(figsize=(5,5))
    plt.scatter(reg_true[sample_idx], reg_pred[sample_idx], s=6, alpha=0.5)
    lim_min = min(reg_true.min(), reg_pred.min())
    lim_max = max(reg_true.max(), reg_pred.max())
    plt.plot([lim_min, lim_max], [lim_min, lim_max], 'r--', linewidth=1)
    plt.title('Regression True vs Pred Scatter')
    plt.xlabel('True'); plt.ylabel('Pred'); plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'reg_true_vs_pred.png'), dpi=140)
    plt.close()


def main():
    args = parse_args()
    device = select_device(args.device)

    # Build test dataset/loader
    # Reuse data_provider; we only need test split. The provider relies on args fields.
    # Provide batch_size via args.eval_batch_size expectation; mimic run_main naming.
    args.eval_batch_size = args.batch_size
    test_data, test_loader = data_provider(args, 'test')

    # Auto-set enc/dec/c_out if dataset exposes enc_in (covariates etc.)
    if hasattr(test_data, 'enc_in'):
        args.enc_in = test_data.enc_in
        args.dec_in = test_data.enc_in
        args.c_out = test_data.enc_in

    # Content (prompt) if needed
    args.content = load_content(args)

    model = build_model(args).to(device)

    if not os.path.isfile(args.checkpoint):
        raise FileNotFoundError(f'Checkpoint not found: {args.checkpoint}')
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state, strict=False)

    all_hist, all_true, all_pred = run_inference(args, model, test_data, test_loader, device)
    metrics = compute_metrics(args, all_true, all_pred)

    os.makedirs(args.output_dir, exist_ok=True)
    # Save raw arrays
    np.save(os.path.join(args.output_dir, 'hist.npy'), all_hist)
    np.save(os.path.join(args.output_dir, 'true.npy'), all_true)
    np.save(os.path.join(args.output_dir, 'pred.npy'), all_pred)

    save_metrics(args.output_dir, metrics)
    # plot_samples(args, args.output_dir, all_hist, all_true, all_pred)

    print('Evaluation complete.')
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
