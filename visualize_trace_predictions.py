#!/usr/bin/env python
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt

"""
Visualize Trace multi-task predictions:
- Select up to N fail instances (any future classification label/prob >= threshold)
- Select up to N non-fail instances
- For each instance plot memory usage (history + future prediction) and vertical lines at
  predicted fail steps (and optionally ground-truth fail steps)

Input arrays expected in --results_dir:
Either training-style names: x_hist.npy, y_pred.npy, y_true.npy
Or eval script names: hist.npy, pred.npy, true.npy

Channel conventions:
  channel 0: regression (avg_usage_memory) (already inverse-transformed if saved by run_main)
  channel 1: classification (fail probability or logits). For run_main saved arrays, y_pred classification channel is already sigmoid probability.

Produces:
  fail_instances_grid.png  (grid of fail instances)
  nonfail_instances_grid.png (grid of non-fail instances)
  individual instance figures (optional, if --save_individual)
"""

def parse_args():
    p = argparse.ArgumentParser(description='Visualize Trace predictions with fail vertical lines')
    p.add_argument('--results_dir', type=str, required=True, help='Directory containing saved prediction arrays')
    p.add_argument('--output_dir', type=str, default=None, help='Directory to save visualization (default: results_dir)')
    p.add_argument('--mem_channel', type=int, default=0, help='Index of memory regression channel')
    p.add_argument('--cls_channel', type=int, default=1, help='Index of classification channel')
    p.add_argument('--threshold', type=float, default=0.5, help='Fail probability threshold')
    p.add_argument('--viz_fail', type=int, default=10, help='Number of fail instances to visualize')
    p.add_argument('--viz_nonfail', type=int, default=10, help='Number of non-fail instances to visualize')
    p.add_argument('--save_individual', action='store_true', help='Also save individual figures per instance')
    p.add_argument('--dpi', type=int, default=140)
    p.add_argument('--seed', type=int, default=2021)
    p.add_argument('--hist_tail', type=int, default=0, help='If >0, only show the last hist_tail steps of history (e.g. 150)')
    return p.parse_args()


def _load_arrays(results_dir):
    # First try training style names
    train_names = [
        os.path.join(results_dir, 'x_hist.npy'),
        os.path.join(results_dir, 'y_pred.npy'),
        os.path.join(results_dir, 'y_true.npy'),
    ]
    eval_names = [
        os.path.join(results_dir, 'hist.npy'),
        os.path.join(results_dir, 'pred.npy'),
        os.path.join(results_dir, 'true.npy'),
    ]
    if all(os.path.isfile(p) for p in train_names):
        x_hist = np.load(train_names[0])  # [N, T, C]
        y_pred = np.load(train_names[1])  # [N, H, C]
        y_true = np.load(train_names[2])  # [N, H, C]
        return x_hist, y_pred, y_true
    elif all(os.path.isfile(p) for p in eval_names):
        x_hist = np.load(eval_names[0])
        y_pred = np.load(eval_names[1])
        y_true = np.load(eval_names[2])
        return x_hist, y_pred, y_true
    else:
        raise FileNotFoundError('Could not find required arrays in results_dir')


def _select_indices(y_true, cls_channel, threshold, viz_fail, viz_nonfail, seed):
    rng = np.random.default_rng(seed)
    H = y_true.shape[1]
    cls_true = None
    if y_true.shape[2] > cls_channel:
        cls_true = y_true[:, :, cls_channel]
    else:
        return [], []
    # Fail instance definition: any label == 1 (if labels are {0,1}) or >= threshold
    has_fail = (cls_true >= 0.5).sum(axis=1) > 0
    fail_indices = np.where(has_fail)[0]
    nonfail_indices = np.where(~has_fail)[0]
    if len(fail_indices) > viz_fail:
        fail_indices = rng.choice(fail_indices, size=viz_fail, replace=False)
    if len(nonfail_indices) > viz_nonfail:
        nonfail_indices = rng.choice(nonfail_indices, size=viz_nonfail, replace=False)
    return list(fail_indices), list(nonfail_indices)


def _plot_instance(ax, hist, pred_mem, true_mem, pred_cls_prob, true_cls, threshold, title_prefix,
                   mem_hist_label='hist_avg_usage_memory', mem_pred_label='pred_avg_usage_memory', mem_true_label='true_avg_usage_memory'):
    T = hist.shape[0]
    H = pred_mem.shape[0]
    # Memory usage: show history, predicted future, and true future separately
    ax.plot(np.arange(T), hist, color='tab:gray', linewidth=1.0, label=mem_hist_label)
    ax.plot(np.arange(T, T+H), pred_mem, color='tab:blue', linestyle='--', linewidth=1.3, label=mem_pred_label)
    if true_mem is not None:
        ax.plot(np.arange(T, T+H), true_mem, color='tab:green', linewidth=1.2, alpha=0.9, label=mem_true_label)

    # Vertical lines for predicted fail events in future horizon
    if pred_cls_prob is not None:
        fail_steps_pred = np.where(pred_cls_prob >= threshold)[0]
        for j, s in enumerate(fail_steps_pred):
            ax.axvline(T + s, color='red', linestyle='--', linewidth=1, alpha=0.7,
                       label='Pred Fail' if j == 0 else None)

    # Optionally ground truth fail vertical lines
    if true_cls is not None:
        fail_steps_true = np.where(true_cls >= 0.5)[0]
        for j, s in enumerate(fail_steps_true):
            ax.axvline(T + s, color='green', linestyle=':', linewidth=1, alpha=0.7,
                       label='True Fail' if j == 0 else None)

    ax.set_title(f'{title_prefix}  (T={T}, H={H})', fontsize=10)
    ax.set_xlim(0, T + H - 1)
    ax.grid(alpha=0.3, linestyle='--')
    ax.tick_params(labelsize=8)


def _grid_plot(indices, x_hist, y_pred, y_true, mem_channel, cls_channel, threshold, output_path, title, dpi, save_individual, hist_tail):
    if len(indices) == 0:
        return
    import math
    cols = 5
    rows = math.ceil(len(indices) / cols)
    plt.figure(figsize=(3.2 * cols, 2.4 * rows))
    for k, idx in enumerate(indices):
        ax = plt.subplot(rows, cols, k + 1)
        full_hist_mem = x_hist[idx, :, mem_channel]
        hist_mem = full_hist_mem[-hist_tail:] if hist_tail > 0 else full_hist_mem
        pred_mem = y_pred[idx, :, mem_channel]
        true_mem = y_true[idx, :, mem_channel] if y_true.shape[2] > mem_channel else None
        pred_cls_prob = None
        true_cls = None
        if y_pred.shape[2] > cls_channel:
            pred_cls_prob = y_pred[idx, :, cls_channel]
        if y_true.shape[2] > cls_channel:
            true_cls = y_true[idx, :, cls_channel]
        _plot_instance(ax, hist_mem, pred_mem, true_mem, pred_cls_prob, true_cls, threshold, f'Idx {idx}')
        if k == 0:
            ax.legend(fontsize=7)
        else:
            # Avoid duplicate legend entries in grid
            handles, labels = ax.get_legend_handles_labels()
            by_label = dict(zip(labels, handles))
            ax.legend(by_label.values(), by_label.keys(), fontsize=6)
    plt.suptitle(title, fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_path, dpi=dpi)
    plt.close()

    if save_individual:
        os.makedirs(os.path.join(os.path.dirname(output_path), 'individual'), exist_ok=True)
        for idx in indices:
            plt.figure(figsize=(6, 2.8))
            full_hist_mem = x_hist[idx, :, mem_channel]
            hist_mem = full_hist_mem[-hist_tail:] if hist_tail > 0 else full_hist_mem
            pred_mem = y_pred[idx, :, mem_channel]
            true_mem = y_true[idx, :, mem_channel] if y_true.shape[2] > mem_channel else None
            pred_cls_prob = y_pred[idx, :, cls_channel] if y_pred.shape[2] > cls_channel else None
            true_cls = y_true[idx, :, cls_channel] if y_true.shape[2] > cls_channel else None
            ax = plt.gca()
            _plot_instance(ax, hist_mem, pred_mem, true_mem, pred_cls_prob, true_cls, threshold, f'Idx {idx}')
            handles, labels = ax.get_legend_handles_labels()
            by_label = dict(zip(labels, handles))
            ax.legend(by_label.values(), by_label.keys(), fontsize=7)
            plt.tight_layout()
            plt.savefig(os.path.join(os.path.dirname(output_path), 'individual', f'instance_{idx}.png'), dpi=dpi)
            plt.close()


def main():
    args = parse_args()
    if args.output_dir is None:
        args.output_dir = args.results_dir
    os.makedirs(args.output_dir, exist_ok=True)

    x_hist, y_pred, y_true = _load_arrays(args.results_dir)

    # Select indices
    fail_indices, nonfail_indices = _select_indices(
        y_true, args.cls_channel, args.threshold,
        args.viz_fail, args.viz_nonfail, args.seed
    )

    # Save index lists
    np.save(os.path.join(args.output_dir, 'selected_fail_indices.npy'), np.array(fail_indices, dtype=int))
    np.save(os.path.join(args.output_dir, 'selected_nonfail_indices.npy'), np.array(nonfail_indices, dtype=int))

    # Grid plots
    _grid_plot(fail_indices, x_hist, y_pred, y_true, args.mem_channel, args.cls_channel, args.threshold,
               os.path.join(args.output_dir, 'fail_instances_grid.png'), 'Fail Instances (Pred vs True Fail Lines)', args.dpi, args.save_individual, args.hist_tail)
    _grid_plot(nonfail_indices, x_hist, y_pred, y_true, args.mem_channel, args.cls_channel, args.threshold,
               os.path.join(args.output_dir, 'nonfail_instances_grid.png'), 'Non-Fail Instances (No True Fail)', args.dpi, args.save_individual, args.hist_tail)

    print('[Done] Visualization saved to', args.output_dir)
    print(f'Fail indices: {fail_indices}')
    print(f'Non-fail indices: {nonfail_indices}')

if __name__ == '__main__':
    main()
