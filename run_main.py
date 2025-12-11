# run_main.py

import argparse
import torch
from accelerate import Accelerator, DeepSpeedPlugin
from accelerate import DistributedDataParallelKwargs
from torch import nn, optim
from torch.optim import lr_scheduler
from tqdm import tqdm

from models import Autoformer, DLinear, TimeLLM

from data_provider.data_factory import data_provider
import time
import random
import numpy as np
import os

os.environ['CURL_CA_BUNDLE'] = ''
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64"

from utils.tools import del_files, EarlyStopping, adjust_learning_rate, vali, load_content

parser = argparse.ArgumentParser(description='Time-LLM')

fix_seed = 2021
random.seed(fix_seed)
torch.manual_seed(fix_seed)
np.random.seed(fix_seed)

# basic config
parser.add_argument('--task_name', type=str, required=True, default='long_term_forecast',
                    help='task name, options:[long_term_forecast, short_term_forecast, imputation, classification, anomaly_detection]')
parser.add_argument('--is_training', type=int, required=True, default=1, help='status')
parser.add_argument('--model_id', type=str, required=True, default='test', help='model id')
parser.add_argument('--model_comment', type=str, required=True, default='none', help='prefix when saving test results')
parser.add_argument('--model', type=str, required=True, default='Autoformer',
                    help='model name, options: [Autoformer, DLinear]')
parser.add_argument('--seed', type=int, default=2021, help='random seed')

# data loader
parser.add_argument('--data', type=str, required=True, default='ETTm1', help='dataset type')
parser.add_argument('--root_path', type=str, default='./dataset', help='root path of the data file')
parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file')
parser.add_argument('--features', type=str, default='M',
                    help='forecasting task, options:[M, S, MS]; '
                         'M:multivariate predict multivariate, S: univariate predict univariate, '
                         'MS:multivariate predict univariate')
parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
parser.add_argument('--loader', type=str, default='modal', help='dataset type')
parser.add_argument('--freq', type=str, default='h',
                    help='freq for time features encoding, '
                         'options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], '
                         'you can also use more detailed freq like 15min or 3h')
parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')

# forecasting task
parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
parser.add_argument('--label_len', type=int, default=48, help='start token length')
parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
parser.add_argument('--seasonal_patterns', type=str, default='Monthly', help='subset for M4')

# model define
parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
parser.add_argument('--c_out', type=int, default=7, help='output size')
parser.add_argument('--d_model', type=int, default=16, help='dimension of model')
parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
parser.add_argument('--d_ff', type=int, default=32, help='dimension of fcn')
parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
parser.add_argument('--factor', type=int, default=1, help='attn factor')
parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
parser.add_argument('--embed', type=str, default='timeF',
                    help='time features encoding, options:[timeF, fixed, learned]')
parser.add_argument('--activation', type=str, default='gelu', help='activation')
parser.add_argument('--output_attention', action='store_true', help='whether to output attention in encoder')
parser.add_argument('--patch_len', type=int, default=16, help='patch length')
parser.add_argument('--stride', type=int, default=8, help='stride')
parser.add_argument('--prompt_domain', type=int, default=0, help='')
parser.add_argument('--llm_model', type=str, default='LLAMA', help='LLM model') # LLAMA, GPT2, BERT
parser.add_argument('--llm_dim', type=int, default='4096', help='LLM model dimension')# LLama7b:4096; GPT2-small:768; BERT-base:768

# multi-task trace dataset args
parser.add_argument('--multi_task', action='store_true', help='Enable multi-task regression+classification forecasting for Trace dataset')
parser.add_argument('--reg_col', type=str, default='avg_usage_memory', help='Regression target column for Trace dataset')
parser.add_argument('--cls_col', type=str, default='fail_in_window', help='Classification target column for Trace dataset (0/1)')
parser.add_argument('--cls_loss_weight', type=float, default=1.0, help='Weight for classification BCE loss term')
parser.add_argument('--trace_test_ratio', type=float, default=0.1, help='Ratio of instances for test split in Trace dataset')
parser.add_argument('--trace_val_ratio', type=float, default=0.1, help='Ratio of instances for validation split in Trace dataset')
parser.add_argument('--trace_split_file', type=str, default=None, help='JSON file to read/write fixed instance splits for reproducibility')
parser.add_argument('--last_hour_eval', action='store_true', help='Run custom evaluation on the last-hour window per instance using current pred_len or last_hour_steps')
parser.add_argument('--last_hour_steps', type=int, default=12, help='Number of steps considered as one hour (set to 60 for 1-min data)')
parser.add_argument('--trace_use_covariates', type=lambda v: str(v).lower() in ['1','true','yes'], default=True, help='Include numeric covariates beyond two targets (default: true)')


# optimization
parser.add_argument('--num_workers', type=int, default=10, help='data loader num workers')
parser.add_argument('--itr', type=int, default=1, help='experiments times')
parser.add_argument('--train_epochs', type=int, default=10, help='train epochs')
parser.add_argument('--align_epochs', type=int, default=10, help='alignment epochs')
parser.add_argument('--batch_size', type=int, default=32, help='batch size of train input data')
parser.add_argument('--eval_batch_size', type=int, default=8, help='batch size of model evaluation')
parser.add_argument('--patience', type=int, default=10, help='early stopping patience')
parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate')
parser.add_argument('--des', type=str, default='test', help='exp description')
parser.add_argument('--loss', type=str, default='MSE', help='loss function')
parser.add_argument('--lradj', type=str, default='type1', help='adjust learning rate')
parser.add_argument('--pct_start', type=float, default=0.2, help='pct_start')
parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)
parser.add_argument('--llm_layers', type=int, default=6)
parser.add_argument('--percent', type=int, default=100)
parser.add_argument('--debug_samples', type=int, default=0, help='Limit number of samples per split for quick debug runs (0=off)')

# --- for result saving/visualization ---
parser.add_argument('--save_results', action='store_true', default=True, help='save predictions/plots for test')
parser.add_argument('--results_root', type=str, default='./results', help='root directory to save npy and plots')
parser.add_argument('--viz_k', type=int, default=5, help='number of samples to visualize')

def _save_numpy_and_plots(args, save_dir, all_hist, all_pred, all_true, accelerator):
    import numpy as np
    os.makedirs(save_dir, exist_ok=True)

    # Save numpy arrays
    np.save(os.path.join(save_dir, 'x_hist.npy'), all_hist)   # [N, T, C]
    # If multi-task, apply sigmoid to classification channel before saving for interpretability
    if args.multi_task and all_pred.shape[2] >= 2:
        all_pred_sig = all_pred.copy()
        all_pred_sig[:, :, 1] = 1/(1+np.exp(-all_pred_sig[:, :, 1]))
        np.save(os.path.join(save_dir, 'y_pred.npy'), all_pred_sig)
    else:
        np.save(os.path.join(save_dir, 'y_pred.npy'), all_pred)   # [N, H, C]
    np.save(os.path.join(save_dir, 'y_true.npy'), all_true)   # [N, H, C]

    # Visualize (local main process only)
    if not accelerator.is_local_main_process or not args.save_results:
        return

    import matplotlib.pyplot as plt
    K = min(args.viz_k, all_true.shape[0])
    ch = 0

    # Per-sample history + forecast
    for i in range(K):
        h = all_hist[i, :, ch]
        gt = all_true[i, :, ch]
        pd = all_pred[i, :, ch]
        T = h.shape[0]
        H = gt.shape[0]
        plt.figure(figsize=(10, 4))
        plt.plot(range(T), h, label='History')
        # If horizon is a single step, draw markers so the single future point is visible
        if H == 1:
            plt.plot(range(T, T+H), gt, 'o-', label='GT(future)', markersize=6)
            plt.plot(range(T, T+H), pd, 'o--', label='Pred(future)', markersize=6)
        else:
            plt.plot(range(T, T+H), gt, label='GT(future)')
            plt.plot(range(T, T+H), pd, '--', label='Pred(future)')
        plt.axvline(T-0.5, color='gray', alpha=0.4)
        plt.title(f'Sample {i} (ch={ch})  T={T}, H={H}')
        plt.xlabel('time step'); plt.ylabel('value'); plt.legend(); plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'sample_{i:03d}.png'), dpi=160)
        plt.close()

    # Grid of forecasts (future only)
    import math
    cols = 4
    rows = math.ceil(K/cols)
    H = all_true.shape[1]
    plt.figure(figsize=(4*cols, 3*rows))
    for i in range(K):
        ax = plt.subplot(rows, cols, i+1)
        gt = all_true[i, :, ch]
        pd = all_pred[i, :, ch]
        if H == 1:
            ax.plot(range(H), gt, 'o-', label='GT', markersize=5)
            ax.plot(range(H), pd, 'o--', label='Pred', markersize=5)
        else:
            ax.plot(range(H), gt, label='GT')
            ax.plot(range(H), pd, '--', label='Pred')
        ax.set_title(f'Sample {i}')
        if i == 0:
            ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'grid_future.png'), dpi=160)
    plt.close()

    # Additional classification-focused visualization for multi-task
    if args.multi_task and all_pred.shape[2] >= 2:
        # Raw logits -> probability
        cls_logits = all_pred[:, :, 1]
        cls_prob = 1/(1+np.exp(-cls_logits))
        cls_true = all_true[:, :, 1]  # 0/1 labels per step

        # Determine fail/non-fail instances: any label=1 in horizon
        has_fail = cls_true.sum(axis=1) > 0
        fail_indices = np.where(has_fail)[0][:10]
        non_fail_indices = np.where(~has_fail)[0][:10]

        # Individual plots for fail instances
        for idx in fail_indices:
            plt.figure(figsize=(8, 3))
            plt.plot(cls_prob[idx], label='Pred Prob', color='tab:blue')
            plt.scatter(range(H), cls_true[idx], label='True Fail', color='tab:red', s=12)
            plt.axhline(0.5, color='gray', linestyle='--', linewidth=1)
            plt.ylim(-0.05, 1.05)
            plt.title(f'Fail Instance {idx} (any fail=1)')
            plt.xlabel('forecast step'); plt.ylabel('fail prob / label')
            plt.legend(loc='upper right')
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, f'fail_instance_{idx:03d}.png'), dpi=160)
            plt.close()

        # Individual plots for non-fail instances
        for idx in non_fail_indices:
            plt.figure(figsize=(8, 3))
            plt.plot(cls_prob[idx], label='Pred Prob', color='tab:blue')
            plt.scatter(range(H), cls_true[idx], label='True Fail', color='tab:green', s=12)
            plt.axhline(0.5, color='gray', linestyle='--', linewidth=1)
            plt.ylim(-0.05, 1.05)
            plt.title(f'Non-Fail Instance {idx} (all 0)')
            plt.xlabel('forecast step'); plt.ylabel('fail prob / label')
            plt.legend(loc='upper right')
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, f'nonfail_instance_{idx:03d}.png'), dpi=160)
            plt.close()

        # Grid summary for fail vs non-fail (future classification only)
        def _grid(indices, title, fname):
            if len(indices) == 0:
                return
            cols_g = 5
            rows_g = math.ceil(len(indices)/cols_g)
            plt.figure(figsize=(3.6*cols_g, 2.6*rows_g))
            for j, idx in enumerate(indices):
                ax = plt.subplot(rows_g, cols_g, j+1)
                ax.plot(cls_prob[idx], label='Pred Prob', color='tab:blue')
                ax.scatter(range(H), cls_true[idx], label='True', color=('tab:red' if has_fail[idx] else 'tab:green'), s=10)
                ax.axhline(0.5, color='gray', linestyle='--', linewidth=0.8)
                ax.set_ylim(-0.05, 1.05)
                ax.set_title(f'Idx {idx}')
                if j == 0:
                    ax.legend(fontsize=8)
            plt.suptitle(title)
            plt.tight_layout(rect=[0,0,1,0.96])
            plt.savefig(os.path.join(save_dir, fname), dpi=160)
            plt.close()

        _grid(fail_indices, 'Fail Instances (Classification)', 'grid_fail_cls.png')
        _grid(non_fail_indices, 'Non-Fail Instances (Classification)', 'grid_nonfail_cls.png')

@torch.no_grad()
def run_test_and_save(args, accelerator, model, test_data, test_loader, setting):
    model.eval()

    all_hist = []
    all_pred = []
    all_true = []

    for batch_x, batch_y, batch_x_mark, batch_y_mark in test_loader:
        batch_x = batch_x.float().to(accelerator.device)           # [B, T, C]
        batch_y = batch_y.float().to(accelerator.device)           # [B, L+H, C]
        batch_x_mark = batch_x_mark.float().to(accelerator.device)
        batch_y_mark = batch_y_mark.float().to(accelerator.device)

        # decoder input
        dec_inp = torch.zeros_like(batch_y[:, -args.pred_len:, :]).float().to(accelerator.device)
        dec_inp = torch.cat([batch_y[:, :args.label_len, :], dec_inp], dim=1).float()

        # forward
        if args.output_attention:
            outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
        else:
            outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

        f_dim = -1 if args.features == 'MS' else 0
        outputs = outputs[:, -args.pred_len:, f_dim:]
        target  = batch_y[:, -args.pred_len:, f_dim:]

        out_g = accelerator.gather_for_metrics(outputs)
        tgt_g = accelerator.gather_for_metrics(target)
        x_g   = accelerator.gather_for_metrics(batch_x)

        all_pred.append(out_g.cpu())
        all_true.append(tgt_g.cpu())
        all_hist.append(x_g.cpu())

    # Concatenate and save
    all_pred = torch.cat(all_pred, dim=0).numpy()   # [N, H, C]
    all_true = torch.cat(all_true, dim=0).numpy()   # [N, H, C]
    all_hist = torch.cat(all_hist, dim=0).numpy()   # [N, T, C]

    save_dir = os.path.join(args.results_root, f'{setting}-{args.model_comment}')
    _save_numpy_and_plots(args, save_dir, all_hist, all_pred, all_true, accelerator)

    if accelerator.is_local_main_process:
        accelerator.print(f"[Saved] npy & plots -> {save_dir}")

def main():
    args = parser.parse_args()
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    # import platform
    # if platform.system() == "Darwin":
    #     deepspeed_plugin = None
    # else:
    #     deepspeed_plugin = DeepSpeedPlugin(hf_ds_config='./ds_config_zero2.json')
    # accelerator = Accelerator(kwargs_handlers=[ddp_kwargs], deepspeed_plugin=deepspeed_plugin)
    accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])

    for ii in range(args.itr):
        # setting record of experiments
        setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_fc{}_eb{}_{}_{}'.format(
            args.task_name,
            args.model_id,
            args.model,
            args.data,
            args.features,
            args.seq_len,
            args.label_len,
            args.pred_len,
            args.d_model,
            args.n_heads,
            args.e_layers,
            args.d_layers,
            args.d_ff,
            args.factor,
            args.embed,
            args.des, ii)

        train_data, train_loader = data_provider(args, 'train')
        vali_data, vali_loader = data_provider(args, 'val')
        test_data, test_loader = data_provider(args, 'test')

        # Optional dataset subsetting for quick debug
        if args.debug_samples > 0:
            from torch.utils.data import Subset, DataLoader
            tN = min(args.debug_samples, len(train_data))
            # vN = min(args.debug_samples, len(vali_data))
            # teN = min(args.debug_samples, len(test_data))
            train_data = Subset(train_data, list(range(tN)))
            # vali_data = Subset(vali_data, list(range(vN)))
            # test_data = Subset(test_data, list(range(teN)))
            # Rebuild loaders with small batch sizes (cap by subset size)
            train_loader = DataLoader(train_data, batch_size=min(args.batch_size, tN), shuffle=True, num_workers=args.num_workers, drop_last=False)
            # vali_loader = DataLoader(vali_data, batch_size=min(args.eval_batch_size, vN), shuffle=False, num_workers=args.num_workers, drop_last=False)
            # test_loader = DataLoader(test_data, batch_size=min(args.eval_batch_size, teN), shuffle=False, num_workers=args.num_workers, drop_last=False)
            if accelerator.is_local_main_process:
                # accelerator.print(f"[Debug] Subset activated: train={tN} val={vN} test={teN}")
                accelerator.print(f"[Debug] Subset activated: train={tN}")

        # Auto-set enc_in/dec_in/c_out from dataset (handles covariates automatically)
        if hasattr(train_data, 'enc_in'):
            args.enc_in = getattr(train_data, 'enc_in', args.enc_in)
            args.dec_in = args.enc_in
            args.c_out = args.enc_in

        if args.model == 'Autoformer':
            model = Autoformer.Model(args).float()
        elif args.model == 'DLinear':
            model = DLinear.Model(args).float()
        else:
            model = TimeLLM.Model(args).float()

        path = os.path.join(args.checkpoints, setting + '-' + args.model_comment)
        args.content = load_content(args)
        if not os.path.exists(path) and accelerator.is_local_main_process:
            os.makedirs(path)

        time_now = time.time()
        train_steps = len(train_loader)
        early_stopping = EarlyStopping(accelerator=accelerator, patience=args.patience)

        trained_parameters = [p for p in model.parameters() if p.requires_grad]
        model_optim = optim.Adam(trained_parameters, lr=args.learning_rate)

        if args.lradj == 'COS':
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(model_optim, T_max=20, eta_min=1e-8)
        else:
            scheduler = lr_scheduler.OneCycleLR(optimizer=model_optim,
                                                steps_per_epoch=train_steps,
                                                pct_start=args.pct_start,
                                                epochs=args.train_epochs,
                                                max_lr=args.learning_rate)

        criterion = nn.MSELoss()
        mae_metric = nn.L1Loss()

        train_loader, vali_loader, test_loader, model, model_optim, scheduler = accelerator.prepare(
            train_loader, vali_loader, test_loader, model, model_optim, scheduler)

        if args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        for epoch in range(args.train_epochs):
            iter_count = 0
            train_loss = []

            model.train()
            epoch_time = time.time()
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in tqdm(enumerate(train_loader)):
                iter_count += 1
                model_optim.zero_grad()

                batch_x = batch_x.float().to(accelerator.device)
                batch_y = batch_y.float().to(accelerator.device)
                batch_x_mark = batch_x_mark.float().to(accelerator.device)
                batch_y_mark = batch_y_mark.float().to(accelerator.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -args.pred_len:, :]).float().to(accelerator.device)
                dec_inp = torch.cat([batch_y[:, :args.label_len, :], dec_inp], dim=1).float().to(accelerator.device)

                # encoder - decoder
                if args.use_amp:
                    with torch.cuda.amp.autocast():
                        if args.output_attention:
                            outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                        f_dim = -1 if args.features == 'MS' else 0
                        outputs = outputs[:, -args.pred_len:, f_dim:]
                        batch_y = batch_y[:, -args.pred_len:, f_dim:].to(accelerator.device)
                        if args.multi_task and outputs.shape[-1] >= 2:
                            mem_pred = outputs[:, :, 0]
                            mem_true = batch_y[:, :, 0]
                            cls_pred = outputs[:, :, 1]
                            cls_true = batch_y[:, :, 1]
                            loss_reg = criterion(mem_pred, mem_true)

                            # 자동으로 현재 배치에서 fail 비율 계산
                            fail_ratio = cls_true.mean().item()
                            # fail_ratio가 0 또는 1이면 pos_weight 계산이 불가능하므로 예외 처리
                            if fail_ratio == 0:
                                pos_weight = torch.tensor([1.0]).to(cls_pred.device)
                            elif fail_ratio == 1:
                                pos_weight = torch.tensor([1.0]).to(cls_pred.device)
                            else:
                                pos_weight = torch.tensor([(1 - fail_ratio) / fail_ratio]).to(cls_pred.device)
                            loss_cls = nn.BCEWithLogitsLoss(pos_weight=pos_weight)(cls_pred, cls_true)
                            
                            loss = loss_reg + args.cls_loss_weight * loss_cls
                        else:
                            loss = criterion(outputs, batch_y)
                        train_loss.append(loss.item())
                else:
                    if args.output_attention:
                        outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                    else:
                        outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                    f_dim = -1 if args.features == 'MS' else 0
                    outputs = outputs[:, -args.pred_len:, f_dim:]
                    batch_y = batch_y[:, -args.pred_len:, f_dim:]
                    if args.multi_task and outputs.shape[-1] >= 2:
                        mem_pred = outputs[:, :, 0]
                        mem_true = batch_y[:, :, 0]
                        cls_pred = outputs[:, :, 1]
                        cls_true = batch_y[:, :, 1]
                        loss_reg = criterion(mem_pred, mem_true)

                        # 자동으로 현재 배치에서 fail 비율 계산
                        fail_ratio = cls_true.mean().item()
                        # fail_ratio가 0 또는 1이면 pos_weight 계산이 불가능하므로 예외 처리
                        if fail_ratio == 0:
                            pos_weight = torch.tensor([1.0]).to(cls_pred.device)
                        elif fail_ratio == 1:
                            pos_weight = torch.tensor([1.0]).to(cls_pred.device)
                        else:
                            pos_weight = torch.tensor([(1 - fail_ratio) / fail_ratio]).to(cls_pred.device)
                        loss_cls = nn.BCEWithLogitsLoss(pos_weight=pos_weight)(cls_pred, cls_true)
                        
                        loss = loss_reg + args.cls_loss_weight * loss_cls
                    else:
                        loss = criterion(outputs, batch_y)
                    train_loss.append(loss.item())

                if (i + 1) % 100 == 0:
                    accelerator.print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((args.train_epochs - epoch) * train_steps - i)
                    accelerator.print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                if args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    accelerator.backward(loss)
                    model_optim.step()

                if args.lradj == 'TST':
                    adjust_learning_rate(accelerator, model_optim, scheduler, epoch + 1, args, printout=False)
                    scheduler.step()

            accelerator.print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            vali_out = vali(args, accelerator, model, vali_data, vali_loader, criterion, mae_metric)
            test_out = vali(args, accelerator, model, test_data, test_loader, criterion, mae_metric)
            vali_loss, vali_mae_loss = vali_out[0], vali_out[1]
            test_loss, test_mae_loss = test_out[0], test_out[1]
            if args.multi_task and len(vali_out) > 2 and vali_out[2] is not None:
                accelerator.print("Epoch: {0} | Train Loss: {1:.7f} Vali Loss: {2:.7f} Test Loss: {3:.7f} MAE: {4:.7f} | V-ACC: {5:.4f} T-ACC: {6:.4f}".format(
                    epoch + 1, train_loss, vali_loss, test_loss, test_mae_loss, vali_out[2], test_out[2]))
            else:
                accelerator.print("Epoch: {0} | Train Loss: {1:.7f} Vali Loss: {2:.7f} Test Loss: {3:.7f} MAE Loss: {4:.7f}".format(
                    epoch + 1, train_loss, vali_loss, test_loss, test_mae_loss))

            early_stopping(vali_loss, model, path)
            if early_stopping.early_stop:
                accelerator.print("Early stopping")
                break

            if args.lradj != 'TST':
                if args.lradj == 'COS':
                    scheduler.step()
                    accelerator.print("lr = {:.10f}".format(model_optim.param_groups[0]['lr']))
                else:
                    if epoch == 0:
                        args.learning_rate = model_optim.param_groups[0]['lr']
                        accelerator.print("lr = {:.10f}".format(model_optim.param_groups[0]['lr']))
                    adjust_learning_rate(accelerator, model_optim, scheduler, epoch + 1, args, printout=True)
            else:
                accelerator.print('Updating learning rate to {}'.format(scheduler.get_last_lr()[0]))

        accelerator.wait_for_everyone()
        if accelerator.is_local_main_process:
            save_path = os.path.join('./checkpoints', f'{args.model}_{args.data}_{args.model_comment}_final.pth')
            torch.save(model.state_dict(), save_path)
            accelerator.print(f'Saved final model to {save_path}')

        run_test_and_save(args, accelerator, model, test_data, test_loader, setting)

        # Optional: Last-hour evaluation per instance
        if args.last_hour_eval and hasattr(test_data, 'get_last_window_indices'):
            from torch.utils.data import Subset, DataLoader
            if args.last_hour_steps != args.pred_len and accelerator.is_local_main_process:
                accelerator.print(f"[Note] last_hour_steps ({args.last_hour_steps}) != pred_len ({args.pred_len}). Using pred_len for evaluation window.")
            last_idx = test_data.get_last_window_indices()
            if len(last_idx) > 0:
                sub = Subset(test_data, last_idx)
                sub_loader = DataLoader(sub, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers, drop_last=False)
                out = vali(args, accelerator, model, test_data, sub_loader, nn.MSELoss(), nn.L1Loss())
                if args.multi_task and len(out)>2 and out[2] is not None:
                    accelerator.print("[Last-hour Eval] Loss: {:.6f} | MAE: {:.6f} | ACC: {:.4f} ({} samples)".format(out[0], out[1], out[2], len(last_idx)))
                else:
                    accelerator.print("[Last-hour Eval] Loss: {:.6f} | MAE: {:.6f} ({} samples)".format(out[0], out[1], len(last_idx)))
            else:
                accelerator.print("[Last-hour Eval] No valid last-window indices computed.")

if __name__ == '__main__':
    main()
