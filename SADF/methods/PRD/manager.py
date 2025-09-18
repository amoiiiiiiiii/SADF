import logging
import math
from copy import deepcopy

import torch
import torch.nn.functional as F
from torch import nn, optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm, trange

from .distill import DistillationLosses
from .loss import *
from utils.functions import EarlyStopping, save_model
from utils.metrics import AverageMeter, Metrics

__all__ = ['PRDManager']


class PRDManager:
    """
    Wrapper for PRD training & evaluation.
    Mapping to paper:
        L_total = L_cls + α·L_STD + β·L_BAD     (eq.11)
    """

    def __init__(self, args, data, model):
        self.logger = logging.getLogger(args.logger_name)
        self.args = args
        self.device = model.device

        # ---------- student ----------
        self.student = model.model
        self.optim = optim.AdamW(
            self.student.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        self.scheduler = ReduceLROnPlateau(
            self.optim,
            mode='min',
            factor=args.factor,
            patience=args.wait_patience,
            verbose=True,
        )

        # ---------- teacher (frozen) ----------
        self.teacher = deepcopy(self.student).to(self.device)
        self.teacher.load_state_dict(
            torch.load(args.teacher_ckpt, map_location=self.device),
            strict=False,
        )
        for p in self.teacher.parameters():
            p.requires_grad = False
        self.teacher.eval()

        self.dl_train = data.mm_dataloader['train']
        self.dl_dev = data.mm_dataloader['dev']
        self.dl_test = data.mm_dataloader['test']

        self.criterion_cls = nn.CrossEntropyLoss()
        self.distiller = DistillationLosses(
            eta=args.eta if hasattr(args, 'eta') else 0.7
        )
        self.metrics = Metrics(args)
        self.best_score = 0.0

    def train(self):
        early_stopping = EarlyStopping(self.args)

        for epoch in trange(int(self.args.num_train_epochs), desc='Epoch'):
            self.student.train()
            loss_meter = AverageMeter()

            for batch in tqdm(self.dl_train, desc='Iter'):
                text = batch['text_feats'].to(self.device)
                audio = batch['audio_feats'].to(self.device)
                video = batch['video_feats'].to(self.device)
                label = batch['label_ids'].to(self.device)

                # ---- student: masked input ----
                logits_s, h_s = self.student(
                    text, video, audio,
                    mask_mode=True,
                    drop_prob=self.args.drop_prob,
                    intra_ratio=self.args.intra_ratio,
                    return_rep=True,
                )

                # ---- teacher: complete input ----
                with torch.no_grad():
                    logits_t, h_t = self.teacher(
                        text, video, audio,
                        mask_mode=False,
                        return_rep=True,
                    )

                loss_cls = self.criterion_cls(logits_s, label)

                loss_std, loss_bad = self.distiller(
                    h_s=h_s, h_t=h_t,
                    logits_s=logits_s, logits_t=logits_t,
                    y=label,
                    num_classes=self.args.num_labels,
                )

                loss = (
                    loss_cls
                    + self.args.alpha * loss_std      # α·L_STD
                    + self.args.beta * loss_bad       # β·L_BAD
                )

                self.optim.zero_grad()
                loss.backward()
                if self.args.grad_clip > 0:
                    nn.utils.clip_grad_norm_(
                        self.student.parameters(), self.args.grad_clip
                    )
                self.optim.step()

                loss_meter.update(loss.item(), label.size(0))

            # ---- evaluation ----
            dev_out = self.evaluate(self.dl_dev)
            self.scheduler.step(dev_out['loss'])
            early_stopping(dev_out[self.args.eval_monitor], self.student)

            log_dict = {
                'epoch': epoch + 1,
                'train_loss': round(loss_meter.avg, 4),
                'dev_score': round(dev_out[self.args.eval_monitor], 4),
                'best_dev': round(early_stopping.best_score, 4),
            }
            self.logger.info(', '.join(f'{k}={v}' for k, v in log_dict.items()))

            if early_stopping.early_stop:
                self.logger.info('Early-stopping triggered.')
                break

        self.best_score = early_stopping.best_score
        self.student = early_stopping.best_model
        if self.args.save_model:
            save_model(self.student, self.args.model_output_path)

    @torch.no_grad()
    def evaluate(self, dataloader, return_raw=False):
        self.student.eval()
        total_logits = []
        total_labels = []
        loss_meter = AverageMeter()

        for batch in tqdm(dataloader, desc='Eval'):
            text = batch['text_feats'].to(self.device)
            audio = batch['audio_feats'].to(self.device)
            video = batch['video_feats'].to(self.device)
            label = batch['label_ids'].to(self.device)

            logits, _ = self.student(text, video, audio, mask_mode=False)
            loss = self.criterion_cls(logits, label)
            loss_meter.update(loss.item(), label.size(0))

            total_logits.append(logits)
            total_labels.append(label)

        logits = torch.cat(total_logits, dim=0)
        labels = torch.cat(total_labels, dim=0)
        preds = logits.argmax(dim=1).cpu().numpy()
        y_true = labels.cpu().numpy()

        metrics = self.metrics(y_true, preds, show_results=False)
        metrics['loss'] = loss_meter.avg

        if return_raw:
            metrics['logits'] = logits.cpu()
            metrics['labels'] = labels.cpu()
        return metrics

    def test(self):
        results = self.evaluate(self.dl_test, return_raw=True)
        results['best_dev_score'] = round(self.best_score, 4)
        _ = self.metrics(
            results['labels'].numpy(),
            results['logits'].argmax(dim=1).numpy(),
            show_results=True,
        )
        return results