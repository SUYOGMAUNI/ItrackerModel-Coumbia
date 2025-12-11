import sys
sys.path.append('Utils/')  # Adjust if your utils folder is elsewhere

import os
import time
import shutil
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torch.optim
import torch.utils.data as data
import torch.nn.functional as F
from torch.optim.lr_scheduler import StepLR
from visdom import Visdom
from loguru import logger

from eva_error import angular_error
from ITrackerModel_columbia import ITrackerModel
from ITrackData_Columbia import ITrackDataColumbia


# ----------------- ARGS & GLOBALS -----------------

parser = argparse.ArgumentParser(description='iTracker-Columbia-trainer')
parser.add_argument('--data_path', default='/home/data/wjc_data/columbia_prepare',
                    help='Path to prepared Columbia dataset root')
parser.add_argument('--load', action='store_true',
                    help='Resume training from latest checkpoint')
parser.add_argument('--train', action='store_true',
                    help='Run training + validation; if False, only test')
args = parser.parse_args()

data_path = args.data_path
workers = 8
epochs = 25
batch_size = 16
base_lr = 1e-4
weight_decay = 1e-4
print_freq = 10

best_predict = 1e20


# ----------------- UTILS -----------------

class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    def update(self, val, n=1):
        self.val = float(val)
        self.sum += float(val) * n
        self.count += n
        self.avg = self.sum / self.count if self.count > 0 else 0.0


def save_model(state, is_best, path=None):
    """Save checkpoint every epoch and copy best one."""
    if path is None:
        path = Path(data_path)
    model_dir = path / 'model_dir'
    model_dir.mkdir(exist_ok=True)

    epoch = state['epoch']
    model_path = model_dir / f'model_{epoch}.pth.tar'
    torch.save(state, str(model_path))

    if is_best:
        best_path = model_dir / f'best_model_{epoch}.pth.tar'
        shutil.copyfile(str(model_path), str(best_path))


def get_latest_checkpoint(path=None):
    """Return path to latest model_*.pth.tar, or None."""
    if path is None:
        path = Path(data_path)
    model_dir = path / 'model_dir'
    if not model_dir.is_dir():
        return None

    ckpts = sorted(
        [p for p in model_dir.glob('model_*.pth.tar')],
        key=lambda p: int(p.stem.split('_')[-1])
    )
    return ckpts[-1] if ckpts else None


def load_checkpoint(path=None):
    """Load latest checkpoint dict, or None."""
    ckpt_path = get_latest_checkpoint(path)
    if ckpt_path is None:
        print('No checkpoint found, starting from scratch.')
        return None
    print(f'Loading checkpoint: {ckpt_path.name}')
    return torch.load(str(ckpt_path))


def adjust_lr(optimizer, epoch):
    """Optional manual LR schedule if you want; otherwise StepLR handles it."""
    lr = base_lr
    if epoch >= 8:
        lr *= 0.1
    if epoch >= 16:
        lr *= 0.1
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


# ----------------- MAIN -----------------

def main():
    global best_predict

    do_train = args.train
    do_test = not args.train

    model = ITrackerModel()
    model = torch.nn.DataParallel(model).cuda()
    cudnn.benchmark = True

    optimizer = torch.optim.Adam(model.parameters(), lr=base_lr, weight_decay=weight_decay)
    scheduler = StepLR(optimizer, step_size=4, gamma=0.1)

    start_epoch = 0

    if args.load:
        state = load_checkpoint()
        if state is not None:
            model.load_state_dict(state['state_dict'])
            start_epoch = int(state['epoch']) + 1
            best_predict = float(state.get('predict', best_predict))
            print(f'Resuming from epoch {start_epoch}, best val error {best_predict:.4f}')

    if do_test:
        data_test = ITrackDataColumbia(dataPath=data_path, split='test')
        test_loader = data.DataLoader(data_test, batch_size=batch_size,
                                      shuffle=False, num_workers=workers, pin_memory=True)
        test(test_loader, model)
        return

    if do_train:
        data_train = ITrackDataColumbia(dataPath=data_path, split='train')
        data_val = ITrackDataColumbia(dataPath=data_path, split='validate')

        train_loader = data.DataLoader(data_train, batch_size=batch_size, shuffle=True,
                                       num_workers=workers, pin_memory=True)
        val_loader = data.DataLoader(data_val, batch_size=batch_size, shuffle=False,
                                     num_workers=workers, pin_memory=True)

        for epoch in range(start_epoch, epochs):
            print(f'Epoch {epoch}/{epochs - 1}')
            train(train_loader, model, optimizer, scheduler, epoch)
            current_predict = validate(val_loader, model, epoch)

            is_best = current_predict < best_predict
            if is_best:
                best_predict = current_predict

            save_model(
                {'state_dict': model.state_dict(),
                 'epoch': epoch,
                 'predict': current_predict},
                is_best=is_best
            )


# ----------------- TRAIN / VAL / TEST -----------------

def train(train_loader, model, optimizer, scheduler, epoch):
    batch_time = AverageMeter()
    losses = AverageMeter()
    errors = AverageMeter()

    model.train()
    end = time.time()

    for i, (imFace, imEyeL, imEyeR, gaze_direction) in enumerate(train_loader):
        imFace = imFace.cuda(non_blocking=True)
        imEyeL = imEyeL.cuda(non_blocking=True)
        imEyeR = imEyeR.cuda(non_blocking=True)
        gaze_direction = gaze_direction.cuda(non_blocking=True)

        output = model(imFace, imEyeL, imEyeR)

        loss = F.smooth_l1_loss(output, gaze_direction)
        error = angular_error(output, gaze_direction)

        losses.update(loss.item(), imFace.size(0))
        errors.update(error.item(), imFace.size(0))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_time.update(time.time() - end)
        end = time.time()

        if i % print_freq == 0:
            print(f'Epoch: [{epoch}][{i}/{len(train_loader)}]\t'
                  f'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                  f'Loss {losses.val:.4f} ({losses.avg:.4f})\t'
                  f'Error {errors.val:.3f} ({errors.avg:.3f})')

    scheduler.step()


def validate(val_loader, model, epoch):
    batch_time = AverageMeter()
    losses = AverageMeter()
    errors = AverageMeter()

    model.eval()
    end = time.time()

    with torch.no_grad():
        for i, (imFace, imEyeL, imEyeR, gaze_direction) in enumerate(val_loader):
            imFace = imFace.cuda(non_blocking=True)
            imEyeL = imEyeL.cuda(non_blocking=True)
            imEyeR = imEyeR.cuda(non_blocking=True)
            gaze_direction = gaze_direction.cuda(non_blocking=True)

            output = model(imFace, imEyeL, imEyeR)

            loss = F.smooth_l1_loss(output, gaze_direction)
            error = angular_error(output, gaze_direction)

            losses.update(loss.item(), imFace.size(0))
            errors.update(error.item(), imFace.size(0))

            batch_time.update(time.time() - end)
            end = time.time()

    print(f' * Epoch {epoch} Val Loss {losses.avg:.4f} Error {errors.avg:.3f}')
    return errors.avg


def test(test_loader, model):
    model.eval()
    all_preds = []

    with torch.no_grad():
        for imFace, imEyeL, imEyeR, _ in test_loader:
            imFace = imFace.cuda(non_blocking=True)
            imEyeL = imEyeL.cuda(non_blocking=True)
            imEyeR = imEyeR.cuda(non_blocking=True)

            output = model(imFace, imEyeL, imEyeR)
            all_preds.append(output.cpu().numpy())

    all_preds = np.concatenate(all_preds, axis=0)
    out_path = Path(data_path) / 'result.txt'
    np.savetxt(str(out_path), all_preds, fmt='%.6f')
    print(f'Saved test predictions to {out_path}')


if __name__ == '__main__':
    main()
#continue train python train_columbia.py --train --load
#fresh python train_columbia.py --train
