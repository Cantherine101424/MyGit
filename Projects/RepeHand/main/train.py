import os,sys
sys.path.append("/data/users/fr/MyProjects/InterWild-main")
import argparse
from main.config import cfg
from torch.utils.tensorboard import SummaryWriter
from common.base import Trainer, Tester
import swanlab
import torch.backends.cudnn as cudnn
import numpy as np
import os.path as osp
from torch.cuda.amp import GradScaler, autocast  # 导入混合精度训练相关库
from timm.utils import ModelEma                  # 从 timm 导入 ModelEma
from timm.scheduler import CosineLRScheduler
from common.logger import colorlogger
import torch
import re
import glob
from tqdm import tqdm

def del_logger(log_dir, log_name):
    # Construct the full path of the log file
    log_path = os.path.join(log_dir, log_name)

    # Check if the file exists
    if os.path.exists(log_path):
        # If the file exists, remove it
        os.remove(log_path)
        print(f"File {log_name} already exists, and being deleted.")

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=str, dest='gpu_ids', default='2')
    parser.add_argument('--continue', dest='continue_train', action='store_true', default=False)
    # 添加KD 继续训练。修改地方：训练过程的验证、base里的
    parser.add_argument('--continue_kd', dest='continue_train_kd', action='store_true', default=False)
    parser.add_argument('--use_ema', dest='use_ema', action='store_true', help='Enable Exponential Moving Average', default=True)
    parser.add_argument('--use_amp', dest='use_amp', action='store_true', help='Enable Automatic Mixed Precision', default=True)
    # parser.add_argument('--use_augmentation', dest='use_augmentation', action='store_true', help='Enable data augmentation')

    args = parser.parse_args()

    if not args.gpu_ids:
        assert 0, "Please set propoer gpu ids"

    if '-' in args.gpu_ids:
        gpus = args.gpu_ids.split('-')
        gpus[0] = int(gpus[0])
        gpus[1] = int(gpus[1]) + 1
        args.gpu_ids = ','.join(map(lambda x: str(x), list(range(*gpus))))

    return args

def main():
    # argument parse and create log
    args = parse_args()
    cfg.set_args(args.gpu_ids, args.continue_train, args.continue_train_kd)
    cudnn.benchmark = True

    trainer = Trainer()
    trainer._make_batch_generator()
    trainer._make_model()

    tester = Tester(0)
    tester._make_batch_generator()

    # 初始化混合精度训练
    scaler = GradScaler(enabled=args.use_amp)

    # 初始化 EMA
    ema = ModelEma(trainer.model) if args.use_ema else None

    scheduler = None
    best_val_loss = trainer.best_val_loss

    # 恢复训练的特殊处理
    if args.continue_train or args.continue_train_kd:
        # 查找最新检查点
        model_file_list = glob.glob(osp.join(cfg.model_dir, 'snapshot_*.pth.tar'))
        if model_file_list:
            latest_epoch = max(
                [int(re.search(r'snapshot_(\d+).pth.tar', f).group(1)) for f in model_file_list]
            )
            checkpoint_path = osp.join(cfg.model_dir, f'snapshot_{latest_epoch}.pth.tar')
            checkpoint = torch.load(checkpoint_path, map_location='cpu')

            # 修改后的恢复调度器代码
            training_config = checkpoint.get('training_config', {})
            cosine_config = training_config.get('cosine_schedule', {
                't_initial': cfg.end_epoch,  # 默认使用当前配置（兼容旧检查点）
                'lr_min': 1e-6,
                'cycle_limit': 1
            })

            scheduler = CosineLRScheduler(
                trainer.optimizer,
                t_initial=cosine_config['t_initial'],  # 使用保存的原始值
                lr_min=cosine_config['lr_min'],
                cycle_limit=cosine_config['cycle_limit'],
                t_in_epochs=True
            )

            # 恢复调度器状态
            if 'scheduler_state_dict' in checkpoint:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                print(f"Restored scheduler state from epoch {latest_epoch}")

            # 确保学习率正确设置
            current_lr = checkpoint.get('lr', None)
            if current_lr is not None:
                for param_group in trainer.optimizer.param_groups:
                    param_group['lr'] = current_lr
                print(f"Restored learning rate: {current_lr}")
    else:
        # 新训练的情况
        scheduler = CosineLRScheduler(
            trainer.optimizer,
            t_initial=cfg.end_epoch,
            lr_min=1e-6,
            cycle_limit=1,
            t_in_epochs=True
        )
    # train
    # 初始化 TensorBoard 的 SummaryWriter
    writer = SummaryWriter(cfg.tb_dir)
    log_name = 'results_val01.txt'

    swanlab.init(
        project="InterWild",
        experiment_name=f"exp-{cfg.experiment_id}",  # 实验名称（可自定义）
        config=cfg.__dict__,  # 记录所有配置参数
        description="Hand pose estimation training with EMA and AMP"
    )

    if cfg.continue_train is False:
        del_logger(cfg.log_dir, log_name)
    logger = colorlogger(cfg.log_dir, log_name)

    for epoch in range(trainer.start_epoch, cfg.end_epoch):
        # 在 epoch 开始时打印关键信息
        trainer.tot_timer.tic()
        trainer.read_timer.tic()
        epoch_loss = 0.0
        trainer.logger.info(
            f"\nEpoch {epoch}/{cfg.end_epoch} | "
            f"LR: {trainer.get_lr():.6f}"
        )

        for itr, (inputs, targets, meta_info) in enumerate(trainer.batch_generator):
            trainer.read_timer.toc()
            trainer.gpu_timer.tic()
            # forward
            trainer.optimizer.zero_grad()
            with autocast(enabled=args.use_amp):
                loss = trainer.model(inputs, targets, meta_info, 'train')
                loss = {k: v.mean() for k, v in loss.items()}
                total_loss = sum(loss.values())

            # 反向传播
            if args.use_amp:
                scaler.scale(total_loss).backward()
                scaler.step(trainer.optimizer)
                scaler.update()
            else:
                total_loss.backward()
                trainer.optimizer.step()

            # 更新EMA
            if ema:
                ema.update(trainer.model)

            trainer.gpu_timer.toc()
            epoch_loss += total_loss.item()

            # 计算全局步数
            global_step = epoch * trainer.itr_per_epoch + itr

            # 记录每个损失项
            for k, v in loss.items():
                writer.add_scalar(f'loss/{k}', v.detach(), global_step)
                swanlab.log({f"loss/{k}": v.item()}, step=global_step)  # 新增

            # 记录总损失
            writer.add_scalar('loss/total_loss', total_loss.detach(), global_step)
            swanlab.log({"loss/total_loss": total_loss.item()}, step=global_step)  # 新增

            trainer.tot_timer.toc()
            trainer.tot_timer.tic()
            trainer.read_timer.tic()

        epoch_loss /= trainer.itr_per_epoch
        # 每个 epoch 结束时打印平均损失
        trainer.logger.info(
            f"Train Loss: {epoch_loss:.4f} | "
            f"Time: {trainer.tot_timer.total_time:.2f}s"
        )
        if epoch in [cfg.lr_dec_epoch[0], cfg.lr_dec_epoch[1]] or epoch > cfg.end_epoch-5:
            state = {
                'epoch': epoch,
                'network': trainer.model.state_dict(),
                'optimizer': trainer.optimizer.state_dict(),
                'scheduler': scheduler.state_dict() if scheduler else None,
                'amp_state': scaler.state_dict() if args.use_amp else None,
                'ema_state_dict': ema.ema.state_dict() if ema else None,
                'best_val_loss': best_val_loss,
                'lr': trainer.get_lr(),
                # 添加额外的训练状态信息
                'training_config': {
                    'total_epochs': cfg.end_epoch,
                    'current_epoch': epoch,
                    'cosine_schedule': {
                        't_initial': cfg.end_epoch,
                        'lr_min': 1e-6,
                        'cycle_limit': 1
                    }
                }
            }
            # 保存模型
            trainer.save_model(state, epoch)
            # 验证模型
            tester.test_epoch = epoch
            tester._make_model()
            eval_result = {}
            cur_sample_idx = 0
            for itr, (inputs, targets, meta_info) in enumerate(tqdm(tester.batch_generator)):
                # forward
                with torch.no_grad():
                    out = tester.model(inputs, targets, meta_info, 'test')

                # save output
                out = {k: v.cpu().numpy() for k, v in out.items()}
                for k, v in out.items(): batch_size = out[k].shape[0]
                out = [{k: v[bid] for k, v in out.items()} for bid in range(batch_size)]

                # evaluate
                cur_eval_result = tester._evaluate(out, cur_sample_idx)
                for k, v in cur_eval_result.items():
                    if k in eval_result:
                        eval_result[k] += v
                    else:
                        eval_result[k] = v
                cur_sample_idx += len(out)
            eval_result = tester._print_eval_result(eval_result)
            val_loss = np.mean(eval_result['mpjpe_sh'] + eval_result['mpjpe_ih'])

            # 在验证阶段
            logger.info('test_epoch: {}'.format(epoch))
            writer.add_scalar('Validation/Loss', val_loss, epoch)

            swanlab.log({"Validation/Loss": val_loss}, step=epoch)  # 新增
            # 记录其他指标到TensorBoard
            metrics_to_log = [
                ('MPVPE-all', eval_result['mpvpe_sh'] + eval_result['mpvpe_ih']),
                ('MPVPE-s', eval_result['mpvpe_sh']),
                ('MPVPE-i', eval_result['mpvpe_ih']),
                ('MPJPE-all', eval_result['mpjpe_sh'] + eval_result['mpjpe_ih']),
                ('MPJPE-s', eval_result['mpjpe_sh']),
                ('MPJPE-i', eval_result['mpjpe_ih']),
            ]
            # 记录其他指标
            for metric_name, values in metrics_to_log:
                mean_value = np.mean(values)
                logger.info('{}: {:.2f} mm'.format(metric_name, mean_value))
                writer.add_scalar(f'Validation/{metric_name}', mean_value, epoch)
                swanlab.log({f"Validation/{metric_name}": mean_value}, step=epoch)  # 新增

            # 保存测试集上表现最好的模型
            is_best = val_loss < best_val_loss
            if is_best:
                best_val_loss = val_loss
                trainer.save_best_model(state, is_best=is_best)
            # 删除上一个 epoch 的模型
            prev_model_path = os.path.join(cfg.model_dir, 'snapshot_%d.pth.tar' % (epoch - 1))
            if os.path.exists(prev_model_path):
                os.remove(prev_model_path)
            # 记录当前学习率到 TensorBoard
            writer.add_scalar('Learning_Rate/lr', trainer.get_lr(), epoch)
            logger.info('Current learning rate: {:.8f}'.format(trainer.get_lr()))

        if scheduler is not None:
            old_lr = trainer.get_lr()
            scheduler.step(epoch)
            new_lr = trainer.get_lr()
            trainer.logger.info(f'Learning rate updated: {old_lr:.8f} -> {new_lr:.8f}')
            swanlab.log({"lr": new_lr}, step=epoch)  # 新增
    # 关闭 SummaryWriter
    writer.close()

if __name__ == "__main__":
    main()