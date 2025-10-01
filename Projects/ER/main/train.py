import os,sys
sys.path.append("/data/users/fr/MyProjects/InterWild-main")
import argparse
from main.config import cfg
from torch.utils.tensorboard import SummaryWriter
from common.base import Trainer,Tester
from common.logger import colorlogger
from common.nets.module import EarlyStopping
import torch.backends.cudnn as cudnn
import numpy as np
from main.test import test
from tqdm import tqdm
import torch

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
    parser.add_argument('--gpu', type=str, dest='gpu_ids',default='0')
    parser.add_argument('--continue', dest='continue_train', action='store_true', default=True)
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
    cfg.set_args(args.gpu_ids, args.continue_train)
    cudnn.benchmark = True

    trainer = Trainer()
    trainer._make_batch_generator()
    trainer._make_model()

    tester = Tester(0)
    tester._make_batch_generator()

    # train
    # 初始化 TensorBoard 的 SummaryWriter
    writer = SummaryWriter(cfg.tb_dir)
    # 早停机制
    early_stopping = EarlyStopping(patience=5, min_delta=0.001)
    best_val_loss = float('inf')  # 初始化最好的验证损失为无穷大
    log_name = 'results_er_IH_MSCOCO_30.txt'
    if cfg.continue_train is False:
        del_logger(cfg.log_dir, log_name)
    logger = colorlogger(cfg.log_dir, log_name)

    for epoch in range(trainer.start_epoch, cfg.end_epoch):
        trainer.set_lr(epoch)
        trainer.tot_timer.tic()
        trainer.read_timer.tic()

        epoch_loss = 0.0
        val_loss = 0.0

        for itr, (inputs, targets, meta_info) in enumerate(trainer.batch_generator):
            trainer.read_timer.toc()
            trainer.gpu_timer.tic()

            # forward
            trainer.optimizer.zero_grad()
            loss = trainer.model(inputs, targets, meta_info, 'train')
            loss = {k: loss[k].mean() for k in loss}

            # backward
            total_loss = sum(loss.values())
            total_loss.backward()
            trainer.optimizer.step()
            trainer.gpu_timer.toc()

            epoch_loss += total_loss.item()

            # screen = [
            #     'Epoch %d/%d itr %d/%d:' % (epoch, cfg.end_epoch, itr, trainer.itr_per_epoch),
            #     'lr: %g' % (trainer.get_lr()),
            #     'speed: %.2f(%.2fs r%.2f)s/itr' % (
            #         trainer.tot_timer.average_time, trainer.gpu_timer.average_time, trainer.read_timer.average_time),
            #     '%.2fh/epoch' % (trainer.tot_timer.average_time / 3600. * trainer.itr_per_epoch),
            # ]
            # screen += ['%s: %.4f' % ('loss_' + k, v.detach()) for k, v in loss.items()]
            # screen.append('total_loss: %.4f' % total_loss.detach())
            # trainer.logger.info(' '.join(screen))

            # 将每个损失值记录到 TensorBoard
            for k, v in loss.items():
                writer.add_scalar(f'loss/{k}', v.detach(), epoch * trainer.itr_per_epoch + itr)
            writer.add_scalar('loss/total_loss', total_loss.detach(), epoch * trainer.itr_per_epoch + itr)

            trainer.tot_timer.toc()
            trainer.tot_timer.tic()
            trainer.read_timer.tic()

        epoch_loss /= trainer.itr_per_epoch
        writer.add_scalar('Avg_loss', epoch_loss, epoch)
        if epoch in [50,54,58]:
            # 保存模型
            trainer.save_model({
                'epoch': epoch,
                'network': trainer.model.state_dict(),
                'optimizer': trainer.optimizer.state_dict(),
            }, epoch)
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

            logger.info('test_epoch: {}'.format(epoch))
            # 记录验证损失到TensorBoard
            writer.add_scalar('Validation/Loss', val_loss, epoch)

            # 记录其他指标到TensorBoard
            metrics_to_log = [
                ('MPVPE-all', eval_result['mpvpe_sh'] + eval_result['mpvpe_ih']),
                ('MPVPE-s', eval_result['mpvpe_sh']),
                ('MPVPE-i', eval_result['mpvpe_ih']),
                ('MPJPE-all', eval_result['mpjpe_sh'] + eval_result['mpjpe_ih']),
                ('MPJPE-s', eval_result['mpjpe_sh']),
                ('MPJPE-i', eval_result['mpjpe_ih']),
            ]
            for metric_name, values in metrics_to_log:
                mean_value = np.mean(values)
                logger.info('{}: {:.2f} mm'.format(metric_name, mean_value))
                writer.add_scalar(f'Validation/{metric_name}', mean_value, epoch)

            # 保存测试集上表现最好的模型
            is_best = val_loss < best_val_loss
            if is_best:
                best_val_loss = val_loss
                trainer.save_best_model({
                    'epoch': epoch,
                    'network': trainer.model.state_dict(),
                    'optimizer': trainer.optimizer.state_dict(),
                }, is_best=is_best)
            # # 删除上一个 epoch 的模型
            # prev_model_path = os.path.join(cfg.model_dir, 'snapshot_%d.pth.tar' % (epoch - 1))
            # if os.path.exists(prev_model_path):
            #     os.remove(prev_model_path)

            # # Early stopping check
            # if early_stopping.check_early_stop(epoch_loss):
            #     print(f"Early stopping at epoch {epoch}")
            #     break
            # 记录当前学习率到 TensorBoard
            writer.add_scalar('Learning_Rate/lr', trainer.get_lr(), epoch)
            logger.info('Current learning rate: {:.8f}'.format(trainer.get_lr()))

    # 关闭 SummaryWriter
    writer.close()

if __name__ == "__main__":
    main()
