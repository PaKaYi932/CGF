"""by lyuwenyu
modified for multispectral by yimingshaw
"""
# Modified for CGF (2026) -- see NOTICE.

# STATUS: PAPER — training/evaluation entry point for the dual-modal (IR+RGB) model.
# ---------------------------------------------------------------------------
# Same CLI as tools/train.py, but calls solver.fitX() / solver.valX() so that paired batches
# are handled. Use this script for CGF; tools/train.py only supports single-image data.
# ---------------------------------------------------------------------------

import os 
import sys 
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import argparse

def _find_key_in_yaml(path, key):
    """在配置（含 __include__ 递归）里找顶层键；本地文件优先于 include。"""
    import yaml
    d = yaml.safe_load(open(path, encoding='utf-8')) or {}
    if key in d:
        return d[key]
    for inc in (d.get('__include__') or []):
        p = os.path.normpath(os.path.join(os.path.dirname(path), inc))
        if os.path.isfile(p):
            v = _find_key_in_yaml(p, key)
            if v is not None:
                return v
    return None


def _seed_everything(seed, deterministic=False):
    """固定随机种子：模型初始化 / 数据顺序 / 合成错位都会随之确定。"""
    import random
    import numpy as np
    import torch
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False          # 固定卷积算法选择
    torch.backends.cudnn.deterministic = bool(deterministic)
    if deterministic:
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception as e:
            print('  ⚠ [随机种子] 打开确定性算法失败（忽略）：%s' % e)
    os.environ['GM_SEED'] = str(seed)              # ★ 供 fitX 写进日志/配置快照
    print('  ★ [随机种子] seed=%d  cudnn.benchmark=False  cudnn.deterministic=%s'
          % (seed, bool(deterministic)))


import src.misc.dist as dist
from src.core import YAMLConfig
from src.solver import TASKS

def main(args, ) -> None:
    '''main
    '''
    # ★ 必须先播种：YAMLConfig 里会【构造模型】并【建 dataloader】，
    #   在它之后再播种就来不及了（初始化与数据顺序已定）。
    _seed = args.seed if args.seed is not None else _find_key_in_yaml(args.config, 'seed')
    _det = args.deterministic if args.deterministic is not None \
        else bool(_find_key_in_yaml(args.config, 'deterministic') or False)
    if _seed is None:
        print('  ⚠ [随机种子] 未指定（配置里没有 seed:，命令行也没有 --seed）⇒ 本轮不可复现')
    else:
        _seed_everything(_seed, _det)

    os.environ['GM_CONFIG'] = os.path.abspath(args.config)   # ★ 供 fitX 写进日志
    dist.init_distributed()
    cfg = YAMLConfig(args.config, resume=args.resume, use_amp=args.amp)
    solver = TASKS[cfg.yaml_cfg['task']](cfg)
    
    if args.test_only:
        solver.valX()
    else:
        solver.fitX()



if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--config', '-c', type=str, )
    parser.add_argument('--resume', '-r', type=str, )
    parser.add_argument('--test-only', action='store_true', default=False,)
    parser.add_argument('--amp', action='store_true', default=False,)
    parser.add_argument('--seed', type=int, default=None,
                        help='随机种子（固定初始化/数据顺序/合成错位）；不给则读配置顶层 seed:')
    parser.add_argument('--deterministic', action='store_true', default=None,
                        help='额外打开 cudnn.deterministic（更慢，一般不必要）')

    args = parser.parse_args()

    main(args)
