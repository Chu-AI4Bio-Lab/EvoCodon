import os
import torch
import numpy as np
from torch.utils.data import Dataset


class MemmapDataset(Dataset):
    def __init__(self, meta_info: dict, data_dir: str = None):
        """
        :param meta_info: 包含数据维度和原始路径的元数据字典
        :param data_dir: 动态注入的数据根目录绝对路径，用于覆盖 meta_info 中的硬编码路径
        """
        self.num_samples = meta_info['num_samples']
        self.max_src_len = meta_info['max_src_len']
        self.max_tgt_len = meta_info['max_tgt_len']

        # 运行时路径动态解析闭包
        def resolve_path(path_key):
            orig_path = meta_info[path_key]
            if data_dir is not None:
                # 剥离原始相对/绝对路径，仅保留文件名，与显式声明的 data_dir 拼接
                return os.path.join(data_dir, os.path.basename(orig_path))
            return orig_path

        # 只读模式加载，系统自动管理缓存，不占额外内存
        self.src_data = np.memmap(resolve_path('src_path'), dtype='int32', mode='r',
                                  shape=(self.num_samples, self.max_src_len))
        self.tgt_data = np.memmap(resolve_path('tgt_path'), dtype='int32', mode='r',
                                  shape=(self.num_samples, self.max_tgt_len))
        self.vec_data = np.memmap(resolve_path('vec_path'), dtype='float32', mode='r',
                                  shape=(self.num_samples, 64))

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # 必须 copy，否则转 Tensor 会报错 (negative strides)
        src = torch.from_numpy(self.src_data[idx].copy()).long()
        tgt = torch.from_numpy(self.tgt_data[idx].copy()).long()
        vec = torch.from_numpy(self.vec_data[idx].copy()).float()
        return src, tgt, vec


def collate_fn(batch):
    # 对应 BioTokenizer 的 PAD_ID
    PAD_ID = 0
    B = len(batch)

    # 1. 探明物理边界 (仅遍历一维标量，耗时几乎为 0)
    max_src_dim = max(item[0].size(0) for item in batch)
    max_tgt_dim = max(item[1].size(0) for item in batch)

    # 2. 一次性申请连续内存块 (Pre-allocation)，避免动态扩容与多余内存碎片
    # 直接在连续内存中刷入 PAD_ID
    src_tensor = torch.full((B, max_src_dim), PAD_ID, dtype=torch.long)
    tgt_tensor = torch.full((B, max_tgt_dim), PAD_ID, dtype=torch.long)
    # 向量特征直接使用 empty 申请，跳过初始化赋值阶段，速度最快
    vec_tensor = torch.empty((B, 64), dtype=torch.float32)

    # 3. 高速块级拷贝 (Block Copy)
    for i, (src, tgt, vec) in enumerate(batch):
        src_tensor[i, :src.size(0)] = src
        tgt_tensor[i, :tgt.size(0)] = tgt
        vec_tensor[i] = vec

    # 4. 向量化寻找实际有效边界 (Vectorized Masking，底层调用 C++ 并发执行)
    src_mask = (src_tensor != PAD_ID)
    tgt_mask = (tgt_tensor != PAD_ID)

    src_actual_len = torch.where(src_mask.any(dim=0))[0].max().item() + 1 if src_mask.any() else 1
    tgt_actual_len = torch.where(tgt_mask.any(dim=0))[0].max().item() + 1 if tgt_mask.any() else 1

    # 5. 返回张量视图 (View slice, 零内存拷贝)
    return src_tensor[:, :src_actual_len], tgt_tensor[:, :tgt_actual_len], vec_tensor
