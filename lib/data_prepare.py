import torch
import numpy as np
import os
from .utils import print_log, StandardScaler, vrange

# ! X shape: (B, T, N, C)


def get_dataloaders_from_index_data(
    data_dir, tod=False, dow=False, dom=False, batch_size=64, log=None
):
    data = np.load(os.path.join(data_dir, "data.npz"))["data"].astype(np.float32)

    # NOTE:
    # 这里不再通过 features 切片选择通道，直接使用 data 中全部通道。
    # 模型会根据 cfg.model_args.input_dim 自己截取/使用需要的通道。
    data = data

    index = np.load(os.path.join(data_dir, "index.npz"))

    train_index = index["train"]  # (num_samples, 3)
    val_index = index["val"]
    test_index = index["test"]

    x_train_index = vrange(train_index[:, 0], train_index[:, 1])
    y_train_index = vrange(train_index[:, 1], train_index[:, 2])
    x_val_index = vrange(val_index[:, 0], val_index[:, 1])
    y_val_index = vrange(val_index[:, 1], val_index[:, 2])
    x_test_index = vrange(test_index[:, 0], test_index[:, 1])
    y_test_index = vrange(test_index[:, 1], test_index[:, 2])

    x_train = data[x_train_index]
    y_train = data[y_train_index][..., :1]
    x_val = data[x_val_index]
    y_val = data[y_val_index][..., :1]
    x_test = data[x_test_index]
    y_test = data[y_test_index][..., :1]

    # ------------------------------------------------------------
    # 1) 标准化 traffic (ch0) —— 原逻辑保留
    # ------------------------------------------------------------
    scaler = StandardScaler(mean=x_train[..., 0].mean(), std=x_train[..., 0].std() + 1e-6)

    x_train[..., 0] = scaler.transform(x_train[..., 0])
    x_val[..., 0] = scaler.transform(x_val[..., 0])
    x_test[..., 0] = scaler.transform(x_test[..., 0])

    # ------------------------------------------------------------
    # 2) NEW: 标准化连续 weather (ch4/ch5)，仅用 train 统计量，避免泄漏
    #    约定: 0 traffic, 1 tod, 2 dow, 3 day_type, 4 temp, 5 precip
    # ------------------------------------------------------------
    if x_train.shape[-1] >= 6:
        weather_mean = x_train[..., 4:6].mean(axis=(0, 1, 2))
        weather_std = x_train[..., 4:6].std(axis=(0, 1, 2)) + 1e-6
        weather_scaler = StandardScaler(mean=weather_mean, std=weather_std)

        x_train[..., 4:6] = weather_scaler.transform(x_train[..., 4:6])
        x_val[..., 4:6] = weather_scaler.transform(x_val[..., 4:6])
        x_test[..., 4:6] = weather_scaler.transform(x_test[..., 4:6])

    print_log(f"Trainset:\tx-{x_train.shape}\ty-{y_train.shape}", log=log)
    print_log(f"Valset:  \tx-{x_val.shape}  \ty-{y_val.shape}", log=log)
    print_log(f"Testset:\tx-{x_test.shape}\ty-{y_test.shape}", log=log)

    trainset = torch.utils.data.TensorDataset(
        torch.FloatTensor(x_train), torch.FloatTensor(y_train)
    )
    valset = torch.utils.data.TensorDataset(
        torch.FloatTensor(x_val), torch.FloatTensor(y_val)
    )
    testset = torch.utils.data.TensorDataset(
        torch.FloatTensor(x_test), torch.FloatTensor(y_test)
    )

    trainset_loader = torch.utils.data.DataLoader(
        trainset, batch_size=batch_size, shuffle=True
    )
    valset_loader = torch.utils.data.DataLoader(
        valset, batch_size=batch_size, shuffle=False
    )
    testset_loader = torch.utils.data.DataLoader(
        testset, batch_size=batch_size, shuffle=False
    )

    # 注意：这里仍然只返回 traffic 的 scaler（用于反标准化 y / 评估）
    return trainset_loader, valset_loader, testset_loader, scaler

