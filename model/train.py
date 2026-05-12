import argparse
import numpy as np
import pandas as pd
import os
from pathlib import Path
import torch
import torch.nn as nn
import datetime
import time
import matplotlib.pyplot as plt
from torchinfo import summary
import yaml
import json
import sys
import copy
#from wrappers import ModelWithEncoder, NodeFlattenWrapper
#from gru_lstm import GRUSeq, LSTMSeq
#from tcn import TCNSeq
#from graph_wavenet import GraphWaveNeta

sys.path.append("..")
# Robust project-root import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lib.utils import (
    MaskedMAELoss,
    print_log,
    seed_everything,
    set_cpu_num,
    CustomJSONEncoder,
)
from lib.metrics import RMSE_MAE_MAPE
from lib.data_prepare import get_dataloaders_from_index_data
from model.STAEformer import STAEformer
from model.wrappers import ModelWithEncoder, NodeFlattenWrapper
from model.gru_lstm import GRUSeq, LSTMSeq
from model.tcn import TCNSeq
from model.graph_wavenet import GraphWaveNet
from model.dcrnn import DCRNN
from model.agcrn import AGCRN
from model.stid import STID
from model.baselines_simple import LastValueBaseline, MLPBaseline
from model.patchtst import PatchTSTSeq
from model.mtgnn import MTGNN
from model.stgcn import STGCN
from model.pdformer import PDFormer
# ! X shape: (B, T, N, C)


@torch.no_grad()
def eval_model(model, valset_loader, criterion):
    model.eval()
    batch_loss_list = []
    for x_batch, y_batch in valset_loader:
        x_batch = x_batch.to(DEVICE)
        y_batch = y_batch.to(DEVICE)

        out_batch = model(x_batch)
        out_batch = SCALER.inverse_transform(out_batch)
        loss = criterion(out_batch, y_batch)
        batch_loss_list.append(loss.item())

    return np.mean(batch_loss_list)


@torch.no_grad()
def predict(model, loader):
    model.eval()
    y = []
    out = []

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(DEVICE)
        y_batch = y_batch.to(DEVICE)

        out_batch = model(x_batch)
        out_batch = SCALER.inverse_transform(out_batch)

        out_batch = out_batch.cpu().numpy()
        y_batch = y_batch.cpu().numpy()
        out.append(out_batch)
        y.append(y_batch)

    out = np.vstack(out).squeeze()  # (samples, out_steps, num_nodes)
    y = np.vstack(y).squeeze()

    return y, out


def train_one_epoch(
    model, trainset_loader, optimizer, scheduler, criterion, clip_grad, log=None
):
    global cfg, global_iter_count, global_target_length

    model.train()
    batch_loss_list = []
    for x_batch, y_batch in trainset_loader:
        x_batch = x_batch.to(DEVICE)
        y_batch = y_batch.to(DEVICE)
        out_batch = model(x_batch)
        out_batch = SCALER.inverse_transform(out_batch)

        loss = criterion(out_batch, y_batch)
        batch_loss_list.append(loss.item())

        optimizer.zero_grad()
        loss.backward()
        if clip_grad:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        optimizer.step()

    epoch_loss = np.mean(batch_loss_list)
    scheduler.step()

    return epoch_loss


def train(
    model,
    trainset_loader,
    valset_loader,
    optimizer,
    scheduler,
    criterion,
    clip_grad=0,
    max_epochs=200,
    early_stop=10,
    verbose=1,
    plot=False,
    log=None,
    save=None,
):
    model = model.to(DEVICE)

    wait = 0
    min_val_loss = np.inf

    train_loss_list = []
    val_loss_list = []

    for epoch in range(max_epochs):
        train_loss = train_one_epoch(
            model, trainset_loader, optimizer, scheduler, criterion, clip_grad, log=log
        )
        train_loss_list.append(train_loss)

        val_loss = eval_model(model, valset_loader, criterion)
        val_loss_list.append(val_loss)

        if (epoch + 1) % verbose == 0:
            print_log(
                datetime.datetime.now(),
                "Epoch",
                epoch + 1,
                " \tTrain Loss = %.5f" % train_loss,
                "Val Loss = %.5f" % val_loss,
                log=log,
            )

        if val_loss < min_val_loss:
            wait = 0
            min_val_loss = val_loss
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= early_stop:
                break

    model.load_state_dict(best_state_dict)
    train_rmse, train_mae, train_mape = RMSE_MAE_MAPE(*predict(model, trainset_loader))
    val_rmse, val_mae, val_mape = RMSE_MAE_MAPE(*predict(model, valset_loader))

    out_str = f"Early stopping at epoch: {epoch+1}\n"
    out_str += f"Best at epoch {best_epoch+1}:\n"
    out_str += "Train Loss = %.5f\n" % train_loss_list[best_epoch]
    out_str += "Train RMSE = %.5f, MAE = %.5f, MAPE = %.5f\n" % (
        train_rmse,
        train_mae,
        train_mape,
    )
    out_str += "Val Loss = %.5f\n" % val_loss_list[best_epoch]
    out_str += "Val RMSE = %.5f, MAE = %.5f, MAPE = %.5f" % (
        val_rmse,
        val_mae,
        val_mape,
    )
    print_log(out_str, log=log)

    if plot:
        plt.plot(range(0, epoch + 1), train_loss_list, "-", label="Train Loss")
        plt.plot(range(0, epoch + 1), val_loss_list, "-", label="Val Loss")
        plt.title("Epoch-Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.show()

    if save:
        torch.save(best_state_dict, save)
    return model


@torch.no_grad()
def test_model(model, testset_loader, log=None):
    model.eval()
    print_log("--------- Test ---------", log=log)

    start = time.time()
    y_true, y_pred = predict(model, testset_loader)
    end = time.time()
# ================= 插入这一段代码 =================
    print("正在保存预测结果到 real_prediction.npz ...")
    np.savez(
        "real_prediction.npz", 
        prediction=y_pred, 
        truth=y_true
    )
    print("✅ 保存成功！请使用 real_prediction.npz 进行画图。")
    # ================================================
    rmse_all, mae_all, mape_all = RMSE_MAE_MAPE(y_true, y_pred)
    out_str = "All Steps RMSE = %.5f, MAE = %.5f, MAPE = %.5f\n" % (
        rmse_all,
        mae_all,
        mape_all,
    )
    out_steps = y_pred.shape[1]
    for i in range(out_steps):
        rmse, mae, mape = RMSE_MAE_MAPE(y_true[:, i, :], y_pred[:, i, :])
        out_str += "Step %d RMSE = %.5f, MAE = %.5f, MAPE = %.5f\n" % (
            i + 1,
            rmse,
            mae,
            mape,
        )

    print_log(out_str, log=log, end="")
    print_log("Inference time: %.2f s" % (end - start), log=log)

def build_model(cfg):
    """
    cfg: yaml[DATASET] 那一段配置(dict)
    返回：model（可直接训练）
    """
    model_name = cfg.get("model_name", "STAEformer")
    d_model = cfg.get("d_model", 64)
    in_steps = cfg["in_steps"]
    out_steps = cfg["out_steps"]
    num_nodes = cfg["num_nodes"]
    day_type_size = cfg.get("day_type_size", 4)

    # ---------- Simple baselines ----------
    if model_name == "LastValue":
        return LastValueBaseline(out_len=out_steps)

    if model_name == "MLP":
        backbone = MLPBaseline(d_model=d_model, in_len=in_steps, out_len=out_steps, hidden=cfg.get("mlp_hidden", 256))
        return ModelWithEncoder(backbone, d_model=d_model, day_type_size=day_type_size)

    # ---------- Seq baselines (share params across nodes) ----------
    if model_name == "GRU":
        seq = GRUSeq(d_model=d_model, hidden=cfg.get("rnn_hidden", 128), out_len=out_steps,
                     num_layers=cfg.get("rnn_layers", 1), dropout=cfg.get("rnn_dropout", 0.0))
        return ModelWithEncoder(NodeFlattenWrapper(seq), d_model=d_model, day_type_size=day_type_size)

    if model_name == "LSTM":
        seq = LSTMSeq(d_model=d_model, hidden=cfg.get("rnn_hidden", 128), out_len=out_steps,
                      num_layers=cfg.get("rnn_layers", 1), dropout=cfg.get("rnn_dropout", 0.0))
        return ModelWithEncoder(NodeFlattenWrapper(seq), d_model=d_model, day_type_size=day_type_size)

    if model_name == "TCN":
        seq = TCNSeq(d_model=d_model, out_len=out_steps,
                     num_layers=cfg.get("tcn_layers", 4), kernel_size=cfg.get("tcn_kernel", 3))
        return ModelWithEncoder(NodeFlattenWrapper(seq), d_model=d_model, day_type_size=day_type_size)

    if model_name == "PatchTST":
        seq = PatchTSTSeq(
            d_model=d_model, out_len=out_steps,
            patch_len=cfg.get("patch_len", 3), stride=cfg.get("patch_stride", 1),
            n_heads=cfg.get("patch_heads", 4), n_layers=cfg.get("patch_layers", 3),
            ff_dim=cfg.get("patch_ff", 256), dropout=cfg.get("patch_dropout", 0.1),
        )
        return ModelWithEncoder(NodeFlattenWrapper(seq), d_model=d_model, day_type_size=day_type_size)

    # ---------- Graph baselines ----------
    if model_name == "GWN":
        gwn = GraphWaveNet(
            num_nodes=num_nodes, d_model=d_model, out_len=out_steps,
            blocks=cfg.get("gwn_blocks", 2),
            layers_per_block=cfg.get("gwn_layers_per_block", 2),
            kernel_size=cfg.get("gwn_kernel", 2),
            K=cfg.get("gwn_K", 2),
            dropout=cfg.get("gwn_dropout", 0.3),
            adaptive_adj=cfg.get("gwn_adaptive_adj", True),
            embed_dim=cfg.get("gwn_embed_dim", 10),
        )
        return ModelWithEncoder(gwn, d_model=d_model, day_type_size=day_type_size)

    if model_name == "MTGNN":
        mt = MTGNN(
            num_nodes=num_nodes, d_model=d_model, out_len=out_steps,
            layers=cfg.get("mtgnn_layers", 4),
            dropout=cfg.get("mtgnn_dropout", 0.3),
            gdep=cfg.get("mtgnn_gdep", 2),
            alpha=cfg.get("mtgnn_alpha", 0.05),
            embed_dim=cfg.get("mtgnn_embed_dim", 10),
            topk=cfg.get("mtgnn_topk", 20),
        )
        return ModelWithEncoder(mt, d_model=d_model, day_type_size=day_type_size)

    if model_name == "STGCN":
        adj_path = cfg.get("adj_path", None)
        if adj_path is None:
            A = torch.eye(num_nodes)
        else:
            A = torch.tensor(np.load(adj_path), dtype=torch.float32)
        stgcn = STGCN(
            num_nodes=num_nodes, A=A,
            d_model=d_model, out_len=out_steps,
            blocks=cfg.get("stgcn_blocks", 2),
            kernel_size=cfg.get("stgcn_kernel", 3),
            dropout=cfg.get("stgcn_dropout", 0.3),
        )
        return ModelWithEncoder(stgcn, d_model=d_model, day_type_size=day_type_size)
    if model_name == "DCRNN":
        # 建议提供 adj.npy，否则会退化为 Identity 图（能跑但不强）
        adj_path = cfg.get("adj_path", None)
        if adj_path is None:
            A = torch.eye(num_nodes)
        else:
            A = torch.tensor(np.load(adj_path), dtype=torch.float32)

        dcrnn = DCRNN(
            num_nodes=num_nodes,
            A=A,
            d_model=d_model,
            hidden=cfg.get("dcrnn_hidden", d_model),
            out_len=out_steps,
            K=cfg.get("dcrnn_K", 2),
            num_layers=cfg.get("dcrnn_layers", 1),
            dropout=cfg.get("dcrnn_dropout", 0.0),
        )
        return ModelWithEncoder(dcrnn, d_model=d_model, day_type_size=day_type_size)

    if model_name == "AGCRN":
        agcrn = AGCRN(
            num_nodes=num_nodes,
            d_model=d_model,
            hidden=cfg.get("agcrn_hidden", d_model),
            out_len=out_steps,
            embed_dim=cfg.get("agcrn_embed_dim", 10),
            K=cfg.get("agcrn_K", 2),
            num_layers=cfg.get("agcrn_layers", 1),
            dropout=cfg.get("agcrn_dropout", 0.0),
        )
        return ModelWithEncoder(agcrn, d_model=d_model, day_type_size=day_type_size)

    if model_name == "STID":
        stid = STID(
            num_nodes=num_nodes,
            d_model=d_model,
            in_len=in_steps,
            out_len=out_steps,
            hidden=cfg.get("stid_hidden", 256),
            dropout=cfg.get("stid_dropout", 0.1),
        )
        return ModelWithEncoder(stid, d_model=d_model, day_type_size=day_type_size)
    if model_name == "PDFormer":
        adj_path = cfg.get("adj_path", None)
        if adj_path is None:
            A = None
        else:
            A = torch.tensor(np.load(adj_path), dtype=torch.float32)

        pd = PDFormer(
            num_nodes=num_nodes,
            in_steps=in_steps,
            out_steps=out_steps,
            d_model=d_model,
            n_heads=cfg.get("pd_heads", 4),
            n_layers=cfg.get("pd_layers", 3),
            ff_dim=cfg.get("pd_ff", 256),
            dropout=cfg.get("pd_dropout", 0.1),
            use_spatial=cfg.get("pd_use_spatial", True),
            A=A,
            output_dim=1,
            use_pos_emb=cfg.get("pd_use_pos_emb", True),
        )
        return ModelWithEncoder(pd, d_model=d_model, day_type_size=day_type_size)
        

    # ---------- Your model ----------
    if model_name == "STAEformer":
        return STAEformer(**cfg["model_args"])

    raise ValueError(f"Unknown model_name={model_name}")


if __name__ == "__main__":
    # -------------------------- set running environment ------------------------- #

    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--dataset", type=str, default="pems08")
    parser.add_argument("-g", "--gpu_num", type=int, default=0)
    args = parser.parse_args()

    seed = torch.randint(1000, (1,)) # set random seed here
    seed_everything(seed)
    set_cpu_num(1)

    GPU_ID = args.gpu_num
    os.environ["CUDA_VISIBLE_DEVICES"] = f"{GPU_ID}"
    DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    dataset = args.dataset
    dataset = dataset.upper()
    data_path = f"../data/{dataset}"
#    model_name = STAEformer.__name__

#    with open(f"{model_name}.yaml", "r") as f:
#        cfg = yaml.safe_load(f)
#    cfg = cfg[dataset]

    # -------------------------------- load model -------------------------------- #

   # model = STAEformer(**cfg["model_args"])
#    model= build_model(cfg)
    # 1) 固定读取一个配置文件（不要用 model_name 拼文件名）
    with open("STAEformer.yaml", "r") as f:   # 或你自己的 config 名
        cfg_all = yaml.safe_load(f)
    cfg = cfg_all[dataset]

    # 2) 模型名必须来自 cfg
    model_name = cfg.get("model_name", "STAEformer")

    # 3) 构建模型（你已经写对了）
    model = build_model(cfg)



    # ------------------------------- make log file ------------------------------ #

    now = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    log_path = f"../logs/"
    if not os.path.exists(log_path):
        os.makedirs(log_path)
    log = os.path.join(log_path, f"{model_name}-{dataset}-{now}.log")
    log = open(log, "a")
    log.seek(0)
    log.truncate()

    # ------------------------------- load dataset ------------------------------- #

    print_log(dataset, log=log)
    (
        trainset_loader,
        valset_loader,
        testset_loader,
        SCALER,
    ) = get_dataloaders_from_index_data(
        data_path,
        tod=cfg.get("time_of_day"),
        dow=cfg.get("day_of_week"),
        batch_size=cfg.get("batch_size", 64),
        log=log,
    )
    raw = np.load(os.path.join(data_path, "data.npz"))["data"]
    ma_nodes = cfg.get("model_args", {}).get("num_nodes", cfg["num_nodes"])
    print(
        f"[CHECK] data.num_nodes={raw.shape[1]}, "
        f"cfg.num_nodes={cfg['num_nodes']}, "
        f"model_args.num_nodes={ma_nodes}"
    )
    assert raw.shape[1] == cfg["num_nodes"] == ma_nodes

   # print(
   #     f"[CHECK] data.num_nodes={raw.shape[1]}, "
   #     f"cfg.num_nodes={cfg['num_nodes']}, "
   #     f"model_args.num_nodes={cfg['model_args']['num_nodes']}"
   # )
    #assert raw.shape[1] == cfg["num_nodes"] == cfg["model_args"]["num_nodes"], \
    #    f"num_nodes mismatch: data={raw.shape[1]}, cfg={cfg['num_nodes']}, model_args={cfg['model_args']['num_nodes']}"

    print_log(log=log)

    # --------------------------- set model saving path -------------------------- #

    save_path = f"../saved_models/"
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    save = os.path.join(save_path, f"{model_name}-{dataset}-{now}.pt")

    # ---------------------- set loss, optimizer, scheduler ---------------------- #

    if dataset in ("METRLA", "PEMSBAY", "MTD"):
        criterion = MaskedMAELoss()
    elif dataset in ("PEMS03", "PEMS04", "PEMS07", "PEMS08", "PEMS04-W", "PEMS08-W"):
        criterion = nn.HuberLoss()
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg["lr"],
        weight_decay=cfg.get("weight_decay", 0),
        eps=cfg.get("eps", 1e-8),
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=cfg["milestones"],
        gamma=cfg.get("lr_decay_rate", 0.1),
        verbose=False,
    )

    # --------------------------- print model structure -------------------------- #

    print_log("---------", model_name, "---------", log=log)
    print_log(
        json.dumps(cfg, ensure_ascii=False, indent=4, cls=CustomJSONEncoder), log=log
    )
    print_log(
        summary(
            model,
            [
                cfg["batch_size"],
                cfg["in_steps"],
                cfg["num_nodes"],
                next(iter(trainset_loader))[0].shape[-1],
            ],
            verbose=0,  # avoid print twice
        ),
        log=log,
    )
    print_log(log=log)

    # --------------------------- train and test model --------------------------- #

    print_log(f"Loss: {criterion._get_name()}", log=log)
    print_log(log=log)

    model = train(
        model,
        trainset_loader,
        valset_loader,
        optimizer,
        scheduler,
        criterion,
        clip_grad=cfg.get("clip_grad"),
        max_epochs=cfg.get("max_epochs", 200),
        early_stop=cfg.get("early_stop", 10),
        verbose=1,
        log=log,
        save=save,
    )
# 【新增】手动加载你之前训练好的权重文件 (.pt)
    # 请将下面的 'path/to/your/best_model.pt' 换成你 saved_models 文件夹里的真实文件名
    #checkpoint_path = "../saved_models/STAEformer-MTD-2026-01-10-22-44-47.pt" 
    #if os.path.exists(checkpoint_path):
    #    print_log(f"加载已有模型进行测试: {checkpoint_path}", log=log)
    #    model.load_state_dict(torch.load(checkpoint_path))
    #else:
    #    print("❌ 找不到权重文件，请检查路径或取消 train 的注释重新训练！")
    #    exit()
    print_log(f"Saved Model: {save}", log=log)

    test_model(model, testset_loader, log=log)

    log.close()
