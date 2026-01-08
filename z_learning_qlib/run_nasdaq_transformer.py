import sys
import os
import warnings
import pandas as pd

# ================= 报警屏蔽区 =================
os.environ["GYM_NOTICES"] = "0"
original_stderr = sys.stderr
try:
    null_device = "NUL" if os.name == "nt" else "/dev/null"
    with open(null_device, "w") as f:
        sys.stderr = f
        import gym
        import qlib
        from qlib.config import REG_US
        from qlib.utils import init_instance_by_config
        from qlib.workflow import R
        from qlib.backtest import backtest
        from qlib.contrib.model.pytorch_transformer import TransformerModel
        from qlib.contrib.data.handler import Alpha158
        # [关键修正] 回退到普通的 DatasetH，兼容模型接口
        from qlib.data.dataset import DatasetH
except Exception:
    sys.stderr = original_stderr
finally:
    sys.stderr = original_stderr

warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=UserWarning)
warnings.filterwarnings("ignore", message=".*Gym has been unmaintained.*")
# =================================================

# ================= 配置区域 =================
PROVIDER_URI = r"D:\Trade\pycharm\Programming_design\DataBase\NASDAQ_DAILY_ADJUSTED_QLIB"
STOCK_LIST = r"D:\Trade\pycharm\Programming_design\DataBase\stock_collection\stock_collection_nasdaq100.csv"
EXP_NAME = "nasdaq100_transformer_open_v3"

TRAIN_PERIOD = ("2005-01-01", "2021-12-31")
VALID_PERIOD = ("2022-01-01", "2023-12-31")
TEST_PERIOD = ("2024-01-01", "2026-01-01")


# ===========================================

def get_target_instruments():
    if os.path.exists(STOCK_LIST):
        df = pd.read_csv(STOCK_LIST)
        return df.iloc[:, 0].astype(str).apply(lambda x: x.strip().upper()).tolist()
    return "all"


def run_strategy():
    qlib.init(provider_uri=PROVIDER_URI, region=REG_US)
    market = get_target_instruments()
    print(f"[INFO] Qlib initialized. Stock pool size: {len(market)}")

    # 1. 数据配置 (Alpha158)
    data_handler_config = {
        "start_time": TRAIN_PERIOD[0],
        "end_time": TEST_PERIOD[1],
        "fit_start_time": TRAIN_PERIOD[0],
        "fit_end_time": TRAIN_PERIOD[1],
        "instruments": market,
        "infer_processors": [
            {"class": "RobustZScoreNorm", "kwargs": {"fields_group": "feature", "clip_outlier": True}},
            {"class": "Fillna", "kwargs": {"fields_group": "feature"}},
        ],
        "learn_processors": [
            {"class": "DropnaLabel"},
            {"class": "CSRankNorm", "kwargs": {"fields_group": "label"}},
        ],
        # T+1 开盘买入策略
        "label": ["Ref($open, -2) / Ref($open, -1) - 1"],
    }

    # 2. 模型配置 (Transformer)
    task = {
        "model": {
            "class": "TransformerModel",
            "module_path": "qlib.contrib.model.pytorch_transformer",
            "kwargs": {
                "d_feat": 158,  # Alpha158 特征数
                "hidden_size": 64,
                "num_layers": 2,
                "num_heads": 4,
                "dropout": 0.1,
                "n_epochs": 200,
                "lr": 0.001,
                "early_stop": 50,  # 保持耐心
                "batch_size": 2000,
                "metric": "loss",
                "loss": "mse",
                "GPU": 0,
                "seed": 0,
            },
        },
        # [关键修正] 使用 DatasetH，这与 KRNN 成功的配置一致
        "dataset": {
            "class": "DatasetH",
            "module_path": "qlib.data.dataset",
            "kwargs": {
                "handler": {
                    "class": "Alpha158",
                    "module_path": "qlib.contrib.data.handler",
                    "kwargs": data_handler_config,
                },
                "segments": {
                    "train": TRAIN_PERIOD,
                    "valid": VALID_PERIOD,
                    "test": TEST_PERIOD,
                },
                # 注意：移除了 step_len，因为 DatasetH 不支持
            },
        },
    }

    with R.start(experiment_name=EXP_NAME):
        print("\n>>> [1/4] Loading Data & Model (Transformer + Alpha158)...")
        model = init_instance_by_config(task["model"])
        dataset = init_instance_by_config(task["dataset"])

        print("\n>>> [2/4] Training Model...")
        # 现在传入 DatasetH，模型的 fit 方法应该能正常工作了
        model.fit(dataset)

        print("\n>>> [3/4] Generating & Shifting Signals...")
        pred = model.predict(dataset)

        # 信号滞后一天，适配 T+1 开盘交易
        pred_shifted = pred.groupby(level='instrument').shift(1)

        print(f"[STAT] Original Mean: {pred.mean().item():.4f}")
        print(f"[STAT] Shifted Mean:  {pred_shifted.mean().item():.4f}")

        print("\n>>> [4/4] Running Backtest (Execution at OPEN)...")

        portfolio_metric_dict, indicator_dict = backtest(
            start_time=TEST_PERIOD[0],
            end_time=TEST_PERIOD[1],
            strategy={
                "class": "TopkDropoutStrategy",
                "module_path": "qlib.contrib.strategy",
                "kwargs": {
                    "model": None,
                    "dataset": dataset,
                    "signal": pred_shifted,
                    "topk": 20,
                    "n_drop": 4,
                },
            },
            executor={
                "class": "SimulatorExecutor",
                "module_path": "qlib.backtest.executor",
                "kwargs": {
                    "time_per_step": "day",
                    "generate_portfolio_metrics": True,
                },
            },
            benchmark="QQQ",
            account=100000,
            exchange_kwargs={
                "limit_threshold": None,
                "deal_price": "open",
                "open_cost": 0.0001,
                "close_cost": 0.0001,
                "min_cost": 0.35,
            }
        )

        print("\n" + "=" * 50)
        print(">>> Final Report (Transformer Open Strategy)")

        raw_result = portfolio_metric_dict.get('1day', portfolio_metric_dict.get('day'))
        metrics_df = raw_result[0] if isinstance(raw_result, tuple) else raw_result

        if metrics_df is not None and not metrics_df.empty:
            df = metrics_df[metrics_df['value'] > 1000].copy()
            df.sort_index(inplace=True)

            initial_val = 100000
            final_val = df['value'].iloc[-1]
            total_return = (final_val / initial_val) - 1

            trading_days = len(df)
            annualized_return = (1 + total_return) ** (252 / trading_days) - 1 if trading_days > 0 else 0

            df['daily_ret'] = df['value'].pct_change().fillna(0)
            mean_ret = df['daily_ret'].mean()
            std_ret = df['daily_ret'].std()
            sharpe = (mean_ret / std_ret) * (252 ** 0.5) if std_ret != 0 else 0

            df['cummax'] = df['value'].cummax()
            df['drawdown'] = (df['value'] - df['cummax']) / df['cummax']
            max_drawdown = df['drawdown'].min()

            print("-" * 40)
            print(f"Interval: {df.index[0].date()} to {df.index[-1].date()} ({trading_days} days)")
            print(f"Profit:   {final_val - initial_val:,.2f}")
            print("-" * 40)
            print("[Key Performance Indicators]")
            print(f"Total Return:      {total_return:.2%}")
            print(f"Annualized Return: {annualized_return:.2%}")
            print(f"Sharpe Ratio:      {sharpe:.2f}")
            print(f"Max Drawdown:      {max_drawdown:.2%}")
            print("-" * 40)
        else:
            print("[ERROR] Transaction data is empty.")

        print("=" * 50)


if __name__ == "__main__":
    run_strategy()