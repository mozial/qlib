import sys
import os
import warnings

# ================= 报警屏蔽区 =================
# 1. 设置环境变量屏蔽 Gym 提示
os.environ["GYM_NOTICES"] = "0"

# 2. 临时重定向 stderr 以屏蔽导入库时的硬编码警告
original_stderr = sys.stderr
try:
    # Windows 下用 NUL，Linux/Mac 用 /dev/null
    null_device = "NUL" if os.name == "nt" else "/dev/null"
    with open(null_device, "w") as f:
        sys.stderr = f
        import gym
        import qlib
        from qlib.config import REG_US
        from qlib.utils import init_instance_by_config
        from qlib.workflow import R
        from qlib.backtest import backtest
        # 引入 GRU 模型和数据处理器
        from qlib.contrib.model.pytorch_gru import GRU
        from qlib.contrib.data.handler import Alpha360
except Exception:
    sys.stderr = original_stderr
finally:
    sys.stderr = original_stderr

# 3. 屏蔽 Python 层面警告
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=UserWarning)
warnings.filterwarnings("ignore", message=".*Gym has been unmaintained.*")
# =================================================

import pandas as pd

# ================= 配置区域 =================
PROVIDER_URI = r"D:\Trade\pycharm\Programming_design\DataBase\NASDAQ_DAILY_ADJUSTED_QLIB"
STOCK_COLLECTION_PATH = r"D:\Trade\pycharm\Programming_design\DataBase\stock_collection\stock_collection_nasdaq100.csv"
BENCHMARK = "QQQ"
EXP_NAME = "nasdaq100_gru_final_v5"

# 时间范围 (与 LightGBM 成功运行的周期保持一致)
TRAIN_PERIOD = ("2005-01-01", "2021-12-31")
VALID_PERIOD = ("2022-01-01", "2023-12-31")
TEST_PERIOD = ("2024-01-01", "2026-01-01")


# ===========================================

def get_target_instruments():
    if not os.path.exists(STOCK_COLLECTION_PATH):
        print("[WARN] Stock list file not found. Using 'all'")
        return "all"
    try:
        df = pd.read_csv(STOCK_COLLECTION_PATH)
        codes = df.iloc[:, 0].astype(str).tolist()
        clean_codes = [c.strip().upper() for c in codes if c.strip()]
        print(f"[INFO] Successfully loaded {len(clean_codes)} stocks.")
        return clean_codes
    except:
        return "all"


def run_gru_workflow():
    qlib.init(provider_uri=PROVIDER_URI, region=REG_US)
    market = get_target_instruments()

    # 1. 数据配置 (Alpha360)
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
            {"class": "CSZScoreNorm", "kwargs": {"fields_group": "label"}},
        ],
        "label": ["Ref($close, -1) / $close - 1"],
    }

    # 2. 模型配置 (GRU)
    task = {
        "model": {
            "class": "GRU",
            "module_path": "qlib.contrib.model.pytorch_gru",
            "kwargs": {
                "d_feat": 6,  # Alpha360 特征维度
                "hidden_size": 16,  # 保持你设置的参数
                "num_layers": 1,
                "dropout": 0.2,
                "n_epochs": 100,
                "lr": 1e-4,
                "early_stop": 10,
                "batch_size": 800,
                "metric": "loss",
                "loss": "mse",
                "n_jobs": 1,
                "GPU": 0,  # 确保使用 GPU
            },
        },
        "dataset": {
            "class": "DatasetH",
            "module_path": "qlib.data.dataset",
            "kwargs": {
                "handler": {
                    "class": "Alpha360",
                    "module_path": "qlib.contrib.data.handler",
                    "kwargs": data_handler_config,
                },
                "segments": {
                    "train": TRAIN_PERIOD,
                    "valid": VALID_PERIOD,
                    "test": TEST_PERIOD,
                },
            },
        },
    }

    with R.start(experiment_name=EXP_NAME):
        print("\n>>> [1/3] Loading Data & Model (GRU)...")
        model = init_instance_by_config(task["model"])
        dataset = init_instance_by_config(task["dataset"])

        print("\n>>> [2/3] Training GRU Model...")
        model.fit(dataset)

        # 简单打印预测分布
        try:
            pred = model.predict(dataset)
            print(f"[STAT] Prediction distribution: Mean={pred.mean().item():.6f}, Std={pred.std().item():.6f}")
        except:
            pass

        print("\n>>> [3/3] Running Backtest...")

        portfolio_metric_dict, indicator_dict = backtest(
            start_time=TEST_PERIOD[0],
            end_time=TEST_PERIOD[1],
            strategy={
                "class": "TopkDropoutStrategy",
                "module_path": "qlib.contrib.strategy",
                "kwargs": {
                    "model": model,
                    "dataset": dataset,
                    "topk": 10,
                    "n_drop": 2,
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
            benchmark=BENCHMARK,
            account=100000000,
            exchange_kwargs={
                "limit_threshold": None,
                "deal_price": "close",
                "open_cost": 0.0005,
                "close_cost": 0.0005,
                "min_cost": 1,
            }
        )

        print("\n" + "=" * 50)
        print(">>> Final Report (Manual Calculation - GRU)")

        # 1. 提取 DataFrame (万能拆包逻辑)
        raw_result = portfolio_metric_dict.get('1day', portfolio_metric_dict.get('day'))
        metrics_df = raw_result[0] if isinstance(raw_result, tuple) else raw_result

        # 2. 清洗数据与手算指标
        if metrics_df is not None and not metrics_df.empty:
            # 过滤非交易日脏数据
            df = metrics_df[metrics_df['value'] > 1000].copy()
            df.sort_index(inplace=True)

            # --- 手算核心指标 ---
            initial_val = 100000000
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

            # --- 打印 ---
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
            print("\n[Last 5 Days Detail]")
            print(df[['value', 'daily_ret', 'drawdown']].tail())

        else:
            print("[ERROR] Transaction data is empty.")

        print("=" * 50)


if __name__ == "__main__":
    run_gru_workflow()