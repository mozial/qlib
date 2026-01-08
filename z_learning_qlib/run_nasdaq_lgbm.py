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
        # 在静音状态下导入这些库
        import gym
        import qlib
        from qlib.config import REG_US
        from qlib.utils import init_instance_by_config
        from qlib.workflow import R
        from qlib.backtest import backtest
        from qlib.contrib.model.gbdt import LGBModel
        from qlib.contrib.data.handler import Alpha360
finally:
    # 恢复 stderr
    sys.stderr = original_stderr

# 3. 屏蔽 Python 层面的 Warning
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=UserWarning)
warnings.filterwarnings("ignore", message=".*Gym has been unmaintained.*")
# =================================================

import pandas as pd

# ================= 配置区域 =================
# 数据路径
PROVIDER_URI = r"D:\Trade\pycharm\Programming_design\DataBase\NASDAQ_DAILY_ADJUSTED_QLIB"
STOCK_LIST = r"D:\Trade\pycharm\Programming_design\DataBase\stock_collection\stock_collection_nasdaq100.csv"
EXP_NAME = "nasdaq100_alpha360_final_v5"

# 时间范围 (最近1年半)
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

    # 1. 数据配置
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

    # 2. 模型配置
    task = {
        "model": {
            "class": "LGBModel",
            "module_path": "qlib.contrib.model.gbdt",
            "kwargs": {
                "loss": "mse",
                "colsample_bytree": 0.8,
                "learning_rate": 0.05,
                "subsample": 0.8,
                # "lambda_l1": 205.69,
                # "lambda_l2": 580.97,
                "max_depth": 8,
                "num_leaves": 210,
                "num_threads": 20,
                "n_estimators": 1000,
                "early_stopping_rounds": 100,
                "verbose": -1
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
        print("\n>>> [1/3] Loading Alpha360 Data...")
        model = init_instance_by_config(task["model"])
        dataset = init_instance_by_config(task["dataset"])

        print("\n>>> [2/3] Training Model...")
        model.fit(dataset)

        pred = model.predict(dataset)
        print(f"[STAT] Prediction distribution: Mean={pred.mean().item():.6f}, Std={pred.std().item():.6f}")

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
                    "topk": 20,
                    "n_drop": 5,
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
            account=100000000,
            exchange_kwargs={
                "limit_threshold": None,
                "deal_price": "close",
                "open_cost": 0.0001,
                "close_cost": 0.0001,
                "min_cost": 0,
            }
        )

        print("\n" + "=" * 50)
        print(">>> Final Report (Manual Calculation)")

        # 1. 提取 DataFrame
        raw_result = portfolio_metric_dict.get('1day', portfolio_metric_dict.get('day'))
        metrics_df = raw_result[0] if isinstance(raw_result, tuple) else raw_result

        # 2. 清洗数据
        if metrics_df is not None and not metrics_df.empty:
            # 过滤掉非交易日的 0 值行
            df = metrics_df[metrics_df['value'] > 1000].copy()

            # 确保按时间排序
            df.sort_index(inplace=True)

            # --- 核心指标手算 ---

            # 1. 绝对收益 (Total Return)
            initial_val = 100000000
            final_val = df['value'].iloc[-1]
            total_return = (final_val / initial_val) - 1

            # 2. 年化收益 (Annualized Return)
            trading_days = len(df)
            if trading_days > 0:
                annualized_return = (1 + total_return) ** (252 / trading_days) - 1
            else:
                annualized_return = 0

            # 3. 夏普比率 (Sharpe Ratio)
            df['daily_ret'] = df['value'].pct_change().fillna(0)
            mean_ret = df['daily_ret'].mean()
            std_ret = df['daily_ret'].std()
            sharpe = (mean_ret / std_ret) * (252 ** 0.5) if std_ret != 0 else 0

            # 4. 最大回撤 (Max Drawdown)
            df['cummax'] = df['value'].cummax()
            df['drawdown'] = (df['value'] - df['cummax']) / df['cummax']
            max_drawdown = df['drawdown'].min()

            # --- 打印展示 ---
            print("-" * 40)
            print(f"Interval: {df.index[0].date()} to {df.index[-1].date()} ({trading_days} days)")
            print(f"Initial:  {initial_val:,.2f}")
            print(f"Final:    {final_val:,.2f}")
            print(f"Profit:   {final_val - initial_val:,.2f}")
            print("-" * 40)
            print("[Key Performance Indicators]")
            print(f"Total Return:      {total_return:.2%}")
            print(f"Annualized Return: {annualized_return:.2%}")
            print(f"Sharpe Ratio:      {sharpe:.2f}")
            print(f"Max Drawdown:      {max_drawdown:.2%}")
            print("-" * 40)

            # 5. 打印最近 5 天的详细数据
            print("\n[Last 5 Days Detail]")
            print(df[['value', 'daily_ret', 'drawdown']].tail())

        else:
            print("[ERROR] Transaction data is empty.")

        print("=" * 50)


if __name__ == "__main__":
    run_strategy()