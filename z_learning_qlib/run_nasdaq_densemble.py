import sys
import os
import warnings
import pandas as pd
import numpy as np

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
        from qlib.contrib.model.xgboost import XGBModel  # 回归到稳定的 XGBoost
        from qlib.contrib.data.handler import Alpha158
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
EXP_NAME = "nasdaq100_manual_ensemble_open_strategy"  # 改名 Manual Ensemble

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
        "label": ["Ref($open, -2) / Ref($open, -1) - 1"],
    }

    # 2. 准备数据集 (只初始化一次)
    dataset_config = {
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
        },
    }
    print("\n>>> [1/4] Loading Data (Shared for Ensemble)...")
    dataset = init_instance_by_config(dataset_config)

    # 3. 手动集成 (Manual Ensemble)
    # 训练 3 个不同种子的 XGBoost 模型，取平均预测值
    # 这比 Qlib 自带的那个半成品 DoubleEnsemble 靠谱得多
    seeds = [0, 42, 2024]
    all_preds = []

    print(f"\n>>> [2/4] Training Ensemble Models (Count={len(seeds)})...")

    with R.start(experiment_name=EXP_NAME):
        for i, seed in enumerate(seeds):
            print(f"   > Training Sub-model {i + 1}/{len(seeds)} (Seed={seed})...")

            # 每次只换种子，其他参数保持最优
            model_config = {
                "class": "XGBModel",
                "module_path": "qlib.contrib.model.xgboost",
                "kwargs": {
                    "seed": seed,  # 关键：变种子
                    "eval_metric": "rmse",
                    "colsample_bytree": 0.8,
                    "learning_rate": 0.05,
                    "subsample": 0.8,
                    "max_depth": 8,
                    "n_estimators": 1000,
                    "n_jobs": 20,
                    "early_stopping_rounds": 50,
                    "verbosity": 0,
                    # "tree_method": "hist", # GPU 可选
                    # "device": "cuda",
                },
            }
            model = init_instance_by_config(model_config)
            model.fit(dataset)

            # 预测
            pred = model.predict(dataset)
            all_preds.append(pred)

        # 4. 融合预测结果 (Bagging)
        print("\n>>> [3/4] Ensembling Signals...")
        # 将所有预测结果拼接，然后按行求平均
        # concat 后 shape 为 (N, 3)，mean(axis=1) 变成 (N,)
        ensemble_pred = pd.concat(all_preds, axis=1).mean(axis=1)

        # 信号滞后 (T+1 开盘买入)
        # 注意：concat 后索引还在，直接转 Series 处理
        ensemble_pred.name = "score"  # 保持格式
        pred_shifted = ensemble_pred.groupby(level='instrument').shift(1)

        print(f"[STAT] Original Mean: {ensemble_pred.mean().item():.4f}")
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
                    "signal": pred_shifted,  # 传入融合后的信号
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
        print(">>> Final Report (Manual Ensemble Strategy)")

        # 解析结果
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