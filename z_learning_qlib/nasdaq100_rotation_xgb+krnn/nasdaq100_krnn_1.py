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
        from qlib.contrib.model.pytorch_krnn import KRNN
        from qlib.contrib.data.handler import Alpha360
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
EXP_NAME = "nasdaq100_krnn_open_strategy"  # 实验名改为 Open

TRAIN_PERIOD = ("2005-01-01", "2021-12-31")
VALID_PERIOD = ("2022-01-01", "2023-12-31")
TEST_PERIOD = ("2024-01-01", "2026-01-1")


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
            {"class": "CSRankNorm", "kwargs": {"fields_group": "label"}},
        ],
        # [核心修改 1] 标签改为: 明日开盘(T+1) 到 后日开盘(T+2) 的收益率
        # 原逻辑: Ref($close, -1) / $close - 1 (今收买，明收卖)
        # 新逻辑: Ref($open, -2) / Ref($open, -1) - 1 (明开买，后开卖)
        "label": ["Ref($open, -2) / Ref($open, -1) - 1"],
    }

    # 2. 模型配置 (KRNN)
    task = {
        "model": {
            "class": "KRNN",
            "module_path": "qlib.contrib.model.pytorch_krnn",
            "kwargs": {
                # "fea_dim": 6, # alpha360
                "fea_dim": 158,
                "cnn_dim": 8,
                "cnn_kernel_size": 3,
                "rnn_dim": 8,
                "rnn_dups": 2,
                "rnn_layers": 2,
                "n_epochs": 200,
                "lr": 0.001,
                "early_stop": 50,
                "batch_size": 2000,
                "metric": "loss",
                "loss": "mse",
                "GPU": 0,
            },
        },
        "dataset": {
            "class": "DatasetH",
            "module_path": "qlib.data.dataset",
            "kwargs": {
                "handler": {
                    # "class": "Alpha360", # alpha360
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
        },
    }

    with R.start(experiment_name=EXP_NAME):
        print("\n>>> [1/4] Loading Data & Model (Open Strategy)...")
        model = init_instance_by_config(task["model"])
        dataset = init_instance_by_config(task["dataset"])

        print("\n>>> [2/4] Training Model...")
        model.fit(dataset)

        # [核心修改 2] 信号滞后 (Signal Shift)
        print("\n>>> [3/4] Generating & Shifting Signals...")
        pred = model.predict(dataset)

        # 解释: pred 的索引是 T日(数据产生日)。
        # 我们需要在 T+1日(交易日) 开盘时看到这个信号。
        # 回测引擎遍历到 T+1日时，会去查当天的信号。如果直接用 pred，它查到的是 T+1日收盘产生的信号(未来函数)。
        # 所以必须把 T日的信号，强行移动到 T+1日的位置。
        pred_shifted = pred.groupby(level='instrument').shift(1)

        # 打印一下验证
        print(f"[STAT] Original Mean: {pred.mean().item():.4f}")
        print(f"[STAT] Shifted Mean:  {pred_shifted.mean().item():.4f} (Should be similar)")

        print("\n>>> [4/4] Running Backtest (Execution at OPEN)...")

        portfolio_metric_dict, indicator_dict = backtest(
            start_time=TEST_PERIOD[0],
            end_time=TEST_PERIOD[1],
            strategy={
                "class": "TopkDropoutStrategy",
                "module_path": "qlib.contrib.strategy",
                "kwargs": {
                    "model": None,  # 设为 None，防止策略内部重复预测
                    "dataset": dataset,
                    "signal": pred_shifted,  # 传入移动后的信号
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
                "limit_threshold": None,  # 美股无涨跌停
                "deal_price": "open",  # [核心] 开盘成交
                # IBKR Tiered 0.0035/股，折算下来极低。
                # 这里设为 0.0001 (万1) 是一个包含滑点和监管费的保守估计。
                "open_cost": 0.0001,
                "close_cost": 0.0001,
                # [核心] 模拟 IBKR 的最低收费 $0.35 (Qlib 不支持 per order min，这里用 min_cost 近似)
                # 注意：Qlib 的 min_cost 单位通常是元。
                "min_cost": 0.35,
            }
        )

        print("\n" + "=" * 50)
        print(">>> Final Report (Open-to-Open Strategy)")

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