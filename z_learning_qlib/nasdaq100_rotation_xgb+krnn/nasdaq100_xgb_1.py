import sys
import os
import warnings
import pandas as pd
import numpy as np
import datetime
from dateutil.relativedelta import relativedelta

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
        from qlib.contrib.model.xgboost import XGBModel
        from qlib.contrib.data.handler import Alpha158
        from qlib.data import D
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
EXP_NAME = "nasdaq100_xgb_rolling_v5_final"

START_DATE = "2000-01-01"
END_DATE = "2026-01-01"
ROLLING_SPLIT_PARTS = 10


# ===========================================

def get_target_instruments():
    if os.path.exists(STOCK_LIST):
        df = pd.read_csv(STOCK_LIST)
        return df.iloc[:, 0].astype(str).apply(lambda x: x.strip().upper()).tolist()
    return "all"


def calc_comprehensive_metrics(pred_df, label_df, topk=10):
    """
    计算全市场指标 (All Stocks) 和 头部指标 (Top K)
    """
    # 1. 规范化预测值
    if isinstance(pred_df, pd.Series):
        df = pred_df.to_frame('score')
    else:
        df = pred_df.copy()
        if df.shape[1] >= 1:
            df.columns = ['score'] + list(df.columns[1:])
        else:
            return {}

    # 2. 规范化标签值
    if isinstance(label_df, pd.DataFrame):
        if label_df.empty: return {}
        label_s = label_df.iloc[:, 0]
    else:
        label_s = label_df

    df['label'] = label_s.reindex(df.index)
    df = df.dropna()
    if df.empty: return {}

    metrics = {}

    try:
        groupby_obj = df.groupby(level='datetime')

        # ================= [All Stocks Indicators] =================
        # 计算全市场的 IC / RankIC
        ic_series = groupby_obj.apply(lambda x: x['score'].corr(x['label']))
        rank_ic_series = groupby_obj.apply(lambda x: x['score'].corr(x['label'], method='spearman'))

        # 命名回归原始 (IC, ICIR...)
        metrics['IC'] = ic_series.mean()
        metrics['ICIR'] = ic_series.mean() / ic_series.std() if ic_series.std() != 0 else 0
        metrics['RankIC'] = rank_ic_series.mean()
        metrics['RankICIR'] = rank_ic_series.mean() / rank_ic_series.std() if rank_ic_series.std() != 0 else 0

        # ================= [Top K Indicators] =================

        def calculate_topk_stats(group):
            # 选出分数最高的 topk 个
            if len(group) < topk:
                top_group = group  # 样本不足直接用全部
            else:
                top_group = group.nlargest(topk, 'score')

            # 1. 收益率类
            avg_ret = top_group['label'].mean()
            hit_rate = (top_group['label'] > 0).sum() / len(top_group)

            # 2. 相关性类 (Top 10 内部的排序准确度)
            # 注意：样本只有10个，相关性波动会很大，但能反映头部排序的精细度
            if len(top_group) > 1:  # 至少2个样本才能算相关性
                top_ic = top_group['score'].corr(top_group['label'])
                top_rank_ic = top_group['score'].corr(top_group['label'], method='spearman')
            else:
                top_ic = 0
                top_rank_ic = 0

            return pd.Series({
                'topk_ret': avg_ret,
                'hit_rate': hit_rate,
                'topk_ic': top_ic,
                'topk_rank_ic': top_rank_ic
            })

        # 按天计算 Top K 统计
        topk_stats = groupby_obj.apply(calculate_topk_stats)

        # 市场基准
        market_ret = groupby_obj['label'].mean()

        # 汇总 Top 10 指标
        metrics['Top10_Mean_Ret'] = topk_stats['topk_ret'].mean()
        metrics['Market_Mean_Ret'] = market_ret.mean()
        metrics['Top10_Active_Ret'] = metrics['Top10_Mean_Ret'] - metrics['Market_Mean_Ret']
        metrics['Top10_Hit_Rate'] = topk_stats['hit_rate'].mean()

        # [新增] Top 10 IC/ICIR
        metrics['Top10_IC'] = topk_stats['topk_ic'].mean()
        metrics['Top10_ICIR'] = topk_stats['topk_ic'].mean() / topk_stats['topk_ic'].std() if topk_stats[
                                                                                                  'topk_ic'].std() != 0 else 0
        metrics['Top10_RankIC'] = topk_stats['topk_rank_ic'].mean()
        metrics['Top10_RankICIR'] = topk_stats['topk_rank_ic'].mean() / topk_stats['topk_rank_ic'].std() if topk_stats[
                                                                                                                'topk_rank_ic'].std() != 0 else 0

    except Exception as e:
        # print(f"[Warning] Metrics calc failed: {e}")
        return {}

    return metrics

def get_rolling_dates(start_date, end_date, parts=10):
    dates = pd.date_range(start=start_date, end=end_date, periods=parts + 1)
    dates = [d.strftime("%Y-%m-%d") for d in dates]

    rolling_tasks = []
    for i in range(1, len(dates) - 1):
        train_start = dates[0]
        train_end_raw = dates[i]
        test_start = dates[i]
        test_end = dates[i + 1]

        t_start = pd.Timestamp(train_start)
        t_end = pd.Timestamp(train_end_raw)
        total_days = (t_end - t_start).days
        valid_days = int(total_days * 0.2)

        valid_start_dt = t_end - datetime.timedelta(days=valid_days)
        valid_start = valid_start_dt.strftime("%Y-%m-%d")
        real_train_end_dt = valid_start_dt - datetime.timedelta(days=1)
        real_train_end = real_train_end_dt.strftime("%Y-%m-%d")

        rolling_tasks.append({
            "train": (train_start, real_train_end),
            "valid": (valid_start, train_end_raw),
            "test": (test_start, test_end)
        })
    return rolling_tasks


def run_strategy():
    qlib.init(provider_uri=PROVIDER_URI, region=REG_US)
    market = get_target_instruments()
    print(f"[INFO] Qlib initialized. Stock pool size: {len(market)}")

    tasks = get_rolling_dates(START_DATE, END_DATE, ROLLING_SPLIT_PARTS)
    print(f"[INFO] Rolling Strategy Started. Total Rounds: {len(tasks)}")

    all_pred_list = []  # [关键修改] 收集每一轮的预测结果
    all_ic_metrics = []

    # ---------------- 第一阶段：滚动训练与预测 ----------------
    for i, task_period in enumerate(tasks):
        print(f"\n{'=' * 20} Rolling Round {i + 1}/{len(tasks)} {'=' * 20}")
        print(f"Train: {task_period['train'][0]} to {task_period['train'][1]}")
        print(f"Valid: {task_period['valid'][0]} to {task_period['valid'][1]}")
        print(f"Test : {task_period['test'][0]}  to {task_period['test'][1]}")

        data_handler_config = {
            "start_time": task_period['train'][0],
            "end_time": task_period['test'][1],
            "fit_start_time": task_period['train'][0],
            "fit_end_time": task_period['train'][1],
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

        model_config = {
            "class": "XGBModel",
            "module_path": "qlib.contrib.model.xgboost",
            "kwargs": {
                "eval_metric": "rmse",
                "colsample_bytree": 0.8,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "max_depth": 8,
                "n_estimators": 1000,
                "n_jobs": 20,
                "early_stopping_rounds": 50,
                "verbosity": 0,
                "tree_method": "hist",
                "device": "cuda",
            },
        }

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
                    "train": task_period['train'],
                    "valid": task_period['valid'],
                    "test": task_period['test'],
                },
            },
        }

        model = init_instance_by_config(model_config)
        dataset = init_instance_by_config(dataset_config)

        model.fit(dataset)
        pred = model.predict(dataset, segment="test")

        # 收集预测结果
        if not pred.empty:
            all_pred_list.append(pred)

        test_labels = dataset.prepare("test", col_set=["label"])
        ic_res = calc_comprehensive_metrics(pred, test_labels, topk=10)
        all_ic_metrics.append(ic_res)
        print(f"[IC Metrics] {ic_res}")

    # ---------------- 第二阶段：全局统一回测 ----------------
    print("\n" + "=" * 50)
    print(">>> Generating Final Unified Backtest...")

    if all_pred_list:
        # 1. 拼接所有时间段的预测值
        # 注意：这里可能会有重叠日期，因为 rolling 的边界。drop_duplicates 解决。
        full_pred = pd.concat(all_pred_list)
        full_pred = full_pred[~full_pred.index.duplicated(keep='last')]
        full_pred = full_pred.sort_index()

        # 2. 信号滞后处理
        pred_shifted = full_pred.groupby(level='instrument').shift(1)

        # 3. 准备回测用的 Dataset (只需要 Test 段)
        # 为了回测，我们需要加载全时间段的行情数据
        backtest_start = full_pred.index.get_level_values('datetime').min().strftime("%Y-%m-%d")
        backtest_end = full_pred.index.get_level_values('datetime').max().strftime("%Y-%m-%d")

        # 重新初始化一个覆盖全时段的 dataset，只为了提供 backtest 所需的行情
        backtest_handler_config = data_handler_config.copy()
        backtest_handler_config['start_time'] = backtest_start
        backtest_handler_config['end_time'] = backtest_end
        backtest_handler_config['fit_start_time'] = backtest_start
        backtest_handler_config['fit_end_time'] = backtest_end

        # 这里实际上不需要真正 fit，只需要行情数据
        backtest_dataset = init_instance_by_config({
            "class": "DatasetH",
            "module_path": "qlib.data.dataset",
            "kwargs": {
                "handler": {
                    "class": "Alpha158",
                    "module_path": "qlib.contrib.data.handler",
                    "kwargs": backtest_handler_config,
                },
                "segments": {
                    "test": (backtest_start, backtest_end),
                },
            },
        })

        # 4. 执行一次性完整回测
        print(f"Backtesting Range: {backtest_start} to {backtest_end}")
        portfolio_metric_dict, _ = backtest(
            start_time=backtest_start,
            end_time=backtest_end,
            strategy={
                "class": "TopkDropoutStrategy",
                "module_path": "qlib.contrib.strategy",
                "kwargs": {
                    "model": None,
                    "dataset": backtest_dataset,  # 传入全量 dataset
                    "signal": pred_shifted,  # 传入全量 signal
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
            benchmark="QQQ",
            account=100000,
            exchange_kwargs={
                "limit_threshold": None,
                "deal_price": "close",  # 依然推荐用 close 避免 open 缺失
                "open_cost": 0.0001,
                "close_cost": 0.0001,
                "min_cost": 0.35,
            }
        )

        # 5. 输出最终报告
        print("\n" + "=" * 50)
        print(">>> Final Rolling Summary Report")

        # --- Metrics 汇总打印 (精简版) ---
        if all_ic_metrics:
            ic_df = pd.DataFrame(all_ic_metrics)

            print("\n" + "-" * 20 + " All Stocks Metrics " + "-" * 20)
            cols_all = ['IC', 'ICIR', 'RankIC', 'RankICIR']
            # 打印全市场指标
            print(ic_df[[c for c in cols_all if c in ic_df.columns]].mean())

            print("\n" + "-" * 20 + " Top 10 Metrics " + "-" * 20)
            # 定义需要打印的列
            cols_top = ['Top10_Mean_Ret', 'Market_Mean_Ret', 'Top10_Active_Ret', 'Top10_Hit_Rate']
            # [修改] 提取数据并重命名 index，去掉 "Top10_" 前缀
            top_metrics = ic_df[[c for c in cols_top if c in ic_df.columns]].mean()
            top_metrics = top_metrics.rename({
                'Top10_Mean_Ret': 'Mean_Ret',
                'Top10_Active_Ret': 'Active_Ret',
                'Top10_Hit_Rate': 'Hit_Rate',
                'Market_Mean_Ret': 'Market_Base_Ret'  # 市场基准保留全名以示区别
            })
            print(top_metrics)

        # --- 回测数据处理 ---
        raw_result = portfolio_metric_dict.get('1day', portfolio_metric_dict.get('day'))
        metrics_df = raw_result[0] if isinstance(raw_result, tuple) else raw_result

        if metrics_df is not None and not metrics_df.empty:
            df = metrics_df.copy()

            # 寻找第一个非零值作为初始值
            valid_values = df['value'][df['value'] > 1e-5]
            if not valid_values.empty:
                initial_val = valid_values.iloc[0]
                final_val = df['value'].iloc[-1]
                total_return = (final_val / initial_val) - 1
            else:
                initial_val = 100000
                total_return = 0

            trading_days = len(df)

            # 清洗 pct_change
            df['daily_ret'] = df['value'].pct_change()
            df['daily_ret'] = df['daily_ret'].replace([np.inf, -np.inf], 0).fillna(0)

            if trading_days > 0:
                annualized_return = (1 + total_return) ** (252 / trading_days) - 1
            else:
                annualized_return = 0

            mean_ret = df['daily_ret'].mean()
            std_ret = df['daily_ret'].std()

            if std_ret > 1e-6:
                sharpe = (mean_ret / std_ret) * (252 ** 0.5)
            else:
                sharpe = 0

            df['cummax'] = df['value'].cummax()
            df['drawdown'] = (df['value'] - df['cummax']) / df['cummax']
            max_drawdown = df['drawdown'].min()

            print("\n[Whole Period Backtest Performance]")
            print(f"Period: {df.index[0].date()} to {df.index[-1].date()}")
            print(f"Total Return:      {total_return:.2%}")
            print(f"Annualized Return: {annualized_return:.2%}")
            print(f"Sharpe Ratio:      {sharpe:.2f}")
            print(f"Max Drawdown:      {max_drawdown:.2%}")

            print("\n[Yearly Return Breakdown]")
            df['year'] = df.index.get_level_values('datetime').year
            yearly_ret = df.groupby('year')['daily_ret'].apply(lambda x: (1 + x).prod() - 1)
            print(yearly_ret.apply(lambda x: f"{x:.2%}"))

        else:
            print("[Error] Final backtest result is empty.")
    else:
        print("[Error] No predictions generated.")

    print("=" * 50)


if __name__ == "__main__":
    run_strategy()