# -*- coding: utf-8 -*-
"""Global config for the LendingClub credit-risk project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
REP_DIR = ROOT / "reports"
for d in (DATA_DIR, FIG_DIR, REP_DIR):
    d.mkdir(parents=True, exist_ok=True)

RAW = DATA_DIR / "LoanStats3a.csv"

RANDOM_STATE = 42
BASE_SCORE = 600      # 基准分
PDO = 50              # Points to Double the Odds
BASE_ODDS = 20.0      # 基准分对应的 好:坏 比

LGD = 0.80            # 违约损失率（无处级担保消费信贷，扣除回收后）
PREPAY_ANNUAL = 0.25   # 年化提前还款率（CPR），会显著削减利息收入
FUNDING_RATE = 0.05    # 资金成本（年化），用于算净息差
OPEX_RATE = 0.02       # 运营成本（年化），用于定价的盈亏平衡利率

# 授信额度策略
LIMIT_MIN = 3000
LIMIT_MAX = 40000

# 评级映射：按模型 PD 上界切档（AAA 最优）
GRADE_BANDS = [("AAA", 0.050), ("AA", 0.065), ("A", 0.080), ("BBB", 0.100),
               ("BB", 0.125), ("B", 0.160), ("CCC", 0.210), ("CC", 0.300),
               ("C", 1.001)]

# 违约时点假设：相对期限的比例（消费信贷违约集中在账龄前 1/3~1/2）
DEFAULT_DEFAULT_MONTH_FRAC = 0.40

# 时间切分（真正做跨时间 OOT）：训练 2007–2010，验证 2011H1，测试 2011H2
TRAIN_END = "2010-12-31"
VALID_RANGE = ("2011-01-01", "2011-06-30")
TEST_RANGE = ("2011-07-01", "2011-12-31")

# 禁止进入模型的"事后字段"（放款后才能观测 / 由定价反推的字段）
LEAKAGE_COLS = ["last_fico_range_high", "last_fico_range_low", "recoveries",
                "collection_recovery_fee", "total_rec_prncp", "total_rec_int",
                "total_rec_late_fee", "out_prncp", "out_prncp_inv",
                "total_pymnt", "total_pymnt_inv", "next_pymnt_d",
                "issue_d", "funded_amnt", "funded_amnt_inv", "id", "member_id", "url"]

# 定价结果字段：与风险互为因果，主模型剔除，另做对照实验
PRICING_COLS = ["int_rate", "installment", "grade", "sub_grade"]
