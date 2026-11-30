from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score

folder = Path(__file__).resolve().parent
data = pd.read_csv(folder / "student_mat_processed.csv")

study = ["studytime", "absences"]
family = ["Medu", "Fedu", "famrel", "famsup", "famsize"]
family += [column for column in data.columns if column.startswith(("Mjob_", "Fjob_"))]
lifestyle = ["freetime", "goout", "Dalc", "Walc", "health", "romantic"]

target = data["G3"]
# 모든 모형을 같은 5개 교차검증 분할로 평가한다.
cv = KFold(n_splits=5, shuffle=True, random_state=42)

# 각 학습 집단의 평균 성적을 예측하는 기준 모형을 평가한다.
baseline_scores = cross_val_score(
    DummyRegressor(strategy="mean"),
    data[study],
    target,
    cv=cv,
    scoring="neg_mean_absolute_error",
)

# 그래프에 사용할 기준 모형의 오차를 저장한다.
mae_results = {"평균 성적만 예측": -baseline_scores.mean()}
print(f"평균 성적만 예측: {-baseline_scores.mean():.3f}점")

# 단독 모형, 전체 모형, 요인군을 하나씩 제외한 모형을 구성한다.
models = {
    "학습 습관만": study,
    "가정환경만": family,
    "생활환경만": lifestyle,
    "세 요인군 전체": study + family + lifestyle,
    "학습 습관 제외": family + lifestyle,
    "가정환경 제외": study + lifestyle,
    "생활환경 제외": study + family,
}

# 모형별 평균절대오차(MAE)를 계산해 출력한다.
for name, columns in models.items():
    scores = cross_val_score(
        LinearRegression(),
        data[columns],
        target,
        cv=cv,
        scoring="neg_mean_absolute_error",
    )
    mae_results[name] = -scores.mean()
    print(f"{name}: {mae_results[name]:.3f}점")

# 부모 직업의 기준 범주를 '기타 직업(other)'으로 설정한다.
mother_job = [
    column for column in family
    if column.startswith("Mjob_") and column != "Mjob_other"
]
father_job = [
    column for column in family
    if column.startswith("Fjob_") and column != "Fjob_other"
]
other_family = [
    column for column in family
    if not column.startswith(("Mjob_", "Fjob_"))
]

# 세 요인군을 모두 포함한 모형의 회귀계수를 구한다.
individual_columns = study + other_family + lifestyle
all_columns = individual_columns + mother_job + father_job

full_model = LinearRegression().fit(data[all_columns], target)
full_coefficients = dict(zip(all_columns, full_model.coef_))

# 개별 변수의 단독 모형과 전체 모형에서 같은 계수를 비교한다.
print("\n[가설 2] 회귀계수 비교")
print("변수 | 단독 모형 | 전체 모형")

single_groups = [[column] for column in individual_columns]
single_groups += [mother_job, father_job]

for columns in single_groups:
    single_model = LinearRegression().fit(data[columns], target)

    for column, single in zip(columns, single_model.coef_):
        adjusted = full_coefficients[column]
        print(f"{column} | {single:+.3f} | {adjusted:+.3f}")

# Windows에서 그래프의 한글을 표시한다.
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

# 기준 모형, 단독 모형, 전체 모형의 예측 오차를 비교한다.
main_models = [
    "평균 성적만 예측", "학습 습관만", "가정환경만",
    "생활환경만", "세 요인군 전체"
]
main_labels = ["기준 모형", "학습 습관만", "가정환경만", "생활환경만", "전체 모형"]
main_values = [mae_results[name] for name in main_models]

bars1 = ax1.barh(main_labels, main_values, color="#3E648A")
ax1.bar_label(bars1, fmt="%.3f", padding=4)
ax1.invert_yaxis()
ax1.set_xlim(0, 4.1)
ax1.set_xlabel("평균절대오차(MAE, 점)")
ax1.set_title("모형별 예측 오차")

# 요인군을 하나씩 제외했을 때 전체 모형 대비 오차 변화를 그린다.
excluded_models = ["학습 습관 제외", "가정환경 제외", "생활환경 제외"]
full_mae = mae_results["세 요인군 전체"]
changes = [mae_results[name] - full_mae for name in excluded_models]

bars2 = ax2.barh(excluded_models, changes, color="#528D83")
ax2.bar_label(bars2, fmt="%+.3f", padding=4)
ax2.axvline(0, color="#555555", linewidth=1)
ax2.invert_yaxis()
ax2.set_xlim(-0.055, 0.095)
ax2.set_xlabel("제외 모형 MAE - 전체 모형 MAE (점)")
ax2.set_title("요인군 제외에 따른 오차 변화")

fig.tight_layout()
graph_file = folder / "mae_comparison.png"
fig.savefig(graph_file, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"\n그래프 저장 위치: {graph_file}")
