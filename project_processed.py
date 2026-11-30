from pathlib import Path

import pandas as pd

folder = Path(__file__).resolve().parent
# 파이썬 파일과 같은 폴더에서 원본 CSV를 읽는다.
students = pd.read_csv(folder / "student-mat.csv", sep=";")

study = ["studytime", "absences"]
family = ["Medu", "Fedu", "famrel", "Mjob", "Fjob", "famsup", "famsize"]
lifestyle = ["freetime", "goout", "Dalc", "Walc", "health", "romantic"]

# 세 요인군의 변수와 최종 수학 성적을 선택한다.
data = students[study + family + lifestyle + ["G3"]].copy()

# 가족의 교육 지원, 연애 관계, 가족 규모를 0과 1로 변환한다.
data["famsup"] = data["famsup"].map({"no": 0, "yes": 1})
data["romantic"] = data["romantic"].map({"no": 0, "yes": 1})
data["famsize"] = data["famsize"].map({"LE3": 0, "GT3": 1})

# 부모 직업을 직업별 0/1 열로 변환한다.
data = pd.get_dummies(data, columns=["Mjob", "Fjob"], dtype=int)

# 가공한 데이터를 별도의 CSV 파일로 저장한다.
output_file = folder / "student_mat_processed.csv"
data.to_csv(output_file, index=False)

print("행과 열 개수:", data.shape)
print("결측값 개수:", data.isna().sum().sum())
print("저장 위치:", output_file)
