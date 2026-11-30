# 학생의 학업 성취도 관련 요인 분석

학습 습관, 가정환경, 생활환경이 최종 수학 성적(G3)과 어떤 관련이 있는지 선형회귀로 분석한 프로젝트입니다.

## 실행 방법

Windows에서 Python 3.14를 사용했습니다. 저장소의 파일을 내려받아 같은 폴더에 둔 뒤, 해당 폴더에서 PowerShell을 열고 아래 명령을 한 줄씩 실행합니다.

```powershell
py -3.14 -m pip install pandas scikit-learn matplotlib
py -3.14 project_processed.py
py -3.14 project_analysis.py
```

- `project_processed.py`는 원본 데이터 `student-mat.csv`를 읽어 `student_mat_processed.csv`를 생성합니다.
- `project_analysis.py`는 모형별 평균절대오차(MAE)와 개별 변수의 회귀계수를 출력하고, `mae_comparison.png`를 저장합니다.

## 데이터 출처

[UCI Machine Learning Repository — Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance)
