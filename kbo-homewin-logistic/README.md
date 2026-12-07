# KBO 홈팀 승리 예측 (로지스틱 회귀)

경기 전 팀 최근 30경기 승률·득실차, 관중 점유율, 날씨 등으로 KBO 홈팀 승리 여부를 예측한다.

## 실행
python kbo_logistic.py kbo_games_2021_2025.csv results.json

## 결과 (2025 시즌 698경기로 평가)
정확도 0.53 / 정밀도 0.54 / 재현율 0.54 / F1 0.54

## 데이터 출처
KBO 경기별 기록 2021~2025 (3,494경기)
https://github.com/ppappillo930-cloud/kbo-home-advantage-group21
원자료: kbo-crowd (KENNYSOFT), 기상청 ASOS
원 저장소에 라이선스 표기가 없어 CSV는 포함하지 않았다.


