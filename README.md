# Streamlit Community Cloud 배포 폴더

이 폴더(`deploy_streamlit_cloud`)만 GitHub에 올리면 바로 배포할 수 있습니다.

## 포함 파일
- `streamlit_app.py`: Streamlit Cloud 엔트리포인트
- `app_moc_strategy_lab.py`: 메인 앱
- `backtest_soxl_last30min_moc_yearly.py`, `util/`: 모드 계산 로직
- `raw data_min price/soxl_last30min_ver2_updated.csv`: SOXL 로컬 데이터
- `requirements.txt`, `runtime.txt`, `.streamlit/config.toml`

## 로컬 테스트
```powershell
cd deploy_streamlit_cloud
streamlit run streamlit_app.py
```

## Streamlit Community Cloud 배포
1. GitHub에 새 리포지토리 생성
2. 이 폴더 내용만 리포지토리에 푸시
3. https://share.streamlit.io 접속
4. `New app` -> 리포지토리 선택
5. Main file path: `streamlit_app.py`
6. Deploy

## 운영 참고
- 12시간 무트래픽이면 앱이 sleep 상태로 전환됩니다.
- 접속 시 자동으로 다시 깨어납니다.
