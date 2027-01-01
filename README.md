# hyean-quant-2027-01-03-2027-01-09

2027년 1월 2주차(2027-01-03–2027-01-09) 증시 전망(수출 1조 달러 돌파·메모리 단가/재고 괴리·1/8 삼성전자 잠정실적 및 미국 고용보고서·CES 2027·연초 외국인 수급)을 **80% 실제 시장 데이터(yfinance·FRED, 2006–2026년)**와 **20% 가상 시나리오 스트레스 테스트**로 분리 검증하는 Python-R 교차검증 저장소입니다.

## 실행 방법

### 로컬 실행
```bash
pip install -r requirements.txt
export FRED_API_KEY="YOUR_FRED_API_KEY"

python -m src.pipeline_workflow --output-dir outputs
Rscript r_analytics/semi_macro_cross_validation.R outputs/empirical_market_panel.csv outputs/empirical_fred_macro.csv outputs/mc_double_event_paths.csv outputs/semi_r_summary.txt
python -m src.pipeline_workflow --output-dir outputs --r-summary outputs/semi_r_summary.txt
pytest -v
