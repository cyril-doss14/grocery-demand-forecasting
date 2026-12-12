.PHONY: setup data run test
setup:
	python -m pip install -r requirements.txt
data:  # join the competition on kaggle.com first (Store Sales - Time Series Forecasting → Join)
	kaggle competitions download -c store-sales-time-series-forecasting -p data/raw
	cd data/raw && unzip -o store-sales-time-series-forecasting.zip
run:
	@test -f data/raw/train.csv || $(MAKE) data
	python -m src.run
test:
	python -m pytest -q

.PHONY: demo-data
demo-data:
	python -m src.demo
