reproduce:
	python src/prepare.py
	python src/baselines.py
	python src/intel/train.py
	python src/planner/tune.py
	python src/auditor/evaluate.py
	python src/trend/scout.py
	python src/final.py
	pytest -q

app:
	streamlit run app/app.py
