.PHONY: install test trace
install:
	python -m pip install -r requirements.txt
test:
	pytest -q
trace:
	python -m welllog.trace $(IMAGE) --track $(TRACK) --curves $(CURVES)
