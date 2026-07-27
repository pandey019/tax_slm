.PHONY: setup test lint fmt smoke size clean corpus tokenizer train bench

setup:                     ## create venv and install everything
	python3 -m venv .venv
	. .venv/bin/activate && pip install -U pip && pip install -e ".[dev,scrape]"
	@echo "\nNow run:  source .venv/bin/activate"

test:                      ## the three silent-failure tests
	pytest

lint:
	ruff check src tests

fmt:
	ruff check --fix src tests && ruff format src tests

size:                      ## how big is the model? (allocates nothing)
	python scripts/model_size.py configs/$(or $(CFG),base).yaml

smoke:                     ## 60-second END-TO-END run. DO THIS BEFORE EVERY REAL RUN.
	python -m taxslm.data.build_corpus configs/smoke.yaml --target-tokens 200000
	python -m taxslm.tokenizer.train_bpe configs/smoke.yaml
	python -m taxslm.data.tokenize_corpus configs/smoke.yaml
	python scripts/pretrain.py configs/smoke.yaml

corpus:                    ## build the real corpus
	python -m taxslm.data.build_corpus configs/$(or $(CFG),base).yaml

tokenizer:                 ## train BPE on the corpus
	python -m taxslm.tokenizer.train_bpe configs/$(or $(CFG),base).yaml
	python -m taxslm.data.tokenize_corpus configs/$(or $(CFG),base).yaml

train:                     ## the real run
	python scripts/pretrain.py configs/$(or $(CFG),base).yaml

bench:                     ## how long will it take? measure before you commit hours.
	python scripts/benchmark.py configs/$(or $(CFG),base).yaml

clean:
	rm -rf artifacts/smoke-* .pytest_cache **/__pycache__
