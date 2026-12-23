# HAIKU ZERO — developer commands (Linux / macOS; Windows: use the .bat launchers)
#
#   make test      CPU smoke test + quality-gate self-test, no GPU needed
#   make data      rebuild both corpora and the tokenizer from source
#   make train     stage 1 (poetry) then stage 2 (haiku), ~65 min on a 4050
#   make serve     the HTTP API on :8000
#   make desk      the Streamlit desk sheet on :8601
#   make gate      the 24-poem regression gate against logs/quality_floor.json
#   make figures   rebuild the README charts from logs/training/*.csv

PYTHON  ?= python3
DIMS    := --embed-dim 384 --layers 8 --ffn-dim 1536

.PHONY: help setup test selftest data tokenizer train stage1 stage2 serve desk gate probe figures status clean

help:
	@echo "make setup    install the model stack (CPU torch) for tests/dev"
	@echo "make test     CPU smoke test + gate self-test (no GPU, no data needed)"
	@echo "make data     fetch Gutenberg poetry + build haiku corpora + tokenizer"
	@echo "make train    stage 1 (poetry pretrain) then stage 2 (haiku fine-tune)"
	@echo "make serve    HTTP API on :8000        | make desk: Streamlit on :8601"
	@echo "make gate     24-poem regression gate | make probe: fixed quality probes"
	@echo "make figures  rebuild docs/images/*.svg from the training CSVs"
	@echo "make status   one-command pipeline status"

setup:
	$(PYTHON) -m pip install torch --index-url https://download.pytorch.org/whl/cpu
	$(PYTHON) -m pip install "tokenizers>=0.20,<1.0" numpy pyarrow streamlit

test:
	$(PYTHON) tests/test_smoke.py
	$(PYTHON) scripts/eval/quality_floor.py --self-test

selftest:
	$(PYTHON) scripts/eval/quality_floor.py --self-test

data:
	$(PYTHON) scripts/data/fetch_poetry.py --out data/poetry_pretrain_v2.txt --max-chars 150e6 --max-books 3000
	$(PYTHON) -m backend.prepare_data --raw-dir data/raw --out data/haikus_clean.txt
	$(MAKE) tokenizer

tokenizer:
	$(PYTHON) -m backend.train_tokenizer

stage1:
	$(PYTHON) -m backend.train --corpus data/poetry_pretrain_v2.txt --epochs 5 $(DIMS) \
		--ckpt-dir checkpoints_pretrain_v2

stage2:
	$(PYTHON) -m backend.train --corpus data/haikus_classical.txt --epochs 25 --lr 1e-4 \
		--init-from checkpoints_pretrain_v2/best.pt --ckpt-dir checkpoints $(DIMS)

train: stage1 stage2

serve:
	$(PYTHON) -m backend.server

desk:
	$(PYTHON) -m streamlit run streamlit_app.py --server.port 8601

gate:
	$(PYTHON) scripts/eval/quality_floor.py

probe:
	$(PYTHON) scripts/eval/quality_probe.py

figures:
	$(PYTHON) scripts/make_charts.py
	$(PYTHON) scripts/make_report_figures.py

status:
	$(PYTHON) scripts/status.py

clean:
	rm -rf __pycache__ backend/__pycache__ scripts/__pycache__ scripts/*/__pycache__ .pytest_cache
	@echo "checkpoints/, corpora and logs are deliberately untouched — see .gitignore"
