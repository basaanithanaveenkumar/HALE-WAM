UV_RUN ?= uv run --no-sync
ROBOT ?= aloha
LLM_DTYPE ?= bfloat16
CONFIG ?= configs/master/base.yaml
PRETRAIN_CKPT ?= outputs/experiments/master_pretrain/halo_vla_epoch3.pt
MIDTRAIN_CKPT ?= outputs/experiments/master_midtrain/halo_vla_epoch3.pt

.PHONY: help install-scripts trace pretrain midtrain finetune master posttrain vlm-ppo vlm-ppo-small vlm-ppo-smoke test lint

help:
	@echo "HALE-WAM targets (language dream disabled by default):"
	@echo "  make install-scripts          Install editable CLI script targets into .venv/bin"
	@echo "  make trace CONFIG=<path>      Print inheritance chain and resolved values for any YAML"
	@echo "  make pretrain                 Stage 1: pretrain (configs/master/pretrain.yaml)"
	@echo "  make midtrain                 Stage 2: midtrain (configs/master/midtrain.yaml)"
	@echo "  make finetune                 Stage 3: finetune (configs/master/finetune.yaml)"
	@echo "  make master                   Run pretrain -> midtrain -> finetune sequentially"
	@echo "  make posttrain                Stage 4: VLM PPO post-training (configs/rl/vlm_ppo_master.yaml)"
	@echo "  make vlm-ppo                  Run full VLM PPO pipeline (configs/rl/vlm_ppo.yaml)"
	@echo "  make vlm-ppo-small            Run fast 80-step VLM PPO pipeline (configs/rl/vlm_ppo_small.yaml)"
	@echo "  make vlm-ppo-smoke            Run quick VLM PPO smoke test (configs/rl/vlm_ppo_smoke.yaml)"
	@echo "  make test                     Run non-slow pytest suite"
	@echo "  make lint                     Run ruff lint check"

install-scripts:
	uv pip install --python .venv/bin/python -e . --no-deps

trace:
	$(UV_RUN) python -m Halo_VLA.config.trace $(CONFIG)

pretrain:
	$(UV_RUN) hale-wam-train --config configs/master/pretrain.yaml --llm_dtype $(LLM_DTYPE)

midtrain:
	$(UV_RUN) hale-wam-train --config configs/master/midtrain.yaml --llm_dtype $(LLM_DTYPE) $(if $(wildcard $(PRETRAIN_CKPT)),--init_from $(PRETRAIN_CKPT),)

finetune:
	$(UV_RUN) hale-wam-train --config configs/master/finetune.yaml --hf_robot $(ROBOT) --llm_dtype $(LLM_DTYPE) $(if $(wildcard $(MIDTRAIN_CKPT)),--init_from $(MIDTRAIN_CKPT),)

master: pretrain midtrain finetune

posttrain:
	$(UV_RUN) hale-wam-vlm-ppo all --config configs/rl/vlm_ppo_master.yaml

vlm-ppo:
	$(UV_RUN) hale-wam-vlm-ppo all --config configs/rl/vlm_ppo.yaml

vlm-ppo-small:
	$(UV_RUN) hale-wam-vlm-ppo all --config configs/rl/vlm_ppo_small.yaml

vlm-ppo-solve:
	$(UV_RUN) hale-wam-vlm-ppo all --config configs/rl/vlm_ppo_sim_height_small.yaml

vlm-grpo-small:
	$(UV_RUN) hale-wam-vlm-ppo all --config configs/rl/vlm_grpo_small.yaml

vlm-ppo-smoke:
	$(UV_RUN) hale-wam-vlm-ppo all --config configs/rl/vlm_ppo_smoke.yaml

profile:
	$(UV_RUN) hale-wam-profile --config configs/master/pretrain.yaml --inference-only

test:
	$(UV_RUN) pytest tests/ai_generated -q -m "not slow"

lint:
	$(UV_RUN) ruff check --ignore N999,N812,N806 src/Halo_VLA tests/ai_generated
