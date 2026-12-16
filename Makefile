UV_RUN ?= uv run --no-sync
ROBOT ?= aloha
LLM_DTYPE ?= bfloat16
TIER ?= master
CONFIG ?= configs/$(TIER)/base.yaml
PRETRAIN_CKPT ?= outputs/experiments/$(TIER)_pretrain/halo_vla_best.pt
MIDTRAIN_CKPT ?= outputs/experiments/$(TIER)_midtrain/halo_vla_best.pt

.PHONY: help install-scripts trace pretrain midtrain master posttrain posttrain-grpo vlm-ppo vlm-ppo-small vlm-ppo-smoke test lint

help:
	@echo "HALE-WAM 3-stage recipe targets (language_dream disabled by default, keep_last=1 best ckpt):"
	@echo "  make install-scripts          Install editable CLI script targets into .venv/bin"
	@echo "  make trace CONFIG=<path>      Print resolved values for any YAML"
	@echo "  make pretrain [TIER=master]   Stage 1: pretrain (configs/$(TIER)/pretrain.yaml)"
	@echo "  make midtrain [TIER=master]   Stage 2: midtrain w/ depth+normals+flow+ego_motion+consistency"
	@echo "  make posttrain [TIER=master]  Stage 3: VLM-PPO post-training (configs/$(TIER)/ppo.yaml)"
	@echo "  make posttrain-grpo [TIER=master] Stage 3: VLM-GRPO post-training (configs/$(TIER)/grpo.yaml)"
	@echo "  make master                   Run pretrain -> midtrain -> posttrain sequentially"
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
	$(UV_RUN) hale-wam-train --config configs/$(TIER)/pretrain.yaml --llm_dtype $(LLM_DTYPE)

midtrain:
	$(UV_RUN) hale-wam-train --config configs/$(TIER)/midtrain.yaml --llm_dtype $(LLM_DTYPE) $(if $(wildcard $(PRETRAIN_CKPT)),--init_from $(PRETRAIN_CKPT),)

master: pretrain midtrain posttrain

posttrain:
	$(UV_RUN) hale-wam-vlm-ppo all --config configs/$(TIER)/ppo.yaml

posttrain-grpo:
	$(UV_RUN) hale-wam-vlm-ppo all --config configs/$(TIER)/grpo.yaml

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
