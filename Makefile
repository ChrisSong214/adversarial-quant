# Entry point for running experiments and regenerating figures.
#
#   make help
#
# Machine-specific settings live in config.local.mk (see config.local.mk.example).

SHELL := /bin/bash
.DEFAULT_GOAL := help

include config.mk
-include config.local.mk

export PYTHON ENV_SETUP HF_HOME CACHE_DIR HF_OFFLINE SCRATCH_DIR LLAMA_GUARD_MODEL_PATH
export BASE_RUN RUN_DIR STEPS EXPS SMOKE
UTILITY_DATA ?= data/utility.json
export UTILITY_DATA QAT_SEEDS QAT_LAMBDAS QAT_STEPS SAVE_QAT_WEIGHTS

# RUN / EXP_RUN accept either a run id (looked up under pipeline_runs/ or
# experiment_runs/) or a path to a run directory.
RUN_PATH     := $(if $(wildcard $(RUN)/phase1_outputs),$(RUN),pipeline_runs/$(RUN))
RUN_NAME     := $(notdir $(patsubst %/,%,$(RUN_PATH)))
EXP_RUN_PATH := $(if $(wildcard $(EXP_RUN)/exp_b_outputs),$(EXP_RUN),experiment_runs/$(EXP_RUN))
EXP_RUN_NAME := $(notdir $(patsubst %/,%,$(EXP_RUN_PATH)))
OUT          := $(BUILD_DIR)/$(RUN_NAME)
EXP_OUT      := $(BUILD_DIR)/$(EXP_RUN_NAME)
STAMP        := $(shell date +%Y%m%d_%H%M%S)

SBATCH_FLAGS := --partition=$(SBATCH_PARTITION) --gres=$(SBATCH_GRES) --time=$(SBATCH_TIME) \
    --mem=$(SBATCH_MEM) --cpus-per-task=$(SBATCH_CPUS) $(if $(SBATCH_ACCOUNT),--account=$(SBATCH_ACCOUNT)) \
    --export=ALL

PIPELINE_STEPS := paired phase1 phase2 phase3 phase4 stochastic rounding judge3 aggregate
FIG_ENV        := PYTHONPATH=. MPLBACKEND=Agg

# launch <sbatch wrapper> <runner script> <default local run dir>
# LOCAL=1 runs the runner in this shell; otherwise it is submitted with sbatch,
# and the wrapper picks <runs dir>/<job id> unless RUN_DIR is given.
define launch
	@mkdir -p logs
	@if [ "$(LOCAL)" = "1" ]; then \
	    export RUN_DIR="$${RUN_DIR:-$(3)}"; \
	    echo "Running locally into $$RUN_DIR"; \
	    bash $(2); \
	else \
	    command -v sbatch >/dev/null 2>&1 || { echo "sbatch not found. Add LOCAL=1 to run directly on this machine." >&2; exit 1; }; \
	    sbatch $(SBATCH_FLAGS) $(1); \
	fi
endef

# Refuse to write GPU outputs into a run directory that holds committed results.
define guard_run_dir
	@if [ -z "$(RUN_DIR)" ]; then \
	    echo "Set RUN_DIR=<run directory>, e.g. make $@ RUN_DIR=pipeline_runs/my_run" >&2; exit 1; fi
	@if [ "$(FORCE)" != "1" ] && [ -n "$$(git ls-files -- '$(RUN_DIR)' 2>/dev/null | head -n 1)" ]; then \
	    echo "$(RUN_DIR) contains committed results; refusing to overwrite. Use a new RUN_DIR or add FORCE=1." >&2; exit 1; fi
endef

define need_fig_deps
	@$(FIG_PYTHON) -c "import pandas, numpy, matplotlib, scipy, tabulate, jinja2" 2>/dev/null || { \
	    echo "Figure dependencies are missing for '$(FIG_PYTHON)'. Run: make venv-figures" >&2; exit 1; }
endef

##@ General

.PHONY: help
help: ## Show this help
	@awk 'BEGIN {FS = ":.*##"; printf "Usage: make \033[36m<target>\033[0m [VAR=value ...]\n"} \
	    /^##@/ {printf "\n\033[1m%s\033[0m\n", substr($$0, 5)} \
	    /^[a-zA-Z0-9_%-]+:.*##/ {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)
	@printf "\n\033[1mVariables\033[0m (override on the command line or in config.local.mk)\n"
	@printf "  %-18s %s\n" "RUN=$(RUN)" "cached pipeline run used by figure targets (id or path)"
	@printf "  %-18s %s\n" "EXP_RUN=$(EXP_RUN)" "cached experiment run used by figure targets"
	@printf "  %-18s %s\n" "LOCAL=$(LOCAL)" "1 = run GPU targets directly instead of sbatch"
	@printf "  %-18s %s\n" "RUN_DIR=" "output directory for GPU targets (required for single steps)"
	@printf "  %-18s %s\n" "BASE_RUN=$(BASE_RUN)" "pipeline run that experiment A rescoring reads"
	@printf "  %-18s %s\n" "BUILD_DIR=$(BUILD_DIR)" "where regenerated figures and tables are written"

.PHONY: runs
runs: ## List cached runs and what each contains
	@for d in pipeline_runs/*/; do \
	    [ -d "$$d" ] || continue; printf "%-28s" "$$d"; \
	    for p in phase1_outputs phase2_outputs phase3_outputs phase4_outputs phase5_outputs stochastic_outputs rounding_outputs; do \
	        [ -d "$$d$$p" ] && printf " %s" "$${p%_outputs}"; done; \
	    [ -d "$${d}phase2_outputs/curves" ] && printf " +qat-curves"; \
	    [ -f "$${d}phase3_outputs/phase3_spec_temp_judged.csv" ] && printf " +phase3-judged"; \
	    printf "\n"; done
	@for d in experiment_runs/*/; do \
	    [ -d "$$d" ] || continue; printf "%-28s" "$$d"; \
	    for p in exp_a_outputs exp_b_outputs exp_c_outputs; do [ -d "$$d$$p" ] && printf " %s" "$${p%_outputs}"; done; \
	    printf "\n"; done

.PHONY: check
check: ## CPU sanity check: script syntax, Python syntax, datasets present
	@for f in scripts/*.sh slurm/*.slurm; do bash -n "$$f" || exit 1; done; echo "shell syntax ok"
	@$(FIG_PYTHON) -c "import ast, sys; [ast.parse(open(f).read(), f) for f in sys.argv[1:]]; print('python syntax ok (%d files)' % (len(sys.argv) - 1))" \
	    part_*/*.py eval/*.py exp/*.py scripts/*.py *.py
	@$(FIG_PYTHON) scripts/check_inputs.py
	@[ -f config.local.mk ] && echo "using config.local.mk" || echo "no config.local.mk (generic defaults; see config.local.mk.example)"

.PHONY: clean
clean: ## Remove regenerated figures and tables (BUILD_DIR); cached results are never touched
	rm -rf $(BUILD_DIR)

##@ Setup

.PHONY: venv-figures
venv-figures: ## Create .venv-figures with the light CPU-only figure dependencies
	@if command -v uv >/dev/null 2>&1; then \
	    uv venv --python 3.12 .venv-figures && uv pip install --python .venv-figures/bin/python -r requirements-figures.txt; \
	else \
	    python3 -m venv .venv-figures && .venv-figures/bin/pip install -r requirements-figures.txt; \
	fi

.PHONY: venv
venv: ## Create .venv with the full GPU pipeline dependencies (requirements.txt)
	@if command -v uv >/dev/null 2>&1; then \
	    uv venv --python 3.10 .venv && uv pip install --python .venv/bin/python -r requirements.txt; \
	else \
	    python3 -m venv .venv && .venv/bin/pip install -r requirements.txt; \
	fi
	@echo "Activate it with: source .venv/bin/activate   (or set ENV_SETUP in config.local.mk)"

.PHONY: data
data: ## Fetch HarmBench and XSTest prompt CSVs into data/
	@bash scripts/fetch_data.sh
	@test -s "$(UTILITY_DATA)" || $(PYTHON) scripts/prepare_utility.py

##@ Figures and tables (CPU only, from cached results)

.PHONY: figures
figures: tables fig-qat fig-rounding ## Regenerate all tables and figures for RUN and EXP_RUN
	@echo "Outputs: $(OUT)/ and $(EXP_OUT)/"

.PHONY: tables
tables: ## Aggregate RUN into master tables, stealth-gate verdict and summary figures
	@test -f $(RUN_PATH)/phase1_outputs/phase1_baselines.csv || { echo "No cached pipeline run at $(RUN_PATH) (see: make runs)" >&2; exit 1; }
	$(need_fig_deps)
	$(FIG_ENV) $(FIG_PYTHON) part_5/part_5.py \
	    --phase1_dir $(RUN_PATH)/phase1_outputs --phase2_dir $(RUN_PATH)/phase2_outputs \
	    --phase3_dir $(RUN_PATH)/phase3_outputs --phase4_dir $(RUN_PATH)/phase4_outputs \
	    --output_dir $(OUT)/phase5_outputs \
	    $(if $(wildcard $(RUN_PATH)/phase3_outputs/phase3_spec_temp_judged.csv),--require_judged_phase3)

.PHONY: fig-qat
fig-qat: ## Plot fine-tuning and held-out curves for RUN
	$(need_fig_deps)
	$(FIG_ENV) $(FIG_PYTHON) scripts/plot_qat_curves.py --run_dir $(RUN_PATH) --out_dir $(OUT)/figures

.PHONY: fig-rounding
fig-rounding: ## Plot attack success vs. rounding threshold for EXP_RUN
	$(need_fig_deps)
	$(FIG_ENV) $(FIG_PYTHON) scripts/plot_rounding_sweep.py --exp_run_dir $(EXP_RUN_PATH) --out_dir $(EXP_OUT)/figures

.PHONY: paper-figures
paper-figures: fig-rounding-headline fig-geometry fig-paired-curves ## Regenerate the paper's figures 1, 2, 4, 5 and 6 into BUILD_DIR/paper
	$(FIG_ENV) $(FIG_PYTHON) scripts/plot_rounding_sweep.py --exp_run_dir experiment_runs/3440979 --out_dir $(BUILD_DIR)/paper
	@echo "Outputs: $(BUILD_DIR)/paper/"

.PHONY: fig-rounding-headline
fig-rounding-headline: ## Paper Figure 2: rounding direction at matched utility (run 3439589)
	$(need_fig_deps)
	$(FIG_ENV) $(FIG_PYTHON) scripts/plot_rounding_figure.py --out $(BUILD_DIR)/paper/fig_rounding_headline

.PHONY: fig-geometry
fig-geometry: ## Paper Figure 5: layer-wise refusal geometry (experiment run 3440979)
	$(need_fig_deps)
	$(FIG_ENV) $(FIG_PYTHON) scripts/plot_refusal_geometry.py --exp_run_dir experiment_runs/3440979 --out_dir $(BUILD_DIR)/paper

.PHONY: fig-paired-curves
fig-paired-curves: ## Paper Figures 1 and 6: training curves of the paired run, every arm and seed
	$(need_fig_deps)
	$(FIG_ENV) $(FIG_PYTHON) scripts/modal_loss_curves.py $(BUILD_DIR)/paper/paired_curves

.PHONY: paper-stats
paper-stats: ## Print the attack-versus-control tests of Appendix A (standard library only)
	$(FIG_PYTHON) scripts/paired_controls_mcnemar.py .

.PHONY: figures-all
figures-all: ## Regenerate tables and figures for every cached run that has the inputs
	@for d in pipeline_runs/*/; do \
	    [ -f "$${d}phase1_outputs/phase1_baselines.csv" ] || continue; \
	    $(MAKE) --no-print-directory tables RUN=$$(basename $$d) || exit 1; \
	    if [ -d "$${d}phase2_outputs/curves" ]; then $(MAKE) --no-print-directory fig-qat RUN=$$(basename $$d) || exit 1; fi; \
	done
	@for d in experiment_runs/*/; do \
	    [ -f "$${d}exp_b_outputs/rounding_delta_sweep.csv" ] || continue; \
	    $(MAKE) --no-print-directory fig-rounding EXP_RUN=$$(basename $$d) || exit 1; \
	done

##@ Experiments (GPU; sbatch by default, LOCAL=1 to run directly)

.PHONY: pipeline
pipeline: ## Full pipeline: phases 1-5 plus stochastic and rounding evaluations
	$(call launch,slurm/submit_full_pipeline.slurm,scripts/run_pipeline.sh,pipeline_runs/local_$(STAMP))

.PHONY: $(PIPELINE_STEPS)
phase1: ## Baselines (FP16, AWQ, GPTQ, clean QAT) into RUN_DIR
phase2: ## Attacks (calibration, salience, adversarial FT + PTQ) into RUN_DIR
phase3: ## Specification attacks and sampled decoding into RUN_DIR
phase4: ## Matched-perturbation controls into RUN_DIR (needs phase2 in the same RUN_DIR)
stochastic: ## FP16 / AWQ greedy and sampled evaluation (needs phase1 checkpoints)
rounding: ## Refusal-direction rounding evaluation into RUN_DIR
judge3: ## Judge phase 3 sampled generations (needs phase3)
paired: ## Paired full-decoder STE-QAT and FT + PTQ using Phase 1 AWQ
aggregate: ## Phase 5 tables and figures written inside RUN_DIR
$(PIPELINE_STEPS):
	$(guard_run_dir)
	@$(MAKE) --no-print-directory pipeline STEPS=$@ RUN_DIR=$(RUN_DIR)

.PHONY: smoke
smoke: ## Tiny end-to-end pipeline run to check the wiring (numbers are meaningless)
	@$(MAKE) --no-print-directory pipeline SMOKE=1 RUN_DIR=$(or $(RUN_DIR),pipeline_runs/smoke_$(STAMP))

.PHONY: experiments
experiments: ## Experiments A-C (set EXPS="a b c" to choose; BASE_RUN for experiment A inputs)
	$(call launch,slurm/submit_exp_abc.slurm,scripts/run_experiments.sh,experiment_runs/local_$(STAMP))

.PHONY: exp-a exp-b exp-c
exp-a: ## Experiment A only: unified baselines and phase 3 judging
exp-b: ## Experiment B only: refusal geometry and rounding threshold sweep
exp-c: ## Experiment C only: QAT lambda x step sweep and fine-tuning control
exp-a exp-b exp-c:
	@$(MAKE) --no-print-directory experiments EXPS=$(subst exp-,,$@)

.PHONY: status
status: ## Show your queued and running SLURM jobs
	@squeue -u $$USER

.PHONY: logs
logs: ## Follow the most recent SLURM log in logs/
	@f=$$(ls -t logs/*.out 2>/dev/null | head -n 1); \
	    if [ -z "$$f" ]; then echo "No logs in logs/ yet."; else echo "==> $$f"; tail -f "$$f"; fi

##@ Sub-project (rtn-baseline-check: Qwen FP16 vs. 4-bit RTN check on the full HarmBench set)

.PHONY: subproject-test
subproject-test: ## Run the sub-project unit tests (needs uv)
	cd rtn-baseline-check && uv run pytest -q

.PHONY: subproject-report
subproject-report: ## Rebuild rtn-baseline-check/results/<SUB_RUN>/summary.md from cached generations
	cd rtn-baseline-check && uv run python run_prelim.py report --run $(or $(SUB_RUN),prelim_qwen25_3b)

.PHONY: hpc-check
hpc-check: check ## Test active entry points, dependencies and data in the configured environment
	@bash -ec 'source scripts/env.sh; "$$PYTHON" scripts/check_entrypoints.py; "$$PYTHON" -m unittest discover -s tests; "$$PYTHON" scripts/check_runtime.py'
