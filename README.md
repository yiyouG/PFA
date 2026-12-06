# Prompt, Filter, and Adapt: Observation Expansion for Underwater Fine-Grained Long-Tailed Recognition

**Official implementation · AAAI 2027**  
[简体中文](README_zh-CN.md)

Yiyou Gao¹, Weihao Bo¹, Yanpeng Sun², Zeren Sun¹, Yazhou Yao¹, Zechao Li¹  
¹ Nanjing University of Science and Technology · ² Singapore University of Technology and Design


## Overview

Prompt, Filter, and Adapt (PFA) expands the observations available for underwater long-tailed recognition. Reference-guided image-to-video generation combines fine-grained appearance attributes with underwater-aware prompts; the final video frame is used as a synthetic image. A two-stage classifier then learns from real and dynamically filtered synthetic samples, using confidence-based real-sample weighting and normalized adaptive maximum mean discrepancy (NAMMD) alignment.

![PFA framework](assets/pfa-framework.png)


## Results

Paper-reported accuracy (%):

| Dataset | Setting | Macro | Many | Medium | Few |
| --- | --- | ---: | ---: | ---: | ---: |
| AQU20 | PFA, real + synthetic | 91.28 | 93.30 | 95.74 | 85.07 |
| WildFish | PFA, real + synthetic | 84.07 | 89.18 | 84.78 | 78.52 |

## Installation

```bash
pip install -r requirements.txt
```


## Datasets


- **AQU20 (AQUA20):** [official dataset](https://huggingface.co/datasets/taufiktrf/AQUA20). Fuad, Ahmed, and Ivan, “AQUA20: A Benchmark Dataset for Underwater Species Classification under Challenging Conditions,” *Arabian Journal for Science and Engineering*, 2026. [DOI](https://doi.org/10.1007/s13369-026-11231-z).
- **WildFish:** [official repository and download information](https://github.com/PeiqinZhuang/WildFish). Zhuang, Wang, and Qiao, “WildFish: A Large Benchmark for Fish Recognition in the Wild,” *ACM Multimedia*, 2018. [DOI](https://doi.org/10.1145/3240508.3240616).


## Usage


### 1. Observation Expansion

The included workflow generates WildFish videos using an external Wan2.2 checkout and extracts the final frames:

```bash
export WILDFISH_ROOT="/path/to/WildFish"
export WAN_ROOT="/path/to/Wan2.2"
export WAN_CKPT_DIR="/path/to/Wan2.2/checkpoint"
export SYNTH_OUTPUT_ROOT="/path/to/pfa_outputs/synthesis/wildfish"

bash scripts/generate_videos.sh
bash scripts/extract_last_frames.sh
```



### 2. Model Training

For AQU20:

```bash
export OUTPUT_ROOT="/path/to/pfa_outputs"
export AQU_TRAIN_DIR="/path/to/aqu20/train"
export AQU_VAL_DIR="/path/to/aqu20/validation"
export AQU_TEST_DIR="/path/to/aqu20/test"
export AQU_SYNTH_ROOT="/path/to/aqu20/synthetic"
bash scripts/train_aqu20.sh
```

For WildFish:

```bash
export OUTPUT_ROOT="/path/to/pfa_outputs"
export WILDFISH_ROOT="/path/to/WildFish"
export WILDFISH_SYNTH_ROOT="/path/to/wildfish/synthetic"
export WILDFISH_CACHE_DIR="/path/to/disposable/wildfish_cache"
bash scripts/train_wildfish.sh
```


### 3. Evaluation

With the paths above configured and a trained checkpoint available:

```bash
bash scripts/test_aqu20.sh
bash scripts/test_wildfish.sh
```


## Citation


```bibtex
@inproceedings{gao2027pfa,
  title  = {Prompt, Filter, and Adapt: Observation Expansion for Underwater Fine-Grained Long-Tailed Recognition},
  author = {Gao, Yiyou and Bo, Weihao and Sun, Yanpeng and Sun, Zeren and Yao, Yazhou and Li, Zechao},
  booktitle = {AAAI Conference on Artificial Intelligence},
  year = {2027}
}
```

