# RoboTron-Nav Training Data Generation

This repository is built upon [spoc-robot-training](https://github.com/allenai/spoc-robot-training) to construct training data for [RoboTron-Nav](https://github.com/EmbodiedAI-RoboTron/RoboTron-Nav).

## Overview

The purpose of this repository is to generate specialized training datasets for RoboTron-Nav, including:
- Navigation training data
- EQA (Embodied Question Answering) training data

## Prerequisites

### Environment Setup

Please refer to the original [spoc-robot-training](https://github.com/allenai/spoc-robot-training) repository for:
- Python environment configuration
- Dependencies installation
- System requirements

### Download Original Training Data

Follow the instructions in [spoc-robot-training](https://github.com/allenai/spoc-robot-training) to download the original training datasets.

## Usage

### Generate Navigation Training Data

To generate navigation training data, refer to `replay_type_1.py`:

```bash
python replay_type_1.py
```

See the script for detailed configuration and usage instructions.

### Generate EQA Training Data

To generate EQA training data, refer to `spoc_gpt4o_analysis.ipynb`. Open and run the Jupyter notebook for the step-by-step data generation process.

### Acknowledgments

This project is based on [spoc-robot-training](https://github.com/allenai/spoc-robot-training). We thank the original authors for their excellent work.

