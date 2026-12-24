# MahaGen: Generative Molecular Design via Multi-Objective RL and VGAE Gating

MahaGen began with a plot I kept looking for in the literature. For a representative sample of generated molecules, I wanted to see predicted property values on one axis and values calculated using density functional theory (DFT) on the other. **Would the highest-scoring candidates still fall close to the diagonal?** That question led me to explore whether guiding the search toward regions of chemical space well represented in the training data could make molecular optimization more reliable. I hope more researchers will share these parity plots, including the points far from the diagonal, and make reliability a central measure of progress in generative molecular design.

This repository contains the official implementation of our framework for targeted molecular design. It leverages a Stack-Augmented RNN sequence generator (operating on SELFIES) fine-tuned via Multi-Objective Reinforcement Learning (RL). To ensure chemical validity and adherence to the target chemical space, the RL agent is constrained by a Variational Graph Autoencoder (VGAE) acting as a latent-space gatekeeper.

## 📄 Paper and Citation

**[MahaGen: The Framework of Trust-Region Exploration with Mahalanobis Distance for Generative Molecular Design](https://pubs.acs.org/jaaucr/article/doi/10.1021/jacsau.6c01642/5499777/MahaGen-The-Framework-of-Trust-Region-Exploration)**

Xuewei Hao and Youyong Li · *JACS Au* (2026; published online December 24, 2026) · DOI: [10.1021/jacsau.6c01642](https://doi.org/10.1021/jacsau.6c01642)

If you use MahaGen in your research or build upon it, please cite the original paper. Citation metadata is available in [CITATION.cff](CITATION.cff).

```bibtex
@article{Hao_MahaGen,
  author  = {Hao, Xuewei and Li, Youyong},
  title   = {{MahaGen}: The Framework of Trust-Region Exploration with Mahalanobis Distance for Generative Molecular Design},
  journal = {JACS Au},
  year    = {2026},
  doi     = {10.1021/jacsau.6c01642}
}
```

## 📜 License

MahaGen's original contributions are released under the [MahaGen Noncommercial Research License v1.0](LICENSE). Academic and noncommercial research, educational use, modification, and redistribution are welcome under the license terms. **Commercial use, including commercial use of modified versions, requires prior written permission from Xuewei Hao and any other applicable rights holders.** For commercial licensing inquiries, please [contact the project through GitHub Issues](https://github.com/nanoparticals/MahaGen/issues).

Please retain the original notices and cite the paper in publications and other public research outputs. Third-party materials remain under their own licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

# 🌟 Key Features
Robust Representation: Utilizes SELFIES for 100% chemically valid sequence generation.

VGAE Latent Regularization: Prevents the RL agent from exploiting the reward function by constraining generation to a learned latent space (using Mahalanobis/Euclidean distance thresholds).

Multi-Objective Optimization: Integrates Chemprop predictors natively into the reward function to simultaneously optimize for multiple properties (e.g., dipole moment mu, HOMO-LUMO gap, heat capacity cv, and TPSA).

Teacher Forcing & "Pulse" Injection: Supports injecting known high-performing sequences (teacher pool) during RL training to stabilize policy gradients.

Comprehensive Penalties: Built-in penalty systems for sequence length, heavy atom counts, and duplication (with LRU caching) to encourage diverse and compact generation.

# 📂 Repository Structure
train_rl_multiobj.py: The core Multi-Objective RL training loop using Policy Gradient. Handles soft/hard VGAE gating, Chemprop reward integration, and sequence sampling.

reinforcement.py: Implements the ReLeaSE-style policy gradient logic for the sequence generator.

reward_multiobjective.py: Complex reward calculator handling property scoring, Z-score normalization, duplication penalties, and structural heuristics.

stackRNN.py: The sequence generator architecture (GRU/LSTM with optional Stack augmentation and Z-conditioning).

train_vgae_ref2.py / vgae_prior_GAT.py: Scripts to train the Variational Graph Autoencoder and utilize it as a prior/scorer during RL.

gpu_*.sh: Sample SLURM batch scripts for running the pipeline (training predictors, pre-training generators, RL fine-tuning, and plotting).

# ⚙️ Installation
We recommend using Conda to manage your environment:

conda create -n generate310 python=3.10
conda activate generate310

# Install PyTorch (adjust CUDA version as needed)
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia

pip install rdkit selfies chemprop numpy pandas tqdm joblib

# 🚀 Usage Pipeline
The generative pipeline operates in sequential stages. Sample SLURM scripts are provided for each step.

1. Train the Property Predictor (Chemprop)
Train a directed-message passing neural network to predict your target properties.

sbatch gpu_chemprop.sh

2. Train the VGAE Prior
Learn the latent space of your training dataset to act as a regularization gate.

sbatch gpu_vgae_and_z.sh

3. Pre-train the Sequence Generator
Train the base RNN model via supervised learning on your valid SELFIES dataset.

sbatch gpu_gen_condition_origin.sh

4. Multi-Objective RL Fine-Tuning
Fine-tune the generator to maximize property rewards while staying within the VGAE latent boundaries.

sbatch gpu_rl_vgae_soft_congen.sh
Note: `--vgae-gate off` disables hard OOD rejection during reward evaluation. In this mode, molecules outside the VGAE latent boundary are still evaluated by the property predictors and receive continuous rewards instead of being zeroed out or assigned a fixed rejection penalty. This setting is recommended for smoother RL optimization. The VGAE can still contribute a soft latent-space regularization term when `--vgae-weight` is greater than zero. Sampling-time hard gating is controlled separately by `--sample-hard-gate`; use `--vgae-gate threshold:<value>` only when hard rejection is also desired during reward evaluation. Predictor weights (`--weights`) and duplication penalties can likewise be adjusted directly in the shell script.

5. Analysis and Plotting
Generate paper-ready figures, radar charts, and chemical space visualizations (t-SNE/UMAP).

sbatch gpu_aizynth_3.sh

# 🤝 Contributing and Future Innovations
This repository is intended to serve as a foundational framework for generative molecular design. We strongly encourage the computational chemistry and machine learning communities to build upon this work.

Whether you want to propose algorithmic improvements to the VGAE gating mechanism, design novel multi-objective reward functions, or adapt the pipeline to entirely new chemical domains beyond electrolytes, organic photovoltaics, and energetic materials—your innovations are highly welcome!


If you have an idea, find a bug, or want to contribute a new feature, please feel free to open an issue for discussion or submit a pull request.


