# AI and Machine Learning

Machine learning from PyTorch and classical methods through transformers, pretraining, post-training, reinforcement learning, evaluation, agents, interpretability and safety. The sources are courses from Stanford, Berkeley, MIT and DeepMind, with the key papers. Each module runs lectures → readings → notes → code.

## Curriculum

| # | Module | Source | Topics |
|---|---|---|---|
| 00 | [PyTorch fundamentals](00-pytorch-fundamentals/) | [PyTorch tutorials (Patrick Loeber)](https://www.youtube.com/playlist?list=PLqnslRFeH2UrcDBWF5mfPGpqQDSta6VK4): 7 selected lectures | Tensors and autograd, nn.Module, Training loops, DataLoader, GPU training |
| 01 | [Classical ML in depth](01-classical-ml/) | [Stanford CS229, Autumn 2018 (Andrew Ng)](https://www.youtube.com/playlist?list=PLoROMvodv4rMiGQp3WXShtMGgzqpfVfbU): lectures 3–10, 14<br>[StatQuest, Machine Learning playlist](https://www.youtube.com/playlist?list=PLblh5JKOoLUICTaGLRoHQDuF_7q2GfuJF): 7 selected lectures | Bias-variance trade-off, Regularization (L1, L2, elastic net), Cross-validation and leakage, Generalized linear models, SVMs and kernels, Trees, bagging, random forests, Gradient boosting and XGBoost, EM and mixture models, PCA and SVD, Metrics: ROC, PR, calibration, Class imbalance |
| 02 | [Time series and non-stationary data](02-time-series/) | [MIT 18.S096 Topics in Mathematics with Applications in Finance (Fall 2013)](https://ocw.mit.edu/courses/18-s096-topics-in-mathematics-with-applications-in-finance-fall-2013/video_galleries/video-lectures/): lectures 5, 6, 8, 9, 11, 12, 15, 17<br>[Forecasting: Principles and Practice, 3rd ed. (Hyndman and Athanasopoulos, free): the forecaster's toolbox](https://otexts.com/fpp3/)<br>[scikit-learn user guide: cross-validation of time series data](https://scikit-learn.org/stable/modules/cross_validation.html) | Stationarity and differencing, Autocorrelation, ARIMA, Volatility clustering, Factor models as PCA, Time series cross-validation, Leakage and look-ahead bias, Regime shifts |
| 03 | [Language modeling theory](03-language-modeling/) | [Stanford CS224N, Spring 2024](https://www.youtube.com/playlist?list=PLoROMvodv4rOaMFbaqxPDoLWjDaRAdP9D): lectures 2, 5, 6 | n-gram models and smoothing, Entropy and perplexity, Neural LMs, Tokenization, Attention |
| 04 | [Training dynamics and research craft](04-training-dynamics/) | [Stanford CS229, Autumn 2018](https://www.youtube.com/playlist?list=PLoROMvodv4rMiGQp3WXShtMGgzqpfVfbU): lecture 13<br>[Karpathy, A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/)<br>[Google, Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook)<br>[Distill: Why Momentum Really Works](https://distill.pub/2017/momentum/)<br>[Adam (Kingma and Ba)](https://arxiv.org/abs/1412.6980)<br>[AdamW: Decoupled Weight Decay (Loshchilov and Hutter)](https://arxiv.org/abs/1711.05101) | Overfit-one-batch debugging, Baselines that are hard to beat, Ablations, Hyperparameter sweeps on a budget, Loss spikes and instability, Initialization and normalization, Double descent, Momentum, Adam and AdamW, Warmup, schedules and clipping |
| 05 | [Transformers and LLM architecture](05-transformers/) | [Karpathy, Deep Dive into LLMs like ChatGPT](https://www.youtube.com/watch?v=7xTGNNLPyMI): whole video, in one or two sittings<br>[3Blue1Brown, Neural Networks](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi): chapters 5–7<br>[Stanford CS224N, Spring 2024](https://www.youtube.com/playlist?list=PLoROMvodv4rOaMFbaqxPDoLWjDaRAdP9D): lecture 8<br>[Stanford CS336, Spring 2026](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV): lectures 1, 3, 4 | Attention, Multi-head attention, Positional encodings, Pre-norm, GQA and MLA, Mixture of experts, Decoding |
| 06 | [Pretraining, data and scaling](06-pretraining-and-scaling/) | [Stanford CS336, Spring 2026](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV): lectures 9, 11, 13, 14<br>[Hugging Face, FineWeb: decanting the web](https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1) | Data pipelines and filtering, Deduplication, Scaling laws, Compute-optimal training, μP |
| 07 | [The Hugging Face stack and encoder models](07-huggingface-and-encoders/) | [Hugging Face LLM Course](https://huggingface.co/learn/llm-course/chapter1/1): chapters 1–6 | AutoModel and AutoTokenizer, datasets, Trainer and accelerate, The Hub, Encoders vs decoders, Embeddings |
| 08 | [Post-training I: SFT, LoRA, RLHF, DPO](08-post-training/) | [Stanford CS336, Spring 2026](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV): lecture 15<br>[Stanford CS224R, Spring 2025](https://cs224r.stanford.edu/spring_2025): RL for LLMs: preference optimization (Archit Sharma)<br>[DeepLearning.AI, Fine-tuning and RL for LLMs (Sharon Zhou)](https://www.deeplearning.ai/courses/fine-tuning-and-reinforcement-learning-for-llms-intro-to-post-training): modules 2–4<br>[LoRA (Hu et al.)](https://arxiv.org/abs/2106.09685) | SFT and chat templates, LoRA and QLoRA, Rejection sampling fine-tuning, Distillation, Reward models, RLHF, DPO |
| 09 | [RL foundations](09-rl-foundations/) | [David Silver, UCL RL course (DeepMind)](https://www.youtube.com/watch?v=2pWv7GOvuf0): lectures 1–4, 7<br>[Stanford CS224R, Deep RL (Chelsea Finn), Spring 2025](https://cs224r.stanford.edu/spring_2025): lectures 1–6<br>[OpenAI Spinning Up, Part 3: intro to policy optimization](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html)<br>[PPO (Schulman et al.)](https://arxiv.org/abs/1707.06347) | MDPs and Bellman equations, TD learning, Policy gradients, Baselines and advantages, Actor-critic, PPO |
| 10 | [RL for reasoning: RLVR, GRPO, DAPO](10-rl-for-reasoning/) | [Stanford CS336, Spring 2026](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV): lecture 16<br>[Stanford CS224R, Spring 2025](https://cs224r.stanford.edu/spring_2025): lecture 10<br>[Berkeley Advanced LLM Agents, Spring 2025](https://rdi.berkeley.edu/adv-llm-agents/sp25): lecture 1 | Verifiable rewards, Group-relative advantages, KL control, Outcome vs process rewards, Length bias, Entropy collapse |
| 11 | [Evaluation science](11-evaluation/) | [Stanford CS336, Spring 2026](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV): lecture 12<br>[Stanford CS224N, Spring 2024](https://www.youtube.com/playlist?list=PLoROMvodv4rOaMFbaqxPDoLWjDaRAdP9D): lecture 11<br>[Berkeley Agentic AI, Fall 2025](https://rdi.berkeley.edu/agentic-ai/f25): Predictable noise in LLM evaluation (Sida Wang)<br>[Stanford CME 295, Autumn 2025](https://cme295.stanford.edu/syllabus/): lecture 8<br>[Hamel Husain, Your AI Product Needs Evals](https://hamel.dev/blog/posts/evals/) | Confidence intervals, Paired tests, Contamination, Prompt sensitivity, LLM-as-judge calibration, Benchmark design |
| 12 | [Agents from first principles](12-agents/) | [Berkeley LLM Agents, Fall 2024](https://rdi.berkeley.edu/llm-agents/f24): lectures 2, 3<br>[Stanford CME 295, Autumn 2025](https://cme295.stanford.edu/syllabus/): lecture 7<br>[Anthropic, Building effective agents](https://www.anthropic.com/research/building-effective-agents) | The agent loop, Tool calling, ReAct, Reflection, Plan-and-execute, Supervisor agents, Context management |
| 13 | [Agentic RL and environments](13-agentic-rl/) | [Berkeley Advanced LLM Agents, Spring 2025](https://rdi.berkeley.edu/adv-llm-agents/sp25): lectures 5, 6 | Environments, Deterministic graders, Multi-turn trajectory masking, Reward hacking, Patching graders |
| 14 | [Multimodal models](14-multimodal/) | [Stanford CS336, Spring 2026](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV): lecture 17<br>[ViT: An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929)<br>[CLIP](https://arxiv.org/abs/2103.00020) | Patch embeddings, Contrastive learning, Vision encoders + LLM, Multimodal instruction tuning |
| 15 | [Interpretability primer](15-interpretability/) | [Transformer Circuits: A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)<br>[Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html) | Residual stream, QK and OV circuits, Induction heads, Superposition, Probing |
| 16 | [Alignment and safety foundations](16-alignment-and-safety/) | [Berkeley, Understanding LLMs: Foundations and Safety (Spring 2024)](https://rdi.berkeley.edu/understanding_llms/s24): Risks and research directions (Dan Hendrycks)<br>[DeepMind, Specification gaming: the flip side of AI ingenuity](https://deepmind.google/discover/blog/specification-gaming-the-flip-side-of-ai-ingenuity/) | Specification gaming, Reward hacking, Goal misgeneralization, Scalable oversight, Constitutional AI |

## Repository layout

```
ML_TO_LLMs/
├── README.md
├── 00-pytorch-fundamentals/
├── 01-classical-ml/
├── 02-time-series/
├── 03-language-modeling/
├── 04-training-dynamics/
├── 05-transformers/
├── 06-pretraining-and-scaling/
├── 07-huggingface-and-encoders/
├── 08-post-training/
├── 09-rl-foundations/
├── 10-rl-for-reasoning/
├── 11-evaluation/
├── 12-agents/
├── 13-agentic-rl/
├── 14-multimodal/
├── 15-interpretability/
└── 16-alignment-and-safety/
```

Every module folder has the same shape:

```
<module>/
├── README.md
├── notes/
├── code/
└── materials/
```

- `notes/`: handwritten scans, plus `summary.md` with the key ideas in my own words
- `code/`: runnable implementations
- `materials/`: my own diagrams, cheat sheets and `links.md`

Module folders are named `NN-topic`; the number is the study order.

## References

Used alongside the main courses.

- [PyTorch: Learn the Basics](https://pytorch.org/tutorials/beginner/basics/intro.html)
- [An Introduction to Statistical Learning (James et al., free), chapters 5, 6 and 8](https://www.statlearning.com/)
- [Chip Huyen, Machine Learning Interviews (free book)](https://huyenchip.com/ml-interviews-book/)
- [Same book: time series regression and ARIMA models](https://otexts.com/fpp3/)
- [Jurafsky and Martin, Speech and Language Processing, ch. 3 (n-gram LMs)](https://web.stanford.edu/~jurafsky/slp3/)
- [Bengio et al. 2003, A Neural Probabilistic Language Model](https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf)
- [Deep Double Descent (Nakkiran et al.)](https://arxiv.org/abs/1912.02292)
- [Deep Learning (Goodfellow et al.), ch. 8: optimization](https://www.deeplearningbook.org/contents/optimization.html)
- [Sebastian Raschka, The Big LLM Architecture Comparison](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison)
- [μP: Tensor Programs V (Yang et al.)](https://arxiv.org/abs/2203.03466)
- [BERT (Devlin et al.)](https://arxiv.org/abs/1810.04805)
- [Sentence-BERT (Reimers and Gurevych)](https://arxiv.org/abs/1908.10084)
- [QLoRA (Dettmers et al.)](https://arxiv.org/abs/2305.14314)
- [Hugging Face, Illustrating RLHF](https://huggingface.co/blog/rlhf)
- [TRL documentation: SFTTrainer and DPOTrainer](https://huggingface.co/docs/trl/index)
- [Nathan Lambert, RLHF book](https://rlhfbook.com/)
- [TRL GRPO Trainer docs](https://huggingface.co/docs/trl/grpo_trainer)
- [Inspect (UK AISI) documentation](https://inspect.aisi.org.uk/)
- [EleutherAI lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)
- [Reflexion (Shinn et al.)](https://arxiv.org/abs/2303.11366)
- [Self-Refine (Madaan et al.)](https://arxiv.org/abs/2303.17651)
- [Inspect: agents and sandboxing](https://inspect.aisi.org.uk/)
- [LLaVA: Visual Instruction Tuning](https://arxiv.org/abs/2304.08485)
- [ARENA 3.0, chapter 1 (transformer interpretability)](https://github.com/callummcdougall/ARENA_3.0)
