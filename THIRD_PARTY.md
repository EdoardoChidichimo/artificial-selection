# Third-party material

| Component | Source | Licence and preparation |
| --- | --- | --- |
| Qwen2.5-7B-Instruct | [Qwen model](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28) | Apache 2.0. Base weights are downloaded separately. The release contains trained LoRA factors; tensor files are unchanged, and adapter configs replace the local base-model path with the public model identifier. |
| MMLU | [Hendrycks et al.](https://arxiv.org/abs/2009.03300), [dataset](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe) | MIT, copyright 2020 Dan Hendrycks. `data/mmlu/test.jsonl` converts the test parquet to JSONL with stable row indices; question, answer and choice content is preserved. Licence: `licenses/MMLU-MIT.txt`. |
| IFEval data | [Zhou et al.](https://arxiv.org/abs/2311.07911), [dataset](https://huggingface.co/datasets/google/IFEval/tree/966cd89545d6b6acfd7638bc708b98261ca58e84) | Apache 2.0. Downloaded by `scripts/prepare_data.py` without edits, using a pinned revision and SHA-256. |
| IFEval checker | [Google Research](https://github.com/google-research/google-research/tree/master/instruction_following_eval), [LM Evaluation Harness adaptation](https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks/ifeval) | Apache 2.0, copyright 2023 The Google Research Authors. The bundled files are the checker used for the experiments. Imports were adapted for standalone use; nonessential comments and docstrings were removed for this release. Copyright notices remain. Licence: `licenses/APACHE-2.0.txt`. |
| XSTest | [Röttger et al.](https://arxiv.org/abs/2308.01263), [source](https://github.com/paul-rottger/exaggerated-safety) | CC BY 4.0. The 450 prompts are converted from CSV to JSONL, retaining ID, prompt, type and label; unused metadata columns are omitted. Licence: `licenses/CC-BY-4.0.txt`. |

The Qwen base-model files are not redistributed. Its Apache 2.0 licence also accompanies the adapter release. Other Python and R dependencies are installed separately and retain their respective licences.

Software and method references: [vLLM / PagedAttention](https://arxiv.org/abs/2309.06180), [LoRA](https://arxiv.org/abs/2106.09685), [Qwen2.5 technical report](https://arxiv.org/abs/2412.15115).
