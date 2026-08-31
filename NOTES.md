# Notes / Reminders

## Future: DeepSeek V4 efficiency techniques

**Reminder (user request):** once the pretraining phase works and is verified,
look into incorporating efficiency techniques from the **DeepSeek V4 technical
report** into this model — e.g., its attention redesign for very long contexts.

- [DeepSeek V4 Technical Report](https://deepseekv4.space/blog/deepseek-v4-technical-report)
- [Serving DeepSeek-V4: why million-token context is an inference systems problem (Together AI)](https://www.together.ai/blog/serving-deepseek-v4-why-million-token-context-is-an-inference-systems-problem)
- [deepseek-ai/DeepSeek-V4-Pro on Hugging Face](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro)

Candidates to evaluate (verify against the actual report before adopting):
MLA-style latent attention, sparse attention for long context, and any
architecture simplifications that cut compute per token. Keep the from-scratch
spirit: understand, then implement ourselves.

## Future: Kimi "Attention Residuals"

**Reminder (user request):** also evaluate the **Attention Residuals** idea
from Moonshot AI (Kimi): a residual connection tied to the attention
mechanism ("selective memory") that reportedly improves compute efficiency
~1.25x and training efficiency ~25% with <2% inference-latency increase.

- [Attention Residuals (arXiv 2603.15031)](https://arxiv.org/abs/2603.15031)
- [Explainers: Tencent Cloud / Zhihu write-ups on Attention Residuals](https://cloud.tencent.com.cn/developer/article/2680480)

Verify against the paper before adopting; natural fit after the model is
working (same review point as the DeepSeek V4 items).

## Future: H-Neurons (hallucination-associated neurons)

**Reminder (user request):** also look into **H-Neurons** — the finding that a
tiny subset (~0.1%) of an LLM's neurons are associated with hallucinations,
and that ablating them reduces hallucination. Relevant for the post-training /
analysis phase (e.g., inspecting and abating neurons in our fine-tuned model).

- [H-Neurons: On the Existence, Impact, and Origin of Hallucination-Associated Neurons in LLMs (arXiv 2512.01797)](https://arxiv.org/abs/2512.01797)
- [HF paper page](https://huggingface.co/papers/2512.01797)

Verify against the paper before adopting.
