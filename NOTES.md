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
