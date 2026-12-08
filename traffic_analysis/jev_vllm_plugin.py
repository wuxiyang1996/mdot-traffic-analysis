"""Local vLLM 0.25.1 compatibility: expose Qwen3.5's existing LM-head LoRA path.

The multimodal model already has language_model.lm_head (ParallelLMHead), and
vLLM already wraps nested LM heads with LogitsProcessorWithLoRA. Its empty
embedding_modules declaration prevents that path from being selected. JEV's
trained output head must be loaded, not discarded. No weights or shared package
files are modified here. vLLM general plugins run in API and worker processes.
"""
from importlib.metadata import version


def register():
    if version('vllm') != '0.25.1':
        raise RuntimeError('Revalidate the JEV LM-head compatibility plugin for this vLLM version')
    from vllm.model_executor.models.qwen3_5 import (
        Qwen3_5ForCausalLMBase, Qwen3_5ForConditionalGeneration,
    )
    for model in (Qwen3_5ForCausalLMBase, Qwen3_5ForConditionalGeneration):
        model.embedding_modules = {**model.embedding_modules, 'lm_head': 'output_embeddings'}


if __name__ == '__main__':
    # Register this source module as a local general plugin without changing the
    # shared vLLM install. Run with .venv-jev/bin/python.
    import sysconfig
    from pathlib import Path
    site = Path(sysconfig.get_path('purelib'))
    (site / 'mdot_jev_plugin.pth').write_text(str(Path(__file__).resolve().parent) + '\n')
    info = site / 'mdot_jev_compat-0.1.dist-info'
    info.mkdir(exist_ok=True)
    (info / 'METADATA').write_text('Metadata-Version: 2.1\nName: mdot-jev-compat\nVersion: 0.1\n')
    (info / 'entry_points.txt').write_text('[vllm.general_plugins]\nmdot_jev_compat = jev_vllm_plugin:register\n')
    print('Registered local JEV compatibility plugin:', info)
