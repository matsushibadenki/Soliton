"""Compare exact-prefix fallback with full Gemma prefill on one local worker."""
import argparse
import copy
import json
import os
import subprocess
import time
from pathlib import Path

from vllm_apple.benchmark_gpu_lock import BenchmarkGpuLock
from vllm_apple.mlx_semantic_state import MLXPromptCacheStateAdapter
from vllm_apple.process_memory import resident_bytes
from vllm_apple.semantic_cache import (
    SemanticAnchorCache,
    SemanticAnchorKind,
    semantic_prefix_boundaries,
)
from vllm_apple.semantic_state import SemanticStateCoordinator

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--model', required=True)
parser.add_argument('--output', required=True, type=Path)
parser.add_argument('--energy-probe', required=True, type=Path)
args = parser.parse_args()
if args.output.exists():
    parser.error('output must be new')

with BenchmarkGpuLock():
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache

    model, tokenizer = load(args.model)
    report = dict(rows=[], passed=False, scope='single worker, greedy arithmetic, exact-prefix snapshots',
                  energy_source='Darwin process ri_energy_nj, process accounting; device-wide energy coverage unverified')
    current = [None]

    def energy():
        return int(subprocess.check_output([str(args.energy_probe), str(os.getpid())]))

    def restore(snapshot):
        current[0] = copy.deepcopy(snapshot)
        return True

    adapter = MLXPromptCacheStateAdapter(lambda: copy.deepcopy(current[0]), restore,
        lambda snapshot: None, capacity_entries=2, capacity_bytes=1024**3)
    coordinator = SemanticStateCoordinator(adapter, SemanticAnchorCache(2, 1024**3))
    session = 'a' * 64
    prefix = ' '.join(f'Reference marker {i:04d}.' for i in range(128))
    for cycle in range(3):
        prompt = tokenizer.apply_chat_template([dict(role='user',
            content=prefix+' Ignore markers. What is 1+1? Reply only 2.')],
            tokenize=True, add_generation_prompt=True)
        tokens = tuple(prompt)
        short = len(tokens)//2
        positions = (short, len(tokens)-4)
        boundaries = semantic_prefix_boundaries(tokens, positions)
        current[0] = make_prompt_cache(model)
        mx.eval(model(mx.array([tokens[:short]]), cache=current[0]))
        coordinator.capture(session, boundaries[0][1], short, SemanticAnchorKind.TURN)
        mx.eval(model(mx.array([tokens[short:positions[1]]]), cache=current[0]))
        deep = coordinator.capture(session, boundaries[1][1], positions[1], SemanticAnchorKind.TURN)
        adapter.release_semantic_state(deep.state_handle)
        for mode in (('full', 'fallback') if cycle % 2 == 0 else ('fallback', 'full')):
            rss_before = resident_bytes(os.getpid())
            e0 = energy()
            started = time.perf_counter_ns()
            if mode == 'fallback':
                result = coordinator.restore_deepest(session, boundaries)
                assert result.reused and result.token_position == short
                cache = current[0]
                suffix = tokens[short:]
            else:
                cache = make_prompt_cache(model)
                suffix = tokens
            logits = model(mx.array([suffix]), cache=cache)
            mx.eval(logits)
            prefill_ms = (time.perf_counter_ns()-started)/1e6
            generated = []
            for _ in range(8):
                token = int(mx.argmax(logits[0, -1]).item())
                if token == tokenizer.eos_token_id:
                    break
                generated.append(token)
                logits = model(mx.array([[token]]), cache=cache)
                mx.eval(logits)
            joules = (energy()-e0)/1e9
            report['rows'].append(dict(cycle=cycle, mode=mode, prefill_ms=prefill_ms,
                output_tokens=generated, quality_passed=tokenizer.decode(generated, skip_special_tokens=True).strip()=='2',
                energy_joules=joules, joules_per_token=joules/len(generated) if generated else None,
                rss_before=rss_before, rss_after=resident_bytes(os.getpid()),
                allocator_active=mx.get_active_memory(), allocator_cache=mx.get_cache_memory(),
                reused_tokens=short if mode=='fallback' else 0))
            args.output.write_text(json.dumps(report, indent=2)+chr(10))
        coordinator.close()
    report['passed'] = all(r['quality_passed'] for r in report['rows']) and all(
        report['rows'][i]['output_tokens']==report['rows'][i+1]['output_tokens']
        for i in range(0,6,2))
    args.output.write_text(json.dumps(report, indent=2)+chr(10))
    raise SystemExit(0 if report['passed'] else 1)
