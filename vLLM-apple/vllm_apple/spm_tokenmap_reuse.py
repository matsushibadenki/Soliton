"""Reuse the upstream constructor's vocabulary and clone its pristine state per request."""
from __future__ import annotations

import hashlib
import threading
from copy import deepcopy
from functools import wraps
from pathlib import Path

TOKENIZER_SOURCE_SHA256 = 'c9eea380fd7e1a624f8873a2d2298fd75283285750f74a9348b655659017ee09'
_TEMPLATE_ATTRIBUTE = '_vllm_apple_spm_initializer_template'


class SPMTokenmapReuse:
    def __init__(self, original):
        self._original = original
        self._lock = threading.Lock()
        self._builds = 0
        self._instances = 0
        self._entries = 0

    def initialize(self, instance, tokenizer, trim_space=True):
        template = vars(tokenizer).get(_TEMPLATE_ATTRIBUTE)
        if template is None:
            with self._lock:
                template = vars(tokenizer).get(_TEMPLATE_ATTRIBUTE)
                if template is None:
                    prototype = object.__new__(type(instance))
                    self._original(prototype, tokenizer, trim_space=trim_space)
                    prototype.tokenmap = tuple(prototype.tokenmap)
                    template = vars(prototype)
                    setattr(tokenizer, _TEMPLATE_ATTRIBUTE, template)
                    self._builds += 1
                    self._entries += len(prototype.tokenmap)
        table = template['tokenmap']
        # Preserve the vocabulary by identity without sharing any mutable request state.
        vars(instance).update(deepcopy(template, {id(table): table}))
        instance.trim_space = trim_space
        self._instances += 1

    def snapshot(self):
        return dict(tables_built=self._builds, instances=self._instances,
                    table_entries=self._entries, shared_instances=self._instances-self._builds,
                    scope='immutable table per tokenizer; independent streaming state; non-atomic counters')


def install_spm_tokenmap_reuse(module):
    if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != TOKENIZER_SOURCE_SHA256:
        raise ValueError('SPM reuse requires the reviewed MLX-LM tokenizer source')
    original = module.SPMStreamingDetokenizer.__init__
    existing = getattr(original, '_vllm_spm_reuse', None)
    if existing is not None:
        return existing
    reuse = SPMTokenmapReuse(original)

    @wraps(original)
    def initialize(instance, tokenizer, trim_space=True):
        reuse.initialize(instance, tokenizer, trim_space=trim_space)

    initialize._vllm_spm_reuse = reuse
    module.SPMStreamingDetokenizer.__init__ = initialize
    return reuse
