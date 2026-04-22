"""
MLX-LM Internals Extraction Module (Foundation)

This module will be placed at: mlx_lm/internals.py

Provides internal state extraction during generation for neurotransmitter
signal computation in Socratic tuning.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Callable, Tuple, Dict, Any
from enum import Enum

# These will be: import mlx.core as mx
# For now, using placeholder types for design
try:
    import mlx.core as mx
except ImportError:
    mx = None  # Type stubs for design


class ExtractionMode(Enum):
    """How much internal state to extract."""
    NONE = "none"           # No extraction (baseline behavior)
    STATISTICS = "statistics"  # Compute stats on-device, transfer scalars only
    ZONES = "zones"         # Aggregate by neurotransmitter zones
    SAMPLED = "sampled"     # Every Nth layer
    FULL = "full"           # Complete tensors (warning: huge for 70B)


@dataclass
class ZoneConfig:
    """Configuration for a neurotransmitter zone."""
    name: str
    start_layer: int
    end_layer: int
    neurotransmitter: str
    description: str


# V8 Zone Definitions for 80-layer models (Llama 3.1 70B)
DEFAULT_ZONES = [
    ZoneConfig("GLU", 0, 10, "glutamate", "Encoding/activation strength"),
    ZoneConfig("GABA", 10, 20, "gaba", "Inhibition/consolidation gate"),
    ZoneConfig("ACh", 20, 50, "acetylcholine", "Attention/retrieval focus"),
    ZoneConfig("NE", 50, 70, "norepinephrine", "Amplification/focus"),
    ZoneConfig("DA", 70, 80, "dopamine", "Reward/improvement signal"),
]


@dataclass
class LayerStatistics:
    """Statistics for a single layer's KV cache."""
    layer_idx: int
    mean_abs_k: float      # Mean absolute value of keys
    mean_abs_v: float      # Mean absolute value of values
    max_abs: float         # Maximum absolute value
    std_dev: float         # Standard deviation
    sparsity: float        # Fraction of near-zero values


@dataclass
class ZoneStatistics:
    """Aggregated statistics for a neurotransmitter zone."""
    zone_name: str
    start_layer: int
    end_layer: int
    mean_abs: float        # Mean absolute activation
    max_abs: float         # Peak activation
    delta: float           # Change from previous (if available)
    sparsity: float        # Average sparsity


@dataclass
class AttentionStatistics:
    """Statistics about attention patterns."""
    entropy: float                    # Shannon entropy of attention
    sparsity: float                   # Gini coefficient
    distant_attention_ratio: float    # Attention to first half vs second half
    top_k_concentration: float        # What fraction goes to top-k positions


@dataclass
class TokenInternals:
    """
    Complete internal state for a single generated token.

    This is what the callback receives for each token during generation.
    """
    # Token identification
    token_idx: int
    token_id: int
    text: str  # Decoded text segment

    # Logits (always available)
    logits: Any  # mx.array [vocab_size] - raw logits
    logprobs: Any  # mx.array [vocab_size] - log probabilities

    # Derived metrics from logits
    entropy: float          # Shannon entropy of distribution
    perplexity: float       # exp(entropy)
    confidence: float       # max(softmax(logits))

    # KV Cache statistics (mode-dependent)
    layer_stats: Optional[List[LayerStatistics]] = None  # Per-layer if mode=STATISTICS
    zone_stats: Optional[List[ZoneStatistics]] = None    # Per-zone if mode=ZONES

    # Attention statistics (if capture_attention=True)
    attention_stats: Optional[AttentionStatistics] = None

    # Full tensors (only if mode=FULL, use with caution)
    kv_keys: Optional[List[Any]] = None    # [layers][seq, heads, dim]
    kv_values: Optional[List[Any]] = None  # [layers][seq, heads, dim]
    attention_weights: Optional[Any] = None  # [heads, seq, seq]

    # Performance metadata
    generation_time_ms: float = 0.0


@dataclass
class SpeculativeInternals:
    """
    Additional internals when using speculative decoding.

    The draft/target divergence provides a natural "surprise" signal
    that maps to dopamine - prediction error as learning signal.
    """
    # Which tokens came from draft vs target
    from_draft: bool

    # Draft model state
    draft_logprobs: Optional[Any] = None

    # Target model state
    target_logprobs: Optional[Any] = None

    # Divergence metrics
    kl_divergence: float = 0.0         # KL(target || draft) - surprise
    acceptance_probability: float = 0.0  # How likely draft was accepted

    # Rejection analysis
    rejection_positions: List[int] = field(default_factory=list)  # Where draft failed


# =============================================================================
# EXTRACTION FUNCTIONS (to be called inside generate_step)
# =============================================================================

def compute_logit_metrics(logits) -> Tuple[float, float, float]:
    """
    Compute entropy, perplexity, and confidence from logits.

    Args:
        logits: mx.array of shape [vocab_size]

    Returns:
        (entropy, perplexity, confidence)
    """
    if mx is None:
        return 0.0, 1.0, 1.0

    # Softmax for probabilities
    probs = mx.softmax(logits, axis=-1)

    # Entropy: -sum(p * log(p))
    log_probs = mx.log(mx.clip(probs, 1e-10, 1.0))
    entropy = -mx.sum(probs * log_probs).item()

    # Perplexity
    perplexity = float(mx.exp(mx.array(entropy)).item())

    # Confidence: max probability
    confidence = float(mx.max(probs).item())

    return entropy, perplexity, confidence


def compute_layer_statistics(cache_layer, layer_idx: int) -> LayerStatistics:
    """
    Compute statistics for a single layer's KV cache.

    Args:
        cache_layer: KVCache object with .keys and .values
        layer_idx: Index of this layer

    Returns:
        LayerStatistics
    """
    if mx is None:
        return LayerStatistics(layer_idx, 0, 0, 0, 0, 0)

    keys = cache_layer.keys
    values = cache_layer.values

    if keys is None or values is None:
        return LayerStatistics(layer_idx, 0, 0, 0, 0, 0)

    # Compute statistics on-device
    mean_abs_k = float(mx.mean(mx.abs(keys)).item())
    mean_abs_v = float(mx.mean(mx.abs(values)).item())
    max_abs = float(mx.maximum(mx.max(mx.abs(keys)), mx.max(mx.abs(values))).item())
    std_dev = float(mx.std(values).item())

    # Sparsity: fraction near zero
    threshold = 0.01
    near_zero = mx.sum(mx.abs(values) < threshold)
    total = values.size
    sparsity = float(near_zero.item()) / total if total > 0 else 0.0

    return LayerStatistics(
        layer_idx=layer_idx,
        mean_abs_k=mean_abs_k,
        mean_abs_v=mean_abs_v,
        max_abs=max_abs,
        std_dev=std_dev,
        sparsity=sparsity,
    )


def compute_zone_statistics(
    layer_stats: List[LayerStatistics],
    zones: List[ZoneConfig],
    prev_zone_stats: Optional[List[ZoneStatistics]] = None,
) -> List[ZoneStatistics]:
    """
    Aggregate layer statistics into neurotransmitter zones.

    Args:
        layer_stats: Per-layer statistics
        zones: Zone configurations
        prev_zone_stats: Previous zone stats for delta computation

    Returns:
        List of ZoneStatistics
    """
    result = []

    for i, zone in enumerate(zones):
        zone_layers = [s for s in layer_stats
                       if zone.start_layer <= s.layer_idx < zone.end_layer]

        if not zone_layers:
            result.append(ZoneStatistics(
                zone_name=zone.name,
                start_layer=zone.start_layer,
                end_layer=zone.end_layer,
                mean_abs=0.0,
                max_abs=0.0,
                delta=0.0,
                sparsity=0.0,
            ))
            continue

        mean_abs = sum(s.mean_abs_v for s in zone_layers) / len(zone_layers)
        max_abs = max(s.max_abs for s in zone_layers)
        sparsity = sum(s.sparsity for s in zone_layers) / len(zone_layers)

        # Compute delta from previous
        delta = 0.0
        if prev_zone_stats and i < len(prev_zone_stats):
            delta = mean_abs - prev_zone_stats[i].mean_abs

        result.append(ZoneStatistics(
            zone_name=zone.name,
            start_layer=zone.start_layer,
            end_layer=zone.end_layer,
            mean_abs=mean_abs,
            max_abs=max_abs,
            delta=delta,
            sparsity=sparsity,
        ))

    return result


def compute_attention_statistics(attention_weights) -> AttentionStatistics:
    """
    Compute statistics about attention patterns.

    Args:
        attention_weights: mx.array of shape [num_heads, seq_len, seq_len]
                          or [seq_len] for averaged attention

    Returns:
        AttentionStatistics
    """
    if mx is None or attention_weights is None:
        return AttentionStatistics(0, 0, 0, 0)

    # Average over heads if needed
    if len(attention_weights.shape) == 3:
        attn = mx.mean(attention_weights, axis=0)  # [seq, seq]
        attn = attn[-1, :]  # Last row (current token's attention)
    else:
        attn = attention_weights

    # Entropy
    log_attn = mx.log(mx.clip(attn, 1e-10, 1.0))
    entropy = float(-mx.sum(attn * log_attn).item())

    # Sparsity (Gini coefficient approximation)
    sorted_attn = mx.sort(mx.abs(attn))
    n = attn.size
    cumsum = mx.cumsum(sorted_attn)
    sparsity = float((2 * mx.sum(mx.arange(1, n+1) * sorted_attn) /
                      (n * mx.sum(sorted_attn)) - (n + 1) / n).item())
    sparsity = max(0, min(1, sparsity))  # Clamp to [0, 1]

    # Distant vs recent attention
    seq_len = attn.size
    midpoint = seq_len // 2
    distant = float(mx.sum(attn[:midpoint]).item())
    recent = float(mx.sum(attn[midpoint:]).item())
    distant_ratio = distant / (recent + 1e-8)

    # Top-k concentration
    k = min(5, seq_len)
    top_k_vals = mx.sort(attn)[-k:]
    top_k_concentration = float(mx.sum(top_k_vals).item())

    return AttentionStatistics(
        entropy=entropy,
        sparsity=sparsity,
        distant_attention_ratio=distant_ratio,
        top_k_concentration=top_k_concentration,
    )


# =============================================================================
# MAIN EXTRACTOR CLASS
# =============================================================================

class InternalsExtractor:
    """
    Configurable internal state extractor.

    Usage:
        extractor = InternalsExtractor(mode=ExtractionMode.ZONES)

        for token, logprobs in generate_step(...):
            internals = extractor.extract(
                token_idx=n,
                token_id=token,
                logits=logits,
                logprobs=logprobs,
                cache=prompt_cache,
            )
            # Process internals...
    """

    def __init__(
        self,
        mode: ExtractionMode = ExtractionMode.STATISTICS,
        zones: Optional[List[ZoneConfig]] = None,
        capture_attention: bool = False,
        sample_every_n: int = 10,  # For SAMPLED mode
    ):
        self.mode = mode
        self.zones = zones or DEFAULT_ZONES
        self.capture_attention = capture_attention
        self.sample_every_n = sample_every_n

        # State for delta computation
        self._prev_zone_stats: Optional[List[ZoneStatistics]] = None

    def extract(
        self,
        token_idx: int,
        token_id: int,
        text: str,
        logits,
        logprobs,
        cache: List,
        attention_weights=None,
    ) -> TokenInternals:
        """
        Extract internal state for a single token.

        Args:
            token_idx: Index of token in generation
            token_id: Token ID
            text: Decoded text segment
            logits: Raw logits
            logprobs: Log probabilities
            cache: List of KVCache objects (one per layer)
            attention_weights: Optional attention weights

        Returns:
            TokenInternals with extracted state
        """
        import time
        start = time.perf_counter()

        # Always compute logit metrics
        entropy, perplexity, confidence = compute_logit_metrics(logits)

        # Initialize result
        internals = TokenInternals(
            token_idx=token_idx,
            token_id=token_id,
            text=text,
            logits=logits if self.mode == ExtractionMode.FULL else None,
            logprobs=logprobs,
            entropy=entropy,
            perplexity=perplexity,
            confidence=confidence,
        )

        # Mode-specific extraction
        if self.mode == ExtractionMode.NONE:
            pass

        elif self.mode == ExtractionMode.STATISTICS:
            layer_stats = [
                compute_layer_statistics(c, i)
                for i, c in enumerate(cache)
            ]
            internals.layer_stats = layer_stats

        elif self.mode == ExtractionMode.ZONES:
            layer_stats = [
                compute_layer_statistics(c, i)
                for i, c in enumerate(cache)
            ]
            zone_stats = compute_zone_statistics(
                layer_stats, self.zones, self._prev_zone_stats
            )
            internals.zone_stats = zone_stats
            self._prev_zone_stats = zone_stats

        elif self.mode == ExtractionMode.SAMPLED:
            layer_stats = [
                compute_layer_statistics(c, i)
                for i, c in enumerate(cache)
                if i % self.sample_every_n == 0
            ]
            internals.layer_stats = layer_stats

        elif self.mode == ExtractionMode.FULL:
            # WARNING: This transfers full tensors - use only for debugging
            internals.kv_keys = [c.keys for c in cache]
            internals.kv_values = [c.values for c in cache]
            layer_stats = [
                compute_layer_statistics(c, i)
                for i, c in enumerate(cache)
            ]
            internals.layer_stats = layer_stats

        # Attention statistics
        if self.capture_attention and attention_weights is not None:
            internals.attention_stats = compute_attention_statistics(attention_weights)
            if self.mode == ExtractionMode.FULL:
                internals.attention_weights = attention_weights

        internals.generation_time_ms = (time.perf_counter() - start) * 1000

        return internals

    def reset(self):
        """Reset state between generations."""
        self._prev_zone_stats = None


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def create_token_callback(
    extractor: InternalsExtractor,
    handler: Callable[[TokenInternals], None],
) -> Callable:
    """
    Create a callback function for use with generate_step.

    Args:
        extractor: Configured InternalsExtractor
        handler: Function to call with extracted internals

    Returns:
        Callback function compatible with generate_step
    """
    def callback(token_idx, token_id, text, logits, logprobs, cache, attention=None):
        internals = extractor.extract(
            token_idx=token_idx,
            token_id=token_id,
            text=text,
            logits=logits,
            logprobs=logprobs,
            cache=cache,
            attention_weights=attention,
        )
        handler(internals)

    return callback


def to_dict(internals: TokenInternals) -> Dict[str, Any]:
    """
    Convert TokenInternals to JSON-serializable dict.

    Useful for sending to Tauri app via stdout.
    """
    result = {
        "token_idx": internals.token_idx,
        "token_id": internals.token_id,
        "text": internals.text,
        "entropy": internals.entropy,
        "perplexity": internals.perplexity,
        "confidence": internals.confidence,
        "generation_time_ms": internals.generation_time_ms,
    }

    if internals.layer_stats:
        result["layer_stats"] = [
            {
                "layer_idx": s.layer_idx,
                "mean_abs_k": s.mean_abs_k,
                "mean_abs_v": s.mean_abs_v,
                "max_abs": s.max_abs,
                "std_dev": s.std_dev,
                "sparsity": s.sparsity,
            }
            for s in internals.layer_stats
        ]

    if internals.zone_stats:
        result["zone_stats"] = [
            {
                "zone_name": s.zone_name,
                "start_layer": s.start_layer,
                "end_layer": s.end_layer,
                "mean_abs": s.mean_abs,
                "max_abs": s.max_abs,
                "delta": s.delta,
                "sparsity": s.sparsity,
            }
            for s in internals.zone_stats
        ]

    if internals.attention_stats:
        result["attention_stats"] = {
            "entropy": internals.attention_stats.entropy,
            "sparsity": internals.attention_stats.sparsity,
            "distant_attention_ratio": internals.attention_stats.distant_attention_ratio,
            "top_k_concentration": internals.attention_stats.top_k_concentration,
        }

    return result


# =============================================================================
# EXAMPLE USAGE (for documentation)
# =============================================================================

if __name__ == "__main__":
    print("""
MLX-LM Internals Extraction Module

This module provides internal state extraction during generation.

Example usage after integration into mlx-lm:

    from mlx_lm import generate, load
    from mlx_lm.internals import InternalsExtractor, ExtractionMode, to_dict

    model, tokenizer = load("mlx-community/Llama-3.2-1B-Instruct-4bit")

    extractor = InternalsExtractor(mode=ExtractionMode.ZONES)

    def handle_token(internals):
        # Send to Tauri app
        print(json.dumps(to_dict(internals)))

    for response in stream_generate(
        model, tokenizer, "Hello",
        token_callback=create_token_callback(extractor, handle_token),
    ):
        print(response.text, end="", flush=True)
    """)
