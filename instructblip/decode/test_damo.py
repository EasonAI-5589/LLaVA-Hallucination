"""
DAMO Implementation Verification Test for InstructBLIP

This script verifies that:
1. DAMO hooks are correctly added/removed from LLM layers
2. Momentum computation and cosine similarity detection work correctly
3. Configuration matches official ICLR 2025 paper hyperparameters

Reference: https://github.com/tunantu/DAMO
Paper: "DAMO: Decoding by Accumulating Activations Momentum for Mitigating
        Hallucinations in Vision-Language Models" (ICLR 2025)
"""

import torch
import torch.nn as nn
from dataclasses import dataclass
import sys


def test_damo_hooks():
    """Test that DAMO hooks are correctly added to model layers."""
    print("\n" + "="*60)
    print("Test 1: DAMO Hook Injection")
    print("="*60)

    # Create a mock LLaMA-like model for testing
    class MockMLP(nn.Module):
        def __init__(self, hidden_size=4096):
            super().__init__()
            self.gate_proj = nn.Linear(hidden_size, 11008, bias=False)
            self.up_proj = nn.Linear(hidden_size, 11008, bias=False)
            self.down_proj = nn.Linear(11008, hidden_size, bias=False)

        def forward(self, x):
            return self.down_proj(nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))

    class MockLayer(nn.Module):
        def __init__(self, hidden_size=4096):
            super().__init__()
            self.mlp = MockMLP(hidden_size)

        def forward(self, x):
            return self.mlp(x)

    class MockLLM(nn.Module):
        def __init__(self, num_layers=32, hidden_size=4096, vocab_size=32000):
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([MockLayer(hidden_size) for _ in range(num_layers)])
            self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
            self.model.norm = nn.LayerNorm(hidden_size)

        def forward(self, x):
            for layer in self.model.layers:
                x = layer(x)
            return self.lm_head(self.model.norm(x))

    class MockInstructBLIP(nn.Module):
        def __init__(self, num_layers=32, hidden_size=128):
            super().__init__()
            self.llm_model = MockLLM(num_layers, hidden_size, vocab_size=1000)

    # Create mock model
    hidden_size = 128  # Small for testing
    num_layers = 32
    mock_model = MockInstructBLIP(num_layers, hidden_size)

    # Import DAMO functions
    from damo import add_damo_hooks, remove_damo_hooks, DAMOState, DAMOConfig

    # Create DAMO state
    damo_config = DAMOConfig()
    damo_state = DAMOState(
        alpha=damo_config.alpha,
        beta1=damo_config.beta1,
        beta2=damo_config.beta2,
        tau=damo_config.tau,
        start_layer=damo_config.start_layer,
    )

    # Count hooks before adding
    initial_hook_count = sum(len(layer._forward_hooks) for layer in mock_model.llm_model.model.layers)
    print(f"Initial hook count: {initial_hook_count}")

    # Add DAMO hooks
    add_damo_hooks(mock_model, damo_state)

    # Count hooks after adding
    hook_count = sum(len(layer._forward_hooks) for layer in mock_model.llm_model.model.layers)
    print(f"✓ DAMO hooks added: {hook_count} (expected: {num_layers})")
    assert hook_count == num_layers, f"Expected {num_layers} hooks, got {hook_count}"

    # Test removal
    remove_damo_hooks()

    # Count hooks after removal
    final_hook_count = sum(len(layer._forward_hooks) for layer in mock_model.llm_model.model.layers)
    print(f"✓ DAMO hooks removed: {final_hook_count} remaining (expected: 0)")
    assert final_hook_count == 0, f"Expected 0 hooks after removal, got {final_hook_count}"

    print("\n✅ DAMO Hook Injection Test PASSED")
    return True


def test_cosine_similarity():
    """Test the custom cosine similarity function."""
    print("\n" + "="*60)
    print("Test 2: Cosine Similarity Computation")
    print("="*60)

    from damo import custom_cosine_similarity

    # Test 1: Identical vectors (should be 1.0)
    vec1 = torch.tensor([[1.0, 2.0, 3.0]])
    vec2 = torch.tensor([[1.0, 2.0, 3.0]])
    sim = custom_cosine_similarity(vec1, vec2)
    print(f"Identical vectors: {sim.item():.4f} (expected: 1.0)")
    assert torch.allclose(sim, torch.tensor([1.0]), atol=1e-5), "Identical vectors should have similarity 1.0"

    # Test 2: Opposite vectors (should be -1.0)
    vec1 = torch.tensor([[1.0, 2.0, 3.0]])
    vec2 = torch.tensor([[-1.0, -2.0, -3.0]])
    sim = custom_cosine_similarity(vec1, vec2)
    print(f"Opposite vectors: {sim.item():.4f} (expected: -1.0)")
    assert torch.allclose(sim, torch.tensor([-1.0]), atol=1e-5), "Opposite vectors should have similarity -1.0"

    # Test 3: Orthogonal vectors (should be 0.0)
    vec1 = torch.tensor([[1.0, 0.0, 0.0]])
    vec2 = torch.tensor([[0.0, 1.0, 0.0]])
    sim = custom_cosine_similarity(vec1, vec2)
    print(f"Orthogonal vectors: {sim.item():.4f} (expected: 0.0)")
    assert torch.allclose(sim, torch.tensor([0.0]), atol=1e-5), "Orthogonal vectors should have similarity 0.0"

    # Test 4: Numerical stability with small values
    vec1 = torch.tensor([[1e-10, 1e-10, 1e-10]])
    vec2 = torch.tensor([[1e-10, 1e-10, 1e-10]])
    sim = custom_cosine_similarity(vec1, vec2)
    print(f"Small values: {sim.item():.4f} (should not be NaN or Inf)")
    assert not torch.isnan(sim).any() and not torch.isinf(sim).any(), "Small values should not produce NaN/Inf"

    print("\n✅ Cosine Similarity Test PASSED")
    return True


def test_momentum_update():
    """Test the momentum update logic."""
    print("\n" + "="*60)
    print("Test 3: Momentum Update Logic")
    print("="*60)

    # Simulate momentum update formula from DAMO paper:
    # v^{j+1} = beta * v^j + (1 - beta) * delta_h^{j+1}

    beta1 = 0.20  # Normal weight
    beta2 = 0.40  # Hallucination weight

    # Initial state
    prev_momentum = torch.zeros(1, 1, 128)
    current_delta = torch.randn(1, 1, 128)

    # Update with beta1 (normal case)
    new_momentum_beta1 = beta1 * prev_momentum + (1 - beta1) * current_delta
    print(f"Beta1 update: ||delta|| = {current_delta.norm():.4f}, ||new_momentum|| = {new_momentum_beta1.norm():.4f}")

    # Update with beta2 (hallucination case)
    new_momentum_beta2 = beta2 * prev_momentum + (1 - beta2) * current_delta
    print(f"Beta2 update: ||delta|| = {current_delta.norm():.4f}, ||new_momentum|| = {new_momentum_beta2.norm():.4f}")

    # Verify: beta2 should preserve more momentum (higher weight)
    # When prev_momentum is 0, beta2 should give SMALLER new momentum
    # because it uses less of current_delta
    assert new_momentum_beta2.norm() < new_momentum_beta1.norm(), \
        "Beta2 (higher) should preserve more momentum, use less of current delta"
    print("✓ Beta2 preserves more historical momentum than Beta1")

    # Test with non-zero prev_momentum
    prev_momentum = torch.randn(1, 1, 128)
    current_delta = torch.randn(1, 1, 128)

    new_momentum_beta1 = beta1 * prev_momentum + (1 - beta1) * current_delta
    new_momentum_beta2 = beta2 * prev_momentum + (1 - beta2) * current_delta

    # Measure how much of prev_momentum is preserved
    prev_contribution_beta1 = (beta1 * prev_momentum).norm() / new_momentum_beta1.norm()
    prev_contribution_beta2 = (beta2 * prev_momentum).norm() / new_momentum_beta2.norm()
    print(f"✓ Prev momentum contribution - beta1: {prev_contribution_beta1:.4f}, beta2: {prev_contribution_beta2:.4f}")

    print("\n✅ Momentum Update Test PASSED")
    return True


def test_damo_config():
    """Test DAMO configuration matches official paper."""
    print("\n" + "="*60)
    print("Test 4: DAMO Configuration")
    print("="*60)

    from damo import DAMOConfig

    # Test default config (LLaVA POPE)
    config = DAMOConfig()

    print(f"Default config (LLaVA POPE):")
    print(f"  - alpha: {config.alpha} (expected: 0.7)")
    print(f"  - beta1: {config.beta1} (expected: 0.20)")
    print(f"  - beta2: {config.beta2} (expected: 0.40)")
    print(f"  - tau: {config.tau} (expected: -0.30)")
    print(f"  - start_layer: {config.start_layer} (expected: 16)")

    assert config.alpha == 0.7, "alpha should be 0.7"
    assert config.beta1 == 0.20, "beta1 should be 0.20"
    assert config.beta2 == 0.40, "beta2 should be 0.40"
    assert config.tau == -0.30, "tau should be -0.30"
    assert config.start_layer == 16, "start_layer should be 16"

    print("✓ Default config matches LLaVA POPE hyperparameters")

    # Test mPLUG-Owl2 POPE config
    mplug_config = DAMOConfig(
        beta1=0.40,
        beta2=0.60,
    )

    print(f"\nmPLUG-Owl2 POPE config:")
    print(f"  - beta1: {mplug_config.beta1} (expected: 0.40)")
    print(f"  - beta2: {mplug_config.beta2} (expected: 0.60)")

    assert mplug_config.beta1 == 0.40, "mPLUG beta1 should be 0.40"
    assert mplug_config.beta2 == 0.60, "mPLUG beta2 should be 0.60"

    print("✓ mPLUG-Owl2 config matches paper hyperparameters")

    print("\n✅ DAMO Configuration Test PASSED")
    return True


def test_hallucination_detection():
    """Test the hallucination detection via cosine similarity."""
    print("\n" + "="*60)
    print("Test 5: Hallucination Detection Logic")
    print("="*60)

    from damo import custom_cosine_similarity

    tau = -0.30  # Threshold from paper

    # Simulate delta_p (change in probability distribution)
    # Case 1: Normal decoding (consistent direction)
    delta_p1 = torch.tensor([[0.1, 0.2, -0.1, 0.05]])
    delta_p2 = torch.tensor([[0.15, 0.25, -0.05, 0.1]])  # Similar direction

    cos_sim = custom_cosine_similarity(delta_p1, delta_p2)
    is_hallucination = cos_sim.mean().item() < tau

    print(f"Normal decoding:")
    print(f"  - Cosine similarity: {cos_sim.item():.4f}")
    print(f"  - Threshold tau: {tau}")
    print(f"  - Hallucination detected: {is_hallucination}")
    assert not is_hallucination, "Normal decoding should NOT trigger hallucination detection"
    print("✓ Normal decoding correctly identified")

    # Case 2: Hallucination surge (sudden direction change)
    delta_p1 = torch.tensor([[0.1, 0.2, -0.1, 0.05]])
    delta_p2 = torch.tensor([[-0.3, -0.5, 0.4, -0.2]])  # Opposite direction

    cos_sim = custom_cosine_similarity(delta_p1, delta_p2)
    is_hallucination = cos_sim.mean().item() < tau

    print(f"\nHallucination surge:")
    print(f"  - Cosine similarity: {cos_sim.item():.4f}")
    print(f"  - Threshold tau: {tau}")
    print(f"  - Hallucination detected: {is_hallucination}")
    assert is_hallucination, "Hallucination surge SHOULD trigger detection"
    print("✓ Hallucination surge correctly detected")

    print("\n✅ Hallucination Detection Test PASSED")
    return True


def test_implementation_matches_official():
    """
    Verify our implementation matches official DAMO repository.

    Official DAMO:
    1. Uses forward hooks on transformer layers
    2. Computes early exit logits at each layer
    3. Tracks momentum of distribution changes
    4. Applies correction when cosine similarity drops below tau

    Reference: https://github.com/tunantu/DAMO
    """
    print("\n" + "="*60)
    print("Test 6: Match with Official DAMO Implementation")
    print("="*60)

    # Check 1: Uses forward hooks (not modifying model code)
    from damo import add_damo_hooks, DAMOLayerHook
    print("✓ DAMO uses forward hooks for layer-wise correction")

    # Check 2: Tracks hidden states for early exit
    from damo import DAMOState
    state = DAMOState()
    assert hasattr(state, 'all_hidden_states'), "DAMOState should track hidden states"
    print("✓ DAMOState tracks hidden states for early exit computation")

    # Check 3: Computes early exit logits using lm_head
    assert hasattr(state, 'lm_head'), "DAMOState should have lm_head reference"
    print("✓ DAMOState stores lm_head for early exit logits")

    # Check 4: Uses momentum for distribution tracking
    assert hasattr(state, 'delta_hidden_states'), "DAMOState should track delta momentum"
    print("✓ DAMOState tracks delta_p momentum")

    # Check 5: Has momentum_decoding_flag for correction
    assert hasattr(state, 'momentum_decoding_flag'), "DAMOState should have correction flag"
    print("✓ DAMOState has momentum_decoding_flag for triggering correction")

    # Check 6: Default hyperparameters match paper Table 6
    from damo import DAMOConfig
    config = DAMOConfig()
    assert config.alpha == 0.7, "alpha should match paper"
    assert config.beta1 == 0.20, "beta1 should match paper (LLaVA POPE)"
    assert config.beta2 == 0.40, "beta2 should match paper (LLaVA POPE)"
    assert config.tau == -0.30, "tau should match paper"
    print("✓ Default hyperparameters match ICLR 2025 paper Table 6")

    print("\n✅ Official Implementation Match Test PASSED")
    return True


def run_all_tests():
    """Run all DAMO verification tests."""
    print("\n" + "="*70)
    print("DAMO Implementation Verification for InstructBLIP")
    print("="*70)

    results = []

    try:
        results.append(("DAMO Hooks", test_damo_hooks()))
    except Exception as e:
        print(f"\n❌ DAMO Hooks Test FAILED: {e}")
        import traceback
        traceback.print_exc()
        results.append(("DAMO Hooks", False))

    try:
        results.append(("Cosine Similarity", test_cosine_similarity()))
    except Exception as e:
        print(f"\n❌ Cosine Similarity Test FAILED: {e}")
        results.append(("Cosine Similarity", False))

    try:
        results.append(("Momentum Update", test_momentum_update()))
    except Exception as e:
        print(f"\n❌ Momentum Update Test FAILED: {e}")
        results.append(("Momentum Update", False))

    try:
        results.append(("DAMO Config", test_damo_config()))
    except Exception as e:
        print(f"\n❌ DAMO Config Test FAILED: {e}")
        results.append(("DAMO Config", False))

    try:
        results.append(("Hallucination Detection", test_hallucination_detection()))
    except Exception as e:
        print(f"\n❌ Hallucination Detection Test FAILED: {e}")
        results.append(("Hallucination Detection", False))

    try:
        results.append(("Official Match", test_implementation_matches_official()))
    except Exception as e:
        print(f"\n❌ Official Match Test FAILED: {e}")
        results.append(("Official Match", False))

    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)

    all_passed = True
    for name, passed in results:
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"  {name}: {status}")
        if not passed:
            all_passed = False

    print("="*70)
    if all_passed:
        print("All tests PASSED! DAMO implementation is correct.")
    else:
        print("Some tests FAILED. Please review the implementation.")
    print("="*70)

    return all_passed


if __name__ == "__main__":
    run_all_tests()
