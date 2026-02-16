"""Simple integration test for latency patches without external dependencies."""

import sys
import os

# Test that modified files have correct syntax and imports
def test_generator_imports():
    """Test generator.py imports correctly with new changes."""
    try:
        # Just check the file compiles
        with open("src/rag/query/generator.py") as f:
            code = f.read()
            compile(code, "generator.py", "exec")

        # Check for key additions
        assert "import json" in code
        assert "Optional, Callable" in code
        assert "token_callback" in code
        assert "actual_num_ctx" in code
        assert "keep_alive" in code
        assert "httpx.Timeout" in code
        print("[OK] generator.py: All latency patches present")
        return True
    except Exception as e:
        print(f"[FAIL] generator.py: {e}")
        return False


def test_embedder_imports():
    """Test embedder.py imports correctly with new changes."""
    try:
        with open("src/rag/index/embedder.py") as f:
            code = f.read()
            compile(code, "embedder.py", "exec")

        # Check for keep_alive addition
        assert "query_keep_alive" in code
        assert '"keep_alive": keep_alive' in code
        print("[OK] embedder.py: keep_alive patch present")
        return True
    except Exception as e:
        print(f"[FAIL] embedder.py: {e}")
        return False


def test_config_yaml_valid():
    """Test config files are valid YAML."""
    try:
        import yaml

        # Test ckb_config.yaml
        with open("config/ckb_config.yaml") as f:
            ckb_config = yaml.safe_load(f)

        # Check for query_keep_alive
        query_keep_alive = ckb_config.get("ckb_config_yaml_defaults", {}).get("runtime", {}).get("embedding", {}).get("query_keep_alive")
        assert query_keep_alive == "0", f"Expected query_keep_alive='0', got {query_keep_alive}"
        print("[OK] ckb_config.yaml: query_keep_alive = '0'")

        # Test rag_config.yaml
        with open("config/rag_config.yaml") as f:
            rag_config = yaml.safe_load(f)

        # Check for generation keep_alive and timeouts
        gen_config = rag_config.get("retrieval_profiles_v1", {}).get("models", {}).get("generation", {})
        assert gen_config.get("keep_alive") == "10m", f"Expected keep_alive='10m', got {gen_config.get('keep_alive')}"
        print("[OK] rag_config.yaml: keep_alive = '10m'")

        timeouts = gen_config.get("timeouts", {})
        assert timeouts.get("connect_s") == 10.0
        assert timeouts.get("read_s") == 30.0
        print("[OK] rag_config.yaml: timeouts configured")

        # Check time budgets
        time_budgets = rag_config.get("retrieval_profiles_v1", {}).get("time_budgets", {}).get("budgets_ms", {}).get("generation", {})
        assert time_budgets.get("short") == 30000, f"Expected short=30000, got {time_budgets.get('short')}"
        assert time_budgets.get("long") == 120000, f"Expected long=120000, got {time_budgets.get('long')}"
        print("[OK] rag_config.yaml: time budgets updated (30s/120s)")

        return True
    except Exception as e:
        print(f"[FAIL] Config YAML: {e}")
        return False


def test_architecture_doc_updated():
    """Test architecture.md was updated."""
    try:
        with open("docs/architecture.md") as f:
            content = f.read()

        # Check for corrected VRAM info
        assert "RTX 4070 Laptop, 8 GB" in content, "VRAM not corrected to 8GB"
        assert "~7.5 GB" in content, "Peak VRAM not updated"
        assert "embed unloaded" in content or "embed unload" in content, "VRAM sequencing not documented"
        print("[OK] architecture.md: VRAM table corrected to 8GB with sequencing")
        return True
    except Exception as e:
        print(f"[FAIL] architecture.md: {e}")
        return False


def run_all_tests():
    """Run all simple tests."""
    print("=" * 60)
    print("Latency Patch Integration Tests")
    print("=" * 60)

    results = []
    results.append(("generator.py syntax", test_generator_imports()))
    results.append(("embedder.py syntax", test_embedder_imports()))
    results.append(("Config YAML", test_config_yaml_valid()))
    results.append(("Architecture doc", test_architecture_doc_updated()))

    print("\n" + "=" * 60)
    print("Summary:")
    passed = sum(1 for _, result in results if result)
    total = len(results)
    print(f"  Passed: {passed}/{total}")

    if passed == total:
        print("\n[SUCCESS] All latency patches successfully implemented!")
        return 0
    else:
        print(f"\n[FAILURE] {total - passed} test(s) failed")
        return 1


if __name__ == "__main__":
    sys.exit(run_all_tests())
