# GRPO sampled-PAD regression on 7f4f86c2

Validated merge [ced1f1e1](https://github.com/NVIDIA/Megatron-LM/commit/ced1f1e1d1e09424f6fe0460acca4e76014bcaa0). [Upstream DCO check](https://github.com/NVIDIA/Megatron-LM/runs/146355226179)

CPU host names and temporary paths are omitted. Each result below is taken from the corresponding rank’s pytest JUnit report.

The candidate source tree is `5aea276ea7e7cd5de60c9a6a344cebd3813b4b85`. The runs used RTX 4090 GPUs, PyTorch 2.8.0+cu128 and Transformer Engine 2.10.0.

## Reproduce the passing runs

Run these commands from the updated Megatron-LM checkout in its CUDA unit-test environment.

```sh
torchrun --standalone --nproc-per-node=1 -m pytest -q \
  tests/unit_tests/rl/test_rl_utils.py::TestRLUtils::test_generated_pad_token_is_a_training_target \
  tests/unit_tests/rl/test_rl_utils.py::TestRLUtils::test_align_unpacked_inference_logprobs \
  tests/unit_tests/rl/test_rl_utils.py::TestRLUtils::test_prepare_trajectories \
  tests/unit_tests/rl/test_rl_utils.py::TestRLUtils::test_prepare_data_for_update \
  tests/unit_tests/rl/test_sequence_packing_utils.py \
  tests/unit_tests/rl/test_rl_utils.py::TestRLUtils::test_compute_group_stats_single_turn_end_tokens \
  tests/unit_tests/rl/test_rl_utils.py::TestRLUtils::test_prepare_data_for_update_follows_logit_dtype \
  tests/unit_tests/rl/test_rl_utils.py::TestRLUtils::test_prepare_data_for_update_restores_moe_recompute \
  tests/unit_tests/rl/test_rl_utils.py::TestRLUtils::test_prepare_data_for_update_restores_policy_weights \
  tests/unit_tests/rl/test_rl_utils.py::TestRLUtils::test_prepare_data_for_update_row_accounting
```

```sh
torchrun --standalone --nproc-per-node=2 -m pytest -q \
  tests/unit_tests/rl/test_rl_utils.py::TestRLUtils::test_generated_pad_token_is_a_training_target
```

```sh
torchrun --standalone --nproc-per-node=2 -m pytest -q \
  tests/unit_tests/rl/test_context_parallel.py
```

```sh
torchrun --standalone --nproc-per-node=4 -m pytest -q \
  tests/unit_tests/rl/test_context_parallel.py
```

## Controls

The main-only control applies the updated regression tests to 7f4f86c2. In the old-column control, the only change to the candidate is reverting `next(batches)[2][0, 1:]` to `next(batches)[3][0, 1:]` in the unpacked regression. Both controls use the four shared/distinct PAD × packed/unpacked cases.

## Per-rank results

<details>
<summary>single-rank0 · 51 tests, 0 failures, 0 errors, 0 skips</summary>

```text
PASS tests.unit_tests.rl.test_rl_utils.TestRLUtils::test_generated_pad_token_is_a_training_target[shared-unpacked-initialize_model_parallel0]
PASS tests.unit_tests.rl.test_rl_utils.TestRLUtils::test_generated_pad_token_is_a_training_target[shared-packed-initialize_model_parallel0]
PASS tests.unit_tests.rl.test_rl_utils.TestRLUtils::test_generated_pad_token_is_a_training_target[distinct-unpacked-initialize_model_parallel0]
PASS tests.unit_tests.rl.test_rl_utils.TestRLUtils::test_generated_pad_token_is_a_training_target[distinct-packed-initialize_model_parallel0]
PASS tests.unit_tests.rl.test_rl_utils.TestRLUtils::test_align_unpacked_inference_logprobs
PASS tests.unit_tests.rl.test_rl_utils.TestRLUtils::test_prepare_trajectories[distinct]
PASS tests.unit_tests.rl.test_rl_utils.TestRLUtils::test_prepare_trajectories[shared-zero]
PASS tests.unit_tests.rl.test_rl_utils.TestRLUtils::test_prepare_data_for_update[False-tp1-pp1]
PASS tests.unit_tests.rl.test_rl_utils.TestRLUtils::test_prepare_data_for_update[True-tp1-pp1]
PASS tests.unit_tests.rl.test_sequence_packing_utils::test_sequence_packing_basic
PASS tests.unit_tests.rl.test_sequence_packing_utils::test_sequence_packing_with_generation_masks
PASS tests.unit_tests.rl.test_sequence_packing_utils::test_sequence_packing_with_explicit_lengths
PASS tests.unit_tests.rl.test_sequence_packing_utils::test_sequence_packing_rejects_invalid_lengths[row-count]
PASS tests.unit_tests.rl.test_sequence_packing_utils::test_sequence_packing_rejects_invalid_lengths[negative]
PASS tests.unit_tests.rl.test_sequence_packing_utils::test_sequence_packing_rejects_invalid_lengths[too-long]
PASS tests.unit_tests.rl.test_sequence_packing_utils::test_sequence_packing_empty_bins
PASS tests.unit_tests.rl.test_sequence_packing_utils::test_sequence_packing_integration
PASS tests.unit_tests.rl.test_sequence_packing_utils::test_update_inference_logprobs_group_stats
PASS tests.unit_tests.rl.test_sequence_packing_utils::test_update_inference_logprobs_group_stats_empty_mask
PASS tests.unit_tests.rl.test_sequence_packing_utils::test_update_inference_logprobs_group_stats_with_mismatch
PASS tests.unit_tests.rl.test_sequence_packing_utils::test_compute_packed_inference_logprobs_stats
PASS tests.unit_tests.rl.test_sequence_packing_utils::test_compute_packed_inference_logprobs_stats_with_mismatch
PASS tests.unit_tests.rl.test_sequence_packing_utils::test_compute_packed_inference_logprobs_stats_shape_mismatch
PASS tests.unit_tests.rl.test_sequence_packing_utils::test_pack_inference_logprobs_multi_region
PASS tests.unit_tests.rl.test_sequence_packing_utils::test_packing_observability_metrics
PASS tests.unit_tests.rl.test_sequence_packing_utils::test_cu_seqlens_size[1]
PASS tests.unit_tests.rl.test_sequence_packing_utils::test_cu_seqlens_size[10]
PASS tests.unit_tests.rl.test_sequence_packing_utils::test_cu_seqlens_size[48]
PASS tests.unit_tests.rl.test_sequence_packing_utils::test_cu_seqlens_size[49]
PASS tests.unit_tests.rl.test_sequence_packing_utils::test_cu_seqlens_size[50]
PASS tests.unit_tests.rl.test_sequence_packing_utils::test_get_bins_bs_and_steps[1.0-1-8-8]
PASS tests.unit_tests.rl.test_sequence_packing_utils::test_get_bins_bs_and_steps[1.0-42-8-336]
PASS tests.unit_tests.rl.test_sequence_packing_utils::test_get_bins_bs_and_steps[0.5-1-8-8]
PASS tests.unit_tests.rl.test_sequence_packing_utils::test_get_bins_bs_and_steps[0.3333333333333333-4-8-16]
PASS tests.unit_tests.rl.test_sequence_packing_utils::test_sequence_packing_alignment_pipeline[legacy_back_to_back]
PASS tests.unit_tests.rl.test_sequence_packing_utils::test_sequence_packing_alignment_pipeline[aligned_for_cp]
PASS tests.unit_tests.rl.test_sequence_packing_utils::test_sequence_packing_aligned_fit_accounting
PASS tests.unit_tests.rl.test_sequence_packing_utils::test_sequence_packer_rejects_indivisible_bin
PASS tests.unit_tests.rl.test_sequence_packing_utils::test_default_packed_seq_params_signature_matches_bin_params
PASS tests.unit_tests.rl.test_sequence_packing_utils::test_create_packed_seq_params_rejects_invalid_bin[overfull_bin]
PASS tests.unit_tests.rl.test_sequence_packing_utils::test_create_packed_seq_params_rejects_invalid_bin[misaligned_slots]
PASS tests.unit_tests.rl.test_sequence_packing_utils::test_create_packed_seq_params_rejects_invalid_bin[missing_seq_starts]
PASS tests.unit_tests.rl.test_rl_utils.TestRLUtils::test_compute_group_stats_single_turn_end_tokens[2-True]
PASS tests.unit_tests.rl.test_rl_utils.TestRLUtils::test_compute_group_stats_single_turn_end_tokens[7-False]
PASS tests.unit_tests.rl.test_rl_utils.TestRLUtils::test_prepare_data_for_update_follows_logit_dtype
PASS tests.unit_tests.rl.test_rl_utils.TestRLUtils::test_prepare_data_for_update_restores_moe_recompute[moe-tp1-pp1]
PASS tests.unit_tests.rl.test_rl_utils.TestRLUtils::test_prepare_data_for_update_restores_moe_recompute[layernorm-tp1-pp1]
PASS tests.unit_tests.rl.test_rl_utils.TestRLUtils::test_prepare_data_for_update_restores_policy_weights[tp1-pp1]
PASS tests.unit_tests.rl.test_rl_utils.TestRLUtils::test_prepare_data_for_update_row_accounting[fallback_and_pad-tp1-pp1]
PASS tests.unit_tests.rl.test_rl_utils.TestRLUtils::test_prepare_data_for_update_row_accounting[oversampling-tp1-pp1]
PASS tests.unit_tests.rl.test_rl_utils.TestRLUtils::test_prepare_data_for_update_row_accounting[empty_rollout-tp1-pp1]
```

</details>

<details>
<summary>dp2-rank0 · 4 tests, 0 failures, 0 errors, 0 skips</summary>

```text
PASS tests.unit_tests.rl.test_rl_utils.TestRLUtils::test_generated_pad_token_is_a_training_target[shared-unpacked-initialize_model_parallel0]
PASS tests.unit_tests.rl.test_rl_utils.TestRLUtils::test_generated_pad_token_is_a_training_target[shared-packed-initialize_model_parallel0]
PASS tests.unit_tests.rl.test_rl_utils.TestRLUtils::test_generated_pad_token_is_a_training_target[distinct-unpacked-initialize_model_parallel0]
PASS tests.unit_tests.rl.test_rl_utils.TestRLUtils::test_generated_pad_token_is_a_training_target[distinct-packed-initialize_model_parallel0]
```

</details>

<details>
<summary>dp2-rank1 · 4 tests, 0 failures, 0 errors, 0 skips</summary>

```text
PASS tests.unit_tests.rl.test_rl_utils.TestRLUtils::test_generated_pad_token_is_a_training_target[shared-unpacked-initialize_model_parallel0]
PASS tests.unit_tests.rl.test_rl_utils.TestRLUtils::test_generated_pad_token_is_a_training_target[shared-packed-initialize_model_parallel0]
PASS tests.unit_tests.rl.test_rl_utils.TestRLUtils::test_generated_pad_token_is_a_training_target[distinct-unpacked-initialize_model_parallel0]
PASS tests.unit_tests.rl.test_rl_utils.TestRLUtils::test_generated_pad_token_is_a_training_target[distinct-packed-initialize_model_parallel0]
```

</details>

<details>
<summary>cp2-rank0 · 5 tests, 0 failures, 0 errors, 0 skips</summary>

```text
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_cp_logprobs_match_single_rank_reference[no_grad-single_sequence-cp2]
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_cp_logprobs_match_single_rank_reference[no_grad-packed_bin-cp2]
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_cp_logprobs_match_single_rank_reference[grad-single_sequence-cp2]
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_cp_logprobs_match_single_rank_reference[grad-packed_bin-cp2]
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_scatter_rejects_indivisible_seq_len[cp2]
```

</details>

<details>
<summary>cp2-rank1 · 5 tests, 0 failures, 0 errors, 0 skips</summary>

```text
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_cp_logprobs_match_single_rank_reference[no_grad-single_sequence-cp2]
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_cp_logprobs_match_single_rank_reference[no_grad-packed_bin-cp2]
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_cp_logprobs_match_single_rank_reference[grad-single_sequence-cp2]
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_cp_logprobs_match_single_rank_reference[grad-packed_bin-cp2]
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_scatter_rejects_indivisible_seq_len[cp2]
```

</details>

<details>
<summary>cp4-rank0 · 9 tests, 0 failures, 0 errors, 0 skips</summary>

```text
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_cp_logprobs_match_single_rank_reference[no_grad-single_sequence-cp2]
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_cp_logprobs_match_single_rank_reference[no_grad-single_sequence-cp4]
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_cp_logprobs_match_single_rank_reference[no_grad-packed_bin-cp2]
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_cp_logprobs_match_single_rank_reference[no_grad-packed_bin-cp4]
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_cp_logprobs_match_single_rank_reference[grad-single_sequence-cp2]
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_cp_logprobs_match_single_rank_reference[grad-single_sequence-cp4]
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_cp_logprobs_match_single_rank_reference[grad-packed_bin-cp2]
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_cp_logprobs_match_single_rank_reference[grad-packed_bin-cp4]
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_scatter_rejects_indivisible_seq_len[cp2]
```

</details>

<details>
<summary>cp4-rank1 · 9 tests, 0 failures, 0 errors, 0 skips</summary>

```text
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_cp_logprobs_match_single_rank_reference[no_grad-single_sequence-cp2]
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_cp_logprobs_match_single_rank_reference[no_grad-single_sequence-cp4]
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_cp_logprobs_match_single_rank_reference[no_grad-packed_bin-cp2]
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_cp_logprobs_match_single_rank_reference[no_grad-packed_bin-cp4]
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_cp_logprobs_match_single_rank_reference[grad-single_sequence-cp2]
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_cp_logprobs_match_single_rank_reference[grad-single_sequence-cp4]
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_cp_logprobs_match_single_rank_reference[grad-packed_bin-cp2]
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_cp_logprobs_match_single_rank_reference[grad-packed_bin-cp4]
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_scatter_rejects_indivisible_seq_len[cp2]
```

</details>

<details>
<summary>cp4-rank2 · 9 tests, 0 failures, 0 errors, 0 skips</summary>

```text
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_cp_logprobs_match_single_rank_reference[no_grad-single_sequence-cp2]
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_cp_logprobs_match_single_rank_reference[no_grad-single_sequence-cp4]
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_cp_logprobs_match_single_rank_reference[no_grad-packed_bin-cp2]
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_cp_logprobs_match_single_rank_reference[no_grad-packed_bin-cp4]
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_cp_logprobs_match_single_rank_reference[grad-single_sequence-cp2]
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_cp_logprobs_match_single_rank_reference[grad-single_sequence-cp4]
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_cp_logprobs_match_single_rank_reference[grad-packed_bin-cp2]
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_cp_logprobs_match_single_rank_reference[grad-packed_bin-cp4]
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_scatter_rejects_indivisible_seq_len[cp2]
```

</details>

<details>
<summary>cp4-rank3 · 9 tests, 0 failures, 0 errors, 0 skips</summary>

```text
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_cp_logprobs_match_single_rank_reference[no_grad-single_sequence-cp2]
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_cp_logprobs_match_single_rank_reference[no_grad-single_sequence-cp4]
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_cp_logprobs_match_single_rank_reference[no_grad-packed_bin-cp2]
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_cp_logprobs_match_single_rank_reference[no_grad-packed_bin-cp4]
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_cp_logprobs_match_single_rank_reference[grad-single_sequence-cp2]
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_cp_logprobs_match_single_rank_reference[grad-single_sequence-cp4]
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_cp_logprobs_match_single_rank_reference[grad-packed_bin-cp2]
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_cp_logprobs_match_single_rank_reference[grad-packed_bin-cp4]
PASS tests.unit_tests.rl.test_context_parallel.TestContextParallelLogprobs::test_scatter_rejects_indivisible_seq_len[cp2]
```

</details>

<details>
<summary>main-tests-rank0 · 4 tests, 4 failures, 0 errors, 0 skips</summary>

```text
FAIL tests.unit_tests.rl.test_rl_utils.TestRLUtils::test_generated_pad_token_is_a_training_target[shared-unpacked-initialize_model_parallel0]
assert [] == [2]
  
  Right contains one more item: 2
  Use -v to get more diff
FAIL tests.unit_tests.rl.test_rl_utils.TestRLUtils::test_generated_pad_token_is_a_training_target[shared-packed-initialize_model_parallel0]
assert [3, 3] == [4, 4]
  
  At index 0 diff: 3 != 4
  Use -v to get more diff
FAIL tests.unit_tests.rl.test_rl_utils.TestRLUtils::test_generated_pad_token_is_a_training_target[distinct-unpacked-initialize_model_parallel0]
assert [] == [2]
  
  Right contains one more item: 2
  Use -v to get more diff
FAIL tests.unit_tests.rl.test_rl_utils.TestRLUtils::test_generated_pad_token_is_a_training_target[distinct-packed-initialize_model_parallel0]
assert [3, 3] == [4, 4]
  
  At index 0 diff: 3 != 4
  Use -v to get more diff
```

</details>

<details>
<summary>old-column-rank0 · 4 tests, 2 failures, 0 errors, 0 skips</summary>

```text
FAIL tests.unit_tests.rl.test_rl_utils.TestRLUtils::test_generated_pad_token_is_a_training_target[shared-unpacked-initialize_model_parallel0]
assert [0, 1, 2, 3, 4, 5, ...] == [2]
  
  At index 0 diff: 0 != 2
  Left contains 8 more items, first extra item: 1
  Use -v to get more diff
PASS tests.unit_tests.rl.test_rl_utils.TestRLUtils::test_generated_pad_token_is_a_training_target[shared-packed-initialize_model_parallel0]
FAIL tests.unit_tests.rl.test_rl_utils.TestRLUtils::test_generated_pad_token_is_a_training_target[distinct-unpacked-initialize_model_parallel0]
assert [0, 1, 2, 3, 4, 5, ...] == [2]
  
  At index 0 diff: 0 != 2
  Left contains 8 more items, first extra item: 1
  Use -v to get more diff
PASS tests.unit_tests.rl.test_rl_utils.TestRLUtils::test_generated_pad_token_is_a_training_target[distinct-packed-initialize_model_parallel0]
```

</details>

## Dense reference

| Context parallel size | Max absolute logprob error | Max absolute gradient error |
| --- | ---: | ---: |
| 2 | 9.5367432e-07 | 2.2351742e-08 |
| 4 | 9.5367432e-07 | 5.9604645e-08 |
