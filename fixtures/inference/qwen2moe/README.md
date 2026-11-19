# Frozen original Qwen2-MoE fixtures

21 common tiny models were generated once by the pinned MSVC original. Each has separate complete MSVC and GNU QW2MOE1 captures. The original reports, common model provenance, source witnesses and process closure are bound by PROVENANCE.json. These are original fixtures; candidate execution and family admission remain separate root-owned steps.

The retained checker consumes every expert trace and both 8-token schedules, with exact EOF. Finite expert-stage words and selected IDs match the same host exactly. Gate-dependent NaNs retain classification, without comparing payload/sign. Complete vocabulary rows use abs(error) <= 0.0002 + 0.00002*abs(reference), with exact greedy IDs. Original expectations and these budgets must not change after candidate failure.

The durable test is `cargo test -p llama-inference --test qwen2moe_original -- --exact frozen_original_expert_stages_and_cache_schedules`. It is one test per supported host, replaying all 21 models, 168 traces, 172032 complete-vocabulary words and 336 greedy IDs. This does not certify a pretrained model, NativeContext, C ABI, Windows CRT image census or a full generator dependency census.
