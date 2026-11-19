# Frozen original serial decoder fixtures

119 common models cover Xverse, InternLM2, Exaone, SmolLM3, dense Granite, dense MiniCPM, Arcee, Orion and CodeShell.

All model bytes were generated once by the frozen original writer/quantizers. Each host has separate complete-vocabulary and public RopeExt captures. Original source, caller, request, provider and report pins are in PROVENANCE.json and catalogue.json. These are tiny synthetic CPU inputs, not pretrained certification.

Full-model budget is 0.0002 + 0.00002*abs(reference), with exact greedy IDs. Helper words require exact matching-host F32 bits. All records must be consumed. No expected values or tolerances may be regenerated/changed following candidate failure.
