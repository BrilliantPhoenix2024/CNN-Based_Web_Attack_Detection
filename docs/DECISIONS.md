# Decisions

| ID | Classification | Decision |
|---|---|---|
| D01 | Paper-aligned | Use the reported corpus identity, URL/payload features, binary input dimensions, CNN stage order, SGD, BCE and epoch budgets. |
| D02 | Reproduction assumption | Assign dictionary IDs by decreasing training token frequency with lexical tie-breaking. Use row-major positions and set known token positions to one regardless of label or repetition. Preserve frequencies as dictionary metadata. |
| D03 | Reproduction assumption | Reserve one of 34,000 cells for unknown or capacity-excluded tokens. Fix the vocabulary limit, matrix axis order and mapping version in the encoder. |
| D04 | Reproduction assumption | Start with raw percent escapes and plus signs as literal value content. Split pairs on parameter separators and preserve text after the first equals sign. Finalize malformed-input behavior and parser tests in Phase 03. |
| D05 | Reproduction assumption | Use one sigmoid output for the malicious class. Choose and record filter sizes, strides, dense units and training hyperparameters in Phase 05. |
| D06 | Methodological improvement | Fit feature preprocessing only after splitting. Group equivalent requests and use a separate validation set for checkpoint selection. |
| D07 | Methodological improvement | Preserve prediction-level evidence and calculate metrics independently with malicious as positive. |
| D08 | Experimental extension | Add matched baselines, repeated seeds where feasible, malformed-input and unknown-token analysis, latency, and a local inference demonstration. |
| D09 | Engineering | Target Python 3.12 and CPU execution locally. Treat GPU execution on Linux/WSL as a separate environment to verify. Direct dependencies are pinned for setup and the final research environment will receive platform-specific resolved locks before the reproducibility gate. |
| D10 | Git | Preserve the configured origin and current branch. The existing remote uses underscores in its name. Use the requested display title in documentation. |
| D11 | Dataset substitution | Use publisher-supplied Scully CSIC 2010 Full RAW v02 for methodological reproduction. Use reconstructed requests as the unit, preserve source class namespace and packet index for group control, and treat published Tekerek results as literature evidence. |
| D12 | Methodological improvement | Use seed 42 with whole normalized URL/body and source groups. Quarantine mixed-label groups in full before splitting. Freeze the 60/10/30 manifest and resolve any new tokenizer-based overlap before training. |
| D13 | Reproduction assumption | Use version 1 scoped tokens over literal URL/body bytes with a lossless Latin-1 JSON transport. Keep method and headers outside primary features. Audit sequence, multiset and binary set equality. |
| D14 | Experimental extension | Phase 08 must measure quarantine and method-feature sensitivity on disjoint development-based and ambiguous quarantine folds. The primary independent test remains outside this experiment. |
| D15 | Reproduction assumption | Freeze the train-only vocabulary by descending frequency with a lexical tie-break, one OOV cell and 33,999 known positions. Use binary row-major 200 × 170 × 1 encoding. |
| D16 | Scientific gate | Final OOV/capacity projection introduced cross-partition matrix equality. Freeze all artifacts and pause model work until the user approves an evaluation remediation. Predeclare later token-length, OOV, coverage and performance-by-length analyses and retain Phase 08 sensitivity. |
| D17 | Approved remediation | Preserve the original dictionary as Candidate A. Compare seven preregistered encoders on training and validation only, with the empirical ambiguity floor as the first criterion. |
| D18 | Selected methodological extension | Seal full feature hashing with BLAKE2b-64 and seed 42. The single independent audit found no cross-partition matrix equality. Approve this extension separately before Phase 05 and preserve the original dictionary reference and exact split. |
| D19 | CNN engineering defaults | Use one two-block Flatten CNN for both A and D, one sigmoid, BCE, SGD 0.01, batch 32 and seed 42. Layer sizes and output parameterization are explicit assumptions. |
| D20 | Matched training design | Plan CNN-A-200, CNN-A-400, CNN-D-200 and CNN-D-400 as two shared 400-epoch trajectories with retained 200-epoch checkpoints. Match initial weights, order, optimizer, split and evaluation. |
| D21 | Hardware feasibility | Benchmark both approved tracks in isolated CPU processes with matched development ordinals, fixed warm-up/measurement counts, measured tails and RAM guards. Keep batch 32 as the approved protocol default. |
| D22 | Training execution gate | Prefer an authorized GPU-capable environment for a target-hardware pilot before full training. Preserve both tracks, the same architecture and all partition boundaries. |
| D23 | Verified GPU pilot | Both five-epoch Colab T4 runs passed local archive, checkpoint and optimizer-state audit. Use the observed timings for Phase 06C planning, preserve the frozen development/test boundaries, and require separate full-training approval. |
| D24 | Full GPU segmentation | Keep A/D full training separate from the pilots. Use absolute GPU targets 100, 200, 300, and 400 on the same sealed inputs, compare initial weights, verify optimizer counters and snapshot hashes, and preserve fixed and earliest best-validation checkpoints for both approved budgets. |
| D25 | Segment 2 recovery and limitations | Preserve the verified epoch-200 snapshots and follow the existing stale-lock procedure after excluding an active session. Interpret the single-seed validation gap and density shift within the development split. |
