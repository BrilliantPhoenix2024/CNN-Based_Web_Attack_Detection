# Phase 06C completion report template

**Status** [Segment 1 verified](PHASE_06C_SEGMENT_100_REPORT.md). Fill the remaining fields using actual verified segment imports.

## Input and execution evidence

- Record the sealed development archive SHA-256, CNN configuration, split and encoder fingerprints.
- Record the observed CUDA devices, forward and gradient probe, Python/TensorFlow/Keras versions, and whether hardware or software changed between segments.
- Record identical initialization fingerprints and verify separate run directories and histories for A and D.
- Verify that independent test inputs and predictions are absent from this workflow.

## Segments and checkpoints

For each track and segment, record actual start and end epochs, saved optimizer iteration count, archive SHA-256, verified checkpoints, elapsed wall time, process memory, interruptions, and recovery attempts. Compare the observed counters with 108,600, 217,200, 325,800, and 434,400 at the four planned endpoints. Preserve both fixed and earliest best-validation checkpoints for each 200/400 budget. Verify weights and optimizer state by loading the returned checkpoints.

## Results and limitations

Record fixed-epoch, earliest best-validation and mean metrics within each budget. Generate training and validation curves from the imported histories. Quantify generalization gaps and validation stability and discuss the observed feature-density shift from the pilots. Document any numerical instability and the resulting safe stop. Keep independent test inference for its separate gate.

## Approval

Record regression results, staged path proposal, source status, and Git-ignored artifact locations. Propose `Phase 06C: Complete matched CNN training trajectories and preserve experimental checkpoints` only after both full trajectories are genuinely complete and verified. Commit only after explicit approval.

**Progress update** [Segment 2 verified](PHASE_06C_SEGMENT_200_REPORT.md). Segment 3 awaits approval.

**Progress update** [Segment 300 audit and provisional Segment 400 progress](PHASE_06C_SEGMENT_300_REPORT.md). Final archive validation remains open.
