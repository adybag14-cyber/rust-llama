# Gemma and Gemma2 inference fixtures

Independent frozen C API captures on native MSVC and GNU CPU profiles, with F32 KV, one worker and flash disabled. The 79 inputs include 57 executable configurations and explicit source-error or unsupported boundaries. Expected floats are losslessly stored as little-endian F32 with whole-row deduplication. See provenance.json for source, generator, libraries, comparison bounds and preserved fixture corrections.

The fixture inputs are synthetic and do not establish pretrained quality. Gemma2 tests exercise both normal and sliding layers, pre-dot Q scaling, independent head widths, post norms, soft caps and the 46-layer attention-scale special case.
