# Component separation

::: megatop.pipeline.parametric_separater

## Reconstruction of the component maps

The spectral parameters are always fitted on common-beam maps. `parametric_sep_pars.reconstruction`
selects how the component maps are then made:

| `reconstruction` | Weights | Applied to | Beam of the CMB map |
|---|---|---|---|
| `common_beam` (default) | per pixel | common-beam maps | `common_beam_correction` |
| `native_beams` | per pixel | native-resolution maps | $\sum_\nu W_\nu b_\ell^\nu$ |
| `per_ell_weights` | per multipole | native-resolution maps | `per_ell_output_beam` |

With `native_beams`, foregrounds leak into the CMB map where the beams differ. See
`megatop.utils.reconstruction` for details.
