# Examples

The three examples the brief asks for, made by the pipeline with no retouching. Each folder is complete on its
own: the product photo, the mannequin reference, both output PNGs, an overlay preview and the run's report.

| Brief | Example | Product photo | Result |
|---|---|---|---|
| Short-sleeved top | Midnight piqué polo | [product_midnight_pique.png](pique-polo-midnight/product_midnight_pique.png) | [pique-polo-midnight/](pique-polo-midnight/) |
| Zippered midlayer | Burgundy fleece half-zip | [product_burgundy_fleece.png](fleece-half-zip-burgundy/product_burgundy_fleece.png) | [fleece-half-zip-burgundy/](fleece-half-zip-burgundy/) |
| Shorts or trousers | Forest technical shorts | [product_forest_technical.png](technical-shorts-forest/product_forest_technical.png) | [technical-shorts-forest/](technical-shorts-forest/) |

In each folder:

| File | What |
|---|---|
| `product_*.png` | the product photo the run started from (copied from `assets/`) |
| `mannequin_reference.png` | the supplied mannequin, 1122×1402 (copied from `assets/`) |
| `*_mannequin.png` | the garment worn on the supplied mannequin, 1122×1402 |
| `*_transparent.png` | the same garment on transparency, 1122×1402, lined up with the mannequin PNG |
| `*_preview.png` | product photo, mannequin PNG, and the transparent PNG on checkerboard, white, dark and the original mannequin |
| `*_report.json` | status, chosen attempt, and every attempt's checks |

## Polo

![polo](pique-polo-midnight/pique-polo-midnight_preview.png)

- **Fit:** shoulder seams on the shoulders, the collar standing and open, and the sleeves ending on the upper arm.
- **Detail:** the piqué texture, two-button placket and ribbed cuffs are kept.
- **Opening:** the mannequin's grey tee shows inside the open collar, as worn underneath. In the transparent PNG
  the collar opening is empty.

## Half-zip

![half-zip](fleece-half-zip-burgundy/fleece-half-zip-burgundy_preview.png)

- **Detail:** the zip is half open as in the photo, with its pull. The stand collar and the raglan seams are
  kept, and so is the fleece texture.
- **Fit:** the sleeves follow the arms down to the cuffs over the hands, and the hem falls over the grey shorts.
- **Opening:** the collar opening is clear in the transparent PNG.

## Shorts

![shorts](technical-shorts-forest/technical-shorts-forest_preview.png)

- **Detail:** the zip pockets, the button, the belt loops and the diagonal panel seams are kept.
- **Fit:** the waistband sits at the waist with the tee tucked in, and the legs hang as worn, not laid flat.
- **The documented exception:** to tuck the tee, the mannequin PNG changes a thin strip of tee just above the
  waistband (`shirt_tuck_px` in the report: 3,198 px). So laying the transparent PNG on the *original*
  mannequin differs from the mannequin PNG only in that strip.

## Checks

All three are **pass**, with no review flags. Read back from these files:

| Example | Size | Opaque pixels that differ | Transparent PNG laid on the original mannequin |
|---|---|---|---|
| Polo | 1122×1402 | 0 | identical |
| Half-zip | 1122×1402 | 0 | identical |
| Shorts | 1122×1402 | 0 | identical except the tucked-tee strip |

Colour error after matching (ΔE against the product photo): 0.2 to 0.4.

## Time

These were rendered on a free Kaggle T4. Measured per product, for 3 attempts plus checks and files:

| Example | Run | Time | Attempt chosen |
|---|---|---|---|
| Polo | notebook v5 | 194 s | 1 of 3 |
| Half-zip | notebook v5 | 158 s | 3 of 3 |
| Shorts | notebook v7 | 179 s | 2 of 3 |

The `seconds` value inside these reports is shorter. After the Kaggle runs, the saved renders were finished and
checked again locally with the final code, which skips the GPU drawing step. The half-zip's chosen attempt
changed then, because a false alarm in the "grey clothes showing" check was fixed.
