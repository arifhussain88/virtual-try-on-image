# How it works

The workflow takes one product photo and produces two images of the supplied mannequin wearing it: one with the
mannequin and one on transparency. The core idea is that the image model draws the garment, and plain code does
everything that has to be exact: placement limits, cut-out, colour, edges and both output files.

```
photo ─► checks on the photo ─► garment type (auto, editable)
      ─► 3 attempts: FLUX.2 klein draws the garment inside a region of the mannequin
      ─► each attempt: SAM 2.1 cut-out ─► clean edges ─► colour match ─► one garment layer
      ─► checks on each attempt ─► best attempt ─► mannequin PNG + transparent PNG + preview + report
```

## Fit

- **Only where the garment can be.** Each garment type has a region of the mannequin the model may draw in:
  torso and arms for tops, waist to ankles for trousers, the head for hats. Everything outside it is copied
  from the original photo, so pose, proportions and framing cannot change.
- **The model sees the mannequin and the product.** FLUX.2 klein (inpainting) gets:
  - the mannequin crop;
  - the product photo as a reference;
  - a prompt saying how the garment should sit, for example "shoulder seams on the shoulders, sleeves following
    the arms".

  That is what places collars, cuffs and hems, and gives folds that follow the body.
- **Trousers and shorts start from the product itself.**
  - **Placing:** the product photo is cut out and scaled so its waistband matches the mannequin's waist. Each leg
    is then moved onto the mannequin's leg, row by row.
  - **Narrowing:** a flat-laid trouser leg is wider than a worn one, so each leg is narrowed to a worn width, never
    narrower than the mannequin's own leg. The hip runs in a straight line from the waist to the thigh.
  - **Drawing:** the model draws over this guide. It keeps the cut, length, pockets and seams, and adds the drape.
- **Hats skip the model.** The product photo is placed on the head, scaled to the head width. A front view of a
  cap or beanie is exactly what is needed, and this cannot invent anything.
- **The mannequin's own clothes.** The mannequin wears a grey tee and grey shorts.
  - **Under a top:** the tee stays visible inside an open collar, as worn underneath.
  - **Under trousers:** the tee is tucked into the waistband. In a strip about 28 px tall above the band, the
    mannequin PNG uses the model's tucked tee, so the shirt doesn't look cut off with scissors. An untucked tee
    was rejected because it would hide the waistband's button, loops and drawcord.

## Fidelity

- **Three attempts, ranked.** Each product gets three attempts with different seeds (for legwear: two guided,
  each narrowed differently, and one plain). Each is checked, and the attempt with the lowest penalty wins.
- **Ranking favours the product.** The penalty weighs product similarity heavily: CLIP compares the cut-out
  garment with the product photo.
  - **The legwear exception:** the product photo is flat-laid, so similarity also slightly rewards a flat, boxy
    shape. For legwear, a more worn-looking guided attempt is chosen instead, if it passes every check and scores
    within 8 points of the best.
- **Colour comes from the photo, not the model.** After cutting out, the garment's colour is scaled in linear
  light so its typical colour equals the product's, measured inside the product's outline in its photo.
  Shading and texture are kept, and the colour error after matching is under 1 (ΔE) on all 22 results.
- **Details:** the prompt asks for the exact seams, stitching, closures, pockets and hardware. Closures stay as
  in the photo. A typed instruction can't change them: on the GPU, "zip fully closed" left the half-zip open in
  all three attempts, even with the instruction placed first and repeated, because the 4-step model copies the
  product photo closely. So the upload page has no instructions box; the CLI keeps `--instructions` for other
  wording.

## Masking and edges

1. **Find the garment in the render.** SAM 2.1 does this, prompted with points the garment always covers (chest,
   upper arms, thighs) and points it never covers (face, hands, feet, background).
2. **Complete the shape.** Zips, buttons, hems, linings and tied cords that the segmentation missed are put back.
3. **Remove residue.** Bare mannequin (neck, wrists, ankles), the mannequin's grey clothes and background caught
   in corners such as the underarm are removed. Real openings stay open: the inside of a collar, the gap between
   the legs, and below a hem.
4. **Soft edges.** Alpha matting (pymatting) runs in a thin band along the outline and solves both the
   transparency and the pure garment colour. Edges therefore carry no halo of mannequin or background colour, on
   light or dark backgrounds.
5. **Back to native size.** The layer is shrunk to the mannequin's 1122×1402 in premultiplied form, so the edge
   stays smooth and does not darken. Tiny loose specks are dropped. Fabric highlights are kept, as they are
   told apart from bits of backdrop by colour.

## Alignment

- **Both files come from one layer.** The mannequin PNG is the transparent PNG composited onto the base. So every
  fully opaque pixel is identical in the two files, and shape, scale and position cannot differ.
- **Checked on the saved files.** Each run reads back both PNGs and checks:
  - the size equals the mannequin's;
  - every opaque pixel matches;
  - compositing the transparent PNG reproduces the mannequin PNG exactly.

  All 22 results pass all three.
- **Model drift is undone.** The model sometimes shifts the picture by a pixel or two. The parts that must not
  change are compared with the original (ECC alignment), and the render is moved back before cutting out.
- **One documented exception:** the tucked tee strip above a waistband (trousers and shorts only).
  - **On the original base:** compositing the transparent PNG there shows the original untucked tee in that
    strip. The garment's own pixels still match exactly.
  - **In the report:** `shirt_tuck_px` gives the number of changed pixels. It is 0 for every other garment type.

## Flagged for review

A result is marked **needs review**, with the reasons written in its report, when:

- **the photo can't be trusted for detail:**
  - shorter side under 600 px;
  - blurred or enlarged (fine detail is weak compared with coarse detail);
  - garment close to the background colour;
  - uncertain outline;
- **the best attempt fails a check:**
  - grey mannequin clothes showing;
  - holes in the garment, gaps beside it, a rough waistband,
    or smudged fabric poking into a top's neck opening;
  - the mannequin moved;
  - colour far from the photo;
  - too unlike the product.

Unreadable or unsupported files are refused with a clear message before any work starts. All 22 supplied products
pass; blurred, enlarged and tiny copies of them are flagged (covered by the tests).

## A difficult case: trousers and shorts

Legwear was the hardest category, for two reasons.

**1. The cut-off tee.**
- *Problem:* the model naturally tucks the mannequin's tee into the waistband. The first versions then put the
  original loose tee back above the band, so the shirt looked cut off with scissors.
- *Fix:* the mannequin PNG now keeps the model's tucked tee in a strip just above the band. It uses only pixels
  that look like shirt or backdrop, never bare mannequin, and matches their brightness to the original. A quality
  check confirms none of the grey shorts shows.

**2. Flat-laid trousers.**
- *Problem:*
  - **Plain attempts:** without a guide, the model drew trousers that looked worn but changed details. It invented
    a cargo pocket on a jogger, dropped knee seams, and left the grey shorts band showing on shorts.
  - **Guided attempts:** with the product photo as a guide, the details were right, but the legs looked laid flat:
    boxy, straight-sided, square hems.
- *Fix:* the guide's legs are narrowed to a worn width (a flat tube looks wider than a round one), with a straight
  hip line and never narrower than the leg. On top of that, the choice prefers the most worn-looking attempt when
  the scores are close. The result keeps the pockets, seams, pleats and drawcord, and hangs like worn trousers.
  The black joggers improved the most, from balloon legs to a natural taper.

## Models and services

| Part | Model | Where it runs |
|---|---|---|
| Drawing the garment | FLUX.2 klein 4B (Black Forest Labs, Apache 2.0), inpainting, 4 steps | GPU |
| Cut-out from the render | SAM 2.1 hiera-large (Meta, Apache 2.0) | GPU or CPU |
| Type detection, similarity | CLIP ViT-B/32, LAION-2B (MIT) | GPU or CPU |
| Edges | pymatting (closed-form matting), OpenCV | CPU |

- **Services:** none. No paid API and no account are needed. Models download once from Hugging Face; none is gated.
- **Hardware:** everything fits a free 16 GB Kaggle T4, in float16 with model offloading and a T4-safe attention
  setting.
- **Garment type detection:** CLIP got all 22 supplied products right.

## Processing time

Measured on a Kaggle T4, after the models are loaded:

| Garment | Per product (3 attempts, checks, files) |
|---|---|
| Tops, belts, socks | about 160 s (median of 14; each attempt about 50 s) |
| Trousers, shorts | about 180 s (median of 8; guide building adds a little) |
| Caps, beanies | about 2 s (no image model) |

- **Model loading:** the one-time download and load at the start of a session takes a few minutes. That wasn't
  timed separately.
- **One attempt instead of three:** this would take roughly a third of the time, but then nothing can be chosen
  between.

## Cost

- **$0.** Open models, no API fees, and a free Kaggle GPU. Kaggle's free weekly GPU quota covers several hundred
  products.
- **On a paid cloud T4:** roughly $0.35–0.60 an hour, which comes to about 2–3 cents per product at 3 minutes
  each. That's an estimate from typical prices; nothing paid was used.

## Limits

- **One mannequin:** only `men_mannequin.png` is supported. The garment regions are measured on it; another
  mannequin gives a clear error rather than a bad result.
- **Garment types:** the 11 types in the brief's assets.
- **Product similarity** is a coarse check. It ranks attempts well, but fine details like a pocket shape are
  judged by eye in the preview.
- **Neck smudges:** the image model sometimes smears an open collar into the neck opening (seen on the sage
  half-zip in 2 of 3 attempts). A check flags thin fabric poking into the opening, so a clean attempt is chosen
  or the result is marked for review. A smear that blends smoothly into the collar edge could still pass.
