# UI design mockups

Clickable HTML prototypes of the upload page, made while the pipeline was still being built.
They show the layout and workflow only: nothing is generated in the browser.

- The product photos and the three result sets (midnight polo, burgundy half-zip, forest shorts) are real
  pipeline renders from an early stage of the project, shrunk to WebP.
- Scores and check values are **sample values**, not measurements. The real ones come from `vton/quality.py`.
- Other products show a "no sample render" message.

| Version | File | What changed |
|---|---|---|
| 1. First draft | [versions/v1_first_draft.html](versions/v1_first_draft.html) | Product grid, category, 3 candidates, before/after slider, report.json panel |
| 2. Full featured | [versions/v2_full_featured.html](versions/v2_full_featured.html) | Every item of the brief plus extras: detail photos, closure field, five views, 400% zoom, edge markers |
| 3. Current | [index.html](index.html) | Cut back to what the brief asks for: one upload, mannequin choice, category, Mannequin PNG / Transparent PNG / Overlay check, 200% edge zoom, review flags, both downloads |

To view one, serve this folder and open the file, for example:

```
python -m http.server 8000 --directory mockup
```

then go to `http://localhost:8000/` (current) or `http://localhost:8000/versions/v1_first_draft.html`.
Opening the files straight from disk also works in most browsers.

The "Test set · 22 products" drawer in versions 2 and 3 is for testing only and will be hidden
(`TEST_SET = false`) before submission.
