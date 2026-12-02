# at-work

Source for my personal site: https://alyzaabdullah.github.io/at-work/

One HTML file and my CV. No frameworks, no build step, no tracking scripts.

To add a photo, put `photo.jpg` in this folder and replace the `<div class="mono" aria-hidden="true">AA</div>` line in `index.html` with:

```html
<img class="mono" src="photo.jpg" alt="Alyza Abdullah" style="object-fit:cover">
```

## SYNC longitudinal analysis example

`example-longitudinal.html` works through what many sessions per child can show, on a larger simulated dataset where every effect has a known built-in value. To rebuild it:

```
python generate_longitudinal.py .            # the simulated data (add a seed for a different dataset)
python analyze_longitudinal.py . .           # the analysis; writes longitudinal_results.json
Rscript crosscheck_longitudinal.R . sync_longitudinal_r_check.json   # the same models in lme4, nlme and glmmTMB
python build_longitudinal_page.py sync_longitudinal_results.json sync_longitudinal_recovery_check.json example-longitudinal.html sync_longitudinal_r_check.json
```

`recovery_check.py` counts how often the analysis recovers the built-in values across several simulated datasets. All data are simulated; no real participants are involved.
