# sMRI parity report

This page compares the port's IQMs with standard MRIQC's, for the test T1w of the baseline (`sub-50137` of MRIQC's CI dataset). The baseline ran MRIQC 26.1.0 twice, with `--random-seed 42` and one thread per process; the port ran through `main` with the same settings (`random_seed=42`, and one thread, the default of `AnatSettings`), in the dev container, on `linux/amd64`.

**Result:** all 68 IQMs are equal to run 1's (difference 0), and the port's two files (`+iqms.parquet` and `+iqms.json`) are identical to run 1's, byte for byte. Run 2 is equal to run 1 too. `qi_1` is 0 everywhere because the artefact mask is empty on this T1w, so its match shows less than the others.

## Commands
From the root of the repository, with the baseline unpacked into `baseline/` (README, *The baseline*), start the dev container:
```bash
docker run --rm -it \
-u "$(id -u):$(id -g)" \
-v "$PWD":/work \
-v "$PWD/baseline":/baseline:ro \
-e MRIQC_FLYTE_BASELINE=/baseline \
ghcr.io/nipreps/mriqc-flyte:dev
```
Inside it, run the port on the baseline's own input, with the baseline's seed. `flyte run --local` can't take an `AnatInput`, so it runs from Python. It takes about 7 minutes, and the two IQM files go next to this page:
```bash
python3 - <<'EOF'
import flyte

from mriqc_flyte.main import collect_inputs, main
from mriqc_flyte.settings import AnatSettings

flyte.init()
settings = AnatSettings(synthstrip_model="/opt/freesurfer/models/synthstrip.1.pt", random_seed=42)
flyte.run(main, inputs=collect_inputs("/baseline/bids"), settings=settings, output_dir="/tmp/parity")
EOF
cp /tmp/parity/sub-50137/anat/sub-50137_T1w+iqms.* docs/parity-smri/
```
Then print the table. The script compares both baseline runs with the files in `docs/parity-smri/` (its defaults), and the table below is its section *Parity table*:
```bash
python3 scripts/parity_smri.py
```

## Versions
- MRIQC 26.1.0
- ANTs 2.6.5-gfdce4d2
- AFNI 26.2.05
- Flyte 2.12.5
- Dev container (`docker inspect ghcr.io/nipreps/mriqc-flyte:dev`)
    - tag: `dev`
    - digest: `sha256:bcd5cdb37777416645d00024e2cadc233963c339a5083472a89731b8b89439f1`

## Platform
The port and the table ran on a Linux laptop (`linux/amd64`), and the port is compared with the `amd64` runs of the baseline. MRIQC's own numbers differ slightly between `amd64` and `arm64` (README, *The baseline*), so the comparison holds only against the baseline of the same platform: on an `arm64` machine, compare with the `arm64` runs.

## Table
The output of `scripts/parity_smri.py`, one row per IQM: run 1's value, the port's, the differences of the port and of run 2 to run 1, and whether the port matches exactly. The differences are relative to run 1 (`compare_iqms()`), or absolute where run 1 is 0. `test_parity_smri_baseline` checks that this table is the script's output whenever the tests run with the baseline.
|metric|run-1's value|port's value|relative diff of port to run-1|relative diff of run-2 to run-1|port matches|
|---|---|---|---|---|---|
|cjv|0.5985897887323944|0.5985897887323944|0.0|0.0|True|
|cnr|1.612187801355125|1.612187801355125|0.0|0.0|True|
|efc|0.6958|0.6958|0.0|0.0|True|
|fber|7842.31|7842.31|0.0|0.0|True|
|fwhm_avg|4.19622|4.19622|0.0|0.0|True|
|fwhm_x|4.03171|4.03171|0.0|0.0|True|
|fwhm_y|4.56289|4.56289|0.0|0.0|True|
|fwhm_z|3.99406|3.99406|0.0|0.0|True|
|icvs_csf|0.2664978185392395|0.2664978185392395|0.0|0.0|True|
|icvs_gm|0.37985229847255375|0.37985229847255375|0.0|0.0|True|
|icvs_wm|0.35364988298820677|0.35364988298820677|0.0|0.0|True|
|inu_med|0.693314790725708|0.693314790725708|0.0|0.0|True|
|inu_range|0.38622654378414156|0.38622654378414156|0.0|0.0|True|
|qi_1|0.0|0.0|0.0|0.0|True|
|qi_2|0.0015885133129633824|0.0015885133129633824|0.0|0.0|True|
|rpve_csf|4.996029970472518|4.996029970472518|0.0|0.0|True|
|rpve_gm|4.902468728433714|4.902468728433714|0.0|0.0|True|
|rpve_wm|5.027024837843962|5.027024837843962|0.0|0.0|True|
|size_x|208.0|208.0|0.0|0.0|True|
|size_y|256.0|256.0|0.0|0.0|True|
|size_z|176.0|176.0|0.0|0.0|True|
|snr_csf|2.190788210816293|2.190788210816293|0.0|0.0|True|
|snr_gm|4.760126303539682|4.760126303539682|0.0|0.0|True|
|snr_total|5.214869769670952|5.214869769670952|0.0|0.0|True|
|snr_wm|8.693694794656881|8.693694794656881|0.0|0.0|True|
|snrd_csf|10.105987032707464|10.105987032707464|0.0|0.0|True|
|snrd_gm|14.662704400133595|14.662704400133595|0.0|0.0|True|
|snrd_total|15.279289918498188|15.279289918498188|0.0|0.0|True|
|snrd_wm|21.069178322653507|21.069178322653507|0.0|0.0|True|
|spacing_x|1.0|1.0|0.0|0.0|True|
|spacing_y|1.0|1.0|0.0|0.0|True|
|spacing_z|1.0|1.0|0.0|0.0|True|
|summary_bg_k|344.179|344.179|0.0|0.0|True|
|summary_bg_mad|0.0|0.0|0.0|0.0|True|
|summary_bg_mean|7.1373|7.1373|0.0|0.0|True|
|summary_bg_median|0.0|0.0|0.0|0.0|True|
|summary_bg_n|2972203.0|2972203.0|0.0|0.0|True|
|summary_bg_p05|0.0|0.0|0.0|0.0|True|
|summary_bg_p95|43.0|43.0|0.0|0.0|True|
|summary_bg_stdv|29.0423|29.0423|0.0|0.0|True|
|summary_csf_k|3.4127|3.4127|0.0|0.0|True|
|summary_csf_mad|151.0377|151.0377|0.0|0.0|True|
|summary_csf_mean|434.7385|434.7385|0.0|0.0|True|
|summary_csf_median|448.0|448.0|0.0|0.0|True|
|summary_csf_n|486028.59462834767|486028.59462834767|0.0|0.0|True|
|summary_csf_p05|97.0|97.0|0.0|0.0|True|
|summary_csf_p95|742.0|742.0|0.0|0.0|True|
|summary_csf_stdv|204.4924|204.4924|0.0|0.0|True|
|summary_gm_k|-0.5479|-0.5479|0.0|0.0|True|
|summary_gm_mad|93.0197|93.0197|0.0|0.0|True|
|summary_gm_mean|658.9702|658.9702|0.0|0.0|True|
|summary_gm_median|650.0|650.0|0.0|0.0|True|
|summary_gm_n|692760.1877002959|692760.1877002959|0.0|0.0|True|
|summary_gm_p05|448.0|448.0|0.0|0.0|True|
|summary_gm_p95|915.0|915.0|0.0|0.0|True|
|summary_gm_stdv|136.5509|136.5509|0.0|0.0|True|
|summary_wm_k|2.5221|2.5221|0.0|0.0|True|
|summary_wm_mad|76.9798|76.9798|0.0|0.0|True|
|summary_wm_mean|915.3364|915.3364|0.0|0.0|True|
|summary_wm_median|934.0|934.0|0.0|0.0|True|
|summary_wm_n|644973.2180225307|644973.2180225307|0.0|0.0|True|
|summary_wm_p05|709.0|709.0|0.0|0.0|True|
|summary_wm_p95|1058.0|1058.0|0.0|0.0|True|
|summary_wm_stdv|107.4341|107.4341|0.0|0.0|True|
|tpm_overlap_csf|0.24146729821644286|0.24146729821644286|0.0|0.0|True|
|tpm_overlap_gm|0.5486150043222449|0.5486150043222449|0.0|0.0|True|
|tpm_overlap_wm|0.5550764489453333|0.5550764489453333|0.0|0.0|True|
|wm2max|0.40360844664636647|0.40360844664636647|0.0|0.0|True|
