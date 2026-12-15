mriqc-flyte
===========

*MRIQC*'s image quality workflows, ported from `nipype <https://nipype.readthedocs.io>`__
to the `Flyte 2 <https://www.union.ai/docs/v2/flyte/>`__ orchestrator.

.. warning::

   Work in progress. Started as an ISC (HES-SO Valais-Wallis) semester project in
   November 2026. The supported tool remains `MRIQC <https://github.com/nipreps/mriqc>`__.

What this is
------------
`MRIQC <https://mriqc.readthedocs.io>`__ extracts image quality metrics (IQMs) from structural
(sMRI), functional (fMRI) and diffusion (dMRI) MRI. Today its processing graph is built and
executed with nipype. This repository re-expresses that graph as Flyte 2 tasks:

* **Stage 1:** each Flyte task wraps one of MRIQC's existing interfaces, so results stay
  numerically identical to MRIQC.
* **Stage 2:** tasks call the underlying tools directly and nipype is no longer needed.

The port starts with the sMRI workflow. See `docs/roadmap.md <docs/roadmap.md>`__ for the plan
and `docs/primer.md <docs/primer.md>`__ for a primer on MRIQC and Flyte.

Getting started
---------------
Development happens inside the dev container: MRIQC's own image of the release pinned in
``pyproject.toml`` (ANTs, AFNI, SynthStrip, Python 3.13), plus this package's dependencies.
From a clone of your fork (``CONTRIBUTING.md``, *Your fork*):

.. code-block:: bash

   docker run --rm -it -u "$(id -u):$(id -g)" -v "$PWD":/work ghcr.io/nipreps/mriqc-flyte:dev
   pytest   # inside the container

The repository is mounted at ``/work`` and found through ``PYTHONPATH``, so there is nothing to
install. The image runs natively on ``linux/amd64`` and ``linux/arm64`` (Apple-silicon Macs),
as MRIQC's. It is built by the *Dev container* workflow from ``Dockerfile`` and
``docker-bake.hcl``. The versions of its tools and main packages are in the image labels
(``docker inspect``) and in ``/opt/mriqc-flyte/versions.json``, with the full package lists
beside it. The onboarding issues (label ``onboarding``) take it from there.

The baseline
~~~~~~~~~~~~
The tests compare the port with the **baseline**: standard MRIQC (the pinned release, in its
own image) run twice on the test T1w (sub-50137 of MRIQC's CI dataset), keeping every node's
outputs. MRIQC ran with ``--random-seed 42`` and one thread per process, so the two runs are
identical, as the release notes show. MRIQC's numbers differ slightly between ``amd64`` and
``arm64``, so the baseline has a pair of runs for each: take the one of your machine. It is
published as the pre-release ``baseline-t1w-26.1.0``. Download and unpack it once:

.. code-block:: bash

   url=https://github.com/nipreps/mriqc-flyte/releases/download/baseline-t1w-26.1.0
   case "$(uname -m)" in x86_64) arch=amd64 ;; *) arch=arm64 ;; esac
   mkdir -p baseline && cd baseline
   for f in bids.tar.gz run-1-$arch.tar.gz run-2-$arch.tar.gz SHA256SUMS; do
       curl -fLO "$url/$f"
   done
   grep -E "bids|$arch" SHA256SUMS | shasum -a 256 -c && for f in *.tar.gz; do tar -xzf "$f"; done
   cd ..

Then mount it at ``/baseline`` and point ``MRIQC_FLYTE_BASELINE`` to it. The baseline was
produced there, so the paths stored in its result files resolve as they are:

.. code-block:: bash

   docker run --rm -it -u "$(id -u):$(id -g)" \
       -v "$PWD":/work -v "$PWD/baseline":/baseline:ro -e MRIQC_FLYTE_BASELINE=/baseline \
       ghcr.io/nipreps/mriqc-flyte:dev

The tests that need it are skipped when ``MRIQC_FLYTE_BASELINE`` is unset, as on GitHub Actions.

With the baseline mounted, the tests run the real programs, so a plain ``pytest`` grows to
minutes as the port does (about 12 min for the whole sMRI port, on a recent x86 machine). The
tests that run the whole pipeline carry the ``pipeline`` marker, and a plain ``pytest`` leaves
them out: run them before opening a pull request that changes the pipeline. For a quick check,
run one file, or the tests GitHub Actions runs (under a minute):

.. code-block:: bash

   pytest -m pipeline   # the end-to-end tests only
   pytest test/test_<one file>.py
   pytest -m "not baseline and not binaries"

Running the sMRI port
---------------------
Run the commands below from the root of your clone. You need:

- The dev container image (``ghcr.io/nipreps/mriqc-flyte:dev``).
- A BIDS dataset, its root folder (the one with ``dataset_description.json`` and the
  ``sub-*`` folders) mounted at ``/data``. For the test T1w, MRIQC's test dataset
  ``circle-tests`` will do (120 MB):

  .. code-block:: bash

     mkdir -p data && cd data
     curl -fL -o circle-tests.tar.gz https://files.osf.io/v1/resources/fvuh8/providers/osfstorage/5b6c9950fed49e001a7885b6
     tar -xzf circle-tests.tar.gz   # makes data/circle-tests/
     cd ..

- An output folder, mounted at ``/out``.

Running with Python
~~~~~~~~~~~~~~~~~~~
This workflow can't be called from a simple ``flyte run --local ...`` because one of the inputs
(``AnatInput``) for the ``main`` task contains a ``dict[str, Any]`` which cannot be parsed by Flyte's CLI.

In the root of your clone, create a script (for example ``run_smri.py``) that collects the
inputs and launches the workflow:

.. code-block:: python

   import flyte
   from mriqc_flyte.main import collect_inputs, main
   from mriqc_flyte.settings import AnatSettings

   flyte.init()

   inputs = collect_inputs("/data")

   # run only on test subject
   inputs = [i for i in inputs if i.entities["subject"] == "50137"]

   settings = AnatSettings(
      synthstrip_model="/opt/freesurfer/models/synthstrip.1.pt",
      random_seed=42
   )

   outputs = flyte.run(
      main,
      inputs=inputs,
      settings=settings,
      output_dir="/out",
   ).outputs()[0]

   for out in outputs:
      print(out.iqms.iqms.path)
      print(out.iqms.sidecar.path)
      print(out.html_report.path)

You can then run the script using:

.. code-block:: bash

   mkdir -p out
   docker run --rm \
   -u "$(id -u):$(id -g)" \
   -v "$PWD":/work \
   -v "$PWD/out":/out \
   -v "$PWD/data/circle-tests":/data:ro \
   ghcr.io/nipreps/mriqc-flyte:dev \
   python3 run_smri.py

Create ``out/`` first, as above: otherwise Docker creates it, owned by root, and the port can't
write the IQM files there. For your own dataset, mount its root folder at ``/data`` instead of
``data/circle-tests``.

Outputs
~~~~~~~

- A single test ``T1w`` takes roughly 5 minutes on a modern laptop.
- When running in local mode, the output files (``.parquet`` and ``.json``) are saved to ``{output_dir}/sub-{participant}/anat``
- If participant had multiple visits, the output files will be a folder further: ``{output_dir}/sub-{participant}/ses-{session}/anat``
- To get the exact same outputs as the MRIQC baseline, use ``random_seed=42``

Reading the results
~~~~~~~~~~~~~~~~~~~
The output is a Parquet file and its JSON sidecar.

To read the table, in the dev container (because it has pandas), with ``out/`` mounted at ``/out`` as
above:

.. code-block:: python

   import pandas as pd

   df = pd.read_parquet("/out/sub-50137/anat/sub-50137_T1w+iqms.parquet")
   print(df.head())

Messages you can ignore
~~~~~~~~~~~~~~~~~~~~~~~

Here's a proposal for how to filter out MRIQC's logging output:

- ``INFO`` traces report progress and ignoring them is completely safe, for example:

.. code-block:: text

   INFO     | nipype.interface | stdout 2026-12-13T09:58:08.537620:Masked image saved to: clipped_corrected_desc-brain.nii.gz

- ``SyntaxWarning: invalid escape sequence '\.'``, from svgutils, the first time a report is drawn. Since Python 3.12, Python warns about the backslash in one of svgutils' regular expressions, which still matches what it should:

  .. code-block:: text

     /app/.pixi/envs/mriqc/lib/python3.13/site-packages/svgutils/compose.py:379: SyntaxWarning: invalid escape sequence '\.'
       m = re.match("([0-9]+\.?[0-9]*)([a-z]+)", measure)

- Many nipype-issued warnings are innocuous and/or not actionable by the user, for example, this one about the variability of the background:

  .. code-block:: text

     WARNING  | nipype.interface | Estimated signal variation in the background was too small (MAD=0.0, sigma=29.0423)

- Nipype-issued `INFO` traces only surface routine tooling outputs:

  .. code-block:: text

     INFO     | nipype.interface | stderr 2026-12-14T22:59:12.763375:*+ WARNING: Using the 'Classic' Gaussian FWHM is not recommended :(
     INFO     | nipype.interface | stderr 2026-12-14T22:59:12.764688:*+ WARNING:   If you are performing spatial transformations on an oblique dset,
     INFO     | nipype.interface | stderr 2026-12-14T22:59:12.938338:*+ WARNING: -demed and/or -corder and/or -unif ignored: only 1 input sub-bricks
     INFO     | nipype.interface | stderr 2026-12-14T22:59:18.386407:sh: 1: 1dplot: not found

Known differences from MRIQC
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Some differences from MRIQC are by design:

- Human scans only: MRIQC 26.1 also takes rat scans (``--species rat``).
- ``T1w`` and ``T2w`` only: MRIQC 26.1 also accepts ``FLAIR`` images.
- Local mode only
- No HTML report: the port saves the report's two mosaics as reportlets, but it doesn't build the final HTML report at the time of merging this PR.

See `docs/parity-smri.md <docs/parity-smri.md>`__ for how the port's IQMs compare with MRIQC's on the test ``T1w``.

Contributing
------------
See `CONTRIBUTING.md <CONTRIBUTING.md>`__. This project follows the
`NiPreps community guidelines <https://www.nipreps.org/community/>`__.

License
-------
Apache License 2.0. See `LICENSE <LICENSE>`__ and `NOTICE <NOTICE>`__.
