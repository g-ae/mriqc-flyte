# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright The NiPreps Developers <nipreps@gmail.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# We support and encourage derived works from this project, please read
# about our expectations at
#
#     https://www.nipreps.org/community/licensing/
#
"""sMRI tasks and the anat_qc parent task"""

import asyncio
import shutil
import tempfile
import typing
from numbers import Integral
from pathlib import Path

from flyte.io import File
from niworkflows.interfaces.reportlets.registration import SpatialNormalizationRPT
from templateflow.api import get as get_template

from mriqc_flyte._helpers import (
    localize,
    new_workdir,
    run_interface,
    upload,
    upload_list,
)
from mriqc_flyte.env import anat_env
from mriqc_flyte.models import (
    QI2,
    AirMasks,
    AnatInput,
    AnatQC,
    HeadMask,
    IQMFiles,
    Mosaics,
    Normalization,
    Registration,
    Reportlet,
    Segmentation,
    SkullStrip,
)
from mriqc_flyte.settings import AnatSettings
from mriqc_flyte.shared import (
    estimate_fwhm,
    plot_mosaic_impl,
    skullstrip,
    write_reportlet,
)


def conform_impl(in_file: str, cwd: str | Path) -> str:
    """Conform the input image (MRIQC's ``conform`` node).

    Drops a trailing fourth dimension of size one and reorients
    the array to RAS (array axes running towards the subject's Right, Anterior and Superior).

    Returns a path to the conformed image (`cwd/{prefix}_conformed{ext}`)
    """
    from mriqc.interfaces import ConformImage

    outputs = run_interface(ConformImage(check_dtype=False), cwd=cwd, in_file=in_file)
    return outputs["out_file"]


@anat_env.task
async def conform(in_file: File) -> File:
    """Conform the input scan, the first step of the sMRI workflow."""
    (in_path,) = await localize(in_file)
    cwd = new_workdir(tempfile.gettempdir(), "conform")
    out_path = conform_impl(in_path, cwd)
    return await upload(out_path)


def project_tpms_impl(tpms, reference, inv_xfm, ants_float, cwd) -> list[str]:
    """Resample the template's tissue maps into the subject's space (``tpms_std2t1w``).

    One map at a time, with the inverse transform of the registration. Returns the paths of
    the resampled maps, in the order of ``tpms``.
    """
    from niworkflows.interfaces.fixes import FixHeaderApplyTransforms

    outputs = []

    for tpm in tpms:
        out = run_interface(
            FixHeaderApplyTransforms(
                dimension=3, default_value=0, interpolation="Gaussian", float=ants_float
            ),
            cwd=cwd,
            input_image=tpm,
            reference_image=reference,
            transforms=[inv_xfm],
        )

        outputs.append(out["output_image"])

    return outputs


@anat_env.task
async def project_tpms(
    reference: File, inv_xfm: File, template_id: str, ants_float: bool
) -> list[File]:
    """Resample the template's tissue maps (CSF, GM, WM) into the subject's space."""
    reference_path, inv_xfm_path = await localize(reference, inv_xfm)
    cwd = new_workdir(tempfile.gettempdir(), "tpms_std2t1w")
    tpms = [
        str(p)
        for p in get_template(
            template_id, suffix="probseg", resolution=1, label=["CSF", "GM", "WM"]
        )
    ]

    # tpms is a list[str] with a path. the only thing that changes in that path is the label,
    # Later steps pick the maps by position: check TemplateFlow's order, as MRIQC relies on it
    for tpm, label in zip(tpms, ["CSF", "GM", "WM"], strict=True):
        assert f"_label-{label}_" in Path(tpm).name, f"{tpm} is not the {label} map"

    out = project_tpms_impl(tpms, reference_path, inv_xfm_path, ants_float, cwd)

    return [await upload(s) for s in out]


def register_impl(
    moving,
    moving_mask,
    modality,
    template_id,
    flavor,
    nthreads,
    ants_float,
    seed: int | None,
    cwd,
) -> dict[str, str]:
    """Register the bias-corrected image to the template (MRIQC's ``SpatialNormalization``).

        ``seed`` is ANTs' own seed (``AnatSettings.ants_seed``, derived from the random seed),
    passed as ``ANTS_RANDOM_SEED``. With one thread, the transform then equals MRIQC's for the same
    random seed; with ``None``, it changes from run to run.

    Returns the paths of the composite transform from the subject to the template, of its
    inverse and of the report, as ``fwd_xfm``, ``inv_xfm`` and ``report``.
    """
    reference_mask = str(get_template(template_id, resolution=2, desc="brain", suffix="mask"))
    outputs = run_interface(
        SpatialNormalizationRPT(generate_report=True),
        cwd,
        moving_image=moving,
        moving_mask=moving_mask,
        reference=modality,
        reference_mask=reference_mask,
        flavor=flavor,
        num_threads=nthreads,
        float=ants_float,
        template=template_id,
        environ=None if seed is None else {"ANTS_RANDOM_SEED": str(seed)},
    )
    return {
        "fwd_xfm": outputs["composite_transform"],
        "inv_xfm": outputs["inverse_composite_transform"],
        "report": outputs["out_report"],
    }


@anat_env.task
async def register(
    moving: File,
    moving_mask: File,
    modality: str,
    template_id: str,
    flavor: str,
    nthreads: int,
    ants_float: bool,
    seed: int | None,
) -> Registration:
    """Register the bias-corrected image to the template."""
    moving, moving_mask = await localize(moving, moving_mask)
    cwd = new_workdir(tempfile.gettempdir(), "mni_registration")
    out = register_impl(
        moving,
        moving_mask,
        modality,
        template_id,
        flavor,
        nthreads,
        ants_float,
        seed,
        cwd,
    )
    reg = Registration(
        fwd_xfm=await upload(out["fwd_xfm"]),
        inv_xfm=await upload(out["inv_xfm"]),
        report=await upload(out["report"]),
    )
    return reg


def head_mask_impl(in_file, brainmask, wm_tpm, seed, cwd) -> dict[str, str]:
    """Compute the head mask and the denoised image (MRIQC's ``HeadMaskWorkflow``).

    ``_enhance`` replaces the brightest voxels with noise seeded by ``seed``, the gradient of
    the enhanced image is thresholded into the head mask, and the denoised image is the
    enhanced image within the brain mask. Returns their paths as ``head_mask`` and
    ``denoised``.
    """
    from mriqc.workflows.anatomical.base import (
        _enhance,
        gradient_threshold,
        image_gradient,
    )
    from niworkflows.interfaces.nibabel import ApplyMask

    # path/to/filename.nii.gz -> filename
    in_file_name = str(in_file).split("/")[-1].split(".")[0]
    cwd = Path(cwd)

    # Enhance
    enhance_out_file = cwd / f"{in_file_name}_enhanced.nii.gz"
    _enhance(in_file=in_file, wm_tpm=wm_tpm, out_file=str(enhance_out_file), seed=seed)

    # Grad
    gradient_out_file = cwd / f"{in_file_name}_enhanced_grad.nii.gz"
    image_gradient(in_file=enhance_out_file, brainmask=brainmask, out_file=str(gradient_out_file))

    # GradientThreshold
    grad_thresh_out_file = cwd / f"{in_file_name}_enhanced_grad_gradmask.nii.gz"
    gradient_threshold(
        in_file=gradient_out_file,
        brainmask=brainmask,
        out_file=str(grad_thresh_out_file),
    )

    applied_mask = run_interface(
        ApplyMask(),
        cwd,
        in_file=enhance_out_file,
        in_mask=brainmask,
    )

    return {
        "head_mask": str(grad_thresh_out_file),
        "denoised": applied_mask["out_file"],
    }


@anat_env.task
async def head_mask(corrected: File, mask: File, tpms: list[File], seed: int | None) -> HeadMask:
    """Compute the head mask and the denoised image that Atropos segments."""
    # The WM map by position (CSF, GM, WM): MRIQC finds it by name, which Flyte may change
    corrected, mask, tpm = await localize(corrected, mask, tpms[2])
    cwd = new_workdir(tempfile.gettempdir(), "head_mask")

    out = head_mask_impl(in_file=corrected, brainmask=mask, wm_tpm=tpm, seed=seed, cwd=cwd)

    return HeadMask(
        head_mask=await upload(out["head_mask"]), denoised=await upload(out["denoised"])
    )


def compute_qi2_impl(in_file, hat_mask, cwd) -> dict:
    """Compute QI2, the fit of a noise distribution to the background (MRIQC's ``ComputeQI2``).

    MRIQC connects the hat mask to the interface's ``air_msk`` input: the hat still holds the
    artefacts. Returns ``qi2`` and ``plot``: ``qi2_plot.svg``, or QI2 0 and the placeholder
    ``error.svg`` when the background has under 1000 non-zero voxels.
    """
    from mriqc.interfaces import ComputeQI2

    outputs = run_interface(ComputeQI2(), cwd=cwd, in_file=in_file, air_msk=hat_mask)

    return {"qi2": outputs["qi2"], "plot": outputs["out_file"]}


@anat_env.task
async def compute_qi2(in_file: File, hat_mask: File) -> QI2:
    """Compute QI2 on the conformed image, within the hat mask."""
    in_file, hat_mask = await localize(in_file, hat_mask)
    cwd = new_workdir(tempfile.gettempdir(), "compute_qi2")

    outputs = compute_qi2_impl(in_file=in_file, hat_mask=hat_mask, cwd=cwd)

    return QI2(qi2=outputs["qi2"], plot=await upload(outputs["plot"]))


def write_iqms_impl(
    in_file: str,
    bids_relpath: str,
    modality: str,
    metadata: dict[str, typing.Any],
    entities: dict[str, typing.Any],
    iqms: dict[str, float | int],
    qi2: float,
    air_mask: str,
    rot_mask: str,
    dsname: str,
    debug: bool,
    cwd: str | Path,
) -> dict[str, str]:
    """Write the IQM table and its sidecar (MRIQC's ``provenance`` and ``datasink``).

    The table, ``<scan>+iqms.parquet`` under ``cwd``, has one row: the IQMs and ``qi_2``. Its
    sidecar, ``<scan>+iqms.json``, holds MRIQC's version, the modality, the BIDS entities and
    metadata, the provenance (the input's checksum, the ``testing`` flag and the mask
    warnings) and the type of each column. Returns their paths as ``iqms`` and ``sidecar``.
    """
    from mriqc.interfaces.bids import IQMFileSink
    from mriqc.interfaces.reports import AddProvenance

    prov = run_interface(
        AddProvenance(),
        cwd,
        in_file=in_file,  # the real file: AddProvenance computes its checksum
        air_msk=air_mask,
        rot_msk=rot_mask,
        modality=modality,
    )["out_prov"]
    # Trap: AddProvenance reads its testing flag from mriqc.config, which no task sets up
    prov["settings"]["testing"] = debug
    outputs = run_interface(
        IQMFileSink(out_dir=str(cwd), dataset=dsname),
        cwd,
        # Trap: never opened; the sink walks up it to the sub- folder to name its files
        in_file="/bids/" + bids_relpath,
        modality=modality,
        entities=entities,
        metadata=metadata,
        provenance=prov,
        root=iqms,
        # Trap: qi_2 is not in the sink's spec; run_interface() sets it as an attribute
        qi_2=qi2,
    )
    return {"iqms": outputs["out_file"], "sidecar": outputs["out_sidecar"]}


@anat_env.task
async def write_iqms(
    anat: AnatInput,
    iqms: dict[str, float | int],
    qi2: float,
    air_mask: File,
    rot_mask: File,
    dsname: str,
    debug: bool,
) -> IQMFiles:
    """
    Write the IQM table and its sidecar (MRIQC's ``provenance`` and ``datasink``).
    """
    in_file, air_mask_path, rot_mask_path = await localize(anat.in_file, air_mask, rot_mask)
    cwd = new_workdir(tempfile.gettempdir(), "write_iqms")

    outputs = write_iqms_impl(
        in_file=in_file,
        bids_relpath=anat.bids_relpath,
        modality=anat.modality,
        metadata=anat.metadata,
        entities=anat.entities,
        iqms=iqms,
        qi2=qi2,
        air_mask=air_mask_path,
        rot_mask=rot_mask_path,
        dsname=dsname,
        debug=debug,
        cwd=cwd,
    )

    return IQMFiles(
        iqms=await upload(outputs["iqms"]),
        sidecar=await upload(outputs["sidecar"]),
    )


def segment_tissues_impl(in_file, mask, tpms, nthreads, seeded: bool, cwd) -> dict:
    """Segment the brain into CSF (1), GM (2) and WM (3) with Atropos (MRIQC's ``segmentation``).

    The tissue maps are copied to ``priors_01.nii.gz`` to ``priors_03.nii.gz``, in the order of
    ``tpms`` (CSF, GM, WM): Atropos expands ``priors_%02d.nii.gz``, and the number is the label.
    With ``seeded``, Atropos uses its constant seed instead of the clock, as MRIQC does with a
    random seed (Atropos ignores ``ANTS_RANDOM_SEED``). Returns the label map as ``segm`` and
    the posteriors, in label order, as ``pvms``.
    """
    from nipype.interfaces.ants import Atropos

    # The number in the name is the label; the maps from project_tpms are .nii.gz
    for label, tpm in enumerate(tpms, start=1):
        shutil.copyfile(tpm, Path(cwd) / f"priors_{label:02d}.nii.gz")

    output = run_interface(
        Atropos(
            initialization="PriorProbabilityImages",
            number_of_tissue_classes=3,
            prior_weighting=0.1,
            mrf_radius=[1, 1, 1],
            mrf_smoothing_factor=0.01,
            save_posteriors=True,
            out_classified_image_name="segment.nii.gz",
            output_posteriors_name_template="segment_%02d.nii.gz",
            num_threads=nthreads,
        ),
        cwd=cwd,
        intensity_images=in_file,
        mask_image=mask,
        prior_image=f"{cwd}/priors_%02d.nii.gz",
        use_random_seed=not seeded,
    )

    return {"segm": output["classified_image"], "pvms": output["posteriors"]}


@anat_env.task
async def segment_tissues(
    denoised: File, mask: File, tpms: list[File], nthreads: int, seeded: bool
) -> Segmentation:
    """Segment the denoised image within the brain mask, with the tissue maps as priors."""
    denoised, mask, tpms = await localize(denoised, mask, tpms)
    cwd = new_workdir(tempfile.gettempdir(), "segment_tissues")

    out = segment_tissues_impl(
        in_file=denoised,
        mask=mask,
        tpms=tpms,
        nthreads=nthreads,
        seeded=seeded,
        cwd=cwd,
    )

    return Segmentation(
        segm=await upload(out["segm"]),
        pvms=await upload_list(out["pvms"]),
    )


def air_masks_impl(in_file, head_mask, fwd_xfm, cwd) -> dict:
    """
    Calculate air, artifacts and "hat" masks to evaluate noise in the background.

    In MRIQC, ``synthstrip_wf``'s ``out_mask`` is connected to
    ``AirMaskWorkflow.inputnode.in_mask``, but no node uses it,
    so this port does not either.
    """
    from mriqc.interfaces import ArtifactMask, RotationMask

    rotation_mask_output = run_interface(
        RotationMask(),
        in_file=in_file,
        cwd=cwd,
    )

    artifact_mask_output = run_interface(
        ArtifactMask(),
        in_file=in_file,
        head_mask=head_mask,
        ind2std_xfm=fwd_xfm,
        cwd=cwd,
    )

    return {
        "hat": artifact_mask_output["out_hat_msk"],
        "air": artifact_mask_output["out_air_msk"],
        "art": artifact_mask_output["out_art_msk"],
        "rot": rotation_mask_output["out_file"],
    }


@anat_env.task
async def air_masks(conformed: File, head_mask: File, fwd_xfm: File) -> AirMasks:
    """
    Calculate air, artifacts and "hat" masks to evaluate noise in the background.
    """
    conformed, head_mask, fwd_xfm = await localize(conformed, head_mask, fwd_xfm)
    cwd = new_workdir(tempfile.gettempdir(), "air_masks")

    out = air_masks_impl(in_file=conformed, head_mask=head_mask, fwd_xfm=fwd_xfm, cwd=cwd)

    return AirMasks(
        hat=await upload(out["hat"]),
        air=await upload(out["air"]),
        art=await upload(out["art"]),
        rot=await upload(out["rot"]),
    )


@anat_env.task
async def spatial_normalization(
    corrected: File, mask: File, modality: str, settings: AnatSettings
) -> Normalization:
    """Chain the Spatial Normalization steps (MRIQC's ``SpatialNormalization`` workflow)

    The corrected image goes to both nodes, it is first registered to the template in ``register``
    (MRIQC's ``SpatialNormalization`` node), then project_tpms (MRIQC's ``tpms_std2t1w``)
    applies the inverse composite transform.
    """
    registration = await register(
        moving=corrected,
        moving_mask=mask,
        modality=modality,
        template_id=settings.template_id,
        flavor=settings.registration_flavor,
        nthreads=settings.omp_nthreads,
        ants_float=settings.ants_float,
        seed=settings.ants_seed,
    )

    applied_transforms = await project_tpms(
        reference=corrected,
        inv_xfm=registration.inv_xfm,
        template_id=settings.template_id,
        ants_float=settings.ants_float,
    )

    return Normalization(
        xfm=registration,
        tpms=applied_transforms,
    )


def harmonize_impl(in_file, brain_mask, wm_pvm, cwd) -> dict:
    """
    Rescale the bias-corrected image so that the median intensity of the white matter is 1000.

    ``wm_pvm`` is the white-matter partial-volume map.

    Return the output from MRIQC's ``Harmonize`` interface
    """
    from mriqc.interfaces import Harmonize

    outputs = run_interface(
        Harmonize(),
        cwd=cwd,
        in_file=in_file,
        brain_mask=brain_mask,
        wm_mask=wm_pvm,
    )

    return outputs


@anat_env.task
async def harmonize(in_file: File, seg: Segmentation, brain_mask: File) -> File:
    """
    Rescale the bias-corrected image so that the median intensity of the white matter is 1000.

    The white-matter map is the last of the segmentation's three maps (CSF, GM, WM), as in MRIQC.
    """
    in_file, wm_pvm, brain_mask = await localize(in_file, seg.pvms[2], brain_mask)
    cwd = new_workdir(tempfile.gettempdir(), "harmonize")

    outputs = harmonize_impl(
        in_file=in_file,
        brain_mask=brain_mask,
        wm_pvm=wm_pvm,
        cwd=cwd,
    )

    return await upload(outputs["out_file"])


def structural_measures_impl(
    in_file: str,
    harmonized: str,
    bias: str,
    head_mask: str,
    air_mask: str,
    art_mask: str,
    rot_mask: str,
    segm: str,
    pvms: list[str],
    tpms: list[str],
    fwhm: list[float],
    cwd: str | Path,
) -> dict[str, float | int]:
    """Compute the structural IQMs (MRIQC's ``measures`` node).

    The paths are the inputs of ``StructuralQC``, under the names of the task:
    ``harmonized`` is its ``in_noinu`` and ``bias`` its ``in_bias``. ``fwhm`` is the estimate
    of ``estimate_fwhm``, of which ``StructuralQC`` reads the first three values (x, y, z).

    Returns MRIQC's flat ``out_qc``: floats, and three ints for the image size (``size_x``,
    ``size_y``, ``size_z``), which MRIQC's table keeps as ints. Flyte refuses numpy numbers,
    so numpy integers become ``int``.
    """
    from mriqc.interfaces.anatomical import StructuralQC

    outputs = run_interface(
        StructuralQC(human=True),
        cwd,
        in_file=in_file,
        in_noinu=harmonized,
        in_bias=bias,
        head_msk=head_mask,
        air_msk=air_mask,
        artifact_msk=art_mask,
        rot_msk=rot_mask,
        in_segm=segm,
        in_pvms=pvms,
        mni_tpms=tpms,
        in_fwhm=fwhm,
    )

    # Flyte refuses numpy numbers. numpy's integers are numbers.Integral, its floats are not
    return {
        key: int(value) if isinstance(value, Integral) else value
        for key, value in outputs["out_qc"].items()
    }


@anat_env.task
async def structural_measures(
    conformed: File,
    harmonized: File,
    bias: File,
    head_mask: File,
    air_masks: AirMasks,
    segmentation: Segmentation,
    tpms: list[File],
    fwhm: list[float],
) -> dict[str, float | int]:
    """Compute the structural IQMs of the conformed image."""
    files = {
        "in_file": conformed,
        "harmonized": harmonized,
        "air_mask": air_masks.air,
        "bias": bias,
        "head_mask": head_mask,
        "art_mask": air_masks.art,
        "rot_mask": air_masks.rot,
        "segm": segmentation.segm,
        "pvms": segmentation.pvms,
        "tpms": tpms,
    }
    # localize() keeps the order, so the names and the paths pair up again
    paths = dict(zip(files, await localize(*files.values()), strict=True))
    cwd = new_workdir(tempfile.gettempdir(), "structural_measures")
    return structural_measures_impl(**paths, fwhm=fwhm, cwd=cwd)


@anat_env.task
async def compute_iqms(
    anat: AnatInput,
    conformed: File,
    skull: SkullStrip,
    head_mask: File,
    air: AirMasks,
    seg: Segmentation,
    tpms: list[File],
    settings: AnatSettings,
) -> IQMFiles:
    """Compute the IQMs and write the IQM files (MRIQC's ``ComputeIQMs`` sub-workflow).

    ``estimate_fwhm``, ``compute_qi2`` and ``harmonize`` need only the task's inputs, so they
    are gathered. ``structural_measures`` needs the FWHM and the harmonized image, and
    ``write_iqms`` the IQMs and QI2, so they run after them.

    On a cluster, each gathered task runs in its own container. In local mode, all tasks share
    one thread, and each of these three blocks it until its program returns, so they run one
    after the other (primer, section 6). That also keeps nipype's change of working directory
    to one task at a time.
    """
    fwhm, qi2, harmonized = await asyncio.gather(
        estimate_fwhm(in_file=conformed, mask=skull.mask),
        compute_qi2(in_file=conformed, hat_mask=air.hat),
        harmonize(in_file=skull.corrected, seg=seg, brain_mask=skull.mask),
    )
    iqms = await structural_measures(
        conformed=conformed,
        harmonized=harmonized,
        bias=skull.bias,
        head_mask=head_mask,
        air_masks=air,
        segmentation=seg,
        tpms=tpms,
        fwhm=fwhm,
    )
    return await write_iqms(
        anat=anat,
        iqms=iqms,
        qi2=qi2.qi2,
        air_mask=air.air,
        rot_mask=air.rot,
        dsname=settings.dsname,
        debug=settings.debug,
    )


@anat_env.task
async def anat_qc(anat: AnatInput, settings: AnatSettings) -> AnatQC:
    """Take one scan to its IQM files and its reportlets (MRIQC's ``anat_qc_workflow``,
    without the upload node).

    The steps form a chain: ``conform``, ``skullstrip``, ``spatial_normalization`` and
    ``head_mask``, then ``air_masks`` and ``segment_tissues``, gathered because neither needs
    the other, then ``compute_iqms``. Three steps take their seed from the settings: the
    registration, the noise that ``head_mask`` adds, and Atropos. ``settings.random_seed``
    seeds all three, as MRIQC's ``--random-seed`` does: with the baseline's settings (seed 42,
    one thread), the files are the baseline's. Without a seed, the IQMs can change from run to
    run.
    """
    conformed = await conform(in_file=anat.in_file)

    skull = await skullstrip(
        in_file=conformed,
        model=settings.synthstrip_model,
        nthreads=settings.omp_nthreads,
    )

    norm = await spatial_normalization(
        corrected=skull.corrected,
        mask=skull.mask,
        modality=anat.modality,
        settings=settings,
    )

    hmask = await head_mask(
        corrected=skull.corrected,
        mask=skull.mask,
        tpms=norm.tpms,
        seed=settings.numpy_seed,  # needs numpy seed
    )

    airmask, bts = await asyncio.gather(
        air_masks(conformed=conformed, head_mask=hmask.head_mask, fwd_xfm=norm.xfm.fwd_xfm),
        segment_tissues(
            denoised=hmask.denoised,
            mask=skull.mask,
            tpms=norm.tpms,
            nthreads=settings.omp_nthreads,
            seeded=settings.random_seed is not None,
        ),
    )

    iqmswf = await compute_iqms(
        anat=anat,
        conformed=conformed,
        skull=skull,
        head_mask=hmask.head_mask,
        air=airmask,
        seg=bts,
        tpms=norm.tpms,
        settings=settings,
    )

    if not settings.no_sub:
        await upload_iqms(in_iqms=iqmswf.iqms, settings=settings)

    reportlets = await anat_report(
        anat=anat,
        in_ras=conformed,
        brainmask=skull.mask,
        settings=settings,
    )

    report = await individual_report(
        anat=anat, iqms=iqmswf, reportlets=reportlets, settings=settings
    )

    return AnatQC(
        iqms=iqmswf,
        reportlets=reportlets,
        html_report=report,
    )


@anat_env.task
async def anat_mosaics(in_ras: File, brainmask: File) -> Mosaics:
    """Draw the two mosaics of the visual report (MRIQC's ``PlotMosaicZoomed`` and
    ``PlotMosaicNoise``), with the parameters of those nodes.

    The zoomed mosaic is cropped to the brain mask; the background one stretches the contrast
    to show the noise in the air. ``PlotMosaic`` always names its output ``mosaic.svg``, so
    each call runs in its own folder.
    """
    in_ras, brainmask = await localize(in_ras, brainmask)

    zoomed_cwd = new_workdir(tempfile.gettempdir(), "PlotMosaicZoomed")
    zoomed = plot_mosaic_impl(in_file=in_ras, cwd=zoomed_cwd, bbox_mask=brainmask, cmap="Greys_r")

    noise_cwd = new_workdir(tempfile.gettempdir(), "PlotMosaicNoise")
    noise = plot_mosaic_impl(in_file=in_ras, cwd=noise_cwd, only_noise=True, cmap="viridis_r")

    return Mosaics(zoomed=await upload(zoomed), background=await upload(noise))


def upload_iqms_impl(
    in_iqms: str, endpoint: str, auth_token: str, strict: bool, cwd: str | Path
) -> str | None:
    """Post the IQMs to the MRIQC Web API (MRIQC's ``UploadIQMs`` node); return the record's id.

    ``UploadIQMs`` reads the metadata from the sidecar next to ``in_iqms`` (the same name,
    ending in ``.json``), keeps the whitelisted fields, hashes the subject and session IDs, and
    posts to ``<endpoint>/<modality>``. With an empty endpoint or token, nothing is posted.
    That, like any failed upload, logs a warning and returns ``None``, or raises a
    ``RuntimeError`` if ``strict``.
    """
    from mriqc.interfaces import UploadIQMs

    output = run_interface(
        UploadIQMs(endpoint=endpoint, auth_token=auth_token, strict=strict),
        cwd=cwd,
        in_iqms=in_iqms,
    )

    return output["api_id"]


@anat_env.task
async def upload_iqms(in_iqms: File, settings: AnatSettings) -> str | None:
    """Post the IQMs with ``upload_iqms_impl`` and the settings' endpoint, token and ``strict``.

    ``UploadIQMs`` finds the sidecar next to the table because Flyte's local mode leaves both
    where ``write_iqms`` wrote them. On a cluster, ``in_iqms`` would download alone, and the
    task would need the sidecar as an input too.
    """
    (in_iqms,) = await localize(in_iqms)

    cwd = new_workdir(tempfile.gettempdir(), "UploadIQMs")
    api_id = upload_iqms_impl(
        in_iqms=in_iqms,
        endpoint=settings.webapi_url,
        auth_token=settings.webapi_token,
        strict=settings.upload_strict,
        cwd=cwd,
    )

    return api_id


@anat_env.task
async def anat_report(
    anat: AnatInput, in_ras: File, brainmask: File, settings: AnatSettings
) -> list[Reportlet]:
    """Draw the two mosaics and save them as reportlets (MRIQC's ``anat_report_wf``, without
    verbose reports).

    Returns the reportlets of the zoomed mosaic and of the background one. ``settings`` is for
    the verbose reportlets, which come later.
    """
    mosaics = await anat_mosaics(in_ras, brainmask)

    zoomed, noise = await asyncio.gather(
        write_reportlet(
            svg=mosaics.zoomed,
            bids_relpath=anat.bids_relpath,
            desc="zoomed",
        ),
        write_reportlet(
            svg=mosaics.background,
            bids_relpath=anat.bids_relpath,
            desc="background",
        ),
    )

    return [zoomed, noise]


def individual_report_impl(
    in_file: str,
    bids_relpath: str | Path,
    cwd: str | Path,
    iqms_parquet: str,
    iqms_sidecar: str,
    reportlets: dict[str, str],
    dsname: str,
) -> str:
    """
    Creates the HTML report

    Creates the needed tree in the CWD:
    ```text
    individual_report-_yona8t9
    ├── bids
    │   └── sub-50137
    │       └── anat
    │           └── sub-50137_T1w.nii.gz
    ├── out
    │   └── sub-50137
    │       └── anat
    │           ├── sub-50137_T1w+iqms.json
    │           └── sub-50137_T1w+iqms.parquet
    └── work
        └── reportlets
            └── sub-50137
                └── figures
                    ├── sub-50137_desc-background_T1w.svg
                    └── sub-50137_desc-zoomed_T1w.svg
    ```

    ``reportlets`` maps each figure's path under ``work/reportlets`` (its ``Reportlet.relpath``)
    to its file. The HTML links each figure at that path next to it: nireports copies them
    there in ``out/``, and ``main`` in its output folder.
    """
    from bids import BIDSLayout
    from mriqc import config
    from mriqc.reports.individual import _single_report

    bids_relpath = Path(bids_relpath)

    # needed folders
    cwd = Path(cwd)
    (cwd / "bids" / bids_relpath.parent).mkdir(parents=True, exist_ok=True)
    (cwd / "out" / bids_relpath.parent).mkdir(parents=True, exist_ok=True)

    config.execution.bids_dir = cwd / "bids"
    config.execution.output_dir = cwd / "out"
    config.execution.work_dir = cwd / "work"
    config.execution.dsname = dsname

    # bids dataset directory + nii.gz file
    shutil.copyfile(in_file, config.execution.bids_dir / bids_relpath)

    config.execution.layout = BIDSLayout(config.execution.bids_dir, validate=False)

    # _single_report reads the files in /out/relpath.parquet and json,
    # and /work/reportlets/*.svg
    # so need to create the files there
    # copy parquet
    shutil.copyfile(
        iqms_parquet,
        config.execution.output_dir / bids_relpath.parent / iqms_parquet.split("/")[-1],
    )
    # copy json sidecar
    shutil.copyfile(
        iqms_sidecar,
        config.execution.output_dir / bids_relpath.parent / iqms_sidecar.split("/")[-1],
    )

    # copy reportlets
    for relpath, svg in reportlets.items():
        target = config.execution.work_dir / "reportlets" / relpath
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(svg, target)

    return str(_single_report(config.execution.bids_dir / bids_relpath))


@anat_env.task
async def individual_report(
    anat: AnatInput, iqms: IQMFiles, reportlets: list[Reportlet], settings: AnatSettings
) -> File:
    """Build the scan's HTML report with ``individual_report_impl``.

    The HTML links its figures at each reportlet's ``relpath``, next to it; ``main`` copies
    them there in local mode.
    """
    in_file, parquet, json, reps = await localize(
        anat.in_file,
        iqms.iqms,
        iqms.sidecar,
        [reportlet.svg for reportlet in reportlets],
    )

    cwd = new_workdir(tempfile.gettempdir(), "individual_report")

    report = individual_report_impl(
        in_file=in_file,
        bids_relpath=anat.bids_relpath,
        cwd=cwd,
        iqms_parquet=parquet,
        iqms_sidecar=json,
        reportlets={r.relpath: svg for r, svg in zip(reportlets, reps, strict=True)},
        dsname=settings.dsname,
    )

    return await upload(report)
