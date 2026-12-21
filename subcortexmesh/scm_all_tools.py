#####################################################################################
##########Tools to run the full SubCortexMesh pipeline with parallel jobs############

from typing import Optional, Union, Sequence
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from subcortexmesh.template_data_fetch import template_data_fetch
from subcortexmesh.subseg_getvol import subseg_getvol
from subcortexmesh.vol2surf import vol2surf
from subcortexmesh.mesh_metrics import mesh_metrics
from subcortexmesh.merge_tools import merge_all
from subcortexmesh.cifti_metrics import cifti_metrics
from subcortexmesh.qc_tools import autoqc_outliers, visual_qc_report
from subcortexmesh.stat_tools import cohortwide_stats
from subcortexmesh.utils import get_lockdir
from tqdm import tqdm
import time
import multiprocessing as mp
import contextlib
import traceback
from functools import partial
import os
import re
import pandas as pd
import vtk

#####################################################################################
########################Whole SubCortexMesh pipeline#################################

def scm_all(
    inputdir: Union[str, Path],
    outputdir: Union[str, Path],
    template: str,
    sub_list: Optional[Sequence[str]] = None,
    toolboxdata: Optional[Union[str, Path]] = None,
    pipeline_steps: Optional[dict[str, bool]] = None,
    roilabel: Union[str, Sequence[str]] = ['left-cerebellum-cortex', 'right-cerebellum-cortex', 
                                'left-pallidum', 'right-pallidum', 'left-putamen', 'right-putamen', 'left-thalamus', 'right-thalamus','left-amygdala', 'right-amygdala', 'left-hippocampus','right-hippocampus', 'left-accumbens-area','right-accumbens-area','left-caudate', 'right-caudate', 'left-ventraldc', 'right-ventraldc', 'brain-stem'],
    resample: bool = False,
    dilate_roi: bool = True,
    erode_roi: bool = True,
    dilation_kernel: Sequence[int] = [5,5,5],
    erosion_kernel: Sequence[int] = [5,5,5],
    shape_smooth: int = 15,
    metric: Union[str, Sequence[str]] = ['thickness', 'curvature', 'surfarea'],
    metric_smooth: tuple[int, int, int] = (0, 5, 5),
    native_meshes: bool = True,
    max_rot: Optional[int] = 45,
    cifti_dscalar: Optional[str] = None, 
    cohort_stats_column: Optional[str] = "mean", 
    qc_n_sd: float = 2.5, 
    qc_outliers_table: Optional[Union[str, Path, pd.DataFrame]] = None,
    qc_outlier_threshold: int = 3,
    qc_report_metric_proj: Union[str, Sequence[str]] = None,
    qc_report_rows: int = None,
    qc_report_cols: int = None,
    qc_report_cmap: str = 'jet_r',
    overwrite: bool = False,
    silent: bool = False,
    total_nthread: int = 1,
    sub_nthread: Optional[int] = 1
    ):
    
    """ Run the whole structural processing pipeline 
    
    This function runs the entire processing workflow of SubCortexMesh, separately on all or selected subjects of a FreeSurfer, FSL FIRST or CIFTI pipeline output directory, with options for parallel processing. Instead of sequential quality check viewers, it generates subject-wise reports in a qc/ subdirectory.
    
    scm_all() runs the following steps (wrapping key functions, please find their respective documentations for more details):
    
    1. Extracting subcortical volumes (subseg_getvol() function): each subcortical volume from the base segmentation (e.g., aseg.mgz or *all_fast_firstseg.nii.gz) extracted separately, reoriented to the templates' axes and optionally resampled to the 1mm template voxel size.
    2. Converting volumes to surfaces (vol2surf() function): volumes are converted to surface. This includes pre-conversion dilation/erosion of the volume and smoothing of the surface.
    3. Computing surface-based metrics (mesh_metrics() function): extracts thickness, curvature and surface area metrics from the subcortical surfaces outputted, and projects the metrics in template space.  
    4. Merging all surfaces (merge_all() function): creates a new mesh merging all subcortical meshes outputted by mesh_metrics() in their corresponding template, for available metrics separately.
    5. Review the whole dataset's surfaces and flag outliers (autoqc_outliers() function): this will look at all shapes generated together and identify regions that are abnormally deviating from the average global values of either of five heuristic features (volume, surface area, sphericity, elongation and symmetry), recorded in a qc/ directory (autoqc_outliers.csv sheet).
    6. Generating a visual report for every subjects in a figures/ directory (visual_qc_report()): reports are a .html page which allow users to visualise - for each subject and region - the volume to surface conversion, medial curve generation, and metrics projection to their respective template. This part is done in a separate second round of parallel processes in order to flag inside the reports the potential outliers detected by autoqc_outliers() after the processing.
    
    For CIFTI data, which only requires metrics and merging stages of the worklow, the cifti_metrics() and merge_all() functions are run. cifti_metrics() extracts CIFTI subcortical grayordinates and projects their values to the fsaverage surface template space. 
    
    Parallel processing: scm_all() processes one subject per parallel process, each limited to the number of threads specified in sub_nthread. When scm_all() is run from a script file, the function must be placed after an `if __name__ == "__main__":` which makes sure Python won't raise a RuntimeError about starting new processes before bootstrapping has finished. That is not needed in an interactive session or Jupyter notebook. To avoid conflicts, subjects will be skipped if a "isrunning" tmp file exists (in "f{tempfile.gettempdir()}/subcortexmesh_processes/" or "~tmp/subcortexmesh_processes") to mark them as currently processing. The tmp file is removed at the end or replaced if 1 hour old. If a process has been interrupted, remove the tmp manually to rerun a subject before the 1 hour (its path is printed when flagged) or use the clear_scm_tmp() function to clear the folder entirely.
    
    Parameters
    ----------
    inputdir : str, Path
        The path to a directory containing each individual subject's directory with
        preprocessing data inside. For FreeSurfer, typically the $SUBJECTS_DIR given 
        to the recon-all pipeline. For FSL, a directory with one subdirectory per 
        subject, each receiving its output from run_first_all. For CIFTI data output, a 
        directory where the CIFTI objects were outputted. If the subseg_getvol() step
        is to be skipped (pipeline_steps argument), inputdir can be any folder that
        contains subject subfolders (sub_volumes, sub_surfaces etc.).
    outputdir : str, Path
        The path where all the subcortical data, including individual volumes, surfaces, 
        metrics,  statistics files, and logs will be created.
    sub_list : str, Sequence, optional
        An optional list of subject IDs to be processed. If not specified, all subjects 
        found will be included.
    template : str
        The name of the template the surfaces are supposed to be matching to. For FreeSurfer
        outputs, it is 'fsaverage'. For FSL FIRST, it is 'fslfirst'. 'fsaverage' for
        CIFTI data.
    toolboxdata : str, Path, optional
        The path of the "subcortexmesh_data" package data directory. The  default path 
        is assumed to be the user's home directory (pathlib's Path.home()). Users will 
        be prompted to download it if not found.
    pipeline_steps: dict[str, bool], optional
        Dictionary specifying which processing stages to run among the steps described above. Default is True for all stages. To disable one or a few stage, users only need to set them to False (e.g. `pipeline_steps = {"mesh_metrics": False, "visual_qc_report": False}`) and the rest will be assumed True. "cifti_metrics" is ignored if only a FreeSurfer/FSL FIRST output is given and the same goes for "subseg_getvol" and "vol2surf" if only CIFTI output is given. The default is {"subseg_getvol": True, "vol2surf": True, "mesh_metrics": True, "cifti_metrics": True, "merge_all": True, "cohortwide_stats": True, "autoqc_outliers": True, "visual_qc_report": True}.
    roilabel : str, Sequence
        The name(s) of the region(s)-of-interest to be computed as strings. Default is all
        subcortices across all segmentation templates: 'left-cerebellum-cortex', 'right-cerebellum-cortex', 'left-pallidum', 'right-pallidum', 'left-putamen', 
        'right-putamen', 'left-thalamus', 'right-thalamus','left-amygdala',  'right-amygdala', 'left-hippocampus', 'right-hippocampus', 'left-accumbens-area','right-accumbens-area','left-caudate', 'right-caudate', 'left-ventraldc', 'right-ventraldc', and 'brain-stem'.
    resample: bool
        Whether to resample the raw volumes to the MNI template voxel size if it differs (1mm³, MNI152 for FSL FIRST outputs, MNI 305 for FreeSurfer outputs). Default is True. This matters for the surface area metric which is tied to voxel size.
    dilate_roi : bool
        Uses vtkImageDilateErode3D to slightly dilate the volume before conversion, 
        which helps unify sparse voxels and produce smooth vertices. Default is True.
    erode_roi : bool
        Uses vtkImageDilateErode3D to slightly erode the volume before conversion, 
        which helps unify sparse voxels and produce smooth vertices. Default is True.
    dilation_kernel : int, sequence
        If dilate_roi is True, the size of the kernel in X, Y, Z directions for the ellipsoid that vtkImageDilateErode3D uses to first dilate the region's volume, before eroding. Default is [5,5,5].
    erosion_kernel : int, sequence
        If erode_roi is True, the size of the kernel in X, Y, Z directions for the ellipsoid that vtkImageDilateErode3D uses to erode the region's volume, after dilating. Default is [5,5,5]. 
    shape_smooth : int
        The number of iterations of the smoothing procedure (0 will apply no smoothing). The 
        settings are otherwise those of VTK's SmoothDiscreteMarchingCubes.  Default is 15.
    metric : str, Sequence
        The name(s) of the metric(s) to be computed as strings. Options are "thickness", 
        "curvature", "surfarea", and default is all of them. For CIFTI data processing, this can only be one string, i.e. the name of the CIFTI metric matching the cifti_dscalar to be computed. 
    metric_smooth : tuple
        The full-maximum half-width (FMHW) values that will be applied for smoothing 
        each surface-based measure along the surface. 0 means no smoothing is applied. 
        In the following order: thickness, surface area, curvature. There should be 
        always three floats corresponding to that order, even if some metrics are not 
        selected in the "metric" argument.
    native_meshes : bool, optional
        This option is needed to print a quality check visual report. Whether to save 
        the meshes computed in subject space before they are projected to template space 
        (they will contain one scalar for each metric). Default is True.
    max_rot : int, optional
        The maximum rotation of the subject-to-template mesh alignment. Reducing or 
        increasing it may help refine failed standardisations. Default is 45 degrees.
    cifti_dscalar : str, optional
        Only for CIFTI data processing: all non cifti-related arguments will be ignored if not None. The specific pattern of the CIFTI file names (.dscalar.nii). These files names differ with the values and processing pipelines, so a suffix e.g "_den-91k_stat-reho_boldmap.dscalar" specifies reho maps are to be extracted. Also requires one metric name (e.g., "reho") specified in the metric argument. The function will not extract multiple values ('reho', 'alff', 'cbf' etc.) so make sure the pattern contains one. Wildcards ".*" are allowed if someone wants to specify a BIDS pattern (e.g., ".*ses-2.*rest.*_den-91k_stat-reho_boldmap.dscalar" ).
    cohort_stats_column : str, optional
        Column from the individual statistics tables outputted by mesh_metrics() or cifti_metrics() to be merged in the cohort-wide .csv (will be saved in a "stats/" subdirectory): 'mean', 'sd', 'min', 'max', 'range' or 'n_vert'. Default is 'mean'.
    qc_n_sd : float
        The number of standard deviations from the cohort mean to define subjects as outliers, for each graphical feature value. Default is 2.5. Used by autoqc_outliers().
    qc_outliers_table : str, Path, DataFrame, optional
        The table flagging outliers per subject and region, outputted by autoqc_outliers(): a 
        DataFrame object or the path to the .csv. Outliers will be flagged in the visual
        report if given. Default is "inputdir/qc/autoqc_outliers.csv" if present. Used by
        visual_qc_report().
    qc_outlier_threshold : int
        The minimum number of shape features a region must be an outlier in
        to be flagged (see autoqc_outliers() for more details on the features). 
        Default is 3. Used by visual_qc_report().
    qc_report_metric_proj: str, Sequence
        The name(s) of the metric(s) to be plotted in the visual report. If several are given, 
        each region has one image per metric, and the metric is written next to its title. By default,
        the first measure named inside the metric argument. Used by visual_qc_report().
    qc_report_columns : int
        Number of image columns in the page.  Default is 3 for FreeSurfer/FSL
        processing output, 4 for CIFTI output.
    qc_report_rows : int
        Number of image rows in the page. Default is 3 for FreeSurfer/FSL
        processing output, 2 for CIFTI output.
    qc_report_cmap : str
        Color map for the metric surfaces in the visual report. Default is "jet_r".
    overwrite : bool
        Whether files are to be overwritten or skipped if already in outputdir. 
        Default is False.
    silent : bool
        Whether messages about the process are to be printed. Default is False. Runtime will always be printed.
    total_nthread : int
        The total number of CPU threads to be allocated to the pipeline (default is 1). 
    sub_nthread : int
        The number of CPU threads to be allocated for each subject separately (default is 1).
    """
        
    #template data is needed
    toolboxdata=template_data_fetch(datapath=toolboxdata, template = template)
    
    #prepare outputdir
    os.makedirs(outputdir, exist_ok=True)
    
    if sub_list is None:
        if not os.path.isdir(inputdir):
            raise FileNotFoundError(f"inputdir does not exist or is not a directory: {inputdir}")
        #list subs (1st depth of inputdir, and only counted as sub folders with the right "sub-xxx" pattern)
        pattern = r'(sub-[\w-]+)'
        sub_list = [f for f in next(os.walk(inputdir))[1] if re.search(pattern, f)]
        sub_list.sort()    
    elif isinstance(sub_list, str):
        sub_list=[sub_list]
    
    #error if sub_list empty
    if sub_list==[]:
        raise FileNotFoundError(f"No subject folders identified. Ensure inputdir is the directory that contains sub-ID subfolders.")
    
    #Define pipeline stages do be run. Detects if user specified one to False
    default_steps = {"subseg_getvol": True, "vol2surf": True, "mesh_metrics": True,
    "cifti_metrics": True, "merge_all": True, "cohortwide_stats": True, "autoqc_outliers": True, "visual_qc_report": True}
    if pipeline_steps is not None:
        default_steps.update(pipeline_steps)

    pipeline_steps = default_steps
    inactive_steps = [k for k, v in pipeline_steps.items() if not v]
    
    if not silent:
        print(f"Running SubCortexMesh's pipeline on {len(sub_list)} subject(s)")
        if inactive_steps:
            print(f"Skipping stage(s) via the pipeline_steps argument: {', '.join(inactive_steps)}")
    
    #record duration
    start_time = time.perf_counter()
    
    #making sure VTK, sciPy etc. only use evenly available threads per parallel job, then reinitialise at the end
    if sub_nthread < 1 or total_nthread < 1:
        raise ValueError("total_nthread and sub_nthread must be at least 1.")
    if sub_nthread > total_nthread: #making sure it can be divided
        raise ValueError("sub_nthread cannot be larger than total_nthread.") 
    nworkers = max(1, min(total_nthread // sub_nthread, len(sub_list))) 
    thread_vars = ("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "OMP_NUM_THREADS",
               "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS",
               "BLIS_NUM_THREADS", "VTK_SMP_MAX_THREADS")
    if not silent:
        print(f"{total_nthread} CPU threads set: each subject will be assigned {sub_nthread} CPU threads, {nworkers} subject(s) at a time.")
    
    #will restore initial environment settings
    @contextlib.contextmanager
    def _thread_env(n, names):
        old = {k: os.environ.get(k) for k in names}
        os.environ.update({k: str(n) for k in names})
        try:
            yield
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    
    #prepare logs folder
    os.makedirs(f"{outputdir}/logs/", exist_ok=True)
    
    if pipeline_steps["subseg_getvol"] or pipeline_steps["vol2surf"] or pipeline_steps["mesh_metrics"] or pipeline_steps["cifti_metrics"] or pipeline_steps["merge_all"]:
        if cifti_dscalar is not None and not isinstance(metric, str):
            raise ValueError("The cifti_dscalar argument was given. For CIFTI data, the metric argument must be a single string matching the cifti_dscalar (e.g. metric='reho').")
        
        if cifti_dscalar is None:
            job = partial(_struct_job, inputdir=inputdir, outputdir=outputdir,
                        template=template, toolboxdata=toolboxdata,
                        roilabel=roilabel, resample=resample,
                        dilate_roi=dilate_roi, erode_roi=erode_roi,
                        dilation_kernel=dilation_kernel, erosion_kernel=erosion_kernel,
                        shape_smooth=shape_smooth, metric=metric,
                        metric_smooth=metric_smooth, native_meshes=native_meshes,
                        max_rot=max_rot, overwrite=overwrite, silent=silent, 
                        pipeline_steps=pipeline_steps)
        else:
            if not silent:
                print("cifti_dscalar specified. Processing CIFTI data only")
            job = partial(_cifti_job, inputdir=inputdir, outputdir=outputdir,
                        cifti_dscalar=cifti_dscalar, metric=metric,
                        roilabel=roilabel, toolboxdata=toolboxdata,
                        overwrite=overwrite, silent=silent, 
                        pipeline_steps=pipeline_steps)
        
        #run one subject per worker
        results = []
        with _thread_env(sub_nthread, thread_vars), ProcessPoolExecutor(
                max_workers=nworkers, mp_context=mp.get_context("spawn"),
                initializer=_limit_vtk, initargs=(sub_nthread,)) as executor:
            futures = {executor.submit(job, s): s for s in sub_list}
            for fut in tqdm(as_completed(futures), total=len(sub_list),
                            disable=silent, desc="Processing"):
                subid = futures[fut]
                try:
                    res = fut.result()
                except Exception as e:  #worker died, not a Python error in the job
                    res = (subid, f"worker crashed: {type(e).__name__}: {e}")
                results.append(res)
        
        failed = [(s, status) for s, status in results if status]
        if failed:
            print(f"{len(failed)} subject(s) failed, see {outputdir}/logs/:")
            for s, status in failed:
                print(f"  {s}: {status}")
            if all("BrokenProcessPool" in str(status) for _, status in failed):
                print("All workers crashed before starting. Try restarting the Python session. If it persists, "
                    "run scm_all() from a script (under an `if __name__ == \"__main__\":` condition) "
                    "to see the worker's error.")
    else:
        if not silent:
            print("Skipping preprocessing steps as per the pipeline_steps argument")
    
    ####################################   
    #############stat summary###########
    
    if pipeline_steps["cohortwide_stats"]:
        #prepare folder
        os.makedirs(f"{outputdir}/stats/", exist_ok=True)
        
        #will loop through applicable metrics
        if isinstance(metric, str):
            metric=[metric]
        
        #add _stats to specify tables to read from
        stat_metrics = [f"{m}_stats" for m in metric]
        #will also include the anatomical atlas tables for fsaverage
        if template=='fsaverage':
                stat_metrics = stat_metrics + [f"{m}_atlas" for m in stat_metrics]
        
        if cifti_dscalar is None:
            metrics_dir=f"{outputdir}/surface_metrics/"
        else:
            metrics_dir=f"{outputdir}/surface_metrics_cifti/"
        
        for m_stat in stat_metrics:
            cohortwide_stats(
            inputdir=metrics_dir,
            table=m_stat, 
            column=cohort_stats_column,  
            save=True,
            outputdir=f"{outputdir}/stats/"
            )
    
    ####################################   
    ################QC##################
    #outliers report (structural only, since CIFTI data is all on the same template surface)
    if pipeline_steps["autoqc_outliers"]:
        if not silent:
            print("Identifying outliers for each subject and region...")
            print(f"[Criteria: Minimum N outlying features = {qc_outlier_threshold}; SD ± {qc_n_sd}]")
        sub_surf = f"{outputdir}/sub_surfaces/" #only exists if vol2surf ran at all
        if cifti_dscalar is None and os.path.isdir(sub_surf):
            flag_df=autoqc_outliers(inputdir=f"{outputdir}/sub_surfaces/",
                                    n_sd=qc_n_sd, 
                                    outputdir=f"{outputdir}/qc/",
                                    silent=True)
            if not silent:
                for subid in flag_df.index:
                    flagged_structures = [c for c in flag_df.columns if flag_df.loc[subid, c] >= qc_outlier_threshold]
                    if not flagged_structures:
                        continue
                    print(f"Outlier(s) detected for {subid}: {flagged_structures}")
    else:
        if not silent:
            print(f"Skipping autoqc_outliers() as per the pipeline_steps argument")
    
    ####################################   
    ###########Visual report############
    
    if pipeline_steps["visual_qc_report"]:
        if not silent:
            print("Generating final visual reports...")
        
        #This is another run of parallel jobs to generate visual report
        #It is down separately due to it accounting for outliers generated by autoqc_outliers
        if qc_report_metric_proj is None:
            qc_report_metric_proj=metric[0]
        
        job=partial(_visual_report_job, outputdir=outputdir, 
                    template=template, 
                    qc_report_metric_proj=qc_report_metric_proj, qc_outliers_table=qc_outliers_table,
                    qc_outlier_threshold=qc_outlier_threshold, qc_report_cols=qc_report_cols, qc_report_rows=qc_report_rows, qc_report_cmap=qc_report_cmap, cifti_dscalar=cifti_dscalar, sub_list=sub_list, overwrite=overwrite, silent=silent)
        
        #run one subject per worker
        results = []
        with _thread_env(sub_nthread, thread_vars), ProcessPoolExecutor(
                max_workers=nworkers, mp_context=mp.get_context("spawn"),
                initializer=_limit_vtk, initargs=(sub_nthread,)) as executor:
            futures = {executor.submit(job, s): s for s in sub_list}
            for fut in tqdm(as_completed(futures), total=len(sub_list),
                            disable=silent, desc="Processing"):
                subid = futures[fut]
                try:
                    res = fut.result()
                except Exception as e:  #worker died, not a Python error in the job
                    res = (subid, f"worker crashed: {type(e).__name__}: {e}")
                results.append(res)
        
        failed = [(s, status) for s, status in results if status]
        if failed:
            print(f"{len(failed)} subject(s) failed, see {outputdir}/logs/:")
            for s, status in failed:
                print(f"  {s}: {status}")
            if all("BrokenProcessPool" in str(status) for _, status in failed):
                print("All workers crashed before starting. Try restarting the Python session. If it persists, "
                    "run scm_all() from a script (under an `if __name__ == \"__main__\":` condition) "
                    "to see the worker's error.")
    else:
        if not silent:
            print(f"Skipping visual_qc_report() as per the pipeline_steps argument")
    
    #####################
    #####################
    #print total duration
    if not silent:
        hours, rem = divmod(int(time.perf_counter() - start_time), 3600)
        minutes, seconds = divmod(rem, 60)
        if hours:
            duration = f"{hours}h {minutes:02d}min"
        elif minutes:
            duration = f"{minutes}min {seconds:02d}s"
        else:
            duration = f"{seconds}s"
        print(f"scm_all() completed in {duration}.")
                        
#####################################################################################
##############################Jobs to be ran in parallel#############################

#For structural data (FreeSurfer, FSL)
def _struct_job(subid, inputdir, outputdir, template, toolboxdata, roilabel,
                resample, dilate_roi, erode_roi, dilation_kernel, erosion_kernel, 
                shape_smooth, metric, metric_smooth, native_meshes, 
                max_rot, overwrite, silent, pipeline_steps):
    
    with open(f"{outputdir}/logs/job_{subid}.txt", "w") as f, contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
        try:
            if not silent:
                print(f"Starting job for {subid}")
            
            runtime = time.time()
            
            if pipeline_steps["subseg_getvol"]:
                subseg_getvol(inputdir=inputdir, outputdir=outputdir, template=template,
                            resample=resample, toolboxdata=toolboxdata, overwrite=overwrite,
                            sub_list=subid)
            else: 
                if not silent:
                    print(f"Skipping subseg_getvol() as per the pipeline_steps argument")
            
            #subject id reformatted as in subseg_getvol (limited to sub-xxx) for SCM
            pattern = r'(sub-[\w-]+)'
            subid=re.search(pattern, subid).group(1) 
            
            if pipeline_steps["vol2surf"]:
                vol2surf(inputdir=f"{outputdir}/sub_volumes", outputdir=outputdir,
                        roilabel=roilabel, dilate_roi=dilate_roi, erode_roi=erode_roi,
                        dilation_kernel=dilation_kernel, erosion_kernel=erosion_kernel,
                        smoothing=shape_smooth, overwrite=overwrite,
                        sub_list=subid)
            else: 
                if not silent:
                    print(f"Skipping vol2surf() as per the pipeline_steps argument")
            
            if pipeline_steps["mesh_metrics"]:
                mesh_metrics(inputdir=f"{outputdir}/sub_surfaces", outputdir=outputdir,
                            template=template, toolboxdata=toolboxdata, metric=metric,
                            roilabel=roilabel, smooth=metric_smooth,
                            native_meshes=native_meshes,
                            overwrite=overwrite, sub_list=subid)
            else: 
                if not silent:
                    print(f"Skipping mesh_metrics() as per the pipeline_steps argument")
            
            if pipeline_steps["merge_all"]:
                merge_all(inputdir=f"{outputdir}/surface_metrics/", template=template,
                        toolboxdata=toolboxdata, overwrite=overwrite, sub_list=subid)
            else: 
                if not silent:
                    print(f"Skipping merge_all() as per the pipeline_steps argument")
            
            if not silent:
                print(f"Finished surface processing for {subid}")
            
            runtime=time.time() - runtime
            print(f"Runtime: {runtime:.3f}")
            
            return (subid, None)
        except Exception:
            traceback.print_exc(file=f)
            return (subid, "failed")

#For CIFTI data (ASLprep, HCP pipeline etc.)
def _cifti_job(subid, inputdir, outputdir, cifti_dscalar, metric, roilabel,
               toolboxdata, overwrite, silent, pipeline_steps):
    
    with open(f"{outputdir}/logs/job_{subid}.txt", "w") as f, contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
        try:
            if not silent:
                print(f"Starting job {subid}")
            
            if pipeline_steps["cifti_metrics"]: 
                cifti_metrics(dscalar=cifti_dscalar, metric=metric, inputdir=inputdir,
                            outputdir=outputdir, roilabel=roilabel,
                            toolboxdata=toolboxdata, overwrite=overwrite,
                            sub_list=subid, keep_volumes=True)
            else: 
                if not silent:
                    print(f"Skipping cifti_metrics() as per the pipeline_steps argument")
            
            #because cifti outputs BIDS levels as subject directory, identify those containing the subid
            cifti_sub_list = [
                d for d in os.listdir(os.path.join(outputdir,"surface_metrics_cifti"))
                if os.path.isdir(os.path.join(outputdir,"surface_metrics_cifti",d))
                and subid in d
            ]
            
            if pipeline_steps["merge_all"]:
                merge_all(inputdir=f"{outputdir}/surface_metrics_cifti/", metric=metric,
                        template='fsaverage', toolboxdata=toolboxdata,
                        overwrite=overwrite, sub_list=cifti_sub_list)
            else: 
                if not silent:
                    print(f"Skipping merge_all() as per the pipeline_steps argument")
            
            if not silent:
                print(f"Finished job {subid}")
            return (subid, None)
        except Exception:
            traceback.print_exc(file=f)
            return (subid, "failed")
        

def _visual_report_job(subid, outputdir, template, qc_report_metric_proj,
                        qc_outliers_table, qc_outlier_threshold, qc_report_cols,
                        qc_report_rows, qc_report_cmap, cifti_dscalar, sub_list,
                        overwrite, silent):
    
    with open(f"{outputdir}/logs/job_{subid}.txt", "a") as f, contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
        try:
            if not silent:
                print(f"Generating visual report for {subid}")
            
            #safe guard for odd output names e.g. in FSL FIRST outputs
            pattern = r'(sub-[\w-]+)'
            newsubid=re.search(pattern, subid).group(1) 
            
            if cifti_dscalar is None:
                #FreeSurfer/FSL FIRST
                visual_qc_report(inputdir=outputdir, 
                                template=template,
                                metric_proj=qc_report_metric_proj,
                                outliers=qc_outliers_table,
                                outlier_threshold=qc_outlier_threshold,
                                columns=qc_report_cols,
                                rows=qc_report_rows,
                                cmap=qc_report_cmap,
                                overwrite=overwrite,
                                silent=silent,
                                sub_list=newsubid)
            else:
                visual_qc_report(inputdir=outputdir, 
                                template=template,
                                metric_proj=qc_report_metric_proj,
                                columns=qc_report_cols,
                                rows=qc_report_rows,
                                cmap=qc_report_cmap,
                                overwrite=overwrite,
                                silent=silent,
                                cifti=True,
                                sub_list=newsubid)
             
            return (subid, None)
        except Exception:
            traceback.print_exc(file=f)
            return (subid, "failed")

#helper to cap vtk thread usage            
def _limit_vtk(n):
    vtk.vtkMultiThreader.SetGlobalMaximumNumberOfThreads(n)
    vtk.vtkMultiThreader.SetGlobalDefaultNumberOfThreads(n)
    vtk.vtkSMPTools.Initialize(n)

#####################################################################################
#####################Small function to clear parallel tmp files######################

def clear_scm_tmp(
    pattern: Optional[str] = None, 
):
    """ Clear tmp files used by SubCortexMesh
    
    This function removes all tmp files that SubCortexMesh produces in its processing functions, to indicate that subjects are being processed and avoid overlaps when running processes in parallel. Clearing may be required if a process has been interrupted and tmp files remain undeleted. 
    
    Parameters
    ----------
    pattern : str, optional
        An optional pattern to only remove tmp files specific to a process instead of all tmp files indiscriminately. This includes : "_vol" (subseg_getvol()), "_surf" (vol2surf()), "_metrics" (mesh_metrics()), "_merge" (merge_all()).
        
    """
    lockdir = get_lockdir()
    
    for tmpfile in os.listdir(lockdir):
        filepath = os.path.join(lockdir, tmpfile)
        
        if not os.path.isfile(filepath):
            continue
        
        if pattern is None or pattern in tmpfile:
            try:
                os.remove(filepath)
            except OSError as e:
                print(f"Could not remove {filepath}: {e}")