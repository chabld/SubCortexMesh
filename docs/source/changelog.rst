Updates
=========

v1.4.0 (TBC)
--------------

NEW FEATURES
~~~~~~~~~~~~
- ⚠️ [Affects comparability to previous versions] Volume coregistration with ANTS has now been dropped from `subseg_getvol()`, as it had little to no effect on later surface standardisation, used slow multithreading and because rigid registration still slightly affected the shapes themselves. Only reorientation of axes (e.g., if Y flipped) to match the template convention is applied, if they don't match. `surf_qcplot()` now also requires a 'template' argument to apply this reorientation on the subject volume (using a temporary copy).
- New `clear_scm_tmp()` function allows users to quickly clear SubCortexMesh's generated tmp directory if a process was interrupted without removing the subject's tmp files (those files guarantees no subject overlaps during parallel processes).
- `subseg_getvol()` now has a `resample` boolean argument which detects subjects whose segmentation volumes' voxel size differs from the matching template, and resamples them accordingly (FreeSurfer already does this by default but FSL FIRST does not).
- `surf_qcplot()` now has a `default_slices` argument that lets users predefine the slice number to open the GUI with. Default is the estimated middle slices.
- `vol2surf()` now gives more custom options for the dilation and erosion process (can be one or the other, and each kernel value can be tuned).
- `mesh_metrics` no longer requires the overwrite argument to be True for native space meshes to be written when a `surface_metrics()` output was already generated in template space and is only missing the native_space/ optional outputs. 
- `cohortwide_stats()` is now part of the `scm_all()` pipeline. The argument `cohort_stats_column` in the latter allows users to specify which column of the descriptive stats tables to concatenate across the cohort (default is 'mean'). If the template is 'fsaverage', `scm_all()` will also extract stat tables from the anatomical atlas.
- `cohortwide_stats()` now allows users to just enter the metric name for the `table` argument (instead of e.g. "thickness_stats". If '_stats' is not found, it will be appended automatically to the string given.
- `visual_qc_report()` Now applies the alignment and scaling that `mesh_metrics()` applied to the subject mesh before projection to its template to make the side-by-side comparison clearer. 
- `scm_all()` now generates visual reports inside parallel jobs
- `scm_all()` now prints a subject-wise runtime in seconds in the logs/ directory
- `scm_all()` now has a "qc_check_outliers" boolean argument to let users disable the outliers check.
- `scm_all()` now gives the option to choose which pipeline stages to run or not (`pipeline_steps` argument).

FIXES
~~~~~
- ⚠️ [Affects comparability to previous versions] Default kernel values (now tuneable) in `vol2surf` for dilation and erosion are now equal to minimise effects on shape metrics. Thickness increases as the dilation's kernel gets slightly larger than the erosion's (previous default, which can help with individual artefacts). 
- ⚠️ [Affects comparability to previous versions] medial curve estimation improvements: `mesh_metrics()` now more robustly directs the medial curve of the amygdalae (always up-down directions), of the accumbens areas (anterior-posterior direction), and of the cerebella (the lower curve end estimated from the centroid of the broader middle slices as opposed to only from the lowest vertex coordinate) as inconsistencies across subjects have been noticed, with high spread of medial curve ends. We also sharpen the curves' ends for regions with shakier endings in the thalamus, hippocampus and caudate (straightened to avoid abnormal end-bumps).
- ⚠️ [Affects comparability to previous versions] medial curve estimation improvements: `mesh_metrics()` now smoothes up medial curves with more overall consistent direction, further avoiding superficial "jumps". This is done on the centroids before drawing the curve, which means the low resolution subdivisions (25) has been upscaled to a 100 (the number of slices), which now makes thickness more precise.
- ⚠️ [Affects comparability to previous versions] Surface registration in `mesh_metrics` no longer involves aligning the subject mesh to a template curve. Instead, the iterative closest point algorithm handles the surface alignment after matching the centroids of the two meshes, which works well and gets less rotation errors.
- For FSL FIRST outputs that include the cerebellar segmentations, `subseg_getvol()` now names the output "{subject-ID}_all_fast_firstseg_wcereb.nii.gz" instead of only "all_fast_firstseg_wcereb.nii.gz" for better standard naming.
- `scm_all()` no longer fails to generate visual reports for outputs whose subject IDs had irregular names in their original preprocessed directories.
- `scm_all()` no longer overwrite subject logs when generating visual reports after completing parallel processing stages
- `vol2surf()` pads the volume in case the grid border has been reached to avoid "holes" in the surface.
- In `mesh_metrics()` When one curve's end fails to reach the mesh (in cases of holes, artefacts), the curve now extends proportionally to the curve ends lengths (instead of previously 50 mm, which was too much).
- The "tmp/subcortexmesh_processes" directory created (to prevent overlapping parallel processes) now gets created in the home user directory ('~/tmp') if it happens that the user cannot write temporary files in the system's main tmp/ directory. 

v1.3.0
--------------
*04-11-2026*

NEW FEATURES
~~~~~~~~~~~~
- New function `scm_all()` which allows the full SubCortexMesh processing pipelines (for FreeSurfer/FSL data and CIFTI data), illustrated in the workflow diagram, to entirely run back to back, with one or multiple subjects in parallel. Instead of the 3D interactive plotters, a summary quality report is printed for each subject at the end.
- New function `visual_qc_report()` which allows generating a visual summary report for each subject, giving snippets of every processing stage for every subcortical region. 
- New function `cohortwide_stats()` helps user concatenate all individual descriptive statistics tables generated by `mesh_metrics()` into a single cohort-wide global table. Each row of the global table corresponds to a subject, and each column to a region, with the value selected in the function (e.g. "mean" value).
- Broader pattern management for `cifti_metrics()`. Users can now specify the BIDS components of the `dscalar` to be extracted (using regex wildcards, e.g. ".*ses-2.*rest.*_den-91k_stat-reho_boldmap.dscalar" to only select reho data for ses-2 and task-rest in particular, ignoring the rest).
- Improved projection and alignment inside `cifti_metrics()`, now the mesh is scaled to the volume for the value assignment rather than simply shifted in space. This does not affect the spatial coordinates of the outputted surfaces.
- `autoqc_outliers()` now provides the `outputdir` option to give a path where the table will be automatically saved as "autoqc_outliers.csv".
- `subseg_getvol()`, `vol2surf()`, `mesh_metrics()`, `cifti_metrics()` and `merge_all()` now all have a `sub_list` argument, which allow users to specify which subjects to process.
- Parallel tmp files now stored into the subdirectory `tempdir`/subcortexmesh_processes for easier clearing. 

FIXES
~~~~~
- For FreeSurfer outputs, `subseg_getvol()` now rigidly coregisters the subject's orig.mgz rather than their T1.mgz (which is the same as the former with additional intensity normalization, but remains spatially equal). The reason is that `surf_qcplot()` later uses the coregistered T1, but the intensity normalization made subcortical structure not appear accurate in the plot (e.g. the thalamus sharing similar intensity with white matter).
- Fix for BrainStat and numpy >2.0 compatibily (np.inf instead of np.Inf error)

v1.2.2 
--------------
*17-09-2026*

NEW FEATURES
~~~~~~~~~~~~
- Added an article to showcase CIFTI data extraction
- Added a `cmap` argument for the plotter of `cifti_metrics()`.

FIXES
~~~~~
- `cifti_metrics()` now has a more robust parsing to identify task-, ses-, run- and other BIDS patterns from the files
- `cifti_metrics()` now returns an error when a non-applicable roilabel has been entered instead of failing silently. It will also clearly state if files have not been found a for a subject if silent=False. 

v1.2.1
--------------
*02-09-2026*

FIXES
~~~~~
- `cifti_metrics()` no longer creates subdirectories but create unique directories for a subject's distinct session, run, acquisition or task, based on the BIDS structure of the input dscalars. This allows them to be treated as unique directories and not to be confused by `slm_analysis()`.
- Added missing documentation for `slm_analysis()`.

v1.2.0
--------------
*01-09-2026* 

NEW FEATURES
~~~~~~~~~~~~
- A new function, `cifti_metrics()`, is now available to convert CIFTI 91k subcortical data to surfaces. The function extracts the ~30k voxel-based subcortical grayordinates and projects their values to a the fsaverage surface template space. It is compatible with 91k outputs such as that of the Human Connectome Project preprocessing pipeline or pipelines that output cifti such as ASLprep, fMRIprep, XCP-D. It works similarly to `mesh_metrics()` and creates a surface_metrics_cifti/ output directory, containing surfaces with their CIFTI values (in separate subdirectories per session-,task-,run- and acq- when applicable). It also produces summary statistics in template space. These output surfaces can be analysed and plotted the same way the outputs of `mesh_metrics()` are.

FIXES
~~~~~
- Error messaging when no subject directory is found by merge_tools, instead of silence.

v1.1.0
--------------
*31-07-2026*

NEW FEATURES
~~~~~~~~~~~~
- An anatomical surface-based atlas in fsaverage template was created to help users identify subsections of region-of-interests including the Thalamus, Hippocampus, Amygdala, Cerebellum, Brain-Stem, Pallidum and Ventral Diencephalon. Details of the atlas and how to use it are described on the website in a new article ("Surface-based atlases and subsections"). Functions that can make use of the atlas are: `mesh_metrics()` (adds atlas-based summary statistics), `vis_merged()`, vis_merged_flat(), `slm_plot()` (adds colours and/or outlines button toggles) and `cluster_summary()` (adds atlas-based locations). 
- `merge_all()` to create a merged mesh even when ROIs are missing, replacing them with a corresponding template that has nan values along the non-missing ROIs. Note that if a subject has empty ROIs contained in their merged mesh, `slm_analysis()` will omit the ROI for the whole cohort.
- New function `cluster_summary()` prints descriptions of significant clusters from SLM objects returned by `slm_analysis()`, detailing positive and negative clusters' corresponding regions-of-interest labels, their sizes (n_vert: number of vertices), XYZ coordinates, peak t-statistics and cluster-wise p-values. 

FIXES
~~~~~
- `slm_analysis()` management of sub_list: added a fix for subject IDs that are contained inside other subject IDs strings so they are not confused (now uses exact directory name instead of just pattern found in path)
- `subseg_getvol()` previously ignored the session label for multi-session data (sub-XXX_ses-YY; fmriprep naming convention) and overwrote mutiple sessions of data into the same subject output folder. This is fixed