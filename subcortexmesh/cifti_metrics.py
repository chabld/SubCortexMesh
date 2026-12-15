#####################################################################################
##################Converting CIFTI 91k subcortical data to surfaces################## 

import os
import re
import numpy as np
import nibabel as nib
import vtk
import time
from typing import Optional, Union, Sequence
from pathlib import Path
from vtkmodules.util import numpy_support
import pyvista as pv
from subcortexmesh.template_data_fetch import template_data_fetch
from subcortexmesh.utils import get_lockdir
from subcortexmesh.mesh_metrics import print_stats, print_stats_atlas
from scipy.ndimage import distance_transform_edt, binary_erosion, binary_dilation
from scipy.spatial import cKDTree
from nibabel.processing import resample_from_to

def cifti_metrics(
    dscalar: str, 
    metric: str,
    inputdir: Union[str, Path],
    outputdir: Union[str, Path],
    roilabel: Union[str, Sequence[str]] = ['left-cerebellum-cortex', 'right-cerebellum-cortex', 
                                    'left-pallidum', 'right-pallidum', 'left-putamen', 'right-putamen', 'left-thalamus', 'right-thalamus','left-amygdala', 'right-amygdala', 'left-hippocampus','right-hippocampus', 'left-accumbens-area','right-accumbens-area','left-caudate', 'right-caudate', 'left-ventraldc', 'right-ventraldc', 'brain-stem'],
    toolboxdata: Optional[Union[str, Path]] = None,
    plot_projection: bool = False,
    cmap: str = 'jet',
    keep_volumes: bool = False,
    overwrite: bool = True,
    silent: bool = False,
    sub_list: Optional[Sequence[str]] = None):
    
    """Subcortical grayordinates from CIFTI files
    
    This function extracts the ~30k voxel-based subcortical grayordinates, in CIFTI (Connectivity Informatics Technology Initiative) file format, and projects their values to a surface template space. This is done with SCM's fsaverage template surfaces as CIFTI subcortices are also based on the ASeg segmentations. It is compatible with 91k outputs such as that of the Human Connectome Project preprocessing pipeline or pipelines that output cifti such as ASLprep, fMRIprep, XCP-D. It works similarly to mesh_metrics() and creates a surface_metrics_cifti/ output directory, containing surfaces with their CIFTI values (in separate subdirectories per session-,task-,run- and acq- when applicable). It also produces summary statistics, but only in template space as no subject surface is created in this process.
    
    Parallel processes: to avoid conflicts, subjects will be skipped if a "isrunning" tmp file exists (in "f{tempfile.gettempdir()}/subcortexmesh_processes/" or "~tmp/subcortexmesh_processes") to mark them as currently processing. The tmp file is removed at the end or replaced if 1 hour old. If a process has been interrupted, remove the tmp manually to rerun a subject before the 1 hour (its path is printed when flagged) or use the clear_scm_tmp() function to clear the folder entirely.
    
    Parameters
    ----------
    dscalar: str
        The specific pattern of the CIFTI file names (.dscalar.nii). These files names differ with the values and processing pipelines, so a suffix e.g "_den-91k_stat-reho_boldmap.dscalar" specifies reho maps are to be extracted. The function will not extract multiple values ('reho', 'alff', 'cbf' etc.) so make sure the pattern contains one. Wildcards ".*" are allowed if someone wants to specify a BIDS pattern (e.g., ".*ses-2.*rest.*_den-91k_stat-reho_boldmap.dscalar" ).
    metric: str
        The name of the metric to be computed as string. It will be used to name the surface files, scalars and identify them with the merging tools.
    inputdir : str, Path
        The directory where the CIFTI objects were outputted. The function will look for sub-IDs throughout and identify the files indicated by the dscalar argument.
    outputdir : str, Path
        The path where subcortical meshes with vertex-wise values assigned will be saved (will 
        create a "surface_metrics_cifti" directory, as well as session/run/acq specific outputs).
    roilabel: str, Sequence
        The name(s) of the region(s)-of-interest to be computed as strings. Default is all
        subcortices across all segmentation templates: 'left-cerebellum-cortex', 'right-cerebellum-cortex', 'left-pallidum', 'right-pallidum', 'left-putamen', 
        'right-putamen', 'left-thalamus', 'right-thalamus','left-amygdala',  'right-amygdala', 'left-hippocampus', 'right-hippocampus', 'left-accumbens-area','right-accumbens-area','left-caudate', 'right-caudate', 'left-ventraldc', 'right-ventraldc', and 'brain-stem'.
    toolboxdata : str, Path, optional
        The path of the "subcortexmesh_data" package data directory. The  default path 
        is assumed to be the user's home directory (pathlib's Path.home()). Users will 
        be prompted to download it if not found.
    plot_projection: bool
        Whether to plot the voxel-space values next to the template-space mesh the values are projected to. Default is False.
    cmap: str
        Name of the color map to be assigned to the volume, as listed in matplotlib's colormaps. Default is "jet".
    keep_volumes: bool, optional
        Whether to save the volumes extracted and resampled to fsaverage space before they are 
        projected to the surface template. Default is False. overwrite must be True for this 
        process to be accounted for. 
    overwrite : bool
        Whether files are to be overwritten or skipped if already in outputdir. 
        Default is True.
    silent : bool
        Whether messages about the process are to be printed. Default is False.
    sub_list: str, Sequence, optional
        An optional list of subject IDs to be processed. If not specified, all subjects found will be included.
    """
    
    #template data is needed
    toolboxdata=template_data_fetch(datapath=toolboxdata, template = 'fsaverage')
    
    #paths check
    if not os.path.exists(f"{inputdir}"):
        raise FileNotFoundError("Input directory not found. Please verify the path provided as inputdir.")
    
    #roilabel name checks
    if isinstance(roilabel, str):
        roilabel_list = [roilabel] #if single roilable, turn to list so the check can be done too
    else:
        roilabel_list = list(roilabel)
    invalid = [r for r in roilabel_list if r not in {
        'left-cerebellum-cortex', 'right-cerebellum-cortex',
        'left-pallidum', 'right-pallidum', 'left-putamen', 'right-putamen',
        'left-thalamus', 'right-thalamus', 'left-amygdala', 'right-amygdala',
        'left-hippocampus', 'right-hippocampus', 'left-accumbens-area', 'right-accumbens-area',
        'left-caudate', 'right-caudate', 'left-ventraldc', 'right-ventraldc',
        'brain-stem'}]
    if invalid:
        raise FileNotFoundError(
            f"The following regions given to the roilabel argument are not applicable: {invalid}. "
            f"Refer to the labels laid out in the default documentation for the exact names.")
    
    #creates folder where volumes will go 
    subvol_path = os.path.join(outputdir, "surface_metrics_cifti")
    if not silent and not os.path.exists(subvol_path):
        print(f"Writing the {outputdir}/surface_metrics_cifti directory...")
    os.makedirs(subvol_path, exist_ok=True)

    #mesh loader function
    def load_mesh(path):
        reader = vtk.vtkPolyDataReader()
        reader.SetFileName(path)
        reader.Update()
        return reader.GetOutput()
        
    #list subjects 
    if sub_list is None:
        sub_list = [f for f in next(os.walk(inputdir))[1] if re.search(r'(sub-[\w-]+)', f)]
        sub_list.sort()   
    elif isinstance(sub_list, str):
        sub_list=[sub_list]
    
    #error if sub_list empty
    if sub_list==[]:
        raise FileNotFoundError("No subject folders identified. Ensure inputdir is the directory that contains sub-ID subfolders.")
    
    #error if metric not a single string:
    if not isinstance(metric, str): 
        raise ValueError("metric can only be one string, related to the specified dscalar")
    
    subindex=0
    for subid in sub_list:
        subindex=subindex+1
        
        if not silent: 
            print(f"Extracting CIFTI data for {subid}... [{subindex}/{len(sub_list)}]")
        
        #preparing outputdir
        os.makedirs(f"{outputdir}/surface_metrics_cifti/", exist_ok=True)
        
        #look for relevant dscalar file(s)
        sub_files = [os.path.join(dp, f)
                for dp, dn, fn in os.walk(f"{inputdir}/{subid}/")
                for f in fn if re.search(dscalar, f)]
        
        if not sub_files:
            if not silent: 
                print(f"No files matching dscalar found.")
            
            continue
        
        #parser to get the right potential BIDS sub-divisions in a file
        def extract_bids_key(filename, keys=("ses", "task", "acq", "ce", "rec", "dir", "run")):
            basename = os.path.basename(filename)
            # matches any key-label or key-index token, e.g. 'task-rest', 'run-01'
            tokens = re.findall(r"([a-zA-Z]+)-([a-zA-Z0-9]+)", basename)
            matched = [f"{k}-{v}" for k, v in tokens if k in keys]
            return "_".join(matched) if matched else None
        
        #check for duplicate matches within the same session/task/acq/run (can happen in dscalar is too broad)
        seen = {}
        for f in sub_files:
            key = extract_bids_key(f) or f #fall back to full name if no BIDS entities found
            if key in seen:
                raise ValueError(f"Multiple dscalar files matched the pattern '{dscalar}' for {subid} in the exact same session/task/run. Narrow the `dscalar` pattern to make sure one is selected.")
            seen[key] = f
        
        for ciftifile in sub_files:
            
            #checking for session, run etc. in file name
            sub_ses = extract_bids_key(ciftifile)   # None if no BIDS entities found
            
            #will save it in a ses/run/acq specific folders to avoid conflicts in later tools
            if sub_ses:
                subdir_spec=os.path.join(outputdir,"surface_metrics_cifti",f"{subid}_{sub_ses}") 
                os.makedirs(subdir_spec, exist_ok=True)
                if not silent: 
                    print(f"=> Loading {sub_ses} scalar...")
            else:
                sub_ses=subid
                subdir_spec=os.path.join(outputdir,"surface_metrics_cifti",subid) 
                os.makedirs(subdir_spec, exist_ok=True)
            
            #unique tmp file to avoid parallel loop conflicts
            lockdir=get_lockdir()
            os.makedirs(lockdir, exist_ok=True)
            fname = os.path.join(lockdir, f"{os.path.basename(subdir_spec)}_isrunning_cifti.tmp")
            #if exists already, and tmp file is younger than 1h, skip subject
            if os.path.exists(fname): 
                tmp_lifetime = (time.time() - os.path.getmtime(fname)) / 3600
                if tmp_lifetime < 1:
                    if not silent:
                        print(f"{os.path.basename(subdir_spec)} already running (tmp file: {Path(fname).as_posix()}).") 
                    continue
            #creates tmp if loop wasn't skipped
            with open(fname, "w"):
                pass
            
            ###############################################################################
            ###############################FETCHING CIFTI DATA#############################
            
            img = nib.load(ciftifile)
            bm = img.header.get_axis(1)  #BrainModelAxis 
            is_subcort = bm.volume_mask  #only subcortices are volumes, cortices are surface
            
            vol_coords = bm.voxel[is_subcort]  
            #subcortical labels: 'CIFTI_STRUCTURE_THALAMUS_left' etc.
            vol_labels   = np.asarray(bm.name)[is_subcort] 
            affine  = bm.affine  #MNI affine
            vol_shape = bm.volume_shape #resolution
            vol_values = img.get_fdata()[0, is_subcort]  #voxel-wise functional values
            
            #CIFTI structure named as per SCM
            struct_to_region = {
                "CIFTI_STRUCTURE_BRAIN_STEM": "brain-stem",
                "CIFTI_STRUCTURE_ACCUMBENS_LEFT": "left-accumbens-area",
                "CIFTI_STRUCTURE_ACCUMBENS_RIGHT": "right-accumbens-area",
                "CIFTI_STRUCTURE_AMYGDALA_LEFT": "left-amygdala",
                "CIFTI_STRUCTURE_AMYGDALA_RIGHT": "right-amygdala",
                "CIFTI_STRUCTURE_CAUDATE_LEFT": "left-caudate",
                "CIFTI_STRUCTURE_CAUDATE_RIGHT": "right-caudate",
                "CIFTI_STRUCTURE_CEREBELLUM_LEFT": "left-cerebellum-cortex",
                "CIFTI_STRUCTURE_CEREBELLUM_RIGHT": "right-cerebellum-cortex",
                "CIFTI_STRUCTURE_HIPPOCAMPUS_LEFT": "left-hippocampus",
                "CIFTI_STRUCTURE_HIPPOCAMPUS_RIGHT": "right-hippocampus",
                "CIFTI_STRUCTURE_PALLIDUM_LEFT": "left-pallidum",
                "CIFTI_STRUCTURE_PALLIDUM_RIGHT": "right-pallidum",
                "CIFTI_STRUCTURE_PUTAMEN_LEFT": "left-putamen",
                "CIFTI_STRUCTURE_PUTAMEN_RIGHT": "right-putamen",
                "CIFTI_STRUCTURE_THALAMUS_LEFT": "left-thalamus",
                "CIFTI_STRUCTURE_THALAMUS_RIGHT": "right-thalamus",
                "CIFTI_STRUCTURE_DIENCEPHALON_VENTRAL_LEFT": "left-ventraldc",
                "CIFTI_STRUCTURE_DIENCEPHALON_VENTRAL_RIGHT": "right-ventraldc",
            }
            vol_regions = np.array([struct_to_region[lab] for lab in vol_labels])
                
            #extract per region
            for regionlabel in struct_to_region.values():
                
                if regionlabel not in roilabel_list:
                    continue
                
                out_path=f"{subdir_spec}/{regionlabel}_{metric}.vtk"
                if not os.path.exists(out_path) or overwrite:
                    #get volume straight from the cifti coordinates
                    region_mask = vol_regions == regionlabel
                    if not region_mask.any():
                        continue #not going furhter if region not in CIFTI
                    
                    region_vol = np.zeros(vol_shape, dtype=np.float32)
                    region_vol[tuple(vol_coords[region_mask].T)] = vol_values[region_mask]
                    region_mask_vol = np.zeros(vol_shape, dtype=np.float32)
                    region_mask_vol[tuple(vol_coords[region_mask].T)] = 1
                    
                    if not silent: 
                        print(f"   => {regionlabel}...")
                    
                    #####################################################################################
                    ################################PREPARING VOL########################################
                    
                    #fsaverage's own conformed-space reference volume — this is the exact grid the
                    #mesh's raw voxel-index coordinates were built against
                    templatevol = f"{toolboxdata}/template_data/fsaverage/T1.mgz"
                    fsaverage_ref_img = nib.load(templatevol)
                    
                    #wrap region_vol (CIFTI/MNI space) as a proper nifti with its real affine, then
                    #resample onto fsaverage's grid (the mesh is based upon)
                    region_vol_img = nib.Nifti1Image(region_vol, affine)
                    region_vol_resampled_img = resample_from_to(region_vol_img, fsaverage_ref_img, order=0)
                    region_vol_resampled = np.asarray(region_vol_resampled_img.dataobj)
                    
                    region_mask_img = nib.Nifti1Image(region_mask_vol, affine)
                    region_mask_resampled_img = resample_from_to(region_mask_img, fsaverage_ref_img, order=0)
                    region_mask_resampled = np.asarray(region_mask_resampled_img.dataobj) > 0.5
                    
                    region_vol = region_vol_resampled  #keep old variable name for the rest of the pipeline
                    region_shape = region_vol.shape
                    
                    #####################################################################################
                    #######################################VOL-TO-MESH###################################
                    
                    if not silent: 
                        print("   Projecting data to template surface space...")
                        
                    #load meshes corresponding to volumes
                    mesh = load_mesh(f"{toolboxdata}/template_data/fsaverage/surfaces/{regionlabel}.vtk")
                    
                    #flip Z for mesh and volume coord mismatch
                    pts = numpy_support.vtk_to_numpy(mesh.GetPoints().GetData()).astype(float)  #vertex coord 
                    pts_to_align = pts.copy()
                    pts_to_align[:, 2] = (region_shape[2] - 1) - pts_to_align[:, 2]
                    
                    #ICP alignment between mesh and volume (per-axis scale + translation fitted to the mask surface)
                    pts_aligned, _, _ = _icp_scale_translate(pts_to_align, region_mask_resampled)
                    
                    #rounding to nearest integer converts vertex coords to voxel indices
                    vert_idx = np.round(pts_aligned).astype(int)
                    vert_idx[:, 0] = np.clip(vert_idx[:, 0], 0, region_shape[0] - 1)
                    vert_idx[:, 1] = np.clip(vert_idx[:, 1], 0, region_shape[1] - 1)
                    vert_idx[:, 2] = np.clip(vert_idx[:, 2], 0, region_shape[2] - 1)
                    
                    #Projecting values using Euclidean Distance Transform (EDT): every vertex is assigned its closest 
                    #voxel equivalent
                    labeled_mask = region_mask_resampled #remove background voxels
                    _, nearest_idx = distance_transform_edt(~labeled_mask, return_indices=True)
                    #every vertex is assigned the value of the nearest voxel
                    mesh_values = region_vol[
                        nearest_idx[0][vert_idx[:, 0], vert_idx[:, 1], vert_idx[:, 2]],
                        nearest_idx[1][vert_idx[:, 0], vert_idx[:, 1], vert_idx[:, 2]],
                        nearest_idx[2][vert_idx[:, 0], vert_idx[:, 1], vert_idx[:, 2]]
                    ]
                    
                    #final mesh with assigned scalars
                    vtk_values = numpy_support.numpy_to_vtk(mesh_values, deep=True, array_type=vtk.VTK_FLOAT)
                    vtk_values.SetName(metric)
                    mesh.GetPointData().AddArray(vtk_values)
                    mesh.GetPointData().SetActiveScalars(metric)
                    
                    #####################################################################################
                    #######################################PlOT##########################################
                    
                    if plot_projection is True:
                        #plot 3d voxel-based volume with continuous values
                        region_vol_flipped = np.flip(region_vol, axis=2).copy() #flip Z as in previous code
                        vol = pv.ImageData()
                        vol.dimensions = np.array(region_shape) + 1
                        vol.origin = (-0.5, -0.5, -0.5)   # voxel centers on integer indices, like the mesh
                        vol.cell_data[metric] = region_vol_flipped.flatten(order="F")
                        
                        #remove back ground voxels using the mask
                        region_mask_flipped = np.flip(region_mask_resampled, axis=2).copy()
                        vol.cell_data["in_mask"] = region_mask_flipped.flatten(order="F").astype(np.uint8)
                        vol_thresh = vol.threshold(0.5, scalars="in_mask")   #thresholds on binary mask
                        
                        #shared color range across mesh + volume so they're comparable
                        clim = [
                            min(mesh_values.min(), region_vol[region_mask_resampled].min()),
                            max(mesh_values.max(), region_vol[region_mask_resampled].max()),
                        ]
                        
                        #make plot
                        mesh_pv = pv.wrap(mesh).copy(deep=True)  #copy so the saved mesh keeps template coords
                        mesh_pv.points = np.c_[pts_aligned[:, 0], pts_aligned[:, 1], (region_shape[2] - 1) - pts_aligned[:, 2]]
                        plotter = pv.Plotter()
                        
                        region_surf = vol_thresh.extract_surface(algorithm='dataset_surface')
                        plotter.add_mesh(region_surf, scalars=metric, cmap=cmap, clim=clim, opacity=1)
                        mesh_actor = plotter.add_mesh(mesh_pv, scalars=metric, cmap=cmap, clim=clim, backface_culling=False)
                        
                        #slider to allow users to separate mesh from volume
                        def update_y(value):
                            if abs(value) < 1:
                                mesh_actor.SetPosition(0, 0, 0)
                            else:
                                mesh_actor.SetPosition(0, -value, 0)
                        
                        plotter.add_slider_widget(update_y, rng=[-50, 50], title="Y-axis")
                        plotter.add_scalar_bar(title=metric)
                        plotter.add_axes(interactive=True, ylabel='Y')
                        plotter.show(title=f"{sub_ses} - {regionlabel}: volume vs mesh")
                    
                    #####################################################################################
                    ##############################STATS SUMMARY##########################################
                    
                    if not silent: 
                        print("   Printing descriptive statistics...")
                    #As opposed to mesh_metrics, these statistics are not in subject space
                    #as the voxel values are directly transferred to the template
                    print_stats(subdir_spec, mesh, regionlabel, metric)
                    print_stats_atlas(subdir_spec, mesh, regionlabel, metric, 'fsaverage', toolboxdata)
                    
                    #####################################################################################
                    #######################################SAVE##########################################
                    
                    #guarantee overwriting
                    if os.path.exists(out_path) and overwrite:
                        os.remove(out_path)
                    
                    writer = vtk.vtkPolyDataWriter()
                    writer.SetFileName(out_path)
                    writer.SetInputData(mesh)
                    _ = writer.Write()
                    
                    #save volume if wanted
                    if keep_volumes:
                        native_vol_path = os.path.join(subdir_spec, "volumes")
                        os.makedirs(native_vol_path, exist_ok=True)
                        if not silent:
                            print(f"   Saving volume to {native_vol_path}/...")
                        #values on fsaverage's grid (the one the mesh is based upon), NaN outside the region
                        #so that real zeros of the metric are not confused with background
                        vol_to_save = np.where(region_mask_resampled, region_vol, np.nan).astype(np.float32)
                        subvol = f"{native_vol_path}/{regionlabel}_{metric}_vol.nii.gz"
                        nib.save(nib.Nifti1Image(vol_to_save, region_vol_resampled_img.affine), subvol)
                
                else:
                    if not silent: 
                        print(f"   {regionlabel} already extracted.")
                        
            if os.path.exists(fname):
                os.remove(fname)  #cleanup tmp file
    
    if not silent: 
            print(f"Surface metrics stored to {outputdir}/surface_metrics_cifti/")


#######################################################################################
############################Helpers for alignment######################################

#This transformer estimates the scale of the mesh and shift it so it sit best on the volume’s surface, 
#via nearest neighbour search (iterative closest point, ICP)
def _icp_scale_translate(pts, mask, n_iter=50):
    #get the outline/layer masks of eroded volume and dilated volume 
    #(will get coords of what is in between as it's where the mesh should align)
    inner = mask & ~binary_erosion(mask)
    outer = binary_dilation(mask) & ~mask
    tgt = np.argwhere(inner | outer).astype(float) #get voxel coordinates from the mask
    
    #ICP with a constrained transform (per-axis scale + translation), v * s + t
    tree = cKDTree(tgt) #get simple spatial points to locate for nearest neighbor search
    s = np.ones(3) #scale per axis
    pts_mean = pts.mean(axis=0) #mesh centroid: average coord per axis across all vertices
    t = np.argwhere(mask).mean(axis=0) - pts_mean #mask centroid - mesh centroid, giving translation values
    for _ in range(n_iter): #for each run, find closer and closer neighbors until it converges (only needs very small scaling)
        _, idx = tree.query(pts * s + t) 
        m = tgt[idx]
        s_new = np.ones(3)
        for ax in range(3):
            vc = pts[:, ax] - pts_mean[ax] #vertices distance from centroid
            mc = m[:, ax] - m[:, ax].mean() #target neighbours distance from their own centroid
            denom = (vc ** 2).sum() #sum of square distances
            if denom > 0: #if distance is found at all, find how much distance should be scaled based on the target
                scale_bounds=(0.8, 1.2) #no more than 20% change in scaling, adds ceiling/flooring
                s_new[ax] = np.clip((vc * mc).sum() / denom, *scale_bounds)
        t_new = m.mean(axis=0) - s_new * pts_mean
        #stops when the largest change in scale/translation gets below 1e-4 (no need for more iterations)
        converged = np.abs(s_new - s).max() < 1e-4 and np.abs(t_new - t).max() < 1e-4
        s, t = s_new, t_new
        if converged:
            break
    return pts * s + t, s, t