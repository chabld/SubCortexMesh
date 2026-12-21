#####################################################################################
##############getting subcortical volumes from subcortical segmentations#############

#Currently compatible with FreeSurfer's ASeg and FSL's FIRST segmentation outputs

import os
import re
import glob
import time
from nibabel.processing import resample_to_output
from typing import Optional, Union, Sequence
from pathlib import Path
from subcortexmesh.template_data_fetch import template_data_fetch
from subcortexmesh.utils import get_lockdir 
import nibabel as nib
import numpy as np

def subseg_getvol(
    inputdir: Union[str, Path],
    outputdir: Union[str, Path],
    template: str,
    resample: bool = False,
    toolboxdata: Optional[Union[str, Path]] = None,
    overwrite: bool = True,
    silent: bool = False,
    sub_list: Optional[Sequence[str]] = None,
    ):
    """Extracting subcortical volumes from a cohort's subcortical volumes
    
    This function reads through subjects of a FreeSurfer or FSL FIRST output preprocessing 
    directory and identifies subcortical segmentation volumes. Typically, such volumes are 
    "aseg.mgz" for FreeSurfer, and ``*all_fast_firstseg`` for FSL FIRST (plus, if applicable, 
    ``*Cereb_first.nii.gz``). For each subject, subseg_getvol() extracts each subcortical region-of-interest separately. If they don't match, volume axes are reoriented to the matching template's (fsaverage/MNI305 for FreeSurfer, MNI152 for FSL), with no resampling or registration.
    
    Parallel processes: to avoid conflicts, subjects will be skipped if a "isrunning" tmp file exists (in "f{tempfile.gettempdir()}/subcortexmesh_processes/" or "~tmp/subcortexmesh_processes") to mark them as currently processing. The tmp file is removed at the end or replaced if 1 hour old. If a process has been interrupted, remove the tmp manually to rerun a subject before the 1 hour (its path is printed when flagged) or use the clear_scm_tmp() function to clear the folder entirely.
    
    Note for (optional) FSL cerebellar segmentation: the cerebella need to be created inside 
    the same output directory as run_first_all's, naming them ``*R_Cereb_first`` and 
    ``*L_Cereb_first``. It can be done as follows (do the same for `L_Cereb`):
    
    .. code-block:: bash
        
        first_flirt [subject T1file] "[subject_directory]/[sub-id]" -cort
        run_first -i [subject T1file] \\
            -t "[subject_directory]/[sub-id_cort.mat]" \\
            -n 40 \\
            -o "[subject_directory]/[sub-id]-R_Cereb_first" \\
            -m "${FSLDIR}/data/first/models_336_bin/intref_puta/R_Cereb.bmv" \\
            -intref "${FSLDIR}/data/first/models_336_bin/05mm/R_Puta_05mm.bmv"    
    
    Parameters
    ----------
    inputdir : str, Path
        The path to a directory containing each individual subject's directory with
        preprocessing data inside. For FreeSurfer, typically the $SUBJECTS_DIR given 
        to the recon-all pipeline. For FSL, a directory with one subdirectory per 
        subject, each receiving its output from run_first_all.
    outputdir : str, Path
        The path where subcortical volumes will be saved (creates the "sub_volumes" 
        directory).
    template: str
        The name of the template the surfaces are supposed to be matching to. For FreeSurfer
        outputs, it is 'fsaverage'. For FSL FIRST, it is 'fslfirst'.
    resample: bool
        Whether to resample the volumes to the MNI template voxel size if it differs (1mm³, MNI152 for FSL FIRST outputs, MNI 305 for FreeSurfer outputs). Default is True. This matters for the surface area metric which is tied to voxel size.
    toolboxdata : str, Path, optional
        The path of the "subcortexmesh_data" package data directory. The default path 
        is assumed to be the user's home directory (pathlib's Path.home()). Users will 
        be prompted to download it if not found.
    overwrite : bool
        Whether files are to be overwritten or skipped if already in outputdir. Default is True. 
    silent : bool
        Whether messages about the process are to be silenced. Default is False.
    sub_list: str, Sequence, optional
        An optional list of subject IDs to be processed. If not specified, all subjects found will be included.
    """
    
    #template data is needed
    toolboxdata=template_data_fetch(datapath=toolboxdata, template = template)
    
    #load template affines so axes orientation (direction, xyz) are later standardised
    tmpl_path = (f"{toolboxdata}/template_data/fsaverage/T1.mgz" if template == 'fsaverage'
                else f"{toolboxdata}/template_data/fslfirst/MNI152_T1_1mm_brain.nii.gz")
    tmpl_ornt = nib.io_orientation(nib.load(tmpl_path).affine)
    tmpl_codes = nib.aff2axcodes(nib.load(tmpl_path).affine) #axis direction codes
    tmpl_zooms = nib.load(tmpl_path).header.get_zooms()[:3] #voxel size
    
    #file labelling norm 
    if template=='fsaverage':
        seglabel='aseg'
    else:
        seglabel=template
    
    #other paths checks
    if not os.path.exists(f"{inputdir}"):
        raise FileNotFoundError("Subjects directory not found. Please verify the path provided as inputdir.")
    
    #creates folder where volumes will go 
    subvol_path = os.path.join(outputdir, "sub_volumes")
    if not silent and not os.path.exists(subvol_path):
        print(f"Writing the {outputdir}/sub_volumes directory...")
    os.makedirs(subvol_path, exist_ok=True)
    
    #get ROI indices into an array
    #the aseg table was extracted using mri_segstats --seg on aseg.mgz, 7.4.1's $FREESURFER_HOME/subjects/fsaverage/mri/aseg.mgz
    #the fslfirst table also used mri_segstats, on a .nii volume combining *all_fast_firstseg and L_Cereb_first, and R_Cereb_first, segmented from $FSLDIR/data/standard/MNI152_T1_1mm_brain.nii.gz. 
    #indices are in the second column (from lines with no #) printed
    roi_indices = sorted({int(line.split()[1]) for line in open(f"{toolboxdata}/template_data/{template}/{seglabel}_labels.txt") if not line.startswith("#")})
    
    pattern = r'(sub-[\w-]+)'
    if sub_list is None:
        #list subs (1st depth of inputdir, and only counted as sub folders with the right "sub-xxx" pattern)
        sub_list = [f for f in next(os.walk(inputdir))[1] if re.search(pattern, f)]
        sub_list.sort()     
    elif isinstance(sub_list, str):
        sub_list=[sub_list]
    
    #error if sub_list empty
    if sub_list==[]:
        raise FileNotFoundError("No subject folders identified. Ensure inputdir is the directory that contains sub-ID subfolders.")
    
    subindex=0
    for subid in sub_list: 
        subindex=subindex+1
        
        #unique tmp file to avoid parallel loop conflicts
        lockdir = get_lockdir()
        os.makedirs(lockdir, exist_ok=True)
        fname = os.path.join(lockdir, f"{subid}_isrunning_vol.tmp")
        #if exists already, and tmp file is younger than 1h, skip subject
        if os.path.exists(fname): 
            tmp_lifetime = (time.time() - os.path.getmtime(fname)) / 3600
            if tmp_lifetime < 1:
                if not silent:
                    print(f"{subid} already running (tmp file: {Path(fname).as_posix()}).")
                continue
        #creates tmp if loop wasn't skipped
        with open(fname, "w"):
            pass
        
        #subject id reformatted and limited to sub-xxx for SCM
        newsubid=re.search(pattern, subid).group(1) 
        
        if not silent: 
            print(f"Processing {subid} ... [{subindex}/{len(sub_list)}]")
        
        #####################################################################################
        ##############################Extract segmentation volumes###########################
        
        #create subdir
        os.makedirs(f"{outputdir}/sub_volumes/{newsubid}", exist_ok=True)
        
        #Check if seg volumes exist
        if template=='fsaverage':
            segvol=f"{inputdir}/{subid}/mri/aseg.mgz"
            if not os.path.exists(f"{inputdir}/{subid}/mri/aseg.mgz"):
                if not silent: 
                    print(f"{subid} has no aseg.mgz file in its mri/ directory.")
                if os.path.exists(fname):
                    os.remove(fname)  #cleanup tmp file
                continue
        
        if template=='fslfirst':
            segvol=(glob.glob(f"{inputdir}/*{subid}*all_fast_firstseg.nii.gz") or \
                glob.glob(f"{inputdir}/*/*{subid}*all_fast_firstseg.nii.gz", recursive=True))
            if segvol != []: 
                segvol=segvol[0]
            else:
                if not silent:
                    print(f"{subid} has no *all_fast_firstseg.nii.gz file in the subject directory.")
                if os.path.exists(fname):
                    os.remove(fname)  #cleanup tmp file
                continue
            
            #If present, will include cerebellar volumes
            cerebvol=(glob.glob(f"{inputdir}/*{subid}*Cereb_first.nii*") or \
                glob.glob(f"{inputdir}/*/*{subid}*Cereb_first.nii*", recursive=True))
            if cerebvol != []:
                if not silent:
                    print(f'Cerebellar volumes found. Merging their segmentations and writing {subid}_all_fast_firstseg_wcereb.nii.gz...')
                
                #Merges cerebellar volumes to the main segmentation volume
                segvol_img = nib.load(segvol)
                combined = segvol_img.get_fdata().copy()
                for f in cerebvol:
                    combined = np.maximum(combined, nib.load(f).get_fdata())
                
                #header data from cerebellar segmentations differs, so needs reformatting
                combined = np.round(combined).astype(np.int16)
                clean_header = segvol_img.header.copy()
                clean_header.set_data_dtype(np.int16)
                clean_header['scl_slope'] = 1.0
                clean_header['scl_inter'] = 0.0
                
                segvol = f"{os.path.dirname(segvol)}/{subid}_all_fast_firstseg_wcereb.nii.gz"
                nib.save(nib.Nifti1Image(combined, segvol_img.affine, clean_header), segvol)
        
        #####################################################################################
        ##################Saving each ROI as separate volumes################################
        
        #get volumes of each aseg subcortical region separately
        #read through lookup table, which contains aseg ROI labels, and extract their volume masks independently
        if template=='fsaverage':
            #7.4.1's "$FREESURFER_HOME/FreeSurferColorLUT.txt"
            lookuptable=f"{toolboxdata}/template_data/fsaverage/FreeSurferColorLUT.txt" 
            #indices for ROIs we don't care about (manually checked in the LUT what they referred to) 
            skip_indices={0, 2, 3, 4, 5, 6, 7, 14, 15, 24, 30, 31, 41, 42, 43, 44, 45, 46, 62, 63, 77, 85, 251, 252, 253, 254, 255}
        
        if template=='fslfirst':
            #custom ROI indices table and lookup table, adapted and based on the FreeSurfer LUT
            lookuptable=f"{toolboxdata}/template_data/fslfirst/fslfirstColorLUT.txt" 
            skip_indices={107,147}
        
        #Look into segmentation data and pick which match roi index
        niivol = nib.load(segvol)
        
        #reorient voxel axes to match the template's convention (permute/flip only: no resampling, no registration)
        ornt = nib.orientations.ornt_transform(nib.io_orientation(niivol.affine), tmpl_ornt)
        if not np.array_equal(ornt, nib.orientations.ornt_transform(tmpl_ornt, tmpl_ornt)) and not silent:
            print(f"  => {newsubid}: reorienting {nib.aff2axcodes(niivol.affine)} -> {tmpl_codes}")
        
        niivol = niivol.as_reoriented(ornt)
        
        #resample volume if resample is True and voxel size differs from 1x1x1mm
        zooms = niivol.header.get_zooms()[:3]
        if not np.allclose(zooms, tmpl_zooms, atol=0.01):
            if resample:
                if not silent:
                    print(f" => {newsubid}: voxel size {tuple(round(float(z), 2) for z in zooms)} differs from the {template} template {tuple(round(float(z), 2) for z in tmpl_zooms)}; resampling (nearest-neighbour).")
                
                niivol = resample_to_output(niivol, voxel_sizes=tmpl_zooms, order=0)
        
        seg_data = np.asarray(niivol.dataobj)  
        present_indices = set(np.unique(seg_data).astype(int))  #indices actually present
        nib.openers.Opener.default_compresslevel = 9 #size comparable to mri_convert's outputs
        
        with open(lookuptable, "r", encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                # Skip empty lines or comments
                if not line or line.startswith("#"): 
                    continue
                #get index (first column)
                parts = line.split()
                index = int(parts[0]) 
                #stop once index reaches 251 (subsequent ROI labels ignored)
                if index >= 251: 
                    break
                #if index not among indices found in aseg.mgz,skip 
                if index not in roi_indices: 
                    continue
                if index in skip_indices: 
                    continue
                if index not in present_indices:
                    continue
                #get ROI name 
                label = parts[1] if len(parts) > 1 else None
            
                #Check if volume was extracted already
                if not os.path.exists(f"{outputdir}/sub_volumes/{newsubid}/{label}.nii.gz") or overwrite:
                    if not silent: 
                        print(f"  => Extracting {label} ...")
                    
                    #Nibabel is much faster than freesurfer commands (which require mgz to nii
                    #conversions)
                    roi_data = np.where(seg_data == index, index, 0)
                    nib.save(nib.Nifti1Image(roi_data, niivol.affine, niivol.header),
                            f"{outputdir}/sub_volumes/{newsubid}/{label}.nii.gz")
        
        if os.path.exists(fname):
            os.remove(fname)  #cleanup tmp file
