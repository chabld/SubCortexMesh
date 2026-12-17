#####################################################################################
##########extracting thickness and surface area measures in surface meshes########### 

import vtk
from vtkmodules.util import numpy_support
from vtkmodules.vtkFiltersGeneral import vtkCurvatures
from vtkmodules.vtkRenderingCore import vtkTextActor
import numpy as np
import pandas as pd
import pyvista as pv
import os
import re
import copy
import time
import warnings
from sklearn.decomposition import PCA
from scipy.spatial.transform import Rotation
from typing import Optional, Union, Sequence
from pathlib import Path
from subcortexmesh.template_data_fetch import template_data_fetch
from subcortexmesh.utils import get_lockdir

def mesh_metrics(
    inputdir: Union[str, Path],
    outputdir: Union[str, Path],
    template: str,
    toolboxdata: Optional[Union[str, Path]] = None,
    metric: Union[str, Sequence[str]] = ['thickness', 'curvature', 'surfarea'],
    roilabel: Union[str, Sequence[str]] = ['left-cerebellum-cortex', 'right-cerebellum-cortex', 
                                       'left-pallidum', 'right-pallidum', 'left-putamen', 'right-putamen', 'left-thalamus', 'right-thalamus','left-amygdala', 'right-amygdala', 'left-hippocampus','right-hippocampus', 'left-accumbens-area','right-accumbens-area','left-caudate', 'right-caudate', 'left-ventraldc', 'right-ventraldc', 'brain-stem'],
    smooth: tuple[int, int, int] = (0, 5, 5),
    max_rot: Optional[int] = 45,
    plot_medial_curve: bool = False,
    plot_projection: bool = False,
    native_meshes: bool = False,
    overwrite: bool = True,
    silent: bool = False,
    sub_list: Optional[Sequence[str]] = None
    ):
    """Thickness and surface area computation
    
    This function extract thickness, curvature and surface area metrics from subcortical
    surface objects outputted in "sub_surfaces", via the following steps:
    
    - It renders medial curves, i.e. singular lines spanning the "core" of the meshes, between its two polar axes (estimated with principal component analysis)
    - The medial curve is used to align the subject mesh to the template mesh 
    - Thickness is measured as each surface vertex's distance from the curve (i.e., the radial distance between the surface and the center of the mesh)
    - Surface area is measured as the sum of the area of all triangles a given  vertex belongs to, divided by 3. By default, a Gaussian (FWHM=5) smoothing is applied. 
    - Curvature is the mean curvature from vtkCurvatures, which indicates how bent is the surface at a each vertex, with higher mean curvature meaning more concave surface and lower convex. By default, a Gaussian (FWHM=5) smoothing is applied. 
    - Optional (native_meshes, disabled by default): meshes with their thickness and surface area scalar values can be saved in native subject space, before projection.
    - Metric values, separately, are "projected" on an empty template mesh via a nearest neighbour approach (i.e., each vertex in the template mesh is assigned the metric value of the closest vertex in the subject mesh)
    - Meshes with their thickness and surface area scalar values can be saved in template space.
    
    Two optional arguments can be provided to visualise the medial curve (plot_medial_curve), 
    and later the projection (plot_projection) in order to check the quality of the medial
    curve and projection for every mesh.
    
    Parallel processes: to avoid conflicts, subjects will be skipped if a "isrunning" tmp file exists (in "f{tempfile.gettempdir()}/subcortexmesh_processes/" or "~tmp/subcortexmesh_processes") to mark them as currently processing. The tmp file is removed at the end or replaced if 1 hour old. If a process has been interrupted, remove the tmp manually to rerun a subject before the 1 hour (its path is printed when flagged) or use the clear_scm_tmp() function to clear the folder entirely.
    
    Parameters
    ----------
    inputdir : str, Path
        The sub_surfaces/ directory where the surface objects were outputted (using vol2surf()).
    outputdir : str, Path
        The path where subcortical meshes with vertex-wise metrics assigned will be saved (will 
        create a "surface_metrics" directory).
    template: str
        The name of the template the surfaces are supposed to be matching to. For FreeSurfer
        outputs, it is 'fsaverage'. For FSL FIRST, it is 'fslfirst'.
    toolboxdata : str, Path, optional
        The path of the "subcortexmesh_data" package data directory. The  default path 
        is assumed to be the user's home directory (pathlib's Path.home()). Users will 
        be prompted to download it if not found.
    metric: str, Sequence
        The name(s) of the metric(s) to be computed as strings. Options are "thickness", 
        "curvature", "surfarea", and default is all of them.
    roilabel: str, Sequence
        The name(s) of the region(s)-of-interest to be computed as strings. Default is all
        subcortices across all segmentation templates: 'left-cerebellum-cortex', 'right-cerebellum-cortex', 'left-pallidum', 'right-pallidum', 'left-putamen', 
        'right-putamen', 'left-thalamus', 'right-thalamus','left-amygdala',  'right-amygdala', 'left-hippocampus', 'right-hippocampus', 'left-accumbens-area','right-accumbens-area','left-caudate', 'right-caudate', 'left-ventraldc', 'right-ventraldc', and 'brain-stem'.
    smooth : tuple
        The full-maximum half-width (FMHW) values that will be applied for smoothing 
        each surface-based measure along the surface. 0 means no smoothing is applied. 
        In the following order: thickness, surface area, curvature. There should be 
        always three floats corresponding to that order, even if some metrics are not 
        selected in the "metric" argument.
    max_rot : int, optional
        The maximum rotation of the subject-to-template mesh alignment. Reducing or 
        increasing it may help refine failed standardisations. Default is 45 degrees.
    plot_medial_curve: bool
        Whether to plot the mesh and its computed medial curve. Default is False.
    plot_projection: bool
        Whether to plot the subject-space mesh next to its template-space mesh. 
        Default is False.
    native_meshes: bool, optional
        Whether to save the meshes computed in subject space before they are projected 
        to template space (they will contain one scalar for each metric). Default is 
        False.
    overwrite : bool
        Whether files are to be overwritten or skipped if already in outputdir. 
        Default is True.
    silent : bool
        Whether messages about the process are to be printed. Default is False.
    sub_list: str, Sequence, optional
        An optional list of subject IDs to be processed. If not specified, all subjects found will be included.
    """
    
    #template data is needed
    toolboxdata=template_data_fetch(datapath=toolboxdata, template = template)
    
    #atlas check
    arraypath = f'{toolboxdata}/template_data/{template}/atlas/anatomical_atlas_{template}.npy' #labelled atlas vertices
    if not os.path.isfile(arraypath) and template=='fsaverage':
        warnings.warn(f"No atlas was found in the template data directory ({toolboxdata}). To obtain the atlas, remove the directory and download the up-to-date data using template_data_fetch().")
    
    if sub_list is None:
        #list subjects in the surface subjects directory
        sub_list =[    d for d in os.listdir(inputdir)
            if os.path.isdir(os.path.join(inputdir, d))]
    elif isinstance(sub_list, str):
        sub_list=[sub_list]
    
    #error if sub_list empty
    if sub_list==[]:
        raise FileNotFoundError("No subject folders identified. Ensure inputdir is the directory that contains sub-ID subfolders.")
          
    #Turn roilabel to list if a single string:
    if isinstance(roilabel, str): 
        roilabel = [roilabel]
    
    #to silence prints
    #vtk.vtkObject.GlobalWarningDisplayOff()
    
    #mesh loader function
    def load_mesh(path):
        reader = vtk.vtkPolyDataReader()
        reader.SetFileName(path)
        reader.Update()
        return reader.GetOutput()
    
    if len(smooth) != 3:
        raise ValueError("The smooth argument must contain exactly 3 values corresponding to thickness, surface area, and curvature in order, even if some are ignored in the 'metric' argument.")
    
    subindex=0
    for subid in sub_list:
        subindex=subindex+1
        
        #unique tmp file to avoid parallel loop conflicts
        lockdir=get_lockdir()
        os.makedirs(lockdir, exist_ok=True)
        fname = os.path.join(lockdir, f"{subid}_isrunning_metrics.tmp")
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
        
        if not silent: 
            print(f"Computing surface metrics for {subid}... [{subindex}/{len(sub_list)}]")
        #preparing subdir
        os.makedirs(f"{outputdir}/surface_metrics/", exist_ok=True)
        subdir = f"{outputdir}/surface_metrics/{subid}" 
        os.makedirs(subdir, exist_ok=True)
        
        #list vtk surfaces created by s2
        mesh_list=[f for f in os.listdir(f"{inputdir}/{subid}") if f.endswith(".vtk")]
        
        if len(mesh_list) > 0:
            for meshfile in mesh_list:  
                #get base name to name surface the same way
                base = re.sub(r'\.vtk?$', '', meshfile)
                
                if base not in roilabel:
                    continue
                
                #check if the file already exists flexibly depending on metrics selected
                metric_list = [metric] if isinstance(metric, str) else list(metric)
                files_exist = all(os.path.exists(f"{subdir}/{base}_{m}.vtk") for m in metric_list)
                
                #native mesh missing, or lacking some of the requested metrics
                native_path = f"{subdir}/native_space/{base.lower()}_native.vtk"
                if native_meshes:
                    if os.path.exists(native_path):
                        arrays = load_mesh(native_path).GetPointData()
                        need_native = not all(arrays.HasArray(m) for m in metric_list)
                    else:
                        need_native = True
                else:
                    need_native = False
                
                if not files_exist or overwrite or need_native:
                    ###################################################################################
                    ###############################medial curve building###############################
                    
                    if not silent: 
                        print(f"=> Computing {base}...")
                    
                    #This function identifies ends of the mesh, will slice the shape along the Z axis (100 time works well)
                    #and identify the centre of every slice. By tracing through each centre, you get a medial curve in the
                    #core of the shape, linking both ends, which can be used as a reference for thickness.
                    if not silent: 
                        print("   Generating a medial curve...")
                    
                    #load mesh of interest
                    subject_mesh = load_mesh(f"{inputdir}/{subid}/{meshfile}")
                    subject_mesh = rotator(subject_mesh, template)
                    
                    #compute medial_curve
                    subject_medial_curve = extract_medial_curve(subject_mesh, base, n_slices=100)
                    
                    if plot_medial_curve:
                        if not silent:
                            print(f"Opening medial curve plot...") 
                        #script to plot (transparent) surface and its medical curve crossing through
                        vis_medialcurve(subject_mesh, subject_medial_curve, base, subid)
                        
                    ###################################################################################
                    ###################################thickness measure###############################
                    
                    #Thickness is basically radial distance from the medial curve
                    #Distance is calculated in native space
                    #will later be "projected" on the template space after measure
                    
                    #check if thickness to be written
                    save_thickness = ((not os.path.exists(f"{subdir}/{base}_thickness.vtk")) or overwrite) and 'thickness' in metric
                    
                    if (save_thickness or need_native) and 'thickness' in metric:
                        if not silent: 
                            print("   Computing thickness...")
                        getting_thickness = save_thickness
                        #line to rendered as a 3D tube for VTK's implicit distance filter to actually work
                        tube_filter = vtk.vtkTubeFilter()
                        tube_filter.SetInputData(subject_medial_curve)
                        tube_filter.SetRadius(0.01) #minimum size to mimic the line
                        tube_filter.SetNumberOfSides(20) #polygons to make each segment a round circle
                        tube_filter.CappingOff()
                        tube_filter.Update()
                        medial_curve_tube = tube_filter.GetOutput()
                        
                        def compute_thickness_to_medial(mesh, medial_curve_tube):
                            distance_filter = vtk.vtkImplicitPolyDataDistance()
                            distance_filter.SetInput(medial_curve_tube) #set reference for distances
                            
                            #prepare vertex-wise surfarea array
                            vertexwise_thickness_np = np.zeros(mesh.GetNumberOfPoints())
                            
                            for i in range(mesh.GetNumberOfPoints()): #for each vertex
                                d = distance_filter.EvaluateFunction(mesh.GetPoint(i)) #calculate distance to medial curve
                                vertexwise_thickness_np[i] = abs(d)
                            return vertexwise_thickness_np
                        
                        vertexwise_thickness_np = compute_thickness_to_medial(subject_mesh, medial_curve_tube)
                        vertexwise_thickness_np = scalar_smooth(subject_mesh, vertexwise_thickness_np, smooth[0])
                        
                        #add thickness values to subject mesh
                        vertexwise_thickness_vtk = numpy_support.numpy_to_vtk(vertexwise_thickness_np, deep=True, array_type=vtk.VTK_FLOAT) 
                        vertexwise_thickness_vtk.SetName("thickness")
                        _ = subject_mesh.GetPointData().AddArray(vertexwise_thickness_vtk)
                        
                    else:
                        if not silent: 
                            if 'thickness' in metric:
                                print("   Thickness already computed.")
                        
                        getting_thickness=False
                    
                    
                    ###################################################################################
                    ###############################surface area measure################################
                    
                    #Following FreeSurfer's approach:
                    #"the area of a vertex is 1/3 of the area of all triangles that it is a member of, and it should sum to the area of the surface"
                    #https://www.mail-archive.com/freesurfer@nmr.mgh.harvard.edu/msg07738.html
                    #"is surface area represented vertex-wise, with a vertex' adjacent face's area added and divided by 3?
                    #-That is how the ?h.area file is created."
                    #https://www.mail-archive.com/freesurfer@nmr.mgh.harvard.edu/msg29355.html
                    
                    #check if surfarea to be written
                    save_surfarea = ((not os.path.exists(f"{subdir}/{base}_surfarea.vtk")) or overwrite) and 'surfarea' in metric
                    
                    if (save_surfarea or need_native) and 'surfarea' in metric:
                        if not silent: 
                            print("   Computing surface area...")
                            
                        getting_surfarea=save_surfarea
                        def get_surface_area(subject_mesh):
                            #read vertex coordinates
                            points = subject_mesh.GetPoints()
                            
                            #read triangles
                            cells = subject_mesh.GetPolys()
                            cells.InitTraversal()
                            id_list = vtk.vtkIdList()
                            
                            #prepare vertex-wise surfarea array
                            vertexwise_area_np = np.zeros(subject_mesh.GetNumberOfPoints())
                            
                            #for each triangle 
                            while cells.GetNextCell(id_list):
                                
                                #catch non-triangles and skip (shouldn't be there anyways)
                                if id_list.GetNumberOfIds() != 3:
                                    continue  
                                #get vertices of the triangle
                                v1 = np.array(points.GetPoint(id_list.GetId(0)))
                                v2 = np.array(points.GetPoint(id_list.GetId(1)))
                                v3 = np.array(points.GetPoint(id_list.GetId(2)))
                                
                                #triangle area
                                #http://dk81.github.io/dkmathstats_site/linalg-area-paraellogram.html#examples
                                #calculate two edges distance (xyz difference) vectors for two faces of the triangle
                                e1=v2-v1
                                e2=v3-v1
                                #cross product of the two returns a perpendicular distance vector (forming a parallelogram)
                                edgespan=np.cross(e1, e2)
                                #the norm of this vector is the area spanned by the parallelogram
                                area=np.linalg.norm(edgespan) 
                                area=area / 2.0 #the triangle is half that of the parallelogram
                                
                                #Each connected vertex get added 1/3 of that area
                                for i in range(3):
                                    vertexwise_area_np[id_list.GetId(i)] += area / 3.0
                                
                            #convert to vtkFloatArray
                            vertexwise_area_np = scalar_smooth(subject_mesh, vertexwise_area_np, smooth[1])
                            vertexwise_area_vtk = numpy_support.numpy_to_vtk(num_array=vertexwise_area_np, deep=True, array_type=vtk.VTK_FLOAT)
                            vertexwise_area_vtk.SetName("surfarea")
                                
                            return vertexwise_area_vtk
                        
                        #add surface area array to the mesh
                        _ = subject_mesh.GetPointData().AddArray(get_surface_area(subject_mesh))
                    else:
                        if not silent: 
                            if 'surfarea' in metric:
                                print("   Surface area already computed.")
                        
                        getting_surfarea=False
                    
                    ###################################################################################
                    ###############################curvature################################
                    
                    #Following VTK's mean curvature, with additional gaussian smoothing. 
                    #https://vtk.org/doc/nightly/html/classvtkCurvatures.html#details
                    #Inverted to mimick FreeSurfer's norm for the mean curvature (-curvature = convex,                 +curvature=concave) (cf. DOI: 10.1002/hbm.25776 figure 10)
                    
                    #check if curvature to be written
                    save_curvature = ((not os.path.exists(f"{subdir}/{base}_curvature.vtk")) or overwrite) and 'curvature' in metric
                    
                    if (save_curvature or need_native) and 'curvature' in metric:
                        if not silent: 
                            print("   Computing curvature...")
                        
                        getting_curv=save_curvature
                        
                        #get numpy array with vertex-wise mean curvature
                        def get_curv(mesh):
                            curv=vtkCurvatures()
                            curv.SetInputData(mesh)
                            curv.SetCurvatureTypeToMean() 
                            curv.InvertMeanCurvatureOn()  
                            curv.Update()
                            vertexwise_curv = curv.GetOutput().GetPointData().GetArray("Mean_Curvature") 
                            vtk_curv_np = numpy_support.vtk_to_numpy(vertexwise_curv)
                            return vtk_curv_np 
                        
                        vertexwise_curv_np = get_curv(subject_mesh)
                        vertexwise_curv_np = scalar_smooth(subject_mesh, vertexwise_curv_np, smooth[2])
                        #convert to vtkFloatArray
                        vertexwise_curv_vtk = numpy_support.numpy_to_vtk(num_array=vertexwise_curv_np, deep=True, array_type=vtk.VTK_FLOAT)
                        vertexwise_curv_vtk.SetName("curvature")
                        
                        #add curvature array to the mesh
                        _ = subject_mesh.GetPointData().AddArray(vertexwise_curv_vtk)
                    
                    else:
                        if not silent:
                            if 'curvature' in metric:
                                print("   Curvature already computed.")
                        
                        getting_curv=False
                    
                    ###################################################################################
                    #########################native-space metrics######################################
                    
                    #If you also want the vertex-wise metrics NOT projected to template space,
                    #you can save the aligned native space mesh (thickness and surfarea scalars attached)
                    if native_meshes and (overwrite or need_native):
                        if not silent: 
                            print(f"   Saving subject-space mesh to {subid}/native_space/...")
                        os.makedirs(f"{subdir}/native_space/", exist_ok=True)
                        
                        #save maximum rotation metadata so it can be reused by the visual report
                        #the visual report realigns for the sake of visual correspondance
                        arr = vtk.vtkFloatArray()
                        arr.SetName("max_rot")
                        arr.InsertNextValue(float(max_rot))
                        subject_mesh.GetFieldData().AddArray(arr)
                        
                        #guarantee overwriting
                        out_path=f"{subdir}/native_space/{base.lower()}_native.vtk"
                        if os.path.exists(out_path):
                            os.remove(out_path)
                        
                        writer = vtk.vtkPolyDataWriter()
                        writer.SetFileName(out_path)
                        writer.SetInputData(subject_mesh)
                        _ = writer.Write()
                    
                    if not silent: 
                        print("   Printing descriptive statistics...")
                        
                    #print native-space statistics summary either way
                    print_stats(subdir, subject_mesh, base, metric)
                    
                    ###################################################################################
                    #######################subject-to-template registration############################
                    
                    #if only native meshes were missing, this will skip the projection
                    #step 
                    if not (getting_thickness or getting_surfarea or getting_curv):
                        continue
                    
                    #We align the two object's medial curves via rigid rotation (to later improve the native-to-template values projection)
                    if not silent: 
                        print(f"   Alignment to {template} template...")
                    
                    #prepare the template's mesh and curve
                    template_mesh = load_mesh(f"{toolboxdata}/template_data/{template}/surfaces/{meshfile}")
                    template_mesh = rotator(template_mesh, template)
                    template_medial_curve = extract_medial_curve(template_mesh, base, n_slices=100)
                    
                    #function to get vertices to np coordinate arrays (N rows * 3 (xyz) columns)
                    def pts_to_array(polydata):
                        points = polydata.GetPoints()
                        return np.array([points.GetPoint(i) for i in range(points.GetNumberOfPoints())], dtype=np.float64)
                    
                    #reduce curve points to equal count
                    #function to reduce number of points in the curve for stability/speed (a maximum of 200 works well)
                    def uniform_subsample(points):
                        if len(points) <= 200:
                            return points
                            
                        idx = np.linspace(0, len(points) - 1, 200).round().astype(int) #evenly spaced along curve
                        return points[idx]
                    
                    #custom procrustres function (no scaling)
                    #aligns subject curve's coordinates without resizing to the template's curve coordinates
                    def rigid_procrustes(X, Y, max_rot):
                        #each curve imported as array (here X is subject, Y is template)
                        X = np.asarray(X, dtype=np.float64) 
                        Y = np.asarray(Y, dtype=np.float64)
                        #mean centring all coordinate values along the origin to facilitate rotation
                        mx = X.mean(axis=0)
                        my = Y.mean(axis=0) #means of x,y,z coordinates
                        Xc = X - mx
                        Yc = Y - my
                        
                        #solving the "procrustes problem" with alignment only
                        #basically, it finds an optimal orthogonal matrix with the best rotation of xyz required to align X's points to Y's 
                        cov_matrix = Xc.T @ Yc #gets dot product (covariance) between each possible pair of axes across points (3x3 matrix)
                        U, _, V = np.linalg.svd(cov_matrix) #Singular Value Decomposition (SVD)
                        #SVD basically gets rotation/reflection (across objects X-to-Y for matrix U, Y-to-X for matrix V) based on cov matrix
                        R = V.T @ U.T #the best rotation according to the procrustes solution
                        
                        #check if the matrix' determinant is -1: if so, means the points were mirrored to fit, but we want to preserve hemispheric "orientation", so signs are flipped back if that happens
                        if np.linalg.det(R) < 0:
                            V[-1, :] *= -1
                            R = V.T @ U.T 
                        
                        #limit rotation so it does not flip completely
                        rot = Rotation.from_matrix(R)
                        if rot.magnitude() > np.deg2rad(max_rot):  #limit rotation to 45 degrees radians
                            R = np.eye(3) #no rotation
                        
                        #get translation vector needed to shift rotated X so its points align with Y's
                        #while X is rotated optimally along the same axis, we also want it in the same space (without offset)
                        #basically the difference between template's centroids and subject's centroids along axis
                        t = my - R @ mx 
                        return R, t
                    
                    def align_subject_by_curve(subject_mesh, template_mesh,
                                                subject_medial_curve, template_medial_curve,
                                                max_rot):
                        #get curves
                        subj_curv = uniform_subsample(pts_to_array(subject_medial_curve))
                        tmpl_curv = uniform_subsample(pts_to_array(template_medial_curve))
                        #pad or truncate minimally if one curve smaller than 200
                        m = min(len(subj_curv), len(tmpl_curv))
                        subj_curv, tmpl_curv = subj_curv[:m], tmpl_curv[:m]
                        
                        #estimate rigid transform from curves
                        R, t = rigid_procrustes(subj_curv, tmpl_curv, max_rot)
                        
                        #apply obtained rotation/shift transforms the subject's points
                        subj_aligned = vtk.vtkPolyData()
                        subj_aligned.DeepCopy(subject_mesh)
                        V = pts_to_array(subj_aligned)
                        V_aligned = (R @ V.T).T + t #applies optimal rotation R, and shift t to its coordinates
                        
                        #convert array back to VTK polydata points
                        vtk_pts = vtk.vtkPoints()
                        vtk_pts.SetNumberOfPoints(len(V_aligned))
                        for i, p in enumerate(V_aligned):
                            vtk_pts.SetPoint(i, float(p[0]), float(p[1]), float(p[2]))
                        subj_aligned.SetPoints(vtk_pts)
                        subj_aligned.Modified()
                        
                        return subj_aligned, R, t
                    
                    aligned_subject_mesh, R, t = align_subject_by_curve(
                        subject_mesh, template_mesh,
                        subject_medial_curve, template_medial_curve,
                        max_rot)
                    
                    #additional alignment of subject mesh to template mesh at the vertex level 
                    #for optimisation (Iterative Closest Point)
                    icp = vtk.vtkIterativeClosestPointTransform()
                    icp.SetSource(aligned_subject_mesh)
                    icp.SetTarget(template_mesh)
                    icp.GetLandmarkTransform().SetModeToSimilarity()
                    icp.SetMaximumNumberOfIterations(50)
                    icp.Update()
                    transform_filter = vtk.vtkTransformPolyDataFilter()
                    transform_filter.SetInputData(aligned_subject_mesh)
                    transform_filter.SetTransform(icp)
                    transform_filter.Update()
                    aligned_subject_mesh = transform_filter.GetOutput()
                    
                    ########################################################################################
                    ##############################native-to-template projection#############################
                    
                    #We use he Nearest Neighbor method to project native values to template space 
                    #works fairly well as shapes are not too complex and aligned
                    if not silent:
                        print("   Projecting subject-space data to template space...")
                    
                    def native_to_template(aligned_subject_mesh, template_mesh, scalarname):
                        #setting locator for subject mesh points
                        locator = vtk.vtkPointLocator()
                        locator.SetDataSet(aligned_subject_mesh)
                        locator.BuildLocator()
                        #activated named scalar
                        aligned_subject_mesh.GetPointData().SetActiveScalars(scalarname)
                        
                        #prepare projected scalar array
                        template_scalar_array = vtk.vtkFloatArray()
                        template_scalar_array.SetName(scalarname)
                        
                        #For each vertex in the template mesh, assign scalar value
                        for i in range(template_mesh.GetNumberOfPoints()):
                            pt = template_mesh.GetPoint(i)
                            nearest_id = locator.FindClosestPoint(pt)
                            if nearest_id >= 0 and nearest_id < aligned_subject_mesh.GetPointData().GetScalars().GetNumberOfTuples():
                                template_scalar_array.InsertNextValue(aligned_subject_mesh.GetPointData().GetScalars().GetValue(nearest_id))
                            else:
                                template_scalar_array.InsertNextValue(0.0)  #if no projection feasible
                            
                        _ =template_mesh.GetPointData().AddArray(template_scalar_array)
                        
                        #save mesh in template space
                        if not silent: 
                            print(f"   Saving to {subid}/{base.lower()}_{scalarname.lower()}.vtk")
                        
                        saved_mesh = vtk.vtkPolyData()
                        saved_mesh.DeepCopy(template_mesh) 
                        saved_mesh.GetPointData().Initialize() #clears all arrays
                        saved_mesh.GetPointData().SetScalars(template_scalar_array)
                        
                        #guarantee overwriting
                        out_path=f"{subdir}/{base.lower()}_{scalarname.lower()}.vtk"
                        if os.path.exists(out_path):
                            os.remove(out_path)
                        
                        writer = vtk.vtkPolyDataWriter()
                        writer.SetFileName(out_path)
                        writer.SetInputData(saved_mesh)
                        _ = writer.Write()
                        
                        return template_mesh
                    
                    #project subject's scalars to template space
                    if getting_thickness:
                        subject_mesh_templatespace=native_to_template(aligned_subject_mesh, template_mesh, 'thickness')
                    if getting_surfarea:
                        subject_mesh_templatespace=native_to_template(aligned_subject_mesh, template_mesh, 'surfarea')
                    if getting_curv:
                        subject_mesh_templatespace=native_to_template(aligned_subject_mesh, template_mesh, 'curvature')
                    
                    #########################################################################
                    ##############################subROI stats###############################
                    
                    #if subsegmentations available for that ROI, also compute them too
                    #Atlas ROIs are only in template space, this is not in native space but in template space
                    if template=='fsaverage':
                        print_stats_atlas(subdir, subject_mesh_templatespace, base, metric, template, toolboxdata)
                    
                    #########################################################################
                    ##############################plot#######################################
                    
                    if plot_projection:
                        if not silent:
                            print(f"Opening projection plot...") 
                        #to visualise subject and template's thickness surfaces next to each other
                        if getting_thickness:
                            vis_nativetotemplate(aligned_subject_mesh, subject_mesh_templatespace, 'thickness', base, subid, template)
                        if getting_surfarea:
                            vis_nativetotemplate(aligned_subject_mesh, subject_mesh_templatespace, 'surfarea', base, subid, template)
                        if getting_curv:
                            vis_nativetotemplate(aligned_subject_mesh, subject_mesh_templatespace, 'curvature', base, subid, template)
                        
                else:
                    if not silent: 
                        print(f"=> {base} surface metrics already computed.")
                          
        else:
            if not silent: 
                print(f"=> No mesh file (.vtk) found at all for {subid}.")
        
        if os.path.exists(fname):
            os.remove(fname)  #cleanup tmp file
    
    if not silent: 
            print(f"Surface metrics stored to {outputdir}/surface_metrics/")

###################################################################
###################################################################
#scalar smoother (applies to metrics values on native-space meshes)

def scalar_smooth(mesh, scalararray, FWHM) :
    
    if FWHM > 0:
        #get triangles' edges and make an edge list
        faces = np.array(pv.wrap(mesh).faces.reshape((-1, 4))[:, 1:4]) #triangles Nx3
        #build edges from triangles
        edges = np.vstack([faces[:, [0, 1]],faces[:, [1, 2]],faces[:, [2, 0]]])
        edges = edges + 1 #1-based in brainstat's smoother
        edges = np.sort(edges, axis=1) #normalize order
        edges=np.int64(edges)
        
        #adapted from BrainStat's mesh_smooth
        #https://brainstat.readthedocs.io/en/master/_modules/brainstat/mesh/data.html#mesh_smooth
        #© Copyright 2021, MICA Lab, CNG Lab Revision 1f3068fb.
        v = len(scalararray) 
        niter = int(np.ceil(FWHM**2 / (2 * np.log(2))))
        agg_1 = np.bincount(edges[:, 0], minlength=(v + 1)) * 2
        agg_2 = np.bincount(edges[:, 1], minlength=(v + 1)) * 2
        Y1 = (agg_1 + agg_2)[1:]
        
        Ys = scalararray.copy()
        for _ in range(niter):
            Y = Ys[edges[:, 0]-1] + Ys[edges[:, 1]-1]
            agg_tmp1 = np.bincount(edges[:, 0], Y, (v + 1))[1:]
            agg_tmp2 = np.bincount(edges[:, 1], Y, (v + 1))[1:]
            with np.errstate(invalid="ignore"):
                Ys = (agg_tmp1 + agg_tmp2) / Y1
    else:
        Ys = scalararray.copy()
    
    return Ys

###################################################################
###################################################################
#rotator script to adapt meshes depending on template

def rotator(mesh, template):
    if template=='fslfirst':
        #rotation
        transform = vtk.vtkTransform()
        transform.RotateX(-90)
        tf = vtk.vtkTransformPolyDataFilter()
        tf.SetTransform(transform)
        tf.SetInputData(mesh)
        tf.Update()
        return tf.GetOutput()
    else:
        return mesh

###################################################################
###################################################################
#function to write down summary statistics in a .txt

def print_stats(subdir, mesh, base, metric):
    os.makedirs(f"{subdir}/stats", exist_ok=True)
    #if metric is a single string, turn to list so it can still be looped
    metric = metric if isinstance(metric, (list, tuple)) else [metric]
    #one table for each metric separately
    for scalarname in metric:
        if mesh.GetPointData().HasArray(scalarname):
            #predefined row and column names 
            labels = ["left-accumbens-area", "right-accumbens-area", "left-amygdala", "right-amygdala",
                "left-caudate", "right-caudate", "left-cerebellum-cortex", "right-cerebellum-cortex",
                "left-hippocampus", "right-hippocampus", "left-pallidum", "right-pallidum",
                "left-putamen", "right-putamen", "left-thalamus", "right-thalamus",
                "left-ventraldc", "right-ventraldc", "brain-stem"]
            columns = ["mean", "sd", "min", "max", "range", "n_vert"]
            
            #load or initialize table
            outfile = f"{subdir}/stats/{scalarname}_stats.txt"
            if os.path.exists(outfile):
                df = pd.read_csv(outfile, sep="\t", index_col="label")
            else:
                df = pd.DataFrame(index=labels, columns=columns) 
            
            #get scalar's stats for that ROI
            arr = mesh.GetPointData().GetArray(scalarname)
            data = np.array([arr.GetValue(i) for i in range(arr.GetNumberOfTuples())])
            stats= [np.mean(data), np.std(data), np.min(data), np.max(data), np.max(data) - np.min(data), 
                    mesh.GetNumberOfPoints()]
            df.loc[base] = stats
            # Save table
            df.to_csv(outfile, sep="\t", index_label="label", float_format="%.3f")

#summary statistics for atlas sub-segmentations based on anatomical atlas
def print_stats_atlas(subdir, mesh, base, metric, template, toolboxdata):
    #should already exist 
    os.makedirs(f"{subdir}/stats", exist_ok=True)
    #get n_vert per ROI as reference
    roi_id_path = f"{toolboxdata}/template_data/fsaverage/surfaces/allaseg_roi_id.txt"
    roi_lookup = pd.read_csv(roi_id_path, sep='\t')  
    #get atlas array with subsection labels 
    arraypath = f'{toolboxdata}/template_data/{template}/atlas/anatomical_atlas_{template}.npy' #labelled atlas vertices
    
    if os.path.isfile(arraypath):
        atlasarray=np.load(arraypath)
        atlas_lookup=pd.read_csv(f'{toolboxdata}/template_data/{template}/atlas/anatomical_atlas_{template}_names.txt')
        
        #read atlas labels that match roi name
        #list sub-labels included in the present roi (listed in 'roi' column)
        subrois = atlas_lookup[(atlas_lookup['roi'] == base)]
        #Cerebellar Vermis is a problem since it is technically one label, but overlaps two separate mesh/set of vertices. So we will stores stats separately per hemisphere in the table: Vermis_XXX_L/Vermis_XXX_R
        if base == 'left-cerebellum-cortex':
            subrois = atlas_lookup[(atlas_lookup['roi'] == base) | (atlas_lookup['roi'] == 'cerebellum-cortex')].copy()
            subrois.loc[subrois['new_label'].str.contains('Vermis'),'new_label'] = subrois['new_label'] + '_L'
        elif base == 'right-cerebellum-cortex':
            subrois = atlas_lookup[(atlas_lookup['roi'] == base) | (atlas_lookup['roi'] == 'cerebellum-cortex')].copy()
            subrois.loc[subrois['new_label'].str.contains('Vermis'),'new_label'] = subrois['new_label'] + '_R'
        
        #get n_vert for that specific roi (inside allaseg_roi_id.txt)
        roi_row = roi_lookup.set_index('label').loc[base]
        #identify corresponding vertices in atlas data
        start = int(roi_row.n_vert_cumul - roi_row.n_vert)
        end = int(roi_row.n_vert_cumul)
        atlas_id_map = atlasarray[start:end]
        
        if len(atlas_id_map) != mesh.GetNumberOfPoints():
            raise ValueError(f"Documented ROI length ({len(atlas_id_map)}) doesn't match mesh vertex count ({mesh.GetNumberOfPoints()})")
        
        #if metric is a single string, turn to list so it can still be looped
        metric = metric if isinstance(metric, (list, tuple)) else [metric]
        #one table for each metric separately
        for scalarname in metric:
            if mesh.GetPointData().HasArray(scalarname):
                #stat sheet with predefined row and column names  for this measure
                #drop unified vermis and replace it with hemisphere-wise vermis:
                labels = np.array(atlas_lookup.loc[~atlas_lookup['new_label'].str.contains('Vermis'), 'new_label'])
                vermisl=np.array(atlas_lookup.loc[atlas_lookup['new_label'].str.contains('Vermis'),'new_label'] + '_L')
                vermisr=np.array(atlas_lookup.loc[atlas_lookup['new_label'].str.contains('Vermis'),'new_label'] + '_R')
                labels=np.append(labels, np.append(vermisl, vermisr))
                
                columns = ["mean", "sd", "min", "max", "range", "n_vert"]
                #load or initialize table
                outfile = f"{subdir}/stats/{scalarname}_stats_atlas.txt"
                if os.path.exists(outfile):
                    df = pd.read_csv(outfile, sep="\t", index_col="label")
                else:
                    df = pd.DataFrame(index=labels, columns=columns) 
                
                #get vertex-wise metrics values to an array
                metricscalar = mesh.GetPointData().GetArray(scalarname)
                scalararr = np.array([metricscalar.GetValue(i) for i in range(metricscalar.GetNumberOfTuples())])
                #loop through sub-labels
                for _, row in subrois.iterrows():
                    #get vertex coordinates that match this sublabel
                    sub_label = row['new_label']
                    vert_mask = atlas_id_map == int(row['new_id'])
                    #safeguard:
                    if int(vert_mask.sum()) == 0:
                        warnings.warn(f"{sub_label} absent from mesh. No stats computed.")
                        continue  #no vertex matches it, known case: Vermis_
                    #get mean values for vertex-wise values within that sublabel
                    sub_data = scalararr[vert_mask]
                    df.loc[sub_label] = [
                        np.mean(sub_data), np.std(sub_data), np.min(sub_data),
                        np.max(sub_data), np.max(sub_data) - np.min(sub_data), int(vert_mask.sum())]
                
                df.to_csv(outfile, sep="\t", index_label="label", float_format="%.3f")

###################################################################
###################################################################
#function to determine medial curve from mesh
# - mesh is a vtk polydata object
# - base is name of ROI (matters as brain-stem and cerebella get a special treatment)
# - n_slices is the number of planes cut through the mesh in order to create the curve crossing through their centroids (the higher the more detailed the curve)
# - n_points is the number of actual connecting points subdividing dot-to-dot segments across the curve (the lower the smoother)
 
def extract_medial_curve(mesh, base, n_slices=100, n_points=25, curved_ends=True):
    #make array of vertices 3D coordinates
    points = np.array([mesh.GetPoint(i) for i in range(mesh.GetNumberOfPoints())])
    
    #DIRECTIONAL AXIS IDENTIFICATION
    #sklearn's principal component analysis, helps find the directional axis across the mesh
    #get vertices that vary the most in the mesh (i.e., the direction across which it extends the most)
    #this is used to determine the ends of the surface which works well especially for "cylinder/banana" shapes
    pca = PCA(n_components=3)
    pca.fit(points)
    directions = pca.components_[0] #xyz values of the widest identified directional axis (1st component)
    projected = points @ directions #dot product: quantifies how far/close each vertex is along that directional axis
    min_val, max_val = projected.min(), projected.max() #ends are the farthest vertices on both sides of that axis
    
    #for more vertical structure, the ends are more straight forward ("inferior"-"superior" ends)
    #also using this directionality for amygdala as too ambiguous (risk of medial curve being horizontal instead of vertical)
    if ("cerebellum" in base) or ("brain-stem" in base) or ("amygdala" in base):
        #We pick the idx closest to the average 2% lowest Y and 2% highest Y of the vertices
        #This prevents a non representative sharp vertex from becoming the target
        order = np.argsort(points[:, 1])
        k = max(5, int(0.02 * len(points))) # ~2% of vertices at each end
        superior_point = points[order[:k]].mean(axis=0)
        inferior_point = points[order[-k:]].mean(axis=0)
        # axis vector from superior to inferior
        directions = inferior_point - superior_point
        directions /= np.linalg.norm(directions) #normalize
        # project points along this axis
        projected = points @ directions
        min_val, max_val = projected.min(), projected.max()
    
    slice_range = np.linspace(min_val, max_val, n_slices) #100 points in between where a slice will be made
    slice_positions = [directions * pos for pos in slice_range] #each position gets assigned a 3D coordinate
    
    #CENTROIDS DEFINITION
    #get centroid of each slice (through which the medial curve will be drawn)
    centroids, radii = [], []
    for position in slice_positions:
        plane = vtk.vtkPlane() #makes artificial plane
        #use directional axis so vtk knows how is the slice angled
        plane.SetOrigin(position)
        plane.SetNormal(directions) 
        cutter = vtk.vtkCutter() #create a slice using the plane
        cutter.SetCutFunction(plane)
        cutter.SetInputData(mesh)
        cutter.Update()
        slice_poly = cutter.GetOutput()
        #only get centroid if the slice actually cuts any 3D space (otherwise, 0 vertex)
        if slice_poly.GetNumberOfPoints() > 0:
            pts = np.array([slice_poly.GetPoint(i) for i in range(slice_poly.GetNumberOfPoints())])
            centroid = pts.mean(axis=0)
            centroids.append(centroid) 
            radii.append(np.linalg.norm(pts - centroid, axis=1).max()) #record how wide this slice is
    
    #extra filtering of the medial curve (cerebellum handled later for ROI-specific constraints)
    from scipy.ndimage import gaussian_filter1d
    if "cerebellum" not in base:
        centroids = list(gaussian_filter1d(np.array(centroids), sigma=3, axis=0, mode="nearest"))
    
    #FLATTENING OF AXIS ENDS
    #does not apply for cerebellum, see above chunk
    #because the ends are usually differently shaped (not clear cut cylinder), 
    #the slicing tends to go sideways at the ends of the curve, so we stop "drawing" after 80% of the 
    #curve is complete, the last 10% will be assumed to be going straight along the same "core" direction. 
    #It's an assumption but it works well for the tested subcortices
    #get "core" 80% of the medial curve
    trim = 0.25 if "accumbens" in base else 0.1  #accumbens get 25% of each end as dodgier ends
    core = centroids[int(len(centroids) * trim):int(len(centroids) * (1 - trim))]
    
    #Will extend each end (remaining 10% tails) in a straight line until centroids intersect with mesh
    box = vtk.vtkOBBTree() #make a "oriented bounding box" that will be used to detect when line reach boundary
    box.SetDataSet(mesh)
    box.BuildLocator()
    def extender(start_pt, direction): 
        #max_dist in case the line gets drawn outside by error, in which case it would extend infinitely
        search_dist=50
        max_dist=5
        step=0.5
        for i in range(1, int(search_dist / step)): #iterates every new line segment added
            next_pt = start_pt + direction * (i * step)
            points = vtk.vtkPoints() #placeholder for coordinate of the intersection
            box.IntersectWithLine(start_pt, next_pt, points, None) #check if line intersects with box
            if points.GetNumberOfPoints() > 0: #vertices at that point, if there are some then you've reached the mesh 
                return np.array(points.GetPoint(0)) #return intersection's coordinate
        
        warnings.warn(f"The end of the surface was not found when drawing the {base} medial curve. An arbitrary ending ({max_dist} mm) will be chosen")
        return start_pt + direction * max_dist #if it never gets found, will define end as max_dist from start
    
    #define the two end directions 
    #end location": specially refined for cerebellum and accumbens as too much spread across participants
    if "cerebellum" in base:
        #stop the core at the widest slice in the middle of the structure, then bend down
        #to the surface directly below it, so the lower rim cannot drag the curve forward
        lo, hi = int(len(centroids) * 0.4), int(len(centroids) * 0.6) #40-60% of the curve, half way of the cerebellum being where the widest slices sit
        widest = lo + int(np.argmax(radii[lo:hi]))
        core = centroids[int(len(centroids) * 0.1):widest + 1]
        #makes sure it crosses through for the cavity inner surfaces to the true outer end destination
        start_pt=core[-1]
        max_dist=200
        #sets outermost surface point along a long line from start_pt
        hits = vtk.vtkPoints()
        box.IntersectWithLine(start_pt, start_pt + directions * max_dist, hits, None)
        pts = np.array([hits.GetPoint(i) for i in range(hits.GetNumberOfPoints())])
        ext_end=pts[np.argmax((pts - start_pt) @ directions)]
        if hits.GetNumberOfPoints() > 0:
            pts = np.array([hits.GetPoint(i) for i in range(hits.GetNumberOfPoints())])
            ext_end = pts[np.argmax((pts - start_pt) @ directions)]
        else: #line missed the mesh: fall back to the old behaviour
            ext_end = extender(core[-1], directions)
        
        tail = curved_tail(core[-1], core[-1] - core[-4], ext_end)
        ext_start = extender(core[0], -directions)
        extended_core = [ext_start] + core + tail + [ext_end]
    elif "accumbens" in base:
        #straight along the fixed axis (too much zig zagging)
        ext_start = extender(core[0], -directions)
        ext_end = extender(core[-1], directions)
        extended_core = [ext_start] + core + [ext_end]
    else:
        nslice = 5 
        #the extensions continue in the curve's own direction at each tip, so they join without an angle
        def end_direction(tip, inner, axis, max_angle=45):
            """Direction the curve is heading at its tip (from the inner point toward the tip).
            Falls back to the axis if it points more than max_angle degrees away from it"""
            d = tip - inner
            if np.linalg.norm(d) == 0:
                return axis
            
            d = d / np.linalg.norm(d)
            return d if np.degrees(np.arccos(np.clip(d @ axis, -1, 1))) <= max_angle else axis
        
        #direction comes from the 5th slice before the tip to get a broader direction
        ext_start = extender(core[0], end_direction(core[0], core[nslice], -directions))
        ext_end = extender(core[-1], end_direction(core[-1], core[-1 - nslice], directions))
        extended_core = [ext_start] + core + [ext_end]
    
    #LINE BUILDING
    #builds 3D line (made of centroids)
    spline_points = vtk.vtkPoints()
    for pt in extended_core:
        spline_points.InsertNextPoint(pt)
    
    parametric_spline = vtk.vtkParametricSpline()
    parametric_spline.SetPoints(spline_points)
    
    #smooth curve
    spline_source = vtk.vtkParametricFunctionSource()
    spline_source.SetParametricFunction(parametric_spline)
    spline_source.SetUResolution(n_points)  #N subdivisions
    spline_source.Update()
    
    core_poly = spline_source.GetOutput()
    
    #OUTPUT MEDIAL CURVE
    medial_curve = core_poly
    return medial_curve

#Special script for the cerebellar medial curve, as the bottom end is ambiguous.
#We add a smoother so we get a line leaving halfway through to a consistent lower end,
#instead of leaving it completely free to find its centroid (excessive spread across subjects)

def curved_tail(start, heading, target, n=6):
    """Points leading from `start` to `target` (target itself not included).
    They begin by continuing along `heading` (the way the curve was already going),
    then turn gradually toward the target, so there is no sharp drop."""
    heading = heading / np.linalg.norm(heading)
    reach = np.linalg.norm(target - start)
    points = []
    for s in np.linspace(0, 1, n + 2)[1:-1]:
        continue_on = start + heading * reach * s     # keep going the same way
        go_to_target = start + (target - start) * s   # head straight for the target
        w = s * s * (3 - 2 * s)                       # blend weight: 0 -> 1, eased at both ends
        points.append((1 - w) * continue_on + w * go_to_target)
    return points
###################################################################
###################################################################
#visualiser to look at the surface with the medial curve crossing through

def vis_medialcurve(mesh, medial_curve, base='', subid=''):
    
    #flip for consistency with later mesh
    def flip_y(polydata):
        points = polydata.GetPoints()
        for i in range(points.GetNumberOfPoints()):
            x, y, z = points.GetPoint(i)
            points.SetPoint(i, x, -y, z)
        polydata.Modified()
    
    mesh_vis = copy.deepcopy(mesh)
    medial_curve_vis = copy.deepcopy(medial_curve)
    flip_y(mesh_vis)
    flip_y(medial_curve_vis)
    
    #surface mesh 
    subject_mapper = vtk.vtkPolyDataMapper()
    subject_mapper.SetInputData(mesh_vis)
    subject_mapper.SetScalarVisibility(False)
    subject_actor = vtk.vtkActor()
    subject_actor.SetMapper(subject_mapper)
    subject_actor.GetProperty().SetColor(1, 0, 0) #red
    subject_actor.GetProperty().SetOpacity(0.3)
    
    #curve mesh
    curve_mapper = vtk.vtkPolyDataMapper()
    curve_mapper.SetInputData(medial_curve_vis)
    curve_actor = vtk.vtkActor()
    curve_actor.SetMapper(curve_mapper)
    curve_actor.GetProperty().SetColor(0, 0, 0) #black
    curve_actor.GetProperty().SetLineWidth(3.0)
    
    #render
    renderer = vtk.vtkRenderer()
    renderer.AddActor(subject_actor)
    renderer.AddActor(curve_actor)
    renderer.SetBackground(1, 1, 1)
    render_window = vtk.vtkRenderWindow()
    render_window.AddRenderer(renderer)
    render_window.SetSize(1200, 800)
    #flip Y axis of camera as VTK coord syst not following RAS
    renderer.ResetCamera()
    renderer.ResetCameraClippingRange()
    
    #add interactor for rotation
    interactor = vtk.vtkRenderWindowInteractor()
    interactor.SetRenderWindow(render_window)
    interactor.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())
    
    #axis pointer widget
    # Create the axes actor 
    axes = vtk.vtkAxesActor()
    flipaxis = vtk.vtkTransform() 
    flipaxis.Scale(1, -1, -1) #fix the Z/Y axis as this coord sys reverses it
    axes.SetUserTransform(flipaxis)
    widget = vtk.vtkOrientationMarkerWidget() 
    widget.SetOrientationMarker(axes) 
    widget.SetInteractor(interactor) 
    widget.SetEnabled(True) 
    widget.InteractiveOn()
    
    render_window.Render()
    render_window.SetWindowName(f"{subid} - {base} medial curve")
    interactor.Initialize()
    interactor.Start()

###################################################################
###################################################################
#visualiser for the subject and template's surface-based data next to each other and check
#if the projection from native space to template space was successful

def vis_nativetotemplate(aligned_subject_mesh, subject_mesh_templatespace, scalarname, base='', subid='', template=''):
    subj = pv.wrap(aligned_subject_mesh).copy() 
    fsavg = pv.wrap(subject_mesh_templatespace).copy()
    subj.set_active_scalars(scalarname)
    fsavg.set_active_scalars(scalarname)
    
    #distance the two relatively to their own surface boundaries
    subj_size_x = subj.bounds[1] - subj.bounds[0]
    fsavg_size_x = fsavg.bounds[1] - fsavg.bounds[0]
    spacing = max(subj_size_x, fsavg_size_x) * 0.6  #distancing relative to mesh width
    subj.points = subj.points + np.array([-spacing, 0, 0])
    fsavg.points = fsavg.points + np.array([spacing, 0, 0])
    #flip Y to match RAS conventions
    subj.points = subj.points @ np.diag([1,-1,1]) 
    fsavg.points = fsavg.points @ np.diag([1,-1,1])
    
    p = pv.Plotter(window_size=(1200,600))
    p.set_background("white")
    p.add_mesh(subj, scalars=scalarname, cmap="jet_r", nan_color="red")
    p.add_mesh(fsavg, scalars=scalarname, cmap="jet_r", nan_color="red")
    
    p.add_scalar_bar(title=scalarname, color="black", vertical=True, position_x=0.8, position_y=0.9, width=0.05, height=0.8)
    pv.global_theme.colorbar_orientation = 'vertical'
    pv.global_theme.colorbar_horizontal.position_y = 0.9
    
    #camera settings
    p.camera.focal_point = subj.center #adapt focal point to the mesh's centre
    p.camera.position = (subj.center[0], subj.center[1], subj.center[2]+200) #face opposite of Z
    p.camera.up = (0, 1, 0)   #force Y axis up
    p.add_axes(interactive=True) #axis pointer helper
    
    #hovering function to view which mesh is which
    #create text actor that will show next to cursor
    label_actor = vtkTextActor() 
    label_actor.GetTextProperty().SetColor(0,0,0) 
    label_actor.GetTextProperty().SetFontSize(18) 
    label_actor.GetPositionCoordinate().SetCoordinateSystemToDisplay()
    label_actor.SetVisibility(False) 
    p.renderer.AddActor(label_actor)
    #"picker" to track cell the cursor is hovering
    picker = pv._vtk.vtkCellPicker()
    picker.SetTolerance(0.0005)
    def mouse_track(obj, event):
        x,y = obj.GetEventPosition()
        picker.Pick(x,y,0,p.renderer)
        picked_actor = picker.GetActor()
        if picked_actor:
            if picked_actor.GetMapper().GetInput()==subj:
                label_actor.SetInput("Subject")
                label_actor.SetPosition(x+10,y+10)
                label_actor.SetVisibility(True)
            elif picked_actor.GetMapper().GetInput()==fsavg:
                label_actor.SetInput(f"{template}")
                label_actor.SetPosition(x+10,y+10)
                label_actor.SetVisibility(True)
            else:
                label_actor.SetVisibility(False)
        else:
            label_actor.SetVisibility(False)
        p.render()
        
    p.iren.add_observer("MouseMoveEvent", mouse_track)
    
    p.show(title=f"{subid} - {base} {scalarname}")
