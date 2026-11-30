"""Subcortical surface-based analysis toolbox."""

import numpy as np
if not hasattr(np, "Inf"):
    np.Inf = np.inf #monkey patch as old BrainStat is incompatible with numpy 2.0
from subcortexmesh.template_data_fetch import (template_data_fetch)
from subcortexmesh.subseg_getvol import (subseg_getvol)
from subcortexmesh.vol2surf import (vol2surf)
from subcortexmesh.mesh_metrics import (mesh_metrics)
from subcortexmesh.cifti_metrics import (cifti_metrics)
from subcortexmesh.merge_tools import (merge_all)
from subcortexmesh.merge_tools import (vis_merged)
from subcortexmesh.merge_tools import (vis_merged_flat)
from subcortexmesh.qc_tools import (surf_qcplot)
from subcortexmesh.qc_tools import (autoqc_outliers)
from subcortexmesh.qc_tools import (visual_qc_report)
from subcortexmesh.stat_tools import (slm_analysis)
from subcortexmesh.stat_tools import (slm_plot)
from subcortexmesh.stat_tools import (cluster_summary)
from subcortexmesh.stat_tools import (cohortwide_stats)
from subcortexmesh.scm_all_tools import (scm_all)
from subcortexmesh.scm_all_tools import (clear_scm_tmp)

__all__ = [
    "template_data_fetch",
    "subseg_getvol",
    "vol2surf",
    "mesh_metrics",
    "cifti_metrics",
    "merge_all",
    "vis_merged",
    "vis_merged_flat",
    "surf_qcplot",
    "autoqc_outliers",
    "visual_qc_report",
    "slm_analysis",
    "slm_plot",
    "cluster_summary",
    "cohortwide_stats",
    "scm_all",
    "clear_scm_tmp"
]