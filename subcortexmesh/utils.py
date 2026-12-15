import tempfile
import os

#####################################################################################
#####################Small helper for SCM tmp directory##############################

def get_lockdir():
    """ Get path of SubCortexMesh temporary directory
    
    Checks if default tmp dir is accessible to create the "subcortexmesh_processes" directory where temporary processing files are saved to make sure parallel processes don't overlap. If writing permission is not given on the system's tmp/, it will make a tmp/ directory in the user's home directory instead.
    
    Returns
    -------
        lockdir : str
        A path to the tmp/ directory
    """
    lockdir = os.path.join(tempfile.gettempdir(), "subcortexmesh_processes")
    try:
        os.makedirs(lockdir, exist_ok=True)
        if not os.access(lockdir, os.W_OK | os.X_OK):
            raise PermissionError(lockdir)
    except OSError:
        lockdir = os.path.join(os.path.expanduser("~"), "tmp", "subcortexmesh_processes")
        os.makedirs(lockdir, exist_ok=True)
    return lockdir