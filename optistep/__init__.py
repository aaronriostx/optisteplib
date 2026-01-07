# Import finite difference schemes
from ._finite_differences import *

# Import step size selection methods
from ._curtis_reid import *
from ._gill_murray import *
from ._autodx import *
from ._projection_method import *

# Import utilities
from ._utils import *

welcome_logo = r"""

 ██████╗ ██████╗ ████████╗██╗███████╗████████╗███████╗██████╗ ██╗     ██╗██████╗ 
██╔═══██╗██╔══██╗╚══██╔══╝██║██╔════╝╚══██╔══╝██╔════╝██╔══██╗██║     ██║██╔══██╗
██║   ██║██████╔╝   ██║   ██║███████╗   ██║   █████╗  ██████╔╝██║     ██║██████╔╝
██║   ██║██╔═══╝    ██║   ██║╚════██║   ██║   ██╔══╝  ██╔═══╝ ██║     ██║██╔══██╗
╚██████╔╝██║        ██║   ██║███████║   ██║   ███████╗██║     ███████╗██║██████╔╝
 ╚═════╝ ╚═╝        ╚═╝   ╚═╝╚══════╝   ╚═╝   ╚══════╝╚═╝     ╚══════╝╚═╝╚═════╝ 
      A library for optimal step size search for accurate finite differences     
                                                                                 
                                   v0.1.0-beta                                   
                              Author: G. Aaron Rios                              
"""

print(welcome_logo)