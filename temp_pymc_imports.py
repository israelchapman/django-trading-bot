# Import PyMC (v4+) at the module level
try:
    import pymc as pm
    import aesara.tensor as at  # PyMC uses Aesara as backend
    PYMC_AVAILABLE = True
    
    # Try to import ArviZ for diagnostics
    try:
        import arviz as az
        ARVIZ_AVAILABLE = True
    except ImportError:
        ARVIZ_AVAILABLE = False
        logger.warning("ArviZ is not installed. Some diagnostic functions may be limited.")
except ImportError:
    PYMC_AVAILABLE = False
    logger.warning("PyMC is not installed. BayesianNeuralNetwork will not be available.")