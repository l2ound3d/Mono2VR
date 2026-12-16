try:
    from mono2vr.paths import apply_local_env
except ImportError:
    pass
else:
    apply_local_env()
