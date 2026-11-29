"""Invalidate native pixel caches when row count or actual view identities change."""
import numpy as np


def invalidate_new_views(cache,uids):
    previous=cache.get('uid')
    if previous is not None and not np.array_equal(previous,uids):
        cache.clear();return True
    return False
