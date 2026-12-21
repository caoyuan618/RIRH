# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
def make_data_loader(*args, **kwargs):
    from .build import make_data_loader as build_loader

    return build_loader(*args, **kwargs)
